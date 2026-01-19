# context_manager.py
# Grokの文脈欠落を防ぐシンプルなラッパー（改良版）
# 必要: pip install requests python-dotenv

import os
import json
import time
import requests
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

XAI_API_KEY = os.getenv("XAI_API_KEY")
if not XAI_API_KEY:
    raise ValueError("XAI_API_KEY が .env に設定されていません")

# ---- settings ----
API_URL = os.getenv("XAI_API_URL", "https://api.x.ai/v1/chat/completions")
MODEL = os.getenv("XAI_MODEL", "grok-4.1")

STORE_FILE = os.getenv("STORE_FILE", "conversation_store.jsonl")

# 「履歴注入」用の予算（入力側の上限を安全側に近似）
# ※ model の実コンテキスト上限が大きくても、ここは「劣化を抑える」ための運用値
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "8000"))

# 返信側の上限
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "2048"))

TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))

# 要約のトリガー（この値を超えたら要約フェーズに入る）
SUMMARIZE_TRIGGER_TOKENS = int(os.getenv("SUMMARIZE_TRIGGER_TOKENS", "6500"))

# 要約そのものに割り当てる最大トークン
SUMMARY_MAX_TOKENS = int(os.getenv("SUMMARY_MAX_TOKENS", "700"))

# “固定の前提” を置く場所（必要なら env で差し替え）
BASE_SYSTEM_PROMPT = os.getenv(
    "BASE_SYSTEM_PROMPT",
    "あなたはGrokです。会話の整合性を最優先し、事実・前提・決定事項を維持して回答してください。"
)

# ---- utils ----
def approx_token_count(text: str) -> int:
    """
    厳密ではないが安全側の近似：
    - 英数字: 4 chars ≒ 1 token
    - 日本語: 2 chars ≒ 1 token くらいで見積もる（保守的）
    """
    if not text:
        return 0
    # 雑に: 全文字数 / 2.5 を token とみなす（日本語多めでも安全側）
    return int(len(text) / 2.5) + 1


def now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def load_store_jsonl(path: str):
    if not os.path.exists(path):
        return []
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                # 壊れた行はスキップ（運用上の事故対策）
                continue
    return items


def append_store_jsonl(path: str, role: str, content: str, meta: dict | None = None):
    rec = {
        "ts": now_iso(),
        "role": role,
        "content": content,
        "meta": meta or {},
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_recent_messages(store_items, token_budget: int):
    """
    token_budget 内で、末尾から会話を詰める。
    """
    messages = []
    total = 0

    # 末尾から積む
    for item in reversed(store_items):
        role = item.get("role")
        content = item.get("content", "")
        if role not in ("user", "assistant", "system"):
            continue
        cost = approx_token_count(content)
        if total + cost > token_budget:
            break
        messages.append({"role": role, "content": content})
        total += cost

    return list(reversed(messages)), total


def call_grok(messages, model: str, max_tokens: int, temperature: float):
    headers = {
        "Authorization": f"Bearer {XAI_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    resp = requests.post(API_URL, headers=headers, json=payload, timeout=120)

    if resp.status_code != 200:
        raise RuntimeError(f"API error: {resp.status_code} - {resp.text}")

    data = resp.json()
    return data["choices"][0]["message"]["content"]


def summarize_with_grok(store_items) -> str:
    """
    Grok自身に「要点だけ」抽出させる。
    重要: ここで作る要約は “新しい system メモ” として注入し続ける。
    """
    # 直近を多めに持っていく（要約で重要なのは最近の決定事項）
    recent_msgs, _ = build_recent_messages(store_items, token_budget=SUMMARIZE_TRIGGER_TOKENS)

    summarize_prompt = [
        {"role": "system", "content": BASE_SYSTEM_PROMPT},
        {"role": "system", "content": "あなたは会話ログの要約器です。事実・前提・決定事項・用語定義・未解決タスクを落とさず、短く構造化して要約してください。推測は禁止。"},
        {"role": "user", "content": "以下の会話を要約してください。出力は日本語で、箇条書きで：\n"
                                   "- 不変の前提\n- 重要な合意/決定\n- 用語の定義\n- 未解決タスク\n- 直近の文脈\n\n---\n"
                                   + "\n".join([f'{m["role"]}: {m["content"]}' for m in recent_msgs])}
    ]

    summary = call_grok(
        messages=summarize_prompt,
        model=MODEL,
        max_tokens=SUMMARY_MAX_TOKENS,
        temperature=0.2
    )
    return summary.strip()


def chat(user_message: str):
    store = load_store_jsonl(STORE_FILE)

    # まず “要約system” が既にあれば拾う（なければ無し）
    # → 過去の要約を一つに寄せたいので、最新の summary system を優先
    latest_summary = None
    for item in reversed(store):
        if item.get("role") == "system" and item.get("meta", {}).get("type") == "summary":
            latest_summary = item.get("content", "")
            break

    # 直近ログの注入予算：
    #   BASE_SYSTEM_PROMPT + summary + recent_history + user_message
    base_tokens = approx_token_count(BASE_SYSTEM_PROMPT)
    summary_tokens = approx_token_count(latest_summary) if latest_summary else 0
    user_tokens = approx_token_count(user_message)

    # 直近履歴に割ける予算（安全側にマージン）
    history_budget = max(0, MAX_CONTEXT_TOKENS - (base_tokens + summary_tokens + user_tokens + 200))

    recent_messages, recent_tokens = build_recent_messages(store, token_budget=history_budget)

    # トリガー超過なら要約を更新（ただし毎回やるとコストなので、超えた時だけ）
    total_input_tokens = base_tokens + summary_tokens + recent_tokens + user_tokens
    if total_input_tokens > SUMMARIZE_TRIGGER_TOKENS:
        new_summary = summarize_with_grok(store)
        append_store_jsonl(STORE_FILE, "system", new_summary, meta={"type": "summary"})
        latest_summary = new_summary
        summary_tokens = approx_token_count(latest_summary)

        # 要約後に履歴を組み直す（要約が入った分、履歴を減らす）
        history_budget = max(0, MAX_CONTEXT_TOKENS - (base_tokens + summary_tokens + user_tokens + 200))
        recent_messages, _ = build_recent_messages(store, token_budget=history_budget)

    messages = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]

    if latest_summary:
        messages.append({"role": "system", "content": "【会話の要約（更新）】\n" + latest_summary})

    messages += recent_messages
    messages.append({"role": "user", "content": user_message})

    reply = call_grok(
        messages=messages,
        model=MODEL,
        max_tokens=MAX_OUTPUT_TOKENS,
        temperature=TEMPERATURE
    )

    # 永続化
    append_store_jsonl(STORE_FILE, "user", user_message)
    append_store_jsonl(STORE_FILE, "assistant", reply)

    return reply


if __name__ == "__main__":
    print("Grok Context Manager (improved)  /  type 'exit' to quit")
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        try:
            out = chat(user_input)
            print("\nGrok:", out, "\n")
        except Exception as e:
            print("\n[ERROR]", str(e), "\n")
            time.sleep(0.5)
