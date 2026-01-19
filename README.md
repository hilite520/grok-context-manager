# Grok Context Manager

Grok API を使うチャットの **文脈欠落（context drift / forgetting）** を減らすための軽量ラッパーです。

XのGrokで会話の文脈が失われたり、過去のポスト内容を確認する際に困っている方のために作成されました。

- 会話履歴を JSONL で永続化
- 入力長が増えたら **Grok自身で要約** を生成して system に注入
- 直近ログはトークン近似で予算内に収めて注入

## Install

```bash
pip install -r requirements.txt
```

## Setup

`.env` を作成（例: `config.example.env` をコピー）

```bash
cp config.example.env .env
```

`.env` の `XAI_API_KEY` を設定してください。

## Run

```bash
python context_manager.py
```

`exit` / `quit` で終了します。

## Notes

- これは **ユーザー側の文脈管理** であり、xAI / Grok 本体の挙動を変更するものではありません。
- トークン計算は近似です。安全側の設計にしています。
- 要約の品質はモデルとログ内容に依存します。必要なら出力フォーマット（箇条書き項目）を調整してください。

## License

MIT
