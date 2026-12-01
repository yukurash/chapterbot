# chapterbot

**Chapters the moment the recording ends — with the proper nouns spelled right.**

ポッドキャストや配信の音声から、収録が終わった瞬間にチャプター（タイムスタンプ付きの目次）を出すツールです。
音声認識には [AmiVoice API](https://acp.amivoice.com/amivoice_api/) を使います。

```
 [収録前]  過去のショーノート ─ LLM で固有名詞と読みを抽出 ─┐
           今回のタイトル・出演者 ─────────────────────┴▶ 単語登録 (profileWords)
 [収録中]  音声 ─ AmiVoice (WebSocket, ログ保存なし) ─ 単語ごとの時刻・信頼度
 [終了時]  5分ごとの窓で話題の区切りと見出しを生成 ─▶ チャプター (0:00 始まり)
                                               └─ 信頼度の低い固有名詞に「要確認」
```

- 汎用の文字起こしでは、技術用語・製品名・人名などの固有名詞が別の言葉に化けがちです。過去のショーノートから辞書を作って単語登録し、見出しの固有名詞を外さないようにします。
- 信頼度の低い固有名詞には「要確認」の印を付けます。人が見直すのはその箇所だけで済みます。
- 音声はリポジトリに入れません。AmiVoice へはログ保存なし（`/v1/nolog/` / `loggingOptOut=True`）で送ります。

> Status: work in progress.

## 必要なもの

| もの | 用途 |
|---|---|
| Python 3.11 以上 | 本体 |
| ffmpeg | 16kHz・モノラルへの変換 |
| AmiVoice API の APPKEY | 音声認識（環境変数 `AMIVOICE_APPKEY`） |
| Claude Code CLI（任意） | 辞書づくりと見出し生成（`claude -p`） |
| whisper.cpp（任意） | 比較用のベースライン |

```powershell
python -m venv .venv
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\chapterbot doctor
```

音声・作業ファイル・結果は、既定でリポジトリの外（隣の `chapterbot-private\{audio,work,runs,tools}`）に置きます。
場所は `CHAPTERBOT_DATA_DIR` で変えられます。

## 使う音声について

他人の音声を使う場合は、配布元の規約と権利者の意向を確認してください。
このリポジトリには、音声・文字起こし・評価用の生データを含めません。
評価の数値と出力したチャプターは [results/](results/README.md) にあります。

## License

MIT
