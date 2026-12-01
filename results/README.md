# 検証結果

ポッドキャスト「[趣味でOSSをやっている者だ](https://oss4.fun/)」の4回分（[#107](https://oss4.fun/episode/107/)、[#102](https://oss4.fun/episode/102/)、[#88](https://oss4.fun/episode/88/)、[#84](https://oss4.fun/episode/84/)）で chapterbot を評価した結果です（2026-12-01 実行）。正解には各回のショーノートに載っているチャプターを使いました。

## 載せていないもの

- 音声と文字起こしの全文は番組の著作物なので、ここには入れていません。公式チャプターの本文も入れていないので、上のリンク先で確認してください。
- 会話の中でゲストを本名で呼ぶ場面があり、出力した見出しにも本名が入っていました。ここではハンドル名（kawasy）に置き換えています。

## 条件

ファイル名の中の条件名は次のとおりです。`-0s1800` は冒頭30分、`-0s300` は冒頭5分、付いていないものは全編です。

| 条件名 | 音声認識 | 単語登録 | LLM に語彙を渡す |
|---|---|---|---|
| `whisper-l2` | whisper.cpp large-v3-turbo | プロンプトで第2層の語彙を渡す | なし |
| `amivoice-none` | AmiVoice `-a-general` | なし | なし |
| `amivoice-none-...-hintl2` | AmiVoice `-a-general` | なし | 第2層の語彙 |
| `amivoice-l1` | AmiVoice `-a-general` | 第1層（その回のタイトルとゲスト名） | なし |
| `amivoice-l2` | AmiVoice `-a-general` | 第1層＋第2層（過去20回のショーノート） | なし |

LLM はすべて Claude Haiku です。AmiVoice にはログ保存なし（`loggingOptOut=True`）で送りました。

## ファイル

| ファイル | 中身 |
|---|---|
| `eval*.json` | 条件ごとの評価。`boundary` は区切りの精度（公式チャプターと ±30 秒以内で一致）、`nouns` は固有名詞が文字起こしと見出しに正しい表記で出たか、`edit` は公式チャプターに直すまでの手直し量、`llm` は呼び出し回数・トークン数・費用 |
| `chapters-*.txt` / `chapters-*.json` | chapterbot が出したチャプター。JSON には「要確認」の語と LLM の費用も入っています |
| `chapters-live-l2-x1-2440s600.json` | #107 の最後の10分を等速で WebSocket に流した疑似ライブ。`latency` が音声の終わりからチャプターがそろうまでの秒数です |
| `chapters-live-l2-x4.json` | #107 全編を4倍速で流した疑似ライブ |
| `ref-nouns.tsv` | 正解の見出しにある固有名詞の候補と手作業のラベル。`proper` は固有名詞か、`spoken` は実際に話されたか（y / n / ?） |
| `vocab-l1.json` / `vocab-l2.json` | AmiVoice に単語登録した辞書（表記・読み・クラス）。第2層は評価する回より前の回のショーノートだけから作っています |

## 冒頭30分×4回のまとめ

| 条件 | 区切り F1（平均） | 固有名詞：文字起こし | 固有名詞：見出し |
|---|---|---|---|
| `whisper-l2` | 0.47 | 1/5 | 2/5 |
| `amivoice-none` | 0.51 | 1/5 | 2/5 |
| `amivoice-none-...-hintl2` | 0.75 | 1/5 | 3/5 |
| `amivoice-l1` | 0.50 | 4/5 | 3/5 |
| `amivoice-l2` | 0.51 | 4/5 | 4/5 |

固有名詞の母数は、`ref-nouns.tsv` で `proper` と `spoken` がどちらも `n` でない5語（ISUCON、kawasy、Even G2、Go、Plan 9）です。F1 は各条件1回ずつの結果で、LLM の揺らぎを含みます。

## 再現する

AmiVoice の API キー（`AMIVOICE_APPKEY`）と Claude Code CLI が必要です。`--episode` は `fetch` の一覧での番号です。実行した時点では #107 が 0、#102 が 5、#88 が 19、#84 が 23 でしたが、新しい回が出ると番号がずれます。

```sh
chapterbot fetch https://oss4.fun/feed.xml --show oss4fun --limit 30 --download 23
chapterbot vocab --show oss4fun --episode 23
chapterbot transcribe --show oss4fun --episode 23 --dict l2 --start 0 --duration 1800
chapterbot chapters --show oss4fun --episode 23 --transcript amivoice-l2-0s1800
chapterbot nouns --show oss4fun --episode 23      # ref-nouns.tsv を作り、手でラベルを付ける
chapterbot eval --show oss4fun --episode 23 --pred amivoice-l2-0s1800 --start 0 --duration 1800
```

ほかの条件は `--dict none` / `--dict l1`、`chapters --hint l2`、`chapterbot whisper` で作れます。
