# pi-deepseek-tools

A [Pi](https://pi.dev) coding agent extension that registers five tools wrapping DeepSeek's standalone HTTP APIs:

| Tool | DeepSeek API | Endpoint | Documented limits | List price |
|---|---|---|---|---|
| `deepseek_web_search` | Search | `POST /v1/tools/search` | `query` 1–10000 chars, `count` 1–50 (default 10), `need_content` default false | $0.75 per 1,000 successful requests |
| `deepseek_read_url` | Fetch | `POST /v1/tools/fetch` | URL up to 8192 chars, HTTP/HTTPS, no credentials | $0.75 per 1,000 successful requests |
| `deepseek_ocr` | OCR | `POST /v1/tools/ocr` (multipart `file` + `purpose`) | File ≤ 100 MiB, ≤ 1,000 pages, 180 s total timeout | $0.225 per 1,000 pages |
| `deepseek_tts` | Text to Speech | `POST /v1/tools/tts` | Text ≤ 10,000 billed chars, request body ≤ 64 KiB, ≤ 30 min audio; voices `stella` (default) / `tide`; formats `wav` (default) / `pcm` | $0.45 per 10,000 chars ($0.225 limited-time) |
| `deepseek_asr` | Speech to Text | `POST /v1/tools/asr` (multipart `file`) | 16-bit PCM WAV or Ogg Opus, ≤ 8 MiB, ≤ 120 s | $0.116 per hour of audio ($0.058 limited-time) |

Each tool validates its documented input limits before making a request, surfaces API errors (including HTTP 408/413/429/503/504 and OCR's in-body error object), and never logs or echoes the API key. The tool descriptions also state the price and limits so the model avoids wasteful calls.

## Install

From git:

```bash
pi install git:github.com/e-chip/pi-deepseek-tools
```

From a local checkout:

```bash
cd /path/to/pi-deepseek-tools
pi install ./
```

To try it without installing:

```bash
pi --extension ./ "Summarize the latest DeepSeek API news"
```

## Authentication

The API key is resolved in this order:

1. Pi's provider auth for `deepseek`, via `ctx.modelRegistry.getProviderAuth("deepseek")` (for example after `pi auth login deepseek --api-key`, which stores it in `~/.pi/agent/auth.json`).
2. The `DEEPSEEK_API_KEY` environment variable.

If neither is present, the tool returns an actionable error. The key is only sent in the `Authorization: Bearer` header.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DEEPSEEK_API_KEY` | — | Fallback API key when Pi has no `deepseek` provider credential |
| `PI_DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | Base URL override for proxies or compatible gateways. A trailing slash and trailing `/v1` are stripped before the documented `/v1/tools/...` path is appended |

## Output handling

- `deepseek_read_url` returns the page title and Markdown. Pass `output_path` to save the full Markdown to a file; the tool returns the path and a preview. Output larger than 30,000 characters is saved automatically (to `output_path` or a temp file) and returned as a path plus preview.
- `deepseek_ocr` returns text page by page. Pass `output_path` to save it, or let output larger than 30,000 characters fall back to a temp file. `finish_reason: "length"` is marked as incomplete.
- `deepseek_web_search` formats each result with index, title, URL, date, authority, rerank score, summary, and content when `need_content` is true. Output larger than 30,000 characters is saved to a temp file and returned as a path plus preview.
- `deepseek_tts` writes the audio stream to `output_path`, or to `/tmp/deepseek-tools/tts-<timestamp>.<format>` by default, and reports the file path and byte count.
- `deepseek_asr` returns the transcript and `duration_ms`.

Temp files are written under `/tmp/deepseek-tools/`.

## Pricing note

Prices are DeepSeek's published list prices at the time of writing; check the [DeepSeek API docs](https://api-docs.deepseek.com/guides/search/) for current rates and limited-time discounts.

- Search and Fetch: $0.75 per 1,000 successful requests. Only HTTP 200 responses with results/content are billed; failed requests and empty results are free. `count` does not change the price.
- OCR: $0.225 per 1,000 pages, billed by `page_count` for successful recognitions.
- TTS: $0.45 per 10,000 characters list price ($0.225 limited-time). A Chinese character counts as 2 characters; any other character counts as 1.
- ASR: $0.116 per hour of audio list price ($0.058 limited-time), billed by duration to the second.

These tools call the standalone APIs directly, so each successful call is billed by DeepSeek according to the rates above.

## Implementation notes

- ESM TypeScript, Node built-ins only for transport (`fetch`, `FormData`, `Blob`, `node:fs`, `node:path`).
- Shared client logic lives in `src/client.ts`; tool registration lives in `src/index.ts`.
- OCR responses may start with keep-alive newlines; the whole body is trimmed and parsed as JSON, and in-body `{ "error": ... }` payloads are treated as errors.
- `deepseek_ocr` checks the PDF page count from explicit `/Type /Page` dictionaries before upload when the PDF is not using compressed object streams.
- `deepseek_asr` pre-checks the 8 MiB size limit and, when the container can be parsed, the 120 s duration limit for WAV and Ogg Opus files.

## Development

Requires Node.js >= 22.19 (tests use native TypeScript type stripping and the built-in `node:test` runner).

```bash
npm install
npm test
```

The test suite is offline and deterministic: it stubs `globalThis.fetch` and uses synthetic in-memory WAV, Ogg Opus, and PDF fixtures. It imports the real modules from `src/`, covering client helpers, transport error mapping, tool registration, and tool execution. Tests and `devDependencies` are local only; the published package still contains just `src/`, `README.md`, `CHANGELOG.md`, and `LICENSE`.

Live API checks are opt-in and spend credits (two requests). They read the DeepSeek key from `DEEPSEEK_API_KEY` or `~/.pi/agent/auth.json`:

```bash
DEEPSEEK_LIVE_TESTS=1 node --test tests/live.test.ts
```

## License

MIT — see [LICENSE](LICENSE).
