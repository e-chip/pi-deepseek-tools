# Changelog

## [0.1.0] - 2026-12-22

### Added

- Added `deepseek_web_search` (DeepSeek Search API, `POST /v1/tools/search`): ranked results with date, authority, rerank score, summary, and optional page content
- Added `deepseek_read_url` (DeepSeek Fetch API, `POST /v1/tools/fetch`): page title and Markdown, with optional `output_path`
- Added `deepseek_ocr` (DeepSeek OCR API, `POST /v1/tools/ocr`): page-by-page text for PDFs, Office documents, and images
- Added `deepseek_tts` (DeepSeek TTS API, `POST /v1/tools/tts`): speech synthesis to `wav` or raw `pcm` written to disk
- Added `deepseek_asr` (DeepSeek ASR API, `POST /v1/tools/asr`): transcript and duration for WAV and Ogg Opus audio
- Added the shared client in `src/client.ts`: API key resolution from Pi's `deepseek` provider auth with `DEEPSEEK_API_KEY` fallback, documented per-tool input limits checked before each request, HTTP and in-body error mapping, timeouts, and large-output spill to files
- Added an offline `node:test` suite covering client helpers, transport error mapping, tool registration (including per-tool `promptGuidelines`), and tool execution with stubbed `fetch`, plus opt-in live tests under `tests/live.test.ts`
