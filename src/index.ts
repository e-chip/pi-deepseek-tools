import { resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
  assertOcrPageLimit,
  assertTtsBodySize,
  deepseekAudio,
  deepseekJson,
  deepseekMultipart,
  defaultOutputPath,
  LIMITS,
  mimeTypeFor,
  OUTPUT_DIR,
  presentText,
  probeAudioDurationMs,
  readLocalFile,
  ttsBilledChars,
  writeOutputFile,
} from "./client.ts";

const OCR_PURPOSES = ["text_recognition", "rich_layout_recognition"] as const;
type OcrPurpose = (typeof OCR_PURPOSES)[number];

const TTS_VOICES = ["stella", "tide"] as const;
type TtsVoice = (typeof TTS_VOICES)[number];

const TTS_FORMATS = ["wav", "pcm"] as const;
type TtsFormat = (typeof TTS_FORMATS)[number];

// Plain `{ type: "string", enum: [...] }` schemas are accepted by every provider.
function stringEnum<const T extends string>(values: readonly T[], description: string, defaultValue?: T) {
  return Type.Unsafe<T>({
    type: "string",
    enum: [...values],
    description,
    ...(defaultValue ? { default: defaultValue } : {}),
  });
}

const searchParameters = Type.Object({
  query: Type.String({
    minLength: 1,
    maxLength: LIMITS.search.maxQueryChars,
    description:
      "Search query, 1-10000 characters. Supports operators such as site:, -site:, quoted phrases, lang:, after:, before:.",
  }),
  count: Type.Optional(
    Type.Integer({
      minimum: LIMITS.search.minCount,
      maximum: LIMITS.search.maxCount,
      default: 10,
      description: "Number of results, 1-50 (default 10). Does not change the per-request price.",
    }),
  ),
  ori_question: Type.Optional(
    Type.String({
      minLength: 1,
      maxLength: LIMITS.search.maxQueryChars,
      description: "Optional original user question that triggered the search; can improve query understanding.",
    }),
  ),
  localization: Type.Optional(
    Type.String({
      description: "Optional IP address used to localize search results (default empty).",
    }),
  ),
  need_content: Type.Optional(
    Type.Boolean({
      default: false,
      description: "Include page content in each result (default false). Makes the response much larger.",
    }),
  ),
});

const readUrlParameters = Type.Object({
  url: Type.String({
    minLength: 1,
    maxLength: LIMITS.fetch.maxUrlChars,
    description: "HTTP or HTTPS URL to fetch (max 8192 characters, no username or password).",
  }),
  output_path: Type.Optional(
    Type.String({
      description:
        "Optional file path to save the full Markdown. Relative paths resolve from the current working directory.",
    }),
  ),
});

const ocrParameters = Type.Object({
  path: Type.String({
    description:
      "Local path to a PDF, Word (DOC/DOCX), PowerPoint (PPT/PPTX), or image (PNG/JPEG/WebP/GIF/BMP/TIFF).",
  }),
  purpose: Type.Optional(
    stringEnum(
      OCR_PURPOSES,
      "text_recognition (default) extracts text directly from text-only Word/PowerPoint files and recognizes other files page by page; rich_layout_recognition recognizes every file page by page.",
      "text_recognition",
    ),
  ),
  output_path: Type.Optional(
    Type.String({
      description:
        "Optional file path to save the full page-by-page text. Relative paths resolve from the current working directory.",
    }),
  ),
});

const ttsParameters = Type.Object({
  text: Type.String({
    description:
      "Text to speak. Must not be empty; max 10000 billed characters (a Chinese character counts as 2).",
  }),
  voice_id: Type.Optional(stringEnum(TTS_VOICES, "Voice: stella (female, default) or tide (male).", "stella")),
  format: Type.Optional(
    stringEnum(
      TTS_FORMATS,
      "Audio format: wav (default, audio/wav) or pcm (raw 16-bit mono PCM at 24 kHz).",
      "wav",
    ),
  ),
  filter_markdown: Type.Optional(
    Type.Boolean({
      default: true,
      description: "Remove Markdown formatting before reading (default true).",
    }),
  ),
  output_path: Type.Optional(
    Type.String({
      description: `Optional audio file path. Defaults to a timestamped file under ${OUTPUT_DIR}/.`,
    }),
  ),
});

const asrParameters = Type.Object({
  path: Type.String({
    description: "Local audio file path: 16-bit PCM WAV or Ogg Opus, max 8 MiB and max 120 seconds.",
  }),
});

interface SearchResultItem {
  rerank_score?: number;
  title?: string;
  url?: string;
  snippet?: string;
  summary?: string;
  content?: string;
  site_name?: string | null;
  site_icon?: string | null;
  date?: string | null;
  authority?: number;
}

interface SearchApiResponse {
  results?: SearchResultItem[];
}

interface FetchApiResponse {
  title?: string;
  content?: string;
}

interface OcrPage {
  index?: number;
  text?: string;
  finish_reason?: string;
}

interface OcrApiResponse {
  id?: string;
  object?: string;
  created?: number;
  purpose?: string;
  page_count?: number;
  pages?: OcrPage[];
}

interface AsrApiResponse {
  request_id?: string;
  text?: string;
  duration_ms?: number;
}

function indentLines(text: string, prefix: string): string {
  return text
    .split("\n")
    .map((line) => `${prefix}${line}`)
    .join("\n");
}

function formatSearchResults(results: SearchResultItem[], includeContent: boolean): string {
  if (results.length === 0) return "No results found.";
  return results
    .map((result, index) => {
      const lines: string[] = [];
      lines.push(`${index + 1}. ${result.title?.trim() || "(untitled)"}`);
      lines.push(`   URL: ${result.url ?? ""}`);

      const meta: string[] = [];
      if (result.date) meta.push(`date: ${result.date}`);
      if (typeof result.authority === "number") {
        meta.push(`authority: ${result.authority}${result.authority === -1 ? " (unknown)" : ""}`);
      }
      if (typeof result.rerank_score === "number") meta.push(`rerank_score: ${result.rerank_score}`);
      if (meta.length > 0) lines.push(`   ${meta.join(" | ")}`);

      const summary = result.summary?.trim();
      if (summary) lines.push(`   Summary: ${indentLines(summary, "   ").trimStart()}`);
      const content = result.content?.trim();
      if (includeContent && content) lines.push(`   Content:\n${indentLines(content, "   ")}`);
      return lines.join("\n");
    })
    .join("\n\n");
}

function formatOcrPages(data: OcrApiResponse): string {
  const pages = Array.isArray(data.pages) ? data.pages : [];
  const header = [
    data.id ? `OCR id: ${data.id}` : undefined,
    data.purpose ? `purpose: ${data.purpose}` : undefined,
    `pages: ${data.page_count ?? pages.length}`,
  ]
    .filter(Boolean)
    .join(" | ");

  const blocks = pages.map((page, position) => {
    const index = typeof page.index === "number" ? page.index : position;
    const incomplete = page.finish_reason === "length" ? " [incomplete: finish_reason=length]" : "";
    const text = page.text?.trim() ? page.text.trim() : "(no text)";
    return `## Page ${index + 1} (index ${index})${incomplete}\n${text}`;
  });

  return [header, ...blocks].join("\n\n");
}

function validateSearchText(value: string, field: string): void {
  if (!value.trim()) throw new Error(`${field} must not be empty`);
  if (value.length > LIMITS.search.maxQueryChars) {
    throw new Error(`${field} is ${value.length} characters; the limit is ${LIMITS.search.maxQueryChars}.`);
  }
}

function validateFetchUrl(raw: string): string {
  const url = raw.trim();
  if (!url) throw new Error("url must not be empty");
  if (url.length > LIMITS.fetch.maxUrlChars) {
    throw new Error(`url is ${url.length} characters; the limit is ${LIMITS.fetch.maxUrlChars}.`);
  }
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    throw new Error(`Invalid URL: ${url}`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("url must use http or https");
  }
  if (!parsed.hostname) throw new Error("url must include a host");
  if (parsed.username || parsed.password) {
    throw new Error("url must not contain a username or password");
  }
  return url;
}

function validateAsrLimits(file: { filename: string; bytes: Buffer }): void {
  const durationMs = probeAudioDurationMs(file.bytes);
  if (durationMs !== undefined && durationMs > LIMITS.asr.maxDurationMs) {
    throw new Error(
      `ASR audio duration is ${(durationMs / 1000).toFixed(1)}s; the limit is ${LIMITS.asr.maxDurationMs / 1000}s.`,
    );
  }
}

export default function deepseekTools(pi: ExtensionAPI) {
  pi.registerTool({
    name: "deepseek_web_search",
    label: "DeepSeek Web Search",
    description:
      "Search the live web with DeepSeek's Search API and return ranked results (title, URL, date, authority, rerank score, summary, and optional page content). " +
      "Billed at $0.75 per 1,000 successful requests (empty results and failed requests are not billed; count does not change the price). " +
      "Supports 1-50 results (default 10) and query operators such as site:, -site:, quoted phrases, lang:, after:, before:. " +
      "Use only when current web information is needed; avoid redundant searches. Output larger than 30000 chars is saved to a file and returned as path plus preview.",
    promptSnippet: "Search the web with DeepSeek Search API ($0.75 per 1000 successful requests)",
    promptGuidelines: [
      "Use deepseek_web_search only when current web information is needed; each successful call costs $0.75 per 1,000 requests and failed or empty searches are free. Do not repeat identical searches.",
    ],
    parameters: searchParameters,
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      validateSearchText(params.query, "query");
      if (params.ori_question !== undefined) validateSearchText(params.ori_question, "ori_question");
      const count = params.count ?? 10;
      if (!Number.isInteger(count) || count < LIMITS.search.minCount || count > LIMITS.search.maxCount) {
        throw new Error(`count must be an integer between ${LIMITS.search.minCount} and ${LIMITS.search.maxCount}.`);
      }

      const body: Record<string, unknown> = { query: params.query, count };
      if (params.ori_question !== undefined) body.ori_question = params.ori_question;
      if (params.localization) body.localization = params.localization;
      if (params.need_content !== undefined) body.need_content = params.need_content;

      const data = await deepseekJson<SearchApiResponse>(ctx, "/v1/tools/search", body, {
        signal,
        timeoutMs: LIMITS.search.timeoutMs,
      });
      if (!Array.isArray(data.results)) {
        throw new Error("Unexpected DeepSeek Search response: missing results array.");
      }

      const includeContent = params.need_content === true;
      const formatted = formatSearchResults(data.results, includeContent);
      const presented = await presentText(ctx, formatted, { tempPrefix: "search", extension: "txt" });

      return {
        content: [{ type: "text", text: presented.inline }],
        details: {
          query: params.query,
          count,
          resultCount: data.results.length,
          savedPath: presented.savedPath,
          truncated: presented.truncated,
        },
      };
    },
  });

  pi.registerTool({
    name: "deepseek_read_url",
    label: "DeepSeek Read URL",
    description:
      "Fetch a web page with DeepSeek's Fetch API and return its title and content as Markdown. " +
      "Billed at $0.75 per 1,000 successful requests (only a page with returned content is billed). " +
      "The URL must be HTTP or HTTPS, at most 8192 characters, without credentials. " +
      "Output is returned inline up to 30000 chars; longer output is saved to a file and returned as its path plus a preview. Pass output_path to save the full Markdown to a chosen file. " +
      "Use only when you need the readable content of a specific URL.",
    promptSnippet: "Fetch a web page as Markdown with DeepSeek Fetch API ($0.75 per 1000 successful requests)",
    promptGuidelines: [
      "Use deepseek_read_url only to read a specific URL when its page content is needed; each successful call costs $0.75 per 1,000 requests.",
    ],
    parameters: readUrlParameters,
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const url = validateFetchUrl(params.url);
      const data = await deepseekJson<FetchApiResponse>(ctx, "/v1/tools/fetch", { url }, {
        signal,
        timeoutMs: LIMITS.fetch.timeoutMs,
      });

      const title = typeof data.title === "string" ? data.title.trim() : "";
      const content = typeof data.content === "string" ? data.content : "";
      const document = title ? `# ${title}\n\n${content}` : content;
      if (!document.trim()) throw new Error("DeepSeek Fetch returned no usable page content.");

      const presented = await presentText(ctx, document, {
        outputPath: params.output_path,
        tempPrefix: "fetch",
        extension: "md",
      });

      return {
        content: [{ type: "text", text: presented.inline }],
        details: {
          url,
          title,
          chars: document.length,
          savedPath: presented.savedPath,
          truncated: presented.truncated,
        },
      };
    },
  });

  pi.registerTool({
    name: "deepseek_ocr",
    label: "DeepSeek OCR",
    description:
      "Run OCR on a local PDF, Word/PowerPoint document, or image with DeepSeek's OCR API and return text page by page. " +
      "Billed at $0.225 per 1,000 pages (successfully recognized pages only). " +
      "Limits: file up to 100 MiB, at most 1,000 pages, 180 s total timeout, no password-protected files. " +
      "Output is returned inline up to 30000 chars; larger output is saved to a file (or output_path) and returned as path plus preview. " +
      "Use only when you need text extracted from a local document or image.",
    promptSnippet: "OCR a local document or image with DeepSeek OCR ($0.225 per 1000 pages)",
    promptGuidelines: [
      "Use deepseek_ocr only when the user asks to extract text from a document or image; it costs $0.225 per 1,000 pages.",
    ],
    parameters: ocrParameters,
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const purpose: OcrPurpose = params.purpose ?? "text_recognition";
      if (!OCR_PURPOSES.includes(purpose)) {
        throw new Error(`purpose must be one of: ${OCR_PURPOSES.join(", ")}.`);
      }

      const file = await readLocalFile(ctx, params.path, LIMITS.ocr.maxFileBytes, "OCR");
      assertOcrPageLimit(file.filename, file.bytes, LIMITS.ocr.maxPages);

      const form = new FormData();
      form.append("file", new Blob([file.bytes], { type: mimeTypeFor(file.filename) }), file.filename);
      form.append("purpose", purpose);

      const data = await deepseekMultipart<OcrApiResponse>(ctx, "/v1/tools/ocr", form, {
        signal,
        timeoutMs: LIMITS.ocr.timeoutMs,
      });
      if (!Array.isArray(data.pages)) {
        throw new Error("Unexpected DeepSeek OCR response: missing pages array.");
      }

      const formatted = formatOcrPages(data);
      const presented = await presentText(ctx, formatted, {
        outputPath: params.output_path,
        tempPrefix: "ocr",
        extension: "txt",
      });

      return {
        content: [{ type: "text", text: presented.inline }],
        details: {
          id: data.id,
          path: file.absolutePath,
          purpose,
          pageCount: data.page_count ?? data.pages.length,
          savedPath: presented.savedPath,
          truncated: presented.truncated,
        },
      };
    },
  });

  pi.registerTool({
    name: "deepseek_tts",
    label: "DeepSeek TTS",
    description:
      "Synthesize speech from text with DeepSeek's TTS API and save the audio stream to a local file. " +
      "Billed at $0.45 per 10,000 characters list price ($0.225 limited-time); a Chinese character counts as 2, other characters as 1. " +
      "Limits: text up to 10000 billed characters, 64 KiB request body, at most 30 minutes of audio. " +
      "Writes wav (default) or raw 16-bit mono PCM at 24 kHz to output_path or a timestamped file under /tmp/deepseek-tools/. " +
      "Use only when the user asks for audio or speech output.",
    promptSnippet: "Convert text to speech with DeepSeek TTS ($0.45 per 10000 chars list)",
    promptGuidelines: [
      "Use deepseek_tts only when the user asks for audio or speech output; it costs $0.45 per 10,000 characters list price ($0.225 limited-time).",
    ],
    parameters: ttsParameters,
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      if (!params.text.trim()) throw new Error("text must not be empty");
      const billedChars = ttsBilledChars(params.text);
      if (billedChars > LIMITS.tts.maxBilledChars) {
        throw new Error(
          `text is ${billedChars} billed characters; the limit is ${LIMITS.tts.maxBilledChars} (a Chinese character counts as 2).`,
        );
      }

      const voiceId: TtsVoice = params.voice_id ?? "stella";
      const format: TtsFormat = params.format ?? "wav";
      if (!TTS_VOICES.includes(voiceId)) throw new Error(`voice_id must be one of: ${TTS_VOICES.join(", ")}.`);
      if (!TTS_FORMATS.includes(format)) throw new Error(`format must be one of: ${TTS_FORMATS.join(", ")}.`);
      const filterMarkdown = params.filter_markdown ?? true;

      const ttsBody = {
        text: params.text,
        voice_id: voiceId,
        format,
        filter_markdown: filterMarkdown,
      };
      assertTtsBodySize(JSON.stringify(ttsBody));

      const audio = await deepseekAudio(ctx, "/v1/tools/tts", ttsBody, {
        signal,
        timeoutMs: LIMITS.tts.timeoutMs,
      });
      const outputPath = params.output_path
        ? resolve(ctx.cwd, params.output_path)
        : defaultOutputPath("tts", format);
      await writeOutputFile(outputPath, audio);

      return {
        content: [
          {
            type: "text",
            text: `Audio saved to ${outputPath} (${audio.length} bytes, format: ${format}, voice_id: ${voiceId}).`,
          },
        ],
        details: {
          path: outputPath,
          bytes: audio.length,
          format,
          voiceId,
          filterMarkdown,
          billedChars,
        },
      };
    },
  });

  pi.registerTool({
    name: "deepseek_asr",
    label: "DeepSeek ASR",
    description:
      "Transcribe a local audio file with DeepSeek's ASR API and return the transcript and duration_ms. " +
      "Billed at $0.116 per hour of audio list price ($0.058 limited-time), billed to the second. " +
      "Limits: 16-bit PCM WAV or Ogg Opus, max 8 MiB, max 120 seconds; the language is detected automatically. " +
      "Use only when audio transcription is requested.",
    promptSnippet: "Transcribe local audio with DeepSeek ASR ($0.116 per hour list)",
    promptGuidelines: [
      "Use deepseek_asr only when the user asks to transcribe audio; it costs $0.116 per hour of audio list price ($0.058 limited-time).",
    ],
    parameters: asrParameters,
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const file = await readLocalFile(ctx, params.path, LIMITS.asr.maxFileBytes, "ASR");
      validateAsrLimits(file);

      const form = new FormData();
      form.append("file", new Blob([file.bytes], { type: mimeTypeFor(file.filename) }), file.filename);

      const data = await deepseekMultipart<AsrApiResponse>(ctx, "/v1/tools/asr", form, {
        signal,
        timeoutMs: LIMITS.asr.timeoutMs,
      });

      const transcript = typeof data.text === "string" ? data.text : "";
      const durationLabel =
        typeof data.duration_ms === "number" ? `${data.duration_ms} ms` : "unknown";

      return {
        content: [
          {
            type: "text",
            text: `duration_ms: ${durationLabel}\nTranscript:\n${transcript || "(empty transcript)"}`,
          },
        ],
        details: {
          path: file.absolutePath,
          requestId: data.request_id,
          durationMs: data.duration_ms,
          chars: transcript.length,
        },
      };
    },
  });
}
