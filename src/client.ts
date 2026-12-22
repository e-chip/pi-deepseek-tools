import type { Stats } from "node:fs";
import { mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { basename, dirname, extname, resolve } from "node:path";
import { withFileMutationQueue, type ExtensionContext } from "@earendil-works/pi-coding-agent";

export const DEEPSEEK_PROVIDER = "deepseek";
export const DEFAULT_BASE_URL = "https://api.deepseek.com";
export const OUTPUT_DIR = "/tmp/deepseek-tools";
export const MAX_INLINE_CHARS = 30_000;

// Limits documented by DeepSeek: api-docs.deepseek.com (guides/search, guides/ocr, guides/tts, guides/asr).
export const LIMITS = {
  search: {
    maxQueryChars: 10_000,
    minCount: 1,
    maxCount: 50,
    timeoutMs: 90_000,
  },
  fetch: {
    maxUrlChars: 8_192,
    timeoutMs: 90_000,
  },
  ocr: {
    maxFileBytes: 100 * 1024 * 1024,
    maxPages: 1_000,
    timeoutMs: 180_000,
  },
  tts: {
    maxBilledChars: 10_000,
    maxBodyBytes: 64 * 1024,
    timeoutMs: 300_000,
  },
  asr: {
    maxFileBytes: 8 * 1024 * 1024,
    maxDurationMs: 120_000,
    timeoutMs: 180_000,
  },
} as const;

export interface RequestOptions {
  signal?: AbortSignal;
  timeoutMs: number;
}

export class DeepSeekError extends Error {
  readonly status?: number;
  readonly code?: string;

  constructor(message: string, status?: number, code?: string) {
    super(message);
    this.name = "DeepSeekError";
    this.status = status;
    this.code = code;
  }
}

/** Base URL without trailing slash or trailing `/v1`; endpoints always add the documented path. */
export function resolveBaseUrl(): string {
  const configured = (process.env.PI_DEEPSEEK_BASE_URL ?? "").trim();
  const base = (configured || DEFAULT_BASE_URL)
    .replace(/\/+$/, "")
    .replace(/\/v1$/i, "")
    .replace(/\/+$/, "");
  return base || DEFAULT_BASE_URL;
}

/**
 * Resolve the DeepSeek key from Pi's provider auth first, then from DEEPSEEK_API_KEY.
 * The key is only ever placed in the Authorization header and never logged.
 */
export async function resolveApiKey(ctx: ExtensionContext): Promise<string> {
  try {
    const auth = await ctx.modelRegistry?.getProviderAuth(DEEPSEEK_PROVIDER);
    const key = auth?.auth?.apiKey?.trim();
    if (key) return key;
  } catch {
    // Provider auth unavailable; fall back to the environment.
  }
  const fromEnv = process.env.DEEPSEEK_API_KEY?.trim();
  if (fromEnv) return fromEnv;
  throw new Error(
    "DeepSeek API key not configured. Add a deepseek credential in Pi (for example `pi auth login deepseek --api-key`) or set DEEPSEEK_API_KEY.",
  );
}

const HTTP_HINTS: Record<number, string> = {
  400: "invalid request",
  401: "missing or invalid DeepSeek API key",
  402: "insufficient DeepSeek balance",
  403: "request rejected (for fetch, blocked by the security policy)",
  404: "resource not retrievable (for fetch, no usable page content)",
  408: "request or upload timed out; retry",
  413: "request body is too large",
  429: "rate or concurrency limit reached; wait and retry",
  500: "DeepSeek internal error",
  503: "DeepSeek service is busy; retry later",
  504: "DeepSeek request timed out; retry later",
};

interface ServerErrorInfo {
  detail: string;
  code?: string;
}

function formatServerError(raw: string): ServerErrorInfo {
  const trimmed = raw.trim();
  if (!trimmed) return { detail: "" };
  try {
    const parsed = JSON.parse(trimmed) as { error?: unknown };
    const error = parsed?.error;
    if (typeof error === "string") return { detail: error.trim() };
    if (error && typeof error === "object") {
      const record = error as Record<string, unknown>;
      const message = typeof record.message === "string" ? record.message.trim() : "";
      const code = typeof record.code === "string" ? record.code.trim() : undefined;
      const type = typeof record.type === "string" ? record.type.trim() : undefined;
      const suffix = code && code !== message ? ` (${code})` : type && type !== message && type !== code ? ` (${type})` : "";
      return { detail: `${message}${message ? suffix : (code ?? type ?? "")}`, code };
    }
  } catch {
    // Not JSON; keep the bounded raw snippet below.
  }
  const snippet = trimmed.length > 400 ? `${trimmed.slice(0, 400)}…` : trimmed;
  return { detail: snippet.replace(/\s+/g, " ") };
}

async function httpError(res: Response, path: string): Promise<DeepSeekError> {
  const raw = await res.text().catch(() => "");
  const { detail, code } = formatServerError(raw);
  const hint = HTTP_HINTS[res.status];
  const parts = [`DeepSeek API ${path} failed: HTTP ${res.status}`];
  if (hint) parts.push(hint);
  if (detail) parts.push(`server: ${detail}`);
  return new DeepSeekError(parts.join(" — "), res.status, code);
}

function ensureNoErrorPayload(payload: unknown, path: string): void {
  if (!payload || typeof payload !== "object") return;
  const error = (payload as { error?: unknown }).error;
  if (!error) return;
  const record = typeof error === "object" ? (error as Record<string, unknown>) : undefined;
  const message =
    typeof error === "string"
      ? error
      : typeof record?.message === "string"
        ? record.message
        : "unknown error";
  const code = typeof record?.code === "string" ? record.code : undefined;
  throw new DeepSeekError(
    `DeepSeek API ${path} returned an error: ${message}${code ? ` (${code})` : ""}`,
    undefined,
    code,
  );
}

function translateFetchError(
  error: unknown,
  path: string,
  options: RequestOptions,
  timedOut: () => boolean,
): Error {
  if (options.signal?.aborted) {
    return error instanceof Error ? error : new Error(String(error));
  }
  if (timedOut()) {
    return new DeepSeekError(`DeepSeek API ${path} timed out after ${Math.round(options.timeoutMs / 1000)}s`);
  }
  const cause = error instanceof Error ? error.message : String(error);
  return new DeepSeekError(`DeepSeek API ${path} request failed: ${cause}`);
}

function parseJsonResponse<T>(text: string, path: string): T {
  // OCR streams keep-alive newlines before the JSON body; trimming covers them.
  const trimmed = text.trim();
  if (!trimmed) throw new DeepSeekError(`DeepSeek API ${path} returned an empty response body`);
  let payload: T;
  try {
    payload = JSON.parse(trimmed) as T;
  } catch (error) {
    const snippet = trimmed.length > 200 ? `${trimmed.slice(0, 200)}…` : trimmed;
    throw new DeepSeekError(
      `DeepSeek API ${path} returned invalid JSON: ${error instanceof Error ? error.message : String(error)} (body: ${snippet.replace(/\s+/g, " ")})`,
    );
  }
  ensureNoErrorPayload(payload, path);
  return payload;
}

async function apiRequest<T>(
  ctx: ExtensionContext,
  path: string,
  init: RequestInit,
  options: RequestOptions,
  read: (res: Response) => Promise<T>,
): Promise<T> {
  const apiKey = await resolveApiKey(ctx);
  const url = `${resolveBaseUrl()}${path}`;
  const timeoutSignal = AbortSignal.timeout(options.timeoutMs);
  const signal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;
  const timedOut = () => timeoutSignal.aborted && !options.signal?.aborted;

  let res: Response;
  try {
    res = await fetch(url, {
      ...init,
      headers: { Authorization: `Bearer ${apiKey}`, ...(init.headers as Record<string, string> | undefined) },
      signal,
    });
  } catch (error) {
    throw translateFetchError(error, path, options, timedOut);
  }
  if (!res.ok) throw await httpError(res, path);
  try {
    return await read(res);
  } catch (error) {
    if (error instanceof DeepSeekError) throw error;
    throw translateFetchError(error, path, options, timedOut);
  }
}

export async function deepseekJson<T>(
  ctx: ExtensionContext,
  path: string,
  body: unknown,
  options: RequestOptions,
): Promise<T> {
  return apiRequest(
    ctx,
    path,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    options,
    async (res) => parseJsonResponse<T>(await res.text(), path),
  );
}

export async function deepseekMultipart<T>(
  ctx: ExtensionContext,
  path: string,
  form: FormData,
  options: RequestOptions,
): Promise<T> {
  // Content-Type is left to fetch so it includes the multipart boundary.
  return apiRequest(ctx, path, { method: "POST", body: form }, options, async (res) =>
    parseJsonResponse<T>(await res.text(), path),
  );
}

export async function deepseekAudio(
  ctx: ExtensionContext,
  path: string,
  body: unknown,
  options: RequestOptions,
): Promise<Buffer> {
  return apiRequest(
    ctx,
    path,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    options,
    async (res) => {
      const bytes = Buffer.from(await res.arrayBuffer());
      if (bytes.length === 0) throw new DeepSeekError(`DeepSeek API ${path} returned empty audio`);
      const contentLength = res.headers.get("content-length");
      const encoded = res.headers.get("content-encoding");
      // A truncated stream means synthesis failed after audio started and must be treated as an error.
      if (contentLength && !encoded && Number(contentLength) !== bytes.length) {
        throw new DeepSeekError(
          `DeepSeek API ${path} audio stream ended early (${bytes.length} of ${contentLength} bytes)`,
        );
      }
      return bytes;
    },
  );
}

const MIME_TYPES: Record<string, string> = {
  ".pdf": "application/pdf",
  ".doc": "application/msword",
  ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  ".ppt": "application/vnd.ms-powerpoint",
  ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".gif": "image/gif",
  ".bmp": "image/bmp",
  ".tif": "image/tiff",
  ".tiff": "image/tiff",
  ".wav": "audio/wav",
  ".ogg": "audio/ogg",
  ".opus": "audio/ogg",
};

export function mimeTypeFor(filename: string): string {
  return MIME_TYPES[extname(filename).toLowerCase()] ?? "application/octet-stream";
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

export async function readLocalFile(
  ctx: ExtensionContext,
  inputPath: string,
  maxBytes: number,
  label: string,
): Promise<{ absolutePath: string; filename: string; bytes: Buffer }> {
  const absolutePath = resolve(ctx.cwd, inputPath);
  let info: Stats;
  try {
    info = await stat(absolutePath);
  } catch {
    throw new Error(`${label} file not found: ${absolutePath}`);
  }
  if (!info.isFile()) throw new Error(`${label} path is not a regular file: ${absolutePath}`);
  if (info.size > maxBytes) {
    throw new Error(`${label} file is ${formatBytes(info.size)}; the limit is ${formatBytes(maxBytes)}.`);
  }
  const bytes = await readFile(absolutePath);
  if (bytes.length > maxBytes) {
    throw new Error(`${label} file is ${formatBytes(bytes.length)}; the limit is ${formatBytes(maxBytes)}.`);
  }
  return { absolutePath, filename: basename(absolutePath), bytes };
}

const PDF_TYPE = Buffer.from("/Type");
const PDF_PAGE = Buffer.from("/Page");

function isPdfWhitespace(byte: number | undefined): boolean {
  return byte === 0x20 || byte === 0x0a || byte === 0x0d || byte === 0x09 || byte === 0x0c || byte === 0x00;
}

/**
 * Best-effort pre-upload page check for PDFs: counts explicit `/Type /Page` dictionaries.
 * PDFs that keep page objects inside compressed object streams are not counted here and are
 * left to the service's 1,000-page limit.
 */
export function assertOcrPageLimit(filename: string, bytes: Buffer, maxPages: number): void {
  if (extname(filename).toLowerCase() !== ".pdf") return;
  let pages = 0;
  let from = 0;
  while (true) {
    const index = bytes.indexOf(PDF_TYPE, from);
    if (index === -1) break;
    from = index + PDF_TYPE.length;
    let cursor = from;
    while (cursor < bytes.length && isPdfWhitespace(bytes[cursor])) cursor++;
    if (!bytes.subarray(cursor, cursor + PDF_PAGE.length).equals(PDF_PAGE)) continue;
    const next = bytes[cursor + PDF_PAGE.length];
    const nextIsLetter =
      next !== undefined && ((next >= 0x41 && next <= 0x5a) || (next >= 0x61 && next <= 0x7a));
    if (nextIsLetter) continue; // Excludes /Pages.
    pages++;
    if (pages > maxPages) {
      throw new Error(`OCR PDF has more than ${maxPages} pages; the limit is ${maxPages} pages.`);
    }
  }
}

function wavDurationMs(bytes: Buffer): number | undefined {
  let offset = 12;
  let byteRate = 0;
  let validFormat = false;
  let dataBytes = 0;
  while (offset + 8 <= bytes.length) {
    const id = bytes.toString("ascii", offset, offset + 4);
    const size = bytes.readUInt32LE(offset + 4);
    const body = offset + 8;
    if (id === "fmt ") {
      if (body + 16 > bytes.length) return undefined;
      const audioFormat = bytes.readUInt16LE(body);
      const bitsPerSample = bytes.readUInt16LE(body + 14);
      byteRate = bytes.readUInt32LE(body + 8);
      validFormat = audioFormat === 1 && bitsPerSample === 16 && byteRate > 0;
    } else if (id === "data") {
      const remaining = bytes.length - body;
      dataBytes = size === 0 || size === 0xffffffff || size > remaining ? remaining : size;
      break;
    }
    const nextOffset = body + size + (size % 2);
    if (nextOffset <= offset) return undefined;
    offset = nextOffset;
  }
  if (!validFormat || dataBytes === 0) return undefined;
  return Math.round((dataBytes / byteRate) * 1000);
}

const OGGS = Buffer.from("OggS");
const OPUS_HEAD = Buffer.from("OpusHead");
const MAX_GRANULE = 0xffffffffffffffffn;

function oggOpusDurationMs(bytes: Buffer): number | undefined {
  const head = bytes.indexOf(OPUS_HEAD);
  if (head === -1 || head + 12 > bytes.length) return undefined;
  const preSkip = bytes.readUInt16LE(head + 10);
  let granule: bigint | undefined;
  let offset = 0;
  while (offset + 27 <= bytes.length && bytes.subarray(offset, offset + 4).equals(OGGS)) {
    const value = bytes.readBigUInt64LE(offset + 6);
    const segments = bytes[offset + 26] ?? 0;
    if (offset + 27 + segments > bytes.length) break;
    let bodySize = 0;
    for (let i = 0; i < segments; i++) bodySize += bytes[offset + 27 + i] ?? 0;
    if (value !== MAX_GRANULE) granule = value;
    offset += 27 + segments + bodySize;
  }
  if (granule === undefined || granule <= BigInt(preSkip)) return undefined;
  const samples = granule - BigInt(preSkip);
  return Number((samples * 1000n) / 48000n);
}

/** Duration probe for 16-bit PCM WAV and Ogg Opus; undefined when the container is not recognized. */
export function probeAudioDurationMs(bytes: Buffer): number | undefined {
  if (
    bytes.length >= 12 &&
    bytes.toString("ascii", 0, 4) === "RIFF" &&
    bytes.toString("ascii", 8, 12) === "WAVE"
  ) {
    return wavDurationMs(bytes);
  }
  if (bytes.length >= 4 && bytes.subarray(0, 4).equals(OGGS)) {
    return oggOpusDurationMs(bytes);
  }
  return undefined;
}

/** TTS billing count: a Chinese character costs 2, any other character costs 1. */
export function ttsBilledChars(text: string): number {
  let total = 0;
  for (const char of text) {
    const code = char.codePointAt(0) ?? 0;
    const isCjk =
      (code >= 0x3400 && code <= 0x4dbf) ||
      (code >= 0x4e00 && code <= 0x9fff) ||
      (code >= 0xf900 && code <= 0xfaff);
    total += isCjk ? 2 : 1;
  }
  return total;
}

export function assertTtsBodySize(json: string): void {
  const size = Buffer.byteLength(json, "utf8");
  if (size > LIMITS.tts.maxBodyBytes) {
    throw new Error(`TTS request body is ${formatBytes(size)}; the limit is ${formatBytes(LIMITS.tts.maxBodyBytes)}.`);
  }
}

export function defaultOutputPath(prefix: string, extension: string): string {
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const suffix = Math.random().toString(36).slice(2, 6);
  return `${OUTPUT_DIR}/${prefix}-${stamp}-${suffix}.${extension}`;
}

export async function writeOutputFile(absolutePath: string, data: string | Uint8Array): Promise<void> {
  await withFileMutationQueue(absolutePath, async () => {
    await mkdir(dirname(absolutePath), { recursive: true });
    await writeFile(absolutePath, data);
  });
}

export interface PresentedText {
  inline: string;
  savedPath?: string;
  truncated: boolean;
}

/**
 * Return text inline up to MAX_INLINE_CHARS; larger text or an explicit output_path is written
 * to disk and returned as the file path plus an inline preview.
 */
export async function presentText(
  ctx: ExtensionContext,
  text: string,
  options: { outputPath?: string; tempPrefix: string; extension?: string },
): Promise<PresentedText> {
  const fullLength = text.length;
  const needsFile = Boolean(options.outputPath) || fullLength > MAX_INLINE_CHARS;
  if (!needsFile) return { inline: text, truncated: false };

  const targetPath = options.outputPath
    ? resolve(ctx.cwd, options.outputPath)
    : defaultOutputPath(options.tempPrefix, options.extension ?? "txt");
  await writeOutputFile(targetPath, text);

  const preview = fullLength > MAX_INLINE_CHARS ? text.slice(0, MAX_INLINE_CHARS) : text;
  const truncated = preview.length < fullLength;
  const header = `[Full output (${fullLength} chars) saved to ${targetPath}]`;
  const inline = truncated
    ? `${header}\n\n${preview}\n\n[... truncated; read ${targetPath} for the rest]`
    : `${header}\n\n${preview}`;
  return { inline, savedPath: targetPath, truncated };
}
