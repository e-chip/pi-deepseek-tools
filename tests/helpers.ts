import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

export interface MockCtxOptions {
  apiKey?: string | null;
  cwd?: string;
  authError?: Error;
  authResult?: unknown;
}

export function makeCtx(options: MockCtxOptions = {}) {
  const { apiKey = "test-deepseek-key", cwd = process.cwd(), authError, authResult } = options;
  return {
    cwd,
    modelRegistry: {
      async getProviderAuth(provider: string) {
        if (authError) throw authError;
        if (authResult !== undefined) return authResult;
        if (provider !== "deepseek" || apiKey === null) return undefined;
        return { provider, auth: { apiKey } };
      },
    },
  };
}

export interface FetchCall {
  url: string;
  init: RequestInit;
}

export function stubFetch(
  handler: (url: string, init: RequestInit) => Response | Promise<Response>,
): FetchCall[] {
  const calls: FetchCall[] = [];
  globalThis.fetch = (async (input: string | URL | Request, init: RequestInit = {}) => {
    const url =
      typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    calls.push({ url, init });
    return await handler(url, init);
  }) as typeof fetch;
  return calls;
}

export function jsonResponse(data: unknown, init: ResponseInit = {}): Response {
  return new Response(JSON.stringify(data), {
    status: 200,
    ...init,
    headers: { "content-type": "application/json", ...((init.headers as Record<string, string>) ?? {}) },
  });
}

export interface FormField {
  value?: string;
  filename?: string;
  type?: string;
  bytes?: Buffer;
}

export async function readFormFields(form: FormData): Promise<Record<string, FormField>> {
  const fields: Record<string, FormField> = {};
  for (const [key, value] of form.entries()) {
    if (typeof value === "string") {
      fields[key] = { value };
    } else {
      fields[key] = {
        filename: value.name,
        type: value.type,
        bytes: Buffer.from(await value.arrayBuffer()),
      };
    }
  }
  return fields;
}

export async function makeTempDir(): Promise<{ dir: string; cleanup: () => Promise<void> }> {
  const dir = await mkdtemp(join(tmpdir(), "deepseek-tools-test-"));
  return { dir, cleanup: () => rm(dir, { recursive: true, force: true }) };
}

export function makeWav(
  durationMs: number,
  options: { sampleRate?: number; channels?: number; bitsPerSample?: number } = {},
): Buffer {
  const { sampleRate = 8000, channels = 1, bitsPerSample = 16 } = options;
  const bytesPerSample = bitsPerSample / 8;
  const byteRate = sampleRate * channels * bytesPerSample;
  const rawDataBytes = Math.round((durationMs / 1000) * byteRate);
  const frameBytes = bytesPerSample * channels;
  const dataBytes = rawDataBytes - (rawDataBytes % frameBytes);
  const bytes = Buffer.alloc(44 + dataBytes);
  bytes.write("RIFF", 0, "ascii");
  bytes.writeUInt32LE(36 + dataBytes, 4);
  bytes.write("WAVE", 8, "ascii");
  bytes.write("fmt ", 12, "ascii");
  bytes.writeUInt32LE(16, 16);
  bytes.writeUInt16LE(1, 20);
  bytes.writeUInt16LE(channels, 22);
  bytes.writeUInt32LE(sampleRate, 24);
  bytes.writeUInt32LE(byteRate, 28);
  bytes.writeUInt16LE(frameBytes, 32);
  bytes.writeUInt16LE(bitsPerSample, 34);
  bytes.write("data", 36, "ascii");
  bytes.writeUInt32LE(dataBytes, 40);
  return bytes;
}

function oggPage(granule: bigint, body: Buffer, headerType = 0): Buffer {
  const segments = Math.max(1, Math.ceil(body.length / 255));
  const lacing = Buffer.alloc(segments);
  let remaining = body.length;
  for (let index = 0; index < segments; index++) {
    lacing[index] = Math.min(255, remaining);
    remaining -= lacing[index];
  }
  const header = Buffer.alloc(27 + segments);
  header.write("OggS", 0, "ascii");
  header.writeUInt8(0, 4);
  header.writeUInt8(headerType, 5);
  header.writeBigUInt64LE(granule, 6);
  header.writeUInt32LE(1, 14);
  header.writeUInt32LE(0, 18);
  header.writeUInt32LE(0, 22);
  header.writeUInt8(segments, 26);
  lacing.copy(header, 27);
  return Buffer.concat([header, body]);
}

export function makeOggOpus(durationMs: number, options: { preSkip?: number } = {}): Buffer {
  const { preSkip = 312 } = options;
  const sampleRate = 48000;
  const head = Buffer.alloc(19);
  head.write("OpusHead", 0, "ascii");
  head.writeUInt8(1, 8);
  head.writeUInt8(1, 9);
  head.writeUInt16LE(preSkip, 10);
  head.writeUInt32LE(sampleRate, 12);
  head.writeUInt16LE(0, 16);
  head.writeUInt8(0, 18);

  const targetSamples = BigInt(Math.round((durationMs / 1000) * sampleRate));
  const step = 960n;
  const pages = [oggPage(0n, head, 2)];
  let samples = 0n;
  while (samples < targetSamples) {
    samples = samples + step > targetSamples ? targetSamples : samples + step;
    pages.push(oggPage(BigInt(preSkip) + samples, Buffer.alloc(4)));
  }
  return Buffer.concat(pages);
}

export function makePdf(pageCount: number): Buffer {
  const parts = ["%PDF-1.4\n"];
  for (let index = 1; index <= pageCount; index++) {
    parts.push(`${index} 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n`);
  }
  parts.push("%%EOF\n");
  return Buffer.from(parts.join(""), "latin1");
}
