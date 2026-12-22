import test, { afterEach, beforeEach, describe } from "node:test";
import assert from "node:assert/strict";
import { readFile, stat, unlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import {
  assertOcrPageLimit,
  assertTtsBodySize,
  DEEPSEEK_PROVIDER,
  DEFAULT_BASE_URL,
  DeepSeekError,
  deepseekAudio,
  deepseekJson,
  deepseekMultipart,
  defaultOutputPath,
  formatBytes,
  LIMITS,
  MAX_INLINE_CHARS,
  mimeTypeFor,
  OUTPUT_DIR,
  presentText,
  probeAudioDurationMs,
  readLocalFile,
  resolveApiKey,
  resolveBaseUrl,
  ttsBilledChars,
  writeOutputFile,
} from "../src/client.ts";
import {
  jsonResponse,
  makeCtx,
  makeOggOpus,
  makePdf,
  makeTempDir,
  makeWav,
  readFormFields,
  stubFetch,
} from "./helpers.ts";

const originalFetch = globalThis.fetch;
const originalBaseUrl = process.env.PI_DEEPSEEK_BASE_URL;
const originalApiKey = process.env.DEEPSEEK_API_KEY;

function restoreEnv(name: string, value: string | undefined): void {
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
}

beforeEach(() => {
  delete process.env.PI_DEEPSEEK_BASE_URL;
  delete process.env.DEEPSEEK_API_KEY;
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  restoreEnv("PI_DEEPSEEK_BASE_URL", originalBaseUrl);
  restoreEnv("DEEPSEEK_API_KEY", originalApiKey);
});

describe("resolveBaseUrl", () => {
  test("defaults to the documented API host when unset, empty, or whitespace", () => {
    assert.equal(resolveBaseUrl(), DEFAULT_BASE_URL);
    process.env.PI_DEEPSEEK_BASE_URL = "";
    assert.equal(resolveBaseUrl(), DEFAULT_BASE_URL);
    process.env.PI_DEEPSEEK_BASE_URL = "   ";
    assert.equal(resolveBaseUrl(), DEFAULT_BASE_URL);
    process.env.PI_DEEPSEEK_BASE_URL = "/";
    assert.equal(resolveBaseUrl(), DEFAULT_BASE_URL);
  });

  test("strips trailing slashes and a trailing /v1 or /anthropic/v1", () => {
    process.env.PI_DEEPSEEK_BASE_URL = "https://proxy.example/";
    assert.equal(resolveBaseUrl(), "https://proxy.example");

    process.env.PI_DEEPSEEK_BASE_URL = "https://proxy.example/v1";
    assert.equal(resolveBaseUrl(), "https://proxy.example");

    process.env.PI_DEEPSEEK_BASE_URL = "https://proxy.example/v1/";
    assert.equal(resolveBaseUrl(), "https://proxy.example");

    process.env.PI_DEEPSEEK_BASE_URL = "https://proxy.example/anthropic/v1";
    assert.equal(resolveBaseUrl(), "https://proxy.example/anthropic");

    process.env.PI_DEEPSEEK_BASE_URL = "https://proxy.example/anthropic/v1/";
    assert.equal(resolveBaseUrl(), "https://proxy.example/anthropic");

    process.env.PI_DEEPSEEK_BASE_URL = "https://proxy.example/V1";
    assert.equal(resolveBaseUrl(), "https://proxy.example");
  });
});

describe("resolveApiKey", () => {
  test("prefers Pi provider auth for deepseek and trims the key", async () => {
    process.env.DEEPSEEK_API_KEY = "env-key";
    const seen: string[] = [];
    const ctx = {
      cwd: process.cwd(),
      modelRegistry: {
        async getProviderAuth(provider: string) {
          seen.push(provider);
          return { provider, auth: { apiKey: "  ctx-key  " } };
        },
      },
    };
    assert.equal(await resolveApiKey(ctx as never), "ctx-key");
    assert.deepEqual(seen, [DEEPSEEK_PROVIDER]);
  });

  test("falls back to DEEPSEEK_API_KEY when provider auth is missing or whitespace", async () => {
    process.env.DEEPSEEK_API_KEY = "  env-key  ";
    assert.equal(await resolveApiKey(makeCtx({ apiKey: null }) as never), "env-key");
    assert.equal(await resolveApiKey(makeCtx({ apiKey: "   " }) as never), "env-key");
  });

  test("falls back to DEEPSEEK_API_KEY when provider auth throws", async () => {
    process.env.DEEPSEEK_API_KEY = "env-key";
    const ctx = makeCtx({ authError: new Error("keychain unavailable") });
    assert.equal(await resolveApiKey(ctx as never), "env-key");
  });

  test("throws an actionable error when neither source provides a key", async () => {
    await assert.rejects(resolveApiKey(makeCtx({ apiKey: null }) as never), (error: Error) => {
      assert.match(error.message, /DeepSeek API key not configured/);
      assert.match(error.message, /pi auth login deepseek --api-key/);
      assert.match(error.message, /DEEPSEEK_API_KEY/);
      return true;
    });
  });

  test("never echoes the API key in error messages", async () => {
    const secret = "sk-secret-key-that-must-not-leak";
    const calls = stubFetch(
      () =>
        new Response(JSON.stringify({ error: { message: "Authentication Fails" } }), {
          status: 401,
          headers: { "content-type": "application/json" },
        }),
    );
    await assert.rejects(
      deepseekJson(makeCtx({ apiKey: secret }) as never, "/v1/tools/search", { query: "x" }, { timeoutMs: 1000 }),
      (error: Error) => {
        assert.ok(error instanceof DeepSeekError);
        assert.match(error.message, /HTTP 401/);
        assert.ok(!error.message.includes(secret));
        assert.ok(!String(error.stack).includes(secret));
        return true;
      },
    );
    const headers = calls[0]?.init.headers as Record<string, string>;
    assert.equal(headers.Authorization, `Bearer ${secret}`);
  });
});

describe("transport helpers", () => {
  test("deepseekJson posts JSON to the configured base URL with the auth header", async () => {
    process.env.PI_DEEPSEEK_BASE_URL = "https://gateway.example/anthropic/v1/";
    const calls = stubFetch(() => jsonResponse({ results: [{ title: "A" }] }));
    const data = await deepseekJson<{ results: Array<{ title: string }> }>(
      makeCtx({ apiKey: "ctx-key" }) as never,
      "/v1/tools/search",
      { query: "hello", count: 2 },
      { timeoutMs: 1000 },
    );

    assert.deepEqual(data, { results: [{ title: "A" }] });
    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, "https://gateway.example/anthropic/v1/tools/search");
    assert.equal(calls[0].init.method, "POST");
    assert.deepEqual(calls[0].init.headers, {
      Authorization: "Bearer ctx-key",
      "Content-Type": "application/json",
    });
    assert.equal(calls[0].init.body, JSON.stringify({ query: "hello", count: 2 }));
    assert.ok(calls[0].init.signal instanceof AbortSignal);
  });

  test("deepseekJson uses the environment key when provider auth is absent", async () => {
    process.env.DEEPSEEK_API_KEY = "env-key";
    const calls = stubFetch(() => jsonResponse({ ok: true }));
    await deepseekJson(makeCtx({ apiKey: null }) as never, "/v1/tools/fetch", { url: "https://example.com" }, { timeoutMs: 1000 });
    assert.equal((calls[0].init.headers as Record<string, string>).Authorization, "Bearer env-key");
  });

  test("deepseekMultipart posts FormData without overriding the multipart content type", async () => {
    const calls = stubFetch(() => jsonResponse({ ok: true, text: "done" }));
    const form = new FormData();
    form.append("file", new Blob([Buffer.from("abc")], { type: "audio/wav" }), "sample.wav");
    form.append("purpose", "text_recognition");

    const data = await deepseekMultipart<{ ok: boolean }>(
      makeCtx() as never,
      "/v1/tools/ocr",
      form,
      { timeoutMs: 1000 },
    );

    assert.equal(data.ok, true);
    assert.equal(calls[0].url, `${DEFAULT_BASE_URL}/v1/tools/ocr`);
    assert.equal(calls[0].init.method, "POST");
    assert.deepEqual(calls[0].init.headers, { Authorization: "Bearer test-deepseek-key" });
    const fields = await readFormFields(calls[0].init.body as FormData);
    assert.equal(fields.file.filename, "sample.wav");
    assert.equal(fields.file.type, "audio/wav");
    assert.equal(fields.file.bytes?.toString(), "abc");
    assert.equal(fields.purpose.value, "text_recognition");
  });

  test("deepseekJson and deepseekMultipart parse bodies prefixed with keep-alive newlines", async () => {
    stubFetch(() => new Response(`\n\n\n${JSON.stringify({ pages: [{ index: 0, text: "hi" }] })}`, { status: 200 }));
    const json = await deepseekJson<{ pages: unknown[] }>(
      makeCtx() as never,
      "/v1/tools/ocr",
      { probe: true },
      { timeoutMs: 1000 },
    );
    assert.equal(json.pages.length, 1);

    stubFetch(() => new Response(`\n\n${JSON.stringify({ ok: true })}`, { status: 200 }));
    const form = new FormData();
    const multipart = await deepseekMultipart<{ ok: boolean }>(
      makeCtx() as never,
      "/v1/tools/ocr",
      form,
      { timeoutMs: 1000 },
    );
    assert.equal(multipart.ok, true);
  });

  test("deepseekAudio returns the binary response and sends the JSON body", async () => {
    const audio = Buffer.from([0x52, 0x49, 0x46, 0x46, 0x00, 0x01, 0x02, 0x03]);
    const calls = stubFetch(
      () => new Response(audio, { status: 200, headers: { "content-length": String(audio.length) } }),
    );

    const result = await deepseekAudio(
      makeCtx() as never,
      "/v1/tools/tts",
      { text: "hello", format: "wav" },
      { timeoutMs: 1000 },
    );

    assert.ok(Buffer.isBuffer(result));
    assert.deepEqual(result, audio);
    assert.equal(calls[0].url, `${DEFAULT_BASE_URL}/v1/tools/tts`);
    assert.equal(calls[0].init.method, "POST");
    assert.equal(calls[0].init.body, JSON.stringify({ text: "hello", format: "wav" }));
  });

  test("deepseekAudio rejects empty audio and truncated streams", async () => {
    stubFetch(() => new Response(new Uint8Array(0), { status: 200 }));
    await assert.rejects(
      deepseekAudio(makeCtx() as never, "/v1/tools/tts", {}, { timeoutMs: 1000 }),
      /returned empty audio/,
    );

    stubFetch(
      () => new Response(Buffer.from([1, 2, 3]), { status: 200, headers: { "content-length": "100" } }),
    );
    await assert.rejects(
      deepseekAudio(makeCtx() as never, "/v1/tools/tts", {}, { timeoutMs: 1000 }),
      /audio stream ended early \(3 of 100 bytes\)/,
    );

    stubFetch(
      () =>
        new Response(Buffer.from([1, 2, 3]), {
          status: 200,
          headers: { "content-length": "100", "content-encoding": "gzip" },
        }),
    );
    const compressed = await deepseekAudio(makeCtx() as never, "/v1/tools/tts", {}, { timeoutMs: 1000 });
    assert.deepEqual(compressed, Buffer.from([1, 2, 3]));
  });

  test("maps every documented HTTP error status with its hint and detail", async () => {
    const cases: Array<[number, string]> = [
      [400, "invalid request"],
      [401, "missing or invalid DeepSeek API key"],
      [402, "insufficient DeepSeek balance"],
      [403, "request rejected (for fetch, blocked by the security policy)"],
      [404, "resource not retrievable (for fetch, no usable page content)"],
      [408, "request or upload timed out; retry"],
      [413, "request body is too large"],
      [429, "rate or concurrency limit reached; wait and retry"],
      [500, "DeepSeek internal error"],
      [503, "DeepSeek service is busy; retry later"],
      [504, "DeepSeek request timed out; retry later"],
    ];
    stubFetch((url) => {
      const status = Number(url.split("/").pop());
      return new Response("something failed", { status });
    });

    for (const [status, hint] of cases) {
      await assert.rejects(
        deepseekJson(makeCtx() as never, `/v1/status/${status}`, {}, { timeoutMs: 1000 }),
        (error: Error) => {
          assert.ok(error instanceof DeepSeekError, `status ${status} should raise DeepSeekError`);
          assert.equal(error.status, status);
          assert.match(error.message, new RegExp(`HTTP ${status}`));
          assert.ok(error.message.includes(hint), `status ${status} message should include hint: ${error.message}`);
          assert.ok(error.message.includes("server: something failed"));
          assert.equal(error.code, undefined);
          return true;
        },
      );
    }
  });

  test("maps structured JSON error bodies including code and type", async () => {
    stubFetch(
      () =>
        new Response(
          JSON.stringify({ error: { message: "bad parameter", code: "invalid_param", type: "invalid_request_error" } }),
          { status: 400 },
        ),
    );
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 1000 }),
      (error: DeepSeekError) => {
        assert.match(error.message, /server: bad parameter \(invalid_param\)/);
        assert.equal(error.code, "invalid_param");
        return true;
      },
    );

    stubFetch(() => new Response(JSON.stringify({ error: "plain failure" }), { status: 400 }));
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 1000 }),
      /server: plain failure/,
    );

    stubFetch(() => new Response(JSON.stringify({ error: { message: "typed", type: "rate_limit" } }), { status: 429 }));
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 1000 }),
      /server: typed \(rate_limit\)/,
    );

    stubFetch(() => new Response("", { status: 503 }));
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 1000 }),
      (error: DeepSeekError) => {
        assert.match(error.message, /HTTP 503 — DeepSeek service is busy; retry later/);
        assert.ok(!error.message.includes("server:"));
        return true;
      },
    );
  });

  test("summarizes non-JSON error bodies with collapsed whitespace and a bounded snippet", async () => {
    const longBody = `first line\n\n   second line ${"x".repeat(500)}`;
    stubFetch(() => new Response(longBody, { status: 500 }));
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 1000 }),
      (error: DeepSeekError) => {
        assert.match(error.message, /server: first line second line x{100}/);
        assert.ok(error.message.endsWith("…"), "long error body should be truncated with an ellipsis");
        assert.ok(!error.message.includes("first line\n"));
        return true;
      },
    );
  });

  test("treats in-body error objects on HTTP 200 as DeepSeek errors (OCR payload)", async () => {
    stubFetch(() =>
      jsonResponse({ error: { message: "unsupported file type", code: "unsupported_media_type" } }),
    );
    await assert.rejects(
      deepseekMultipart(makeCtx() as never, "/v1/tools/ocr", new FormData(), { timeoutMs: 1000 }),
      (error: DeepSeekError) => {
        assert.ok(error instanceof DeepSeekError);
        assert.equal(error.status, undefined);
        assert.equal(error.code, "unsupported_media_type");
        assert.equal(
          error.message,
          "DeepSeek API /v1/tools/ocr returned an error: unsupported file type (unsupported_media_type)",
        );
        return true;
      },
    );

    stubFetch(() => jsonResponse({ error: "string payload" }));
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/ocr", {}, { timeoutMs: 1000 }),
      /returned an error: string payload/,
    );

    stubFetch(() => jsonResponse({ error: {} }));
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/ocr", {}, { timeoutMs: 1000 }),
      /returned an error: unknown error/,
    );
  });

  test("rejects empty and invalid JSON response bodies", async () => {
    stubFetch(() => new Response("   \n", { status: 200 }));
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 1000 }),
      /returned an empty response body/,
    );

    stubFetch(() => new Response("not json at all", { status: 200 }));
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 1000 }),
      (error: DeepSeekError) => {
        assert.match(error.message, /returned invalid JSON/);
        assert.match(error.message, /\(body: not json at all\)/);
        return true;
      },
    );

    const longInvalid = `{"broken": ${"a".repeat(300)}`;
    stubFetch(() => new Response(longInvalid, { status: 200 }));
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 1000 }),
      (error: DeepSeekError) => {
        assert.match(error.message, /invalid JSON/);
        assert.ok(error.message.includes("…"));
        return true;
      },
    );
  });

  test("maps network failures and timeouts to DeepSeek errors", async () => {
    stubFetch(() => {
      throw new Error("socket hang up");
    });
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 1000 }),
      /DeepSeek API \/v1\/tools\/search request failed: socket hang up/,
    );

    stubFetch(
      (_url, init) =>
        new Promise<Response>((_resolve, reject) => {
          if (init.signal?.aborted) {
            reject(new Error("aborted early"));
            return;
          }
          init.signal?.addEventListener("abort", () => reject(new Error("aborted")));
        }),
    );
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 20 }),
      /DeepSeek API \/v1\/tools\/search timed out after/,
    );

    stubFetch(
      (_url, init) =>
        new Promise<Response>((_resolve, reject) => {
          if (init.signal?.aborted) {
            reject(init.signal.reason ?? new Error("aborted"));
            return;
          }
          init.signal?.addEventListener("abort", () => reject(init.signal?.reason ?? new Error("aborted")));
        }),
    );
    const controller = new AbortController();
    controller.abort(new Error("caller cancelled"));
    await assert.rejects(
      deepseekJson(makeCtx() as never, "/v1/tools/search", {}, { timeoutMs: 1000, signal: controller.signal }),
      /caller cancelled/,
    );
  });
});

describe("limit and validation helpers", () => {
  test("assertOcrPageLimit counts explicit /Type /Page dictionaries and skips non-PDF files", () => {
    assert.doesNotThrow(() => assertOcrPageLimit("doc.pdf", makePdf(3), 3));
    assert.throws(() => assertOcrPageLimit("doc.pdf", makePdf(4), 3), /OCR PDF has more than 3 pages; the limit is 3 pages\./);
    assert.doesNotThrow(() => assertOcrPageLimit("notes.txt", makePdf(100), 1));
    assert.doesNotThrow(() => assertOcrPageLimit("scan.JPG", makePdf(100), 1));
    assert.throws(() => assertOcrPageLimit("doc.PDF", makePdf(4), 3), /more than 3 pages/);

    const pagesAndPages = Buffer.from(
      "%PDF-1.4\n<< /Type /Pages >>\n<< /Type /Pages >>\n<< /Type\n/Page >>\n<< /Type\n\t/Page >>\n",
      "latin1",
    );
    assert.doesNotThrow(() => assertOcrPageLimit("doc.pdf", pagesAndPages, 2));
    assert.throws(() => assertOcrPageLimit("doc.pdf", pagesAndPages, 1), /more than 1 pages/);
  });

  test("probeAudioDurationMs reads 16-bit PCM WAV durations", () => {
    assert.equal(probeAudioDurationMs(makeWav(1000)), 1000);
    assert.equal(probeAudioDurationMs(makeWav(250)), 250);
    assert.equal(probeAudioDurationMs(makeWav(1000, { sampleRate: 1000 })), 1000);
    assert.equal(probeAudioDurationMs(makeWav(1000, { bitsPerSample: 8 })), undefined);

    const streaming = makeWav(1000);
    streaming.writeUInt32LE(0, 40);
    assert.equal(probeAudioDurationMs(streaming), 1000);
  });

  test("probeAudioDurationMs reads Ogg Opus durations and rejects garbage", () => {
    assert.equal(probeAudioDurationMs(makeOggOpus(1000)), 1000);
    assert.equal(probeAudioDurationMs(makeOggOpus(250)), 250);

    const noOpusHead = Buffer.concat([
      Buffer.from("OggS", "ascii"),
      Buffer.alloc(24),
    ]);
    assert.equal(probeAudioDurationMs(noOpusHead), undefined);
    assert.equal(probeAudioDurationMs(Buffer.from("not an audio file")), undefined);
    assert.equal(probeAudioDurationMs(Buffer.alloc(0)), undefined);
    assert.equal(probeAudioDurationMs(Buffer.from("RIFFxxxxWAVEbroken")), undefined);
  });

  test("ttsBilledChars counts CJK as 2 and everything else as 1", () => {
    assert.equal(ttsBilledChars(""), 0);
    assert.equal(ttsBilledChars("abc 123!"), 8);
    assert.equal(ttsBilledChars("你好"), 4);
    assert.equal(ttsBilledChars("a你b好c"), 7);
    assert.equal(ttsBilledChars("\u3400"), 2);
    assert.equal(ttsBilledChars("😀"), 1);
  });

  test("assertTtsBodySize enforces the 64 KiB request body limit", () => {
    const limit = LIMITS.tts.maxBodyBytes;
    assert.equal(limit, 64 * 1024);
    assert.doesNotThrow(() => assertTtsBodySize(JSON.stringify("a".repeat(limit - 2))));
    assert.throws(
      () => assertTtsBodySize(JSON.stringify("a".repeat(limit - 1))),
      /TTS request body is 64\.0 KiB; the limit is 64\.0 KiB\./,
    );
  });

  test("mimeTypeFor maps known extensions case-insensitively and falls back to octet-stream", () => {
    assert.equal(mimeTypeFor("a.pdf"), "application/pdf");
    assert.equal(mimeTypeFor("A.JPG"), "image/jpeg");
    assert.equal(mimeTypeFor("photo.jpeg"), "image/jpeg");
    assert.equal(mimeTypeFor("clip.opus"), "audio/ogg");
    assert.equal(mimeTypeFor("clip.ogg"), "audio/ogg");
    assert.equal(mimeTypeFor("voice.wav"), "audio/wav");
    assert.equal(mimeTypeFor("slides.pptx"), "application/vnd.openxmlformats-officedocument.presentationml.presentation");
    assert.equal(mimeTypeFor("README"), "application/octet-stream");
    assert.equal(mimeTypeFor("archive.tar.gz"), "application/octet-stream");
  });

  test("formatBytes formats bytes, KiB, and MiB", () => {
    assert.equal(formatBytes(0), "0 B");
    assert.equal(formatBytes(1023), "1023 B");
    assert.equal(formatBytes(1024), "1.0 KiB");
    assert.equal(formatBytes(1536), "1.5 KiB");
    assert.equal(formatBytes(1024 * 1024), "1.0 MiB");
    assert.equal(formatBytes(2.5 * 1024 * 1024), "2.5 MiB");
  });

  test("defaultOutputPath builds unique timestamped paths under OUTPUT_DIR", () => {
    const first = defaultOutputPath("tts", "wav");
    const second = defaultOutputPath("tts", "wav");
    assert.match(first, new RegExp(`^${OUTPUT_DIR}/tts-\\d{4}-\\d{2}-\\d{2}T\\d{2}-\\d{2}-\\d{2}-\\d{3}Z-[a-z0-9]{4}\\.wav$`));
    assert.notEqual(first, second);
    assert.match(defaultOutputPath("search", "txt"), /\.txt$/);
  });

  test("presentText returns short text inline without writing a file", async () => {
    const { dir, cleanup } = await makeTempDir();
    try {
      const text = "hello world";
      const presented = await presentText(makeCtx({ cwd: dir }) as never, text, {
        tempPrefix: "search",
        extension: "txt",
      });
      assert.deepEqual(presented, { inline: text, truncated: false });
    } finally {
      await cleanup();
    }
  });

  test("presentText keeps text at exactly MAX_INLINE_CHARS inline", async () => {
    const text = "a".repeat(MAX_INLINE_CHARS);
    const presented = await presentText(makeCtx() as never, text, {
      tempPrefix: "search",
      extension: "txt",
    });
    assert.equal(presented.truncated, false);
    assert.equal(presented.savedPath, undefined);
    assert.equal(presented.inline, text);
  });

  test("presentText spills long text to output_path and returns a path plus truncated preview", async () => {
    const { dir, cleanup } = await makeTempDir();
    try {
      const text = "x".repeat(MAX_INLINE_CHARS + 42);
      const outputPath = join(dir, "nested", "long.txt");
      const presented = await presentText(makeCtx({ cwd: dir }) as never, text, {
        outputPath: "nested/long.txt",
        tempPrefix: "search",
        extension: "txt",
      });

      assert.equal(presented.truncated, true);
      assert.equal(presented.savedPath, outputPath);
      assert.ok(presented.inline.startsWith(`[Full output (${text.length} chars) saved to ${outputPath}]`));
      assert.ok(presented.inline.includes(text.slice(0, MAX_INLINE_CHARS)));
      assert.ok(presented.inline.endsWith(`[... truncated; read ${outputPath} for the rest]`));
      assert.equal(await readFile(outputPath, "utf8"), text);
    } finally {
      await cleanup();
    }
  });

  test("presentText writes explicit output_path even for short text", async () => {
    const { dir, cleanup } = await makeTempDir();
    try {
      const outputPath = join(dir, "short.md");
      const presented = await presentText(makeCtx({ cwd: dir }) as never, "# Title\n\nBody", {
        outputPath: "short.md",
        tempPrefix: "fetch",
        extension: "md",
      });
      assert.equal(presented.truncated, false);
      assert.equal(presented.savedPath, outputPath);
      assert.equal(presented.inline, `[Full output (13 chars) saved to ${outputPath}]\n\n# Title\n\nBody`);
      assert.equal(await readFile(outputPath, "utf8"), "# Title\n\nBody");
    } finally {
      await cleanup();
    }
  });

  test("presentText spills long text without output_path to a temp file under OUTPUT_DIR", async () => {
    const { dir, cleanup } = await makeTempDir();
    let savedPath: string | undefined;
    try {
      const text = "y".repeat(MAX_INLINE_CHARS + 1);
      const presented = await presentText(makeCtx({ cwd: dir }) as never, text, {
        tempPrefix: "search",
        extension: "txt",
      });
      savedPath = presented.savedPath;
      assert.equal(presented.truncated, true);
      assert.ok(savedPath?.startsWith(`${OUTPUT_DIR}/search-`));
      assert.ok(savedPath?.endsWith(".txt"));
      assert.equal(await readFile(savedPath as string, "utf8"), text);
    } finally {
      if (savedPath) await unlink(savedPath).catch(() => {});
      await cleanup();
    }
  });

  test("writeOutputFile creates parent directories and writes text and binary data", async () => {
    const { dir, cleanup } = await makeTempDir();
    try {
      const textPath = join(dir, "a", "b", "file.txt");
      await writeOutputFile(textPath, "hello");
      assert.equal(await readFile(textPath, "utf8"), "hello");

      const binaryPath = join(dir, "c", "file.bin");
      await writeOutputFile(binaryPath, new Uint8Array([1, 2, 3]));
      assert.deepEqual(await readFile(binaryPath), Buffer.from([1, 2, 3]));
    } finally {
      await cleanup();
    }
  });

  test("readLocalFile resolves relative paths, returns bytes, and enforces size and type checks", async () => {
    const { dir, cleanup } = await makeTempDir();
    try {
      await writeFile(join(dir, "input.txt"), "hello");
      const file = await readLocalFile(makeCtx({ cwd: dir }) as never, "input.txt", 100, "OCR");
      assert.equal(file.filename, "input.txt");
      assert.equal(file.absolutePath, join(dir, "input.txt"));
      assert.equal(file.bytes.toString(), "hello");

      await assert.rejects(
        readLocalFile(makeCtx({ cwd: dir }) as never, "missing.txt", 100, "OCR"),
        new RegExp(`OCR file not found: ${join(dir, "missing.txt")}`),
      );
      await assert.rejects(
        readLocalFile(makeCtx({ cwd: dir }) as never, dir, 100, "ASR"),
        /ASR path is not a regular file/,
      );
      await assert.rejects(
        readLocalFile(makeCtx({ cwd: dir }) as never, "input.txt", 4, "ASR"),
        /ASR file is 5 B; the limit is 4 B\./,
      );
      const info = await stat(join(dir, "input.txt"));
      assert.ok(info.isFile());
    } finally {
      await cleanup();
    }
  });
});
