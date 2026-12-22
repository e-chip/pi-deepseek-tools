import test, { afterEach, beforeEach } from "node:test";
import assert from "node:assert/strict";
import { readFile, truncate, writeFile } from "node:fs/promises";
import { join } from "node:path";
import deepseekTools from "../src/index.ts";
import { DEFAULT_BASE_URL, LIMITS } from "../src/client.ts";
import {
  jsonResponse,
  makeCtx,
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

interface RegisteredTool {
  name: string;
  label: string;
  description: string;
  promptSnippet?: string;
  promptGuidelines?: string[];
  parameters: {
    type?: string;
    properties?: Record<string, unknown>;
    required?: string[];
  };
  execute: (
    toolCallId: string,
    params: Record<string, unknown>,
    signal?: AbortSignal,
    onUpdate?: unknown,
    ctx?: unknown,
  ) => Promise<{ content: Array<{ type: string; text: string }>; details?: Record<string, unknown> }>;
}

function registerTools(): Map<string, RegisteredTool> {
  const tools = new Map<string, RegisteredTool>();
  const pi = {
    registerTool(definition: RegisteredTool) {
      tools.set(definition.name, definition);
    },
  };
  deepseekTools(pi as never);
  return tools;
}

const tools = registerTools();

async function runTool(
  name: string,
  params: Record<string, unknown>,
  ctx: unknown,
  signal?: AbortSignal,
): Promise<{ content: Array<{ type: string; text: string }>; details?: Record<string, unknown> }> {
  const tool = tools.get(name);
  assert.ok(tool, `tool ${name} should be registered`);
  return await tool.execute("call-id", params, signal, () => {}, ctx);
}

function stubNoFetch(): ReturnType<typeof stubFetch> {
  return stubFetch(() => {
    throw new Error("fetch must not be called when validation fails");
  });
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

test("registers all five tools with expected names, labels, prompt snippets, and parameters", () => {
  const expected = [
    {
      name: "deepseek_web_search",
      label: "DeepSeek Web Search",
      promptSnippet: "Search the web with DeepSeek Search API ($0.75 per 1000 successful requests)",
      properties: ["query", "count", "ori_question", "localization", "need_content"],
    },
    {
      name: "deepseek_read_url",
      label: "DeepSeek Read URL",
      promptSnippet: "Fetch a web page as Markdown with DeepSeek Fetch API ($0.75 per 1000 successful requests)",
      properties: ["url", "output_path"],
    },
    {
      name: "deepseek_ocr",
      label: "DeepSeek OCR",
      promptSnippet: "OCR a local document or image with DeepSeek OCR ($0.225 per 1000 pages)",
      properties: ["path", "purpose", "output_path"],
    },
    {
      name: "deepseek_tts",
      label: "DeepSeek TTS",
      promptSnippet: "Convert text to speech with DeepSeek TTS ($0.45 per 10000 chars list)",
      properties: ["text", "voice_id", "format", "filter_markdown", "output_path"],
    },
    {
      name: "deepseek_asr",
      label: "DeepSeek ASR",
      promptSnippet: "Transcribe local audio with DeepSeek ASR ($0.116 per hour list)",
      properties: ["path"],
    },
  ];

  assert.deepEqual([...tools.keys()], expected.map((entry) => entry.name));

  for (const entry of expected) {
    const tool = tools.get(entry.name);
    assert.ok(tool);
    assert.equal(tool.label, entry.label);
    assert.equal(tool.promptSnippet, entry.promptSnippet);
    assert.ok(tool.description.length > 0);
    assert.equal(tool.parameters.type, "object");
    assert.deepEqual(Object.keys(tool.parameters.properties ?? {}).sort(), [...entry.properties].sort());
  }
});

test("each tool owns its own promptGuidelines bullet", () => {
  const guidelines = new Set<string>();
  for (const tool of tools.values()) {
    assert.ok(Array.isArray(tool.promptGuidelines), `${tool.name} should declare promptGuidelines`);
    assert.equal(tool.promptGuidelines?.length, 1, `${tool.name} should declare exactly one guideline`);
    const guideline = tool.promptGuidelines?.[0] ?? "";
    assert.ok(guideline.includes(tool.name), `${tool.name} guideline should mention its own tool name`);
    for (const other of tools.values()) {
      if (other.name === tool.name) continue;
      assert.ok(!guideline.includes(other.name), `${tool.name} guideline must not mention ${other.name}`);
    }
    guidelines.add(guideline);
  }
  assert.equal(guidelines.size, tools.size, "promptGuidelines bullets must be unique per tool");
});

test("deepseek_web_search rejects invalid parameters before any fetch", async () => {
  const calls = stubNoFetch();
  const ctx = makeCtx();
  const cases: Array<[Record<string, unknown>, RegExp]> = [
    [{ query: "" }, /query must not be empty/],
    [{ query: "   " }, /query must not be empty/],
    [{ query: "a".repeat(LIMITS.search.maxQueryChars + 1) }, /query is 10001 characters; the limit is 10000\./],
    [{ query: "ok", ori_question: "" }, /ori_question must not be empty/],
    [{ query: "ok", ori_question: "a".repeat(LIMITS.search.maxQueryChars + 1) }, /ori_question is 10001 characters; the limit is 10000\./],
    [{ query: "ok", count: 0 }, /count must be an integer between 1 and 50\./],
    [{ query: "ok", count: 51 }, /count must be an integer between 1 and 50\./],
    [{ query: "ok", count: 1.5 }, /count must be an integer between 1 and 50\./],
  ];

  for (const [params, pattern] of cases) {
    await assert.rejects(runTool("deepseek_web_search", params, ctx), pattern);
  }
  assert.equal(calls.length, 0);
});

test("deepseek_read_url rejects invalid URLs before any fetch", async () => {
  const calls = stubNoFetch();
  const ctx = makeCtx();
  const prefix = "https://example.com/";
  const overlongUrl = prefix + "a".repeat(LIMITS.fetch.maxUrlChars + 1 - prefix.length);
  const cases: Array<[Record<string, unknown>, RegExp]> = [
    [{ url: "" }, /url must not be empty/],
    [{ url: "   " }, /url must not be empty/],
    [{ url: overlongUrl }, /url is 8193 characters; the limit is 8192\./],
    [{ url: "not a url" }, /Invalid URL: not a url/],
    [{ url: "ftp://example.com/file" }, /url must use http or https/],
    [{ url: "file:///etc/passwd" }, /url must use http or https/],
    [{ url: "https://user:pass@example.com/" }, /url must not contain a username or password/],
    [{ url: "https://user@example.com/" }, /url must not contain a username or password/],
  ];

  for (const [params, pattern] of cases) {
    await assert.rejects(runTool("deepseek_read_url", params, ctx), pattern);
  }
  assert.equal(calls.length, 0);
});

test("deepseek_ocr rejects invalid input before any fetch", async () => {
  const { dir, cleanup } = await makeTempDir();
  try {
    const calls = stubNoFetch();
    const ctx = makeCtx({ cwd: dir });
    await writeFile(join(dir, "many-pages.pdf"), makePdf(LIMITS.ocr.maxPages + 1));
    await writeFile(join(dir, "huge.pdf"), "");
    await truncate(join(dir, "huge.pdf"), LIMITS.ocr.maxFileBytes + 1024 * 1024);

    const cases: Array<[Record<string, unknown>, RegExp]> = [
      [{ path: "many-pages.pdf", purpose: "bogus" }, /purpose must be one of: text_recognition, rich_layout_recognition\./],
      [{ path: "missing.pdf" }, new RegExp(`OCR file not found: ${join(dir, "missing.pdf")}`)],
      [{ path: dir }, /OCR path is not a regular file/],
      [{ path: "many-pages.pdf" }, /OCR PDF has more than 1000 pages; the limit is 1000 pages\./],
      [{ path: "huge.pdf" }, /OCR file is 101\.0 MiB; the limit is 100\.0 MiB\./],
    ];

    for (const [params, pattern] of cases) {
      await assert.rejects(runTool("deepseek_ocr", params, ctx), pattern);
    }
    assert.equal(calls.length, 0);
  } finally {
    await cleanup();
  }
});

test("deepseek_tts rejects invalid text and options before any fetch", async () => {
  const calls = stubNoFetch();
  const ctx = makeCtx();
  const cases: Array<[Record<string, unknown>, RegExp]> = [
    [{ text: "" }, /text must not be empty/],
    [{ text: "   " }, /text must not be empty/],
    [{ text: "a".repeat(LIMITS.tts.maxBilledChars + 1) }, /text is 10001 billed characters; the limit is 10000 \(a Chinese character counts as 2\)\./],
    [{ text: "你".repeat(5001) }, /text is 10002 billed characters; the limit is 10000 \(a Chinese character counts as 2\)\./],
    [{ text: "ok", voice_id: "unknown" }, /voice_id must be one of: stella, tide\./],
    [{ text: "ok", format: "mp3" }, /format must be one of: wav, pcm\./],
  ];

  for (const [params, pattern] of cases) {
    await assert.rejects(runTool("deepseek_tts", params, ctx), pattern);
  }
  assert.equal(calls.length, 0);
});

test("deepseek_asr rejects missing, oversized, and overlong audio before any fetch", async () => {
  const { dir, cleanup } = await makeTempDir();
  try {
    const calls = stubNoFetch();
    const ctx = makeCtx({ cwd: dir });
    await writeFile(join(dir, "too-big.wav"), "");
    await truncate(join(dir, "too-big.wav"), LIMITS.asr.maxFileBytes + 1024 * 1024);
    await writeFile(join(dir, "too-long.wav"), makeWav(121_000, { sampleRate: 1000 }));

    const cases: Array<[Record<string, unknown>, RegExp]> = [
      [{ path: "missing.wav" }, new RegExp(`ASR file not found: ${join(dir, "missing.wav")}`)],
      [{ path: dir }, /ASR path is not a regular file/],
      [{ path: "too-big.wav" }, /ASR file is 9\.0 MiB; the limit is 8\.0 MiB\./],
      [{ path: "too-long.wav" }, /ASR audio duration is 121\.0s; the limit is 120s\./],
    ];

    for (const [params, pattern] of cases) {
      await assert.rejects(runTool("deepseek_asr", params, ctx), pattern);
    }
    assert.equal(calls.length, 0);
  } finally {
    await cleanup();
  }
});

test("deepseek_web_search formats results with need_content and forwards request options", async () => {
  const calls = stubFetch(() =>
    jsonResponse({
      results: [
        {
          title: "  First  ",
          url: "https://a.example",
          date: "2026-01-02",
          authority: -1,
          rerank_score: 0.9,
          summary: "Line1\nLine2",
          content: "Body text",
        },
        {
          title: "",
          url: "https://b.example",
          summary: "   ",
          content: "Body text",
        },
      ],
    }),
  );

  const result = await runTool(
    "deepseek_web_search",
    {
      query: "deepseek search",
      count: 2,
      ori_question: "what is new",
      localization: "203.0.113.5",
      need_content: true,
    },
    makeCtx(),
  );

  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, `${DEFAULT_BASE_URL}/v1/tools/search`);
  assert.equal(calls[0].init.method, "POST");
  assert.deepEqual(JSON.parse(calls[0].init.body as string), {
    query: "deepseek search",
    count: 2,
    ori_question: "what is new",
    localization: "203.0.113.5",
    need_content: true,
  });

  assert.equal(
    result.content[0].text,
    [
      "1. First",
      "   URL: https://a.example",
      "   date: 2026-01-02 | authority: -1 (unknown) | rerank_score: 0.9",
      "   Summary: Line1",
      "   Line2",
      "   Content:",
      "   Body text",
      "",
      "2. (untitled)",
      "   URL: https://b.example",
      "   Content:",
      "   Body text",
    ].join("\n"),
  );
  assert.deepEqual(result.details, {
    query: "deepseek search",
    count: 2,
    resultCount: 2,
    savedPath: undefined,
    truncated: false,
  });
});

test("deepseek_web_search omits content unless need_content is true and handles empty results", async () => {
  const calls = stubFetch(() =>
    jsonResponse({
      results: [{ title: "Result", url: "https://a.example", summary: "Summary text", content: "Secret page body" }],
    }),
  );

  const result = await runTool("deepseek_web_search", { query: "q" }, makeCtx());
  assert.deepEqual(JSON.parse(calls[0].init.body as string), { query: "q", count: 10 });
  assert.equal(result.content[0].text, "1. Result\n   URL: https://a.example\n   Summary: Summary text");
  assert.ok(!result.content[0].text.includes("Secret page body"));
  assert.ok(!result.content[0].text.includes("Content:"));

  stubFetch(() => jsonResponse({ results: [] }));
  const empty = await runTool("deepseek_web_search", { query: "nothing", count: 1 }, makeCtx());
  assert.equal(empty.content[0].text, "No results found.");
  assert.deepEqual(empty.details, {
    query: "nothing",
    count: 1,
    resultCount: 0,
    savedPath: undefined,
    truncated: false,
  });

  stubFetch(() => jsonResponse({ data: [] }));
  await assert.rejects(
    runTool("deepseek_web_search", { query: "bad shape" }, makeCtx()),
    /Unexpected DeepSeek Search response: missing results array\./,
  );
});

test("deepseek_read_url returns Markdown inline, writes output_path, and rejects empty pages", async () => {
  const { dir, cleanup } = await makeTempDir();
  try {
    const markdown = "# Example Domain\n\nThis domain is for use in examples.";
    const calls = stubFetch(() => jsonResponse({ title: "Example Domain", content: "This domain is for use in examples." }));

    const saved = await runTool(
      "deepseek_read_url",
      { url: "  https://example.com  ", output_path: "out/page.md" },
      makeCtx({ cwd: dir }),
    );
    const outputPath = join(dir, "out", "page.md");
    assert.equal(calls[0].url, `${DEFAULT_BASE_URL}/v1/tools/fetch`);
    assert.equal(calls[0].init.method, "POST");
    assert.deepEqual(JSON.parse(calls[0].init.body as string), { url: "https://example.com" });
    assert.equal(
      saved.content[0].text,
      `[Full output (${markdown.length} chars) saved to ${outputPath}]\n\n${markdown}`,
    );
    assert.equal(await readFile(outputPath, "utf8"), markdown);
    assert.deepEqual(saved.details, {
      url: "https://example.com",
      title: "Example Domain",
      chars: markdown.length,
      savedPath: outputPath,
      truncated: false,
    });

    stubFetch(() => jsonResponse({ title: "Example Domain", content: "Body" }));
    const inline = await runTool("deepseek_read_url", { url: "https://example.com" }, makeCtx({ cwd: dir }));
    assert.equal(inline.content[0].text, "# Example Domain\n\nBody");
    assert.deepEqual(inline.details, {
      url: "https://example.com",
      title: "Example Domain",
      chars: 22,
      savedPath: undefined,
      truncated: false,
    });

    stubFetch(() => jsonResponse({ content: "Only body" }));
    const untitledResult = await runTool("deepseek_read_url", { url: "https://example.com" }, makeCtx({ cwd: dir }));
    assert.equal(untitledResult.content[0].text, "Only body");

    stubFetch(() => jsonResponse({ title: "", content: "   " }));
    await assert.rejects(
      runTool("deepseek_read_url", { url: "https://example.com" }, makeCtx({ cwd: dir })),
      /DeepSeek Fetch returned no usable page content\./,
    );
  } finally {
    await cleanup();
  }
});

test("deepseek_ocr uploads multipart fields, parses keep-alive newlines, and formats pages", async () => {
  const { dir, cleanup } = await makeTempDir();
  try {
    const pdf = makePdf(2);
    const filePath = join(dir, "doc.pdf");
    await writeFile(filePath, pdf);

    const responseBody = `\n\n\n${JSON.stringify({
      id: "ocr_1",
      purpose: "text_recognition",
      page_count: 2,
      pages: [
        { index: 0, text: "Page one text" },
        { index: 1, text: "   ", finish_reason: "length" },
      ],
    })}`;
    const calls = stubFetch(() => new Response(responseBody, { status: 200 }));

    const result = await runTool("deepseek_ocr", { path: "doc.pdf" }, makeCtx({ cwd: dir }));

    assert.equal(calls[0].url, `${DEFAULT_BASE_URL}/v1/tools/ocr`);
    assert.equal(calls[0].init.method, "POST");
    const fields = await readFormFields(calls[0].init.body as FormData);
    assert.equal(fields.file.filename, "doc.pdf");
    assert.equal(fields.file.type, "application/pdf");
    assert.deepEqual(fields.file.bytes, pdf);
    assert.equal(fields.purpose.value, "text_recognition");

    assert.equal(
      result.content[0].text,
      [
        "OCR id: ocr_1 | purpose: text_recognition | pages: 2",
        "",
        "## Page 1 (index 0)",
        "Page one text",
        "",
        "## Page 2 (index 1) [incomplete: finish_reason=length]",
        "(no text)",
      ].join("\n"),
    );
    assert.deepEqual(result.details, {
      id: "ocr_1",
      path: filePath,
      purpose: "text_recognition",
      pageCount: 2,
      savedPath: undefined,
      truncated: false,
    });
  } finally {
    await cleanup();
  }
});

test("deepseek_ocr sends rich_layout_recognition and writes output_path", async () => {
  const { dir, cleanup } = await makeTempDir();
  try {
    const filePath = join(dir, "layout.pdf");
    await writeFile(filePath, makePdf(1));
    const calls = stubFetch(() =>
      jsonResponse({
        id: "ocr_2",
        purpose: "rich_layout_recognition",
        page_count: 1,
        pages: [{ index: 0, text: "Layout text" }],
      }),
    );

    const result = await runTool(
      "deepseek_ocr",
      { path: "layout.pdf", purpose: "rich_layout_recognition", output_path: "ocr-out.txt" },
      makeCtx({ cwd: dir }),
    );

    const fields = await readFormFields(calls[0].init.body as FormData);
    assert.equal(fields.purpose.value, "rich_layout_recognition");
    assert.equal(fields.file.filename, "layout.pdf");

    const formatted =
      "OCR id: ocr_2 | purpose: rich_layout_recognition | pages: 1\n\n## Page 1 (index 0)\nLayout text";
    const outputPath = join(dir, "ocr-out.txt");
    assert.equal(
      result.content[0].text,
      `[Full output (${formatted.length} chars) saved to ${outputPath}]\n\n${formatted}`,
    );
    assert.equal(await readFile(outputPath, "utf8"), formatted);
    assert.deepEqual(result.details, {
      id: "ocr_2",
      path: filePath,
      purpose: "rich_layout_recognition",
      pageCount: 1,
      savedPath: outputPath,
      truncated: false,
    });
  } finally {
    await cleanup();
  }
});

test("deepseek_ocr rejects responses without a pages array", async () => {
  const { dir, cleanup } = await makeTempDir();
  try {
    await writeFile(join(dir, "doc.pdf"), makePdf(1));
    stubFetch(() => jsonResponse({ id: "ocr_x" }));
    await assert.rejects(
      runTool("deepseek_ocr", { path: "doc.pdf" }, makeCtx({ cwd: dir })),
      /Unexpected DeepSeek OCR response: missing pages array\./,
    );
  } finally {
    await cleanup();
  }
});

test("deepseek_tts sends options and writes the audio bytes to output_path", async () => {
  const { dir, cleanup } = await makeTempDir();
  try {
    const audio = Buffer.from("fake-wave-bytes");
    const calls = stubFetch(
      () => new Response(audio, { status: 200, headers: { "content-length": String(audio.length) } }),
    );
    const outputPath = join(dir, "speech.pcm");

    const result = await runTool(
      "deepseek_tts",
      { text: "Hello world", voice_id: "tide", format: "pcm", filter_markdown: false, output_path: "speech.pcm" },
      makeCtx({ cwd: dir }),
    );

    assert.equal(calls[0].url, `${DEFAULT_BASE_URL}/v1/tools/tts`);
    assert.equal(calls[0].init.method, "POST");
    assert.deepEqual(JSON.parse(calls[0].init.body as string), {
      text: "Hello world",
      voice_id: "tide",
      format: "pcm",
      filter_markdown: false,
    });
    assert.equal(
      result.content[0].text,
      `Audio saved to ${outputPath} (${audio.length} bytes, format: pcm, voice_id: tide).`,
    );
    assert.deepEqual(await readFile(outputPath), audio);
    assert.deepEqual(result.details, {
      path: outputPath,
      bytes: audio.length,
      format: "pcm",
      voiceId: "tide",
      filterMarkdown: false,
      billedChars: 11,
    });
  } finally {
    await cleanup();
  }
});

test("deepseek_tts defaults to stella/wav with markdown filtering", async () => {
  const { dir, cleanup } = await makeTempDir();
  try {
    const audio = Buffer.from("wav-bytes");
    const calls = stubFetch(
      () => new Response(audio, { status: 200, headers: { "content-length": String(audio.length) } }),
    );
    const outputPath = join(dir, "default.wav");

    const result = await runTool(
      "deepseek_tts",
      { text: "Hi", output_path: "default.wav" },
      makeCtx({ cwd: dir }),
    );

    assert.deepEqual(JSON.parse(calls[0].init.body as string), {
      text: "Hi",
      voice_id: "stella",
      format: "wav",
      filter_markdown: true,
    });
    assert.equal(
      result.content[0].text,
      `Audio saved to ${outputPath} (${audio.length} bytes, format: wav, voice_id: stella).`,
    );
    assert.deepEqual(await readFile(outputPath), audio);
    assert.deepEqual(result.details, {
      path: outputPath,
      bytes: audio.length,
      format: "wav",
      voiceId: "stella",
      filterMarkdown: true,
      billedChars: 2,
    });
  } finally {
    await cleanup();
  }
});

test("deepseek_asr uploads audio and returns transcript and duration", async () => {
  const { dir, cleanup } = await makeTempDir();
  try {
    const wav = makeWav(1000);
    const filePath = join(dir, "audio.wav");
    await writeFile(filePath, wav);
    const calls = stubFetch(() =>
      jsonResponse({ request_id: "req_1", text: "hello world", duration_ms: 1000 }),
    );

    const result = await runTool("deepseek_asr", { path: "audio.wav" }, makeCtx({ cwd: dir }));

    assert.equal(calls[0].url, `${DEFAULT_BASE_URL}/v1/tools/asr`);
    assert.equal(calls[0].init.method, "POST");
    const fields = await readFormFields(calls[0].init.body as FormData);
    assert.equal(fields.file.filename, "audio.wav");
    assert.equal(fields.file.type, "audio/wav");
    assert.deepEqual(fields.file.bytes, wav);
    assert.equal(fields.purpose, undefined);

    assert.equal(result.content[0].text, "duration_ms: 1000 ms\nTranscript:\nhello world");
    assert.deepEqual(result.details, {
      path: filePath,
      requestId: "req_1",
      durationMs: 1000,
      chars: 11,
    });

    stubFetch(() => jsonResponse({ request_id: "req_2", text: "", duration_ms: null }));
    const empty = await runTool("deepseek_asr", { path: "audio.wav" }, makeCtx({ cwd: dir }));
    assert.equal(empty.content[0].text, "duration_ms: unknown\nTranscript:\n(empty transcript)");
    assert.deepEqual(empty.details, {
      path: filePath,
      requestId: "req_2",
      durationMs: null,
      chars: 0,
    });
  } finally {
    await cleanup();
  }
});
