import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import deepseekTools from "../src/index.ts";
import { makeCtx } from "./helpers.ts";

const enabled = process.env.DEEPSEEK_LIVE_TESTS === "1";
const liveTest = enabled ? test : test.skip;

interface LiveTool {
  execute: (
    toolCallId: string,
    params: Record<string, unknown>,
    signal?: AbortSignal,
    onUpdate?: unknown,
    ctx?: unknown,
  ) => Promise<{ content: Array<{ type: string; text: string }>; details?: Record<string, unknown> }>;
}

function registerTools(): Map<string, LiveTool> {
  const tools = new Map<string, LiveTool>();
  deepseekTools({
    registerTool(definition: { name: string } & LiveTool) {
      tools.set(definition.name, definition);
    },
  } as never);
  return tools;
}

async function liveApiKey(): Promise<string | undefined> {
  const fromEnv = process.env.DEEPSEEK_API_KEY?.trim();
  if (fromEnv) return fromEnv;
  try {
    const raw = await readFile(join(homedir(), ".pi", "agent", "auth.json"), "utf8");
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const entry = parsed?.deepseek as Record<string, unknown> | undefined;
    const nested = entry?.auth as Record<string, unknown> | undefined;
    const key = entry?.key ?? entry?.apiKey ?? nested?.apiKey;
    return typeof key === "string" && key.trim() ? key.trim() : undefined;
  } catch {
    return undefined;
  }
}

const tools = registerTools();

liveTest("live: deepseek_web_search returns a ranked result with content", { timeout: 120_000 }, async () => {
  const apiKey = await liveApiKey();
  assert.ok(
    apiKey,
    "Set DEEPSEEK_API_KEY or add a deepseek credential to ~/.pi/agent/auth.json to run live tests",
  );
  const tool = tools.get("deepseek_web_search");
  assert.ok(tool);
  const result = await tool.execute(
    "live-search",
    { query: "DeepSeek API", count: 1, need_content: true },
    undefined,
    () => {},
    makeCtx({ apiKey }),
  );
  assert.equal(result.content[0]?.type, "text");
  assert.match(result.content[0]?.text ?? "", /URL: https?:\/\//);
  assert.equal(result.details?.count, 1);
  assert.ok(Number(result.details?.resultCount) >= 1);
});

liveTest("live: deepseek_read_url fetches example.com as Markdown", { timeout: 120_000 }, async () => {
  const apiKey = await liveApiKey();
  assert.ok(
    apiKey,
    "Set DEEPSEEK_API_KEY or add a deepseek credential to ~/.pi/agent/auth.json to run live tests",
  );
  const tool = tools.get("deepseek_read_url");
  assert.ok(tool);
  const result = await tool.execute(
    "live-read-url",
    { url: "https://example.com" },
    undefined,
    () => {},
    makeCtx({ apiKey }),
  );
  assert.match(result.content[0]?.text ?? "", /Example Domain/);
  assert.equal(result.details?.title, "Example Domain");
});
