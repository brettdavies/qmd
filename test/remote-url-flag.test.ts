import { describe, expect, test } from "vitest";
import { createServer } from "node:http";
import { once } from "node:events";
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawn } from "node:child_process";
import { isLoopbackServerUrl } from "../src/remote-qmd.js";

const project = fileURLToPath(new URL("..", import.meta.url));
const script = join(project, "src", "cli", "qmd.ts");
const args = "Bun" in globalThis ? [script] : [join(project, "node_modules", "tsx", "dist", "cli.mjs"), script];
const REFUSAL = "--remote-url accepts only a qmd serve on this machine";

function run(root: string, command: string[]) {
  return new Promise<{ code: number | null; stdout: string; stderr: string }>((resolve, reject) => {
    const child = spawn(process.execPath, [...args, ...command], {
      cwd: root,
      env: {
        PATH: process.env.PATH,
        HOME: root,
        XDG_CONFIG_HOME: join(root, "config"),
        XDG_CACHE_HOME: join(root, "cache"),
        QMD_CONFIG_DIR: join(root, "config"),
        INDEX_PATH: join(root, "index.sqlite"),
        CI: "true",
        NO_COLOR: "1",
      },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "", stderr = "";
    child.stdout.on("data", data => { stdout += data; });
    child.stderr.on("data", data => { stderr += data; });
    child.on("error", reject);
    child.on("close", code => resolve({ code, stdout, stderr }));
  });
}

function makeCollection(root: string) {
  mkdirSync(join(root, "docs"));
  mkdirSync(join(root, "config"));
  writeFileSync(join(root, "docs", "stars.md"), "# Nebula\nA cloud of distant stars.\n");
  writeFileSync(join(root, "config", "index.yml"), `collections:\n  docs:\n    path: ${JSON.stringify(join(root, "docs"))}\n    pattern: '**/*.md'\n`);
}

describe("isLoopbackServerUrl", () => {
  test.each([
    "http://localhost:7832",
    "http://LOCALHOST:7832",
    "https://localhost",
    "http://qmd.localhost:7832",
    "http://127.0.0.1:7832",
    "http://127.1:7832",
    "http://127.255.0.9:7832",
    "http://[::1]:7832",
  ])("accepts %s", url => {
    expect(isLoopbackServerUrl(url)).toBe(true);
  });

  test.each([
    "http://example.com:7832",
    "http://192.168.6.123:7832",
    "http://0.0.0.0:7832",
    "http://127.0.0.1.nip.io:7832",
    "http://localhost.example.com:7832",
    "http://127.0.0.1@example.com:7832",
    "http://127.0.0.1:7832@example.com",
    "http://example.com#@127.0.0.1:7832",
    "ftp://127.0.0.1:7832",
    "file:///tmp/qmd.sock",
    "127.0.0.1:7832",
    "",
  ])("rejects %j", url => {
    expect(isLoopbackServerUrl(url)).toBe(false);
  });
});

describe("--remote-url", () => {
  test("is refused for a host off this machine", async () => {
    const root = mkdtempSync(join(tmpdir(), "qmd-remote-url-"));
    makeCollection(root);
    try {
      for (const command of [["search", "nebula"], ["query", "nebula"]]) {
        const result = await run(root, [...command, "--remote-url", "http://example.invalid:7832"]);
        expect(result.code, result.stderr).toBe(1);
        expect(result.stderr).toContain(REFUSAL);
        expect(result.stderr).toContain("http://example.invalid:7832");
      }
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  }, 60_000);

  test("reaches a qmd serve on a loopback host", async () => {
    const root = mkdtempSync(join(tmpdir(), "qmd-remote-url-"));
    makeCollection(root);
    const requests: string[] = [];
    const server = createServer((request, response) => {
      requests.push(`${request.method} ${request.url}`);
      if (request.url === "/health") {
        response.setHeader("Content-Type", "application/json");
        response.end(JSON.stringify({ ok: true, models: { embed: "e", rerank: "r", generate: "g" } }));
        return;
      }
      response.writeHead(500).end();
    });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const address = server.address();
    if (!address || typeof address === "string") throw new Error("No loopback port");
    try {
      const update = await run(root, ["update"]);
      expect(update.code, update.stderr).toBe(0);
      const result = await run(root, ["query", "nebula", "--remote-url", `http://127.0.0.1:${address.port}`]);
      expect(result.stderr).not.toContain(REFUSAL);
      expect(requests.length, result.stderr).toBeGreaterThan(0);
    } finally {
      await new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
      rmSync(root, { recursive: true, force: true });
    }
  }, 60_000);
});
