// Server-Sent Events: pushes a "changed" event whenever the Python backend
// writes to the SQLite store, so the dashboard updates in near-real-time
// instead of waiting on a poll. SQLite runs in WAL mode, so the bulk of writes
// land in results.db-wal — we watch the main file plus its -wal/-shm sidecars.
import fs from "node:fs";
import { databaseFilePath } from "@/lib/db";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const POLL_MS = 1000;
const HEARTBEAT_MS = 20_000;

function signature(): string {
  const base = databaseFilePath();
  const parts: string[] = [];
  for (const suffix of ["", "-wal", "-shm"]) {
    try {
      const stat = fs.statSync(base + suffix);
      parts.push(`${stat.size}:${stat.mtimeMs}`);
    } catch {
      parts.push("0:0");
    }
  }
  return parts.join("|");
}

export async function GET(request: Request) {
  const encoder = new TextEncoder();

  const stream = new ReadableStream({
    start(controller) {
      let last = "";
      let closed = false;
      const send = (event: string, data: unknown) => {
        if (closed) return;
        try {
          controller.enqueue(encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
        } catch {
          cleanup();
        }
      };

      // Defeat intermediary buffering (Cloudflare's edge / any reverse proxy):
      // proxies hold a small streamed response in a buffer and only flush once a
      // few KB accumulate, so a lone ~90-byte "connected" event never reaches the
      // browser and the live layer looks dead behind the tunnel. An SSE comment
      // line (leading ":") is ignored by EventSource, so a 2KB padding preamble
      // forces that first flush without the client seeing anything.
      controller.enqueue(encoder.encode(`:${" ".repeat(2048)}\n\n`));

      // Greet immediately so the client revalidates on connect.
      send("changed", { ts: new Date().toISOString(), reason: "connected" });
      last = signature();

      const poll = setInterval(() => {
        const sig = signature();
        if (sig !== last) {
          last = sig;
          send("changed", { ts: new Date().toISOString(), reason: "db-write" });
        }
      }, POLL_MS);

      const beat = setInterval(() => send("ping", { ts: new Date().toISOString() }), HEARTBEAT_MS);

      function cleanup() {
        if (closed) return;
        closed = true;
        clearInterval(poll);
        clearInterval(beat);
        try {
          controller.close();
        } catch {
          /* already closed */
        }
      }

      request.signal.addEventListener("abort", cleanup);
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-store, no-transform",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
    },
  });
}
