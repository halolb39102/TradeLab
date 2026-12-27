import { fileURLToPath } from "node:url";
import { dirname } from "node:path";

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // Pin the workspace root to this dashboard dir. Otherwise Next sees a stray
  // lockfile in $HOME and guesses the wrong root for output file tracing.
  outputFileTracingRoot: dirname(fileURLToPath(import.meta.url)),
  // better-sqlite3 is a native module; keep it out of the server bundle so
  // Next doesn't try to trace/bundle the prebuilt .node binary.
  serverExternalPackages: ["better-sqlite3"],
  // The dashboard renders live, DB-backed data, but Next statically prerenders
  // pages like /telemetry and serves them with a one-year s-maxage. That made
  // browsers hold a stale HTML shell across deploys (new metrics didn't show
  // until a manual hard refresh). Force no-store on every HTML/data route while
  // leaving content-hashed assets under /_next/static immutable.
  async headers() {
    return [
      {
        // Exclude api/stream: it sets its own "no-store, no-transform" header,
        // and no-transform is what stops Cloudflare (and other proxies) from
        // gzip-buffering the SSE body — buffering holds every event until the
        // response ends, which behind the tunnel looked like a dead live layer.
        // This blanket rule would otherwise overwrite that with must-revalidate
        // and drop no-transform.
        source: "/((?!_next/static|_next/image|favicon.ico|api/stream).*)",
        headers: [
          { key: "Cache-Control", value: "no-store, must-revalidate" },
        ],
      },
    ];
  },
};

export default nextConfig;
