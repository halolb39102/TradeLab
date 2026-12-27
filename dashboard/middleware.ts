// Optional HTTP Basic Auth for the dashboard and its read-only API routes.
// Configure both variables before exposing the service outside localhost:
// DASHBOARD_BASIC_AUTH_USER and DASHBOARD_BASIC_AUTH_PASS.
import { NextRequest, NextResponse } from "next/server";

function safeEqual(a: string, b: string): boolean {
  let diff = a.length ^ b.length;
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) {
    diff |= (a.charCodeAt(i) | 0) ^ (b.charCodeAt(i) | 0);
  }
  return diff === 0;
}

export function middleware(req: NextRequest) {
  const user = process.env.DASHBOARD_BASIC_AUTH_USER;
  const pass = process.env.DASHBOARD_BASIC_AUTH_PASS;
  if (!user || !pass) return NextResponse.next();

  const header = req.headers.get("authorization") || "";
  if (header.startsWith("Basic ")) {
    try {
      const decoded = atob(header.slice(6));
      const idx = decoded.indexOf(":");
      if (idx >= 0) {
        const gotUser = decoded.slice(0, idx);
        const gotPass = decoded.slice(idx + 1);
        if (safeEqual(gotUser, user) && safeEqual(gotPass, pass)) return NextResponse.next();
      }
    } catch {
      // Fall through to the challenge.
    }
  }
  return new NextResponse("Authentication required.", {
    status: 401,
    headers: { "WWW-Authenticate": 'Basic realm="Strategy Research Monitor", charset="UTF-8"' },
  });
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
