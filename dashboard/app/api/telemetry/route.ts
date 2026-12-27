import { NextResponse } from "next/server";
import { liveTelemetry } from "@/lib/db";

export const dynamic = "force-dynamic";

export async function GET() {
  return NextResponse.json(liveTelemetry(), { headers: { "Cache-Control": "no-store" } });
}
