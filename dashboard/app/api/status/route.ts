import { NextResponse } from "next/server";
import { liveRuntimeStatus } from "@/lib/db";

export const dynamic = "force-dynamic";

export async function GET() {
  return NextResponse.json(liveRuntimeStatus(), { headers: { "Cache-Control": "no-store" } });
}
