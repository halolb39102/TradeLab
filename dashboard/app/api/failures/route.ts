import { NextResponse } from "next/server";
import { liveFailures } from "@/lib/db";

export const dynamic = "force-dynamic";

export async function GET() {
  return NextResponse.json(liveFailures(), { headers: { "Cache-Control": "no-store" } });
}
