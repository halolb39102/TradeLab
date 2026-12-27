import { NextResponse } from "next/server";
import { liveOverview } from "@/lib/db";

export const dynamic = "force-dynamic";

export async function GET() {
  return NextResponse.json(liveOverview(), { headers: { "Cache-Control": "no-store" } });
}
