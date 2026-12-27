import { NextResponse } from "next/server";
import { liveStrategies } from "@/lib/db";

export const dynamic = "force-dynamic";

export async function GET() {
  return NextResponse.json(
    { strategies: liveStrategies(), generatedAt: new Date().toISOString() },
    { headers: { "Cache-Control": "no-store" } },
  );
}
