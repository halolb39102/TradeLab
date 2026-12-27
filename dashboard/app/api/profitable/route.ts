import { NextResponse } from "next/server";
import { liveProfitableStrategies } from "@/lib/db";

export const dynamic = "force-dynamic";

export async function GET() {
  return NextResponse.json(
    { strategies: liveProfitableStrategies(), generatedAt: new Date().toISOString() },
    { headers: { "Cache-Control": "no-store" } },
  );
}
