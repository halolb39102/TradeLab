import { NextResponse } from "next/server";
import { liveFetchFailures } from "@/lib/db";

export const dynamic = "force-dynamic";

export async function GET() {
  return NextResponse.json(liveFetchFailures(), { headers: { "Cache-Control": "no-store" } });
}
