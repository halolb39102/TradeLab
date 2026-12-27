import { NextResponse } from "next/server";
import { liveStrategyDetail } from "@/lib/db";

export const dynamic = "force-dynamic";

export async function GET(
  _request: Request,
  context: { params: Promise<{ id: string }> },
) {
  const { id } = await context.params;
  const detail = liveStrategyDetail(id);
  if (!detail) return NextResponse.json({ error: "Strategy not found" }, { status: 404 });
  return NextResponse.json({ detail }, { headers: { "Cache-Control": "no-store" } });
}
