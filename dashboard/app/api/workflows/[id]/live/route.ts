import { NextResponse } from "next/server";
import { liveWorkflowSnapshot } from "@/lib/db";

export const dynamic = "force-dynamic";

export async function GET(
  _request: Request,
  context: { params: Promise<{ id: string }> },
) {
  const { id } = await context.params;
  const snapshot = liveWorkflowSnapshot(id);
  if (!snapshot) {
    return NextResponse.json({ error: "Workflow snapshot not found" }, { status: 404 });
  }
  return NextResponse.json(snapshot, { headers: { "Cache-Control": "no-store" } });
}
