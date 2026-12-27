"""JSON handoff files between Research Agent and Builder Agent."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from research_agent import validate_spec

IDEAS_DIR = Path("strategy_ideas")


def strategy_id(spec: dict[str, Any]) -> str:
    material = {k: v for k, v in spec.items() if k != "id"}
    encoded = json.dumps(material, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:10]


def write_handoff(spec: dict[str, Any], directory: Path | str = IDEAS_DIR) -> Path:
    clean = validate_spec(spec)
    clean["id"] = strategy_id(clean)
    out_dir = Path(directory)
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{clean['id']}.json"
    path.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write_qualified_handoff(
    spec: dict[str, Any],
    result: dict[str, Any],
    directory: Path | str = IDEAS_DIR,
) -> Path | None:
    """Archive an idea only after the aggregate batch clears both save gates."""
    if not result.get("passed_alpha_gate") or not result.get("beats_market"):
        return None
    return write_handoff(spec, directory=directory)


def read_handoff(path: Path | str) -> dict[str, Any]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    clean = validate_spec(spec)
    clean["id"] = spec.get("id") or strategy_id(clean)
    return clean


def list_handoffs(directory: Path | str = IDEAS_DIR) -> list[Path]:
    path = Path(directory)
    if not path.exists():
        return []
    return sorted(path.glob("*.json"))
