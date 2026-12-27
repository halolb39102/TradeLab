"""Connection and setup checks for the trading research system."""
from __future__ import annotations

import importlib.util
import os
import shlex
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Check:
    name: str
    ok: bool
    detail: str

    @property
    def marker(self) -> str:
        return "OK" if self.ok else "MISSING"


def _has_module(name: str) -> bool:
    # find_spec raises ModuleNotFoundError for a dotted name whose parent is
    # absent (e.g. "google.genai" with no "google") -- treat that as missing.
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _load_dotenv() -> None:
    if _has_module("dotenv"):
        from dotenv import load_dotenv

        load_dotenv()


def _check_packages() -> list[Check]:
    modules = {
        "pandas": "core data frames",
        "numpy": "numeric calculations",
        "yfinance": "stock/ETF market data",
        "backtesting": "codegen backtests and benchmark Sharpe",
        "openpyxl": "results.xlsx export",
        "bs4": "public webpage parsing",
        "trafilatura": "clean article text extraction",
        "google.genai": "Gemini cloud research",
        "apscheduler": "nightly scheduler",
        "ccxt": "optional crypto data",
    }
    checks = []
    for module, purpose in modules.items():
        checks.append(Check(f"package:{module}", _has_module(module), purpose))
    return checks


def _check_files() -> list[Check]:
    ideas = list(Path("strategy_ideas").glob("*.json")) if Path("strategy_ideas").exists() else []
    db_exists = Path("results.db").exists()
    xlsx_exists = Path("results.xlsx").exists()
    return [
        Check(".env file", Path(".env").exists(), "copy .env.example to .env and add baton keys"),
        Check(
            "strategy handoffs",
            True,
            f"{len(ideas)} JSON handoff file(s); created automatically by python bot.py learn",
        ),
        Check(
            "results database",
            True,
            "present" if db_exists else "not created yet; first successful learn run creates it",
        ),
        Check(
            "spreadsheet export",
            True,
            "present" if xlsx_exists else "not created yet; first successful learn run creates it",
        ),
    ]


def _check_gemini(online: bool) -> Check:
    _load_dotenv()
    import llm

    names = []
    missing = []
    for workflow_id in ("A", "B"):
        workflow_names = [llm.agent_key_name(role, workflow_id=workflow_id) for role in ("research", "architect", "debugger", "tuner", "optimizer")]
        names.extend(workflow_names)
        missing.extend([name for name in workflow_names if not os.environ.get(name)])
    if missing:
        return Check("Gemini Workflow A/B keys", False, "missing: " + ", ".join(missing))
    if not online:
        return Check("Gemini Workflow A/B keys", True, "all ten workflow keys are present; run doctor --online to test auth")
    try:
        jobs = [
            (workflow_id, role, llm.agent_key_name(role, workflow_id=workflow_id))
            for workflow_id in ("A", "B")
            for role in ("research", "architect", "debugger", "tuner", "optimizer")
        ]
        checked = []
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {
                executor.submit(
                    llm.generate,
                    "Reply with OK.",
                    model=os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
                    workflow_id=workflow_id,
                    agent_role=role,
                ): name
                for workflow_id, role, name in jobs
            }
            for future in as_completed(futures):
                name = futures[future]
                text = (future.result() or "").strip()
                if not text:
                    return Check("Gemini API auth", False, f"{name} returned empty response")
                checked.append(name)
        return Check("Gemini API auth", True, "auth ok: " + ", ".join(checked))
    except Exception as exc:  # noqa: BLE001
        return Check("Gemini API auth", False, f"Gemini check failed: {exc}")


def _check_yfinance(online: bool) -> Check:
    if not online:
        return Check("yfinance market data", True, "skipped live test; run doctor --online to test download")
    try:
        import yfinance as yf

        df = yf.download("SPY", period="5d", interval="1d", progress=False, auto_adjust=True)
        if df is None or df.empty:
            return Check("yfinance market data", False, "download returned no rows")
        return Check("yfinance market data", True, f"downloaded {len(df)} SPY row(s)")
    except Exception as exc:  # noqa: BLE001
        return Check("yfinance market data", False, f"download failed: {exc}")


def _check_codegen_sandbox() -> Check:
    _load_dotenv()
    command = os.environ.get("SANDBOX_CMD", "").strip()
    if not command:
        return Check(
            "codegen OS sandbox",
            False,
            "SANDBOX_CMD is unset; Builder 1-4 codegen will fail closed",
        )
    if command.lower() in {"bwrap", "builtin:bwrap"}:
        from sandbox.runner import bwrap_selftest

        ok, message = bwrap_selftest()
        if not ok:
            return Check("codegen OS sandbox", False, message)
        return Check(
            "codegen OS sandbox",
            True,
            "built-in Bubblewrap profile: minimal read-only files, isolated tmpfs, no network",
        )
    if command.lower() in {"docker", "builtin:docker"}:
        # Same probe the loop runs before starting (run_loop._check_builder): the
        # CLI being installed says nothing about the daemon or the sandbox image.
        from sandbox.runner import docker_selftest

        ok, message = docker_selftest()
        if not ok:
            return Check("codegen OS sandbox", False, message)
        return Check(
            "codegen OS sandbox",
            True,
            "built-in Docker profile: no network, read-only root, one data slice mounted",
        )
    try:
        executable = shlex.split(command)[0]
    except (ValueError, IndexError) as exc:
        return Check("codegen OS sandbox", False, f"invalid SANDBOX_CMD: {exc}")
    resolved = shutil.which(executable)
    if not resolved:
        return Check("codegen OS sandbox", False, f"executable not found: {executable}")
    return Check(
        "codegen OS sandbox",
        True,
        f"configured via {executable}; sandbox escape regression tests must pass before deployment",
    )


def _check_workflow_pool() -> Check:
    _load_dotenv()
    raw = os.environ.get("WORKFLOW_POOL_SIZE", "2")
    try:
        size = int(raw)
    except ValueError:
        return Check("Workflow A/B lanes", False, f"invalid WORKFLOW_POOL_SIZE={raw!r}")
    return Check(
        "Workflow A/B lanes",
        size == 2,
        "two concurrent lanes configured" if size == 2 else f"WORKFLOW_POOL_SIZE={size}; set it to 2",
    )


def run_doctor(online: bool = False) -> list[Check]:
    checks = []
    checks.extend(_check_packages())
    checks.extend(_check_files())
    checks.append(_check_gemini(online))
    checks.append(_check_workflow_pool())
    checks.append(_check_codegen_sandbox())
    checks.append(_check_yfinance(online))
    return checks


def print_doctor(online: bool = False) -> bool:
    checks = run_doctor(online=online)
    for check in checks:
        print(f"[{check.marker:<7}] {check.name:<22} {check.detail}")

    hard_missing = [
        check.name
        for check in checks
        if not check.ok
        and check.name
        in {
            "package:pandas",
            "package:numpy",
            "package:yfinance",
            "package:backtesting",
            "package:openpyxl",
            "package:bs4",
            "package:trafilatura",
            "package:google.genai",
            "Gemini Workflow A/B keys",
            "Workflow A/B lanes",
            "codegen OS sandbox",
        }
    ]
    if hard_missing:
        print("\nRequired fixes: " + ", ".join(hard_missing) + ".")
        print("Then run `python bot.py loop --use-codegen`.")
        return False

    optional_missing = [
        check.name
        for check in checks
        if not check.ok
        and check.name
        in {
            "package:apscheduler",
            "package:ccxt",
        }
    ]
    if optional_missing:
        print(
            "\nCore research loop is ready, but optional components are missing: "
            + ", ".join(optional_missing)
            + ". Install full requirements for crypto and scheduling."
        )
        return True

    print("\nCore strategy-research loop is ready.")
    return True


if __name__ == "__main__":
    print_doctor(online=False)
