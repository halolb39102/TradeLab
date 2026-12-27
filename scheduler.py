"""Optional APScheduler runner for a nightly research cycle."""
from __future__ import annotations

import argparse

from run_loop import cycle, learn_cycle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hour", type=int, default=20, help="Local hour to run the nightly cycle.")
    parser.add_argument("--minute", type=int, default=0)
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ", "IWM", "TLT", "GLD", "ES=F", "NQ=F", "BTC/USDT", "ETH/USDT"])
    parser.add_argument("--max-trials", type=int, default=20)
    parser.add_argument(
        "--assets-per-strategy", type=int, default=0,
        help="Asset cap; 0 runs the complete configured asset-class universe.",
    )
    parser.add_argument("--learn", action="store_true", help="Run source scan + Gemini research + build.")
    parser.add_argument("--max-pages-per-source", type=int, default=2)
    parser.add_argument("--max-sources-per-cycle", type=int, default=1)
    parser.add_argument("--max-docs", type=int, default=1)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
    except ImportError as exc:
        raise RuntimeError("Install APScheduler first: pip install apscheduler") from exc

    scheduler = BlockingScheduler()
    job = learn_cycle if args.learn else cycle
    kwargs = {
        "symbols": args.symbols,
        "max_trials": args.max_trials,
        "assets_per_strategy": args.assets_per_strategy,
        "offline": args.offline,
    }
    if args.learn:
        kwargs.update(
            {
                "max_pages_per_source": args.max_pages_per_source,
                "max_sources_per_cycle": args.max_sources_per_cycle,
                "max_docs": args.max_docs,
            }
        )

    scheduler.add_job(
        job,
        "cron",
        hour=args.hour,
        minute=args.minute,
        kwargs=kwargs,
    )
    print(f"[scheduler] Running nightly at {args.hour:02d}:{args.minute:02d}. Press Ctrl+C to stop.")
    scheduler.start()


if __name__ == "__main__":
    main()
