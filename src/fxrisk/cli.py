"""Command-line interface for FX Risk Lab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .data import DEFAULT_DATA_PATH, refresh_ecb_snapshot
from .report import DEFAULT_CONFIG_PATH, run_analysis


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fxrisk",
        description="FX Risk Lab: G10 currency analytics and tail-risk model backtests.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the full analysis and regenerate the report.")
    run.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    run.add_argument("--output", type=Path, default=None, help="Output directory (default: reports/)")
    run.add_argument("--skip-panel", action="store_true", help="Skip the nine-currency panel VaR backtests (faster).")

    refresh = sub.add_parser("refresh-data", help="Download the latest ECB history and update the local snapshot.")
    refresh.add_argument("--path", type=Path, default=DEFAULT_DATA_PATH, help="Destination CSV path")
    refresh.add_argument("--start", default=None, help="Optional first date (YYYY-MM-DD)")
    refresh.add_argument("--end", default=None, help="Optional last date (YYYY-MM-DD)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "refresh-data":
        quotes = refresh_ecb_snapshot(path=args.path, start=args.start, end=args.end)
        print(
            f"Saved {len(quotes):,} business days of ECB G10 quotes "
            f"({quotes.index.min():%Y-%m-%d} to {quotes.index.max():%Y-%m-%d}) to {args.path}"
        )
        return 0

    if args.command == "run":
        result = run_analysis(config_path=args.config, output_dir=args.output, skip_panel=args.skip_panel)
        s = result.summary
        print(f"FX Risk Lab v{s['version']} complete")
        print(f"  Sample: {s['data']['start']} to {s['data']['end']} ({s['data']['n_return_observations']:,} daily returns)")
        print(f"  VaR evaluation: {s['var_backtest']['evaluation_start']} to {s['var_backtest']['evaluation_end']} ({s['var_backtest']['n_days']:,} days)")
        for row in s["var_backtest"]["models"]:
            if abs(float(row["confidence"]) - 0.99) < 1e-9:
                print(
                    f"  {row['model']:<12} 99% VaR: {int(row['exceptions']):>3} exceptions "
                    f"({row['exception_rate']:.2%}), Kupiec p={row['kupiec_p']:.3f}, CC p={row['cc_p']:.3f}"
                )
        print(f"  Outputs written to {result.output_dir}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
