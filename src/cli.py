"""Command-line interface for running simulations and benchmarks."""

from __future__ import annotations

import argparse
import sys

from src.simulation.orchestrator import PortfolioSimulationOrchestrator
from src.simulation.reporting import export_reports, print_console_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yubi-apms",
        description="Yubi Autonomous Multi-Agent Portfolio Management System",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("run", "benchmark"):
        p = sub.add_parser(cmd)
        p.add_argument("--accounts", type=int, default=50)
        p.add_argument("--days", type=int, default=504)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--adversarial", action="store_true")
        p.add_argument("--output-dir", type=str, default="reports")

    args = parser.parse_args(argv)
    if args.command == "run":
        orch = PortfolioSimulationOrchestrator(
            num_accounts=args.accounts,
            num_days=args.days,
            seed=args.seed,
            adversarial_mode=args.adversarial,
        )
        summary = orch.run()
        print_console_summary(summary)
        json_p, html_p = export_reports(summary, args.output_dir)
        print(f"Reports exported: {json_p} , {html_p}")
        return (
            0
            if (
                summary.total_compliance_breaches == 0
                and summary.oracle_compliance_breaches == 0
                and summary.total_unsuitable_trades == 0
                and summary.audit_chain_verified
            )
            else 1
        )

    # Benchmark across both standard and adversarial modes
    for adv in (False, True):
        orch = PortfolioSimulationOrchestrator(
            num_accounts=args.accounts,
            num_days=args.days,
            seed=args.seed,
            adversarial_mode=adv,
        )
        summary = orch.run()
        print_console_summary(summary)
        if (
            summary.total_compliance_breaches > 0
            or summary.oracle_compliance_breaches > 0
            or summary.total_unsuitable_trades > 0
            or not summary.audit_chain_verified
        ):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
