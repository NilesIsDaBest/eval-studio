from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from eval_studio.hallu.verifier import verify_answer


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="halluguard",
        description="HalluGuard: Groundedness & citation claim verifier.",
    )
    parser.add_argument("--demo", action="store_true", help="Run groundedness demo.")
    parser.add_argument("--out", default="halluguard_report.json", help="Output JSON report path.")
    args = parser.parse_args()

    sources = {
        "pricing.md": "Starter plan costs $19 per month and includes 10000 API calls.",
        "sla.md": "Standard uptime SLA is 99.9% with 24-hour email support.",
    }
    answer = (
        "The Starter plan costs $19 per month with 10000 API calls. "
        "Enterprise SLA guarantees 99.99% uptime and dedicated phone support."
    )

    report = verify_answer(answer, sources)
    console = Console()
    table = Table(title=f"HalluGuard Report (Groundedness: {report.groundedness_score * 100:.1f}%)")
    table.add_column("Status")
    table.add_column("Overlap", justify="right")
    table.add_column("Source", style="cyan")
    table.add_column("Claim")
    table.add_column("Missing #s")

    for v in report.verdicts:
        color = "green" if v.status == "supported" else ("yellow" if v.status == "weak" else "red")
        table.add_row(
            f"[{color}]{v.status.upper()}[/{color}]",
            f"{v.overlap_score:.2f}",
            v.best_source,
            v.claim,
            ", ".join(v.missing_numbers) or "-",
        )
    console.print(table)
    Path(args.out).write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

