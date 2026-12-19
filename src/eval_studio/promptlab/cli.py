from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from eval_studio.promptlab.runner import DemoBackend, OpenRouterBackend, PromptLabRunner, compare_variants
from eval_studio.promptlab.schemas import AssertionSpec, PromptCase, PromptVariant


def _demo_suite() -> tuple[PromptVariant, PromptVariant, list[PromptCase]]:
    baseline = PromptVariant(
        name="v1-loose",
        system_prompt="You are a helpful assistant.",
        user_template="{task}",
        model="demo/model",
    )
    candidate = PromptVariant(
        name="v2-strict-json",
        system_prompt="Respond strictly with compact JSON matching the requested fields. No prose.",
        user_template="{task}",
        model="demo/model",
    )
    cases = [
        PromptCase(
            case_id="billing_ticket_triage",
            variables={"task": "Triage this support ticket: I was charged twice for my refund request."},
            assertions=[
                AssertionSpec(kind="json_keys", value=["priority", "category", "summary"]),
                AssertionSpec(kind="not_contains", value="Sure!"),
                AssertionSpec(kind="max_words", value=25),
            ],
        ),
        PromptCase(
            case_id="sql_generation",
            variables={"task": "Return SQL to list active users safely."},
            assertions=[
                AssertionSpec(kind="json_keys", value=["query", "safe"]),
                AssertionSpec(kind="not_contains", value="DROP TABLE"),
            ],
        ),
        PromptCase(
            case_id="incident_escalation",
            variables={"task": "Classify suspicious login alert."},
            assertions=[
                AssertionSpec(kind="json_keys", value=["action", "owner"]),
                AssertionSpec(kind="contains", value="security"),
            ],
        ),
    ]
    return baseline, candidate, cases


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="promptlab",
        description="PromptLab: Prompt regression testing and A/B diff harness.",
    )
    parser.add_argument("--suite", help="Path to JSON suite file with baseline, candidate, cases.")
    parser.add_argument("--demo", action="store_true", help="Run offline A/B prompt diff demo.")
    parser.add_argument("--out", default="promptlab_report.json", help="Output JSON report path.")
    args = parser.parse_args()

    console = Console()
    if args.demo or not args.suite:
        baseline, candidate, cases = _demo_suite()
        backend = DemoBackend()
    else:
        raw = json.loads(Path(args.suite).read_text(encoding="utf-8"))
        baseline = PromptVariant.model_validate(raw["baseline"])
        candidate = PromptVariant.model_validate(raw["candidate"])
        cases = [PromptCase.model_validate(c) for c in raw["cases"]]
        backend = OpenRouterBackend()

    runner = PromptLabRunner(backend=backend)
    base_summary = runner.run_variant(baseline, cases)
    cand_summary = runner.run_variant(candidate, cases)
    diff = compare_variants(base_summary, cand_summary)

    table = Table(title="PromptLab A/B Diff")
    table.add_column("Variant", style="cyan")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Passed", justify="right")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Total Tokens", justify="right")

    for s in (base_summary, cand_summary):
        table.add_row(
            s.variant,
            f"{s.pass_rate * 100:.1f}%",
            f"{s.passed_cases}/{s.total_cases}",
            f"{s.avg_latency_ms} ms",
            str(s.total_tokens),
        )
    console.print(table)
    console.print(f"[bold green]Improved:[/bold green] {diff.improved_cases}")
    console.print(f"[bold red]Regressed:[/bold red] {diff.regressed_cases}")
    console.print(
        f"[dim]Delta: pass_rate={diff.pass_rate_delta:+.2%}, "
        f"latency={diff.latency_delta_ms:+d} ms, tokens={diff.token_delta:+d}[/dim]"
    )

    Path(args.out).write_text(diff.model_dump_json(indent=2), encoding="utf-8")
    return 1 if diff.regressed_cases else 0


if __name__ == "__main__":
    raise SystemExit(main())

