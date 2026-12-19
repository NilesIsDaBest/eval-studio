from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from eval_studio.dataset.generator import generate_from_docs

_DEMO_DOCS = {
    "pricing.md": (
        "The Starter plan costs $19 per month and includes 10000 API calls. "
        "The Starter plan costs $19 per month and includes 10000 API calls. "
        "Pro accounts receive priority queue routing and 99.9% uptime SLA."
    ),
    "limits.md": (
        "Rate limits default to 60 requests per minute per workspace key. "
        "File uploads are capped at 25 MB for synchronous processing."
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="evalgen",
        description="Generate deduplicated synthetic Q&A and adversarial eval datasets from docs.",
    )
    parser.add_argument("--docs-dir", type=Path, default=None, help="Directory containing .md/.txt files.")
    parser.add_argument("--threshold", type=float, default=0.8, help="Jaccard dedup threshold (0-1).")
    parser.add_argument("--demo", action="store_true", help="Run on built-in demo docs.")
    parser.add_argument("--out", type=Path, default=None, help="Output JSONL path.")
    args = parser.parse_args()

    if args.demo or args.docs_dir is None:
        docs = _DEMO_DOCS
    else:
        docs = {}
        for p in sorted(args.docs_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".md", ".txt"):
                docs[p.name] = p.read_text(encoding="utf-8")

    rows, stats = generate_from_docs(docs, dedup_threshold=args.threshold)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = "\n".join(json.dumps(r.model_dump()) for r in rows) + "\n"
        args.out.write_text(payload, encoding="utf-8")

    console = Console()
    table = Table(
        title=(
            f"EvalDatasetGen ({stats.deduped_count} kept / {stats.raw_count} raw, "
            f"{stats.removed_duplicates} deduped)"
        ),
        show_lines=True,
    )
    table.add_column("ID", style="cyan")
    table.add_column("Kind", style="green")
    table.add_column("Source")
    table.add_column("Question")
    for r in rows:
        table.add_row(r.id, r.kind, r.source_doc, r.question)
    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

