from __future__ import annotations

import importlib
import sys

SUBCOMMANDS: dict[str, str] = {
    "router": "eval_studio.router.cli",
    "promptlab": "eval_studio.promptlab.cli",
    "dataset": "eval_studio.dataset.cli",
    "rag": "eval_studio.rag.cli",
    "hallu": "eval_studio.hallu.cli",
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("eval-studio — Unified LLM evaluation suite: datasets, prompt A/B, RAG bench, groundedness, and routing.")
        print("\nUsage:")
        for line in [
            f"  evalstudio router     -> from router-eval",
            f"  evalstudio promptlab  -> from prompt-lab",
            f"  evalstudio dataset    -> from eval-dataset-gen",
            f"  evalstudio rag        -> from rag-bench",
            f"  evalstudio hallu      -> from hallu-guard",
        ]:
            print(line)
        print(f"\nRun `evalstudio <subcommand> --help` for subcommand flags.")
        return 0

    sub = sys.argv[1]
    if sub not in SUBCOMMANDS:
        print(f"Unknown subcommand: {sub}. Available: {', '.join(SUBCOMMANDS)}")
        return 2

    mod = importlib.import_module(SUBCOMMANDS[sub])
    sys.argv = [f"evalstudio {sub}", *sys.argv[2:]]
    result = mod.main()
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
