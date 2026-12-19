"""RouterEval: Multi-model coding eval harness and smart LLM router."""

from eval_studio.router.router import SmartModelRouter
from eval_studio.router.runner import EvalRunner, build_leaderboard

__all__ = ["EvalRunner", "SmartModelRouter", "build_leaderboard"]

