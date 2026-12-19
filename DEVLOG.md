# Devlog — eval-studio

## 2026-12-19 — v0.1.0
- Consolidated `router-eval`, `prompt-lab`, `eval-dataset-gen`, `rag-bench`, `hallu-guard` into a single unified package `eval-studio` with CLI `evalstudio`.
- Namespaced each module under `eval_studio.*` to avoid import collisions with standalone installs.
- Migrated all unit tests into a combined `tests/` suite.
