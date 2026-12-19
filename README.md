# eval-studio

Unified LLM evaluation suite: datasets, prompt A/B, RAG bench, groundedness, and routing.

## Included Tools
| Command | Module | Merged From |
| --- | --- | --- |
| `evalstudio router` | `eval_studio.router` | `router-eval` |
| `evalstudio promptlab` | `eval_studio.promptlab` | `prompt-lab` |
| `evalstudio dataset` | `eval_studio.dataset` | `eval-dataset-gen` |
| `evalstudio rag` | `eval_studio.rag` | `rag-bench` |
| `evalstudio hallu` | `eval_studio.hallu` | `hallu-guard` |

## Quick Start
```bash
pip install -e .
evalstudio --help
evalstudio router --demo
pytest -v
```
