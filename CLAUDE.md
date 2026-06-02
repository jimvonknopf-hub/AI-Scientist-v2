# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The AI Scientist-v2 is an end-to-end agentic system that autonomously generates research hypotheses, runs ML experiments via agentic tree search, analyzes results, and writes/reviews a scientific paper (LaTeX → PDF). It generalizes across ML domains with no human-authored per-task templates. The tree search engine in `ai_scientist/treesearch/` is built on top of the [AIDE](https://github.com/WecoAI/aideml) project.

> **Caution:** This codebase executes LLM-written code with no sandboxing of its own. Treat any run as arbitrary code execution and run inside a container/VM. Targets Linux with NVIDIA GPUs (CUDA + PyTorch).

## Setup & commands

There is **no test suite, linter config, or CI** in this repo. `black` is a dependency and is the de-facto formatter — run `black ai_scientist/ launch_scientist_bfts.py` before committing Python changes.

```bash
# Environment (conda; Python 3.11)
conda create -n ai_scientist python=3.11 && conda activate ai_scientist
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
conda install anaconda::poppler conda-forge::chktex   # PDF tools + LaTeX linter
pip install -r requirements.txt
pip install anthropic[bedrock]                          # only if using Claude via Bedrock
```

### Two-step run pipeline

```bash
# 1. Ideation: topic .md -> ideas .json (writes <topic>.json next to the input)
python ai_scientist/perform_ideation_temp_free.py \
  --workshop-file "ai_scientist/ideas/my_topic.md" \
  --model gpt-4o-2024-05-13 --max-num-generations 20 --num-reflections 5

# 2. Full pipeline: experiments (tree search) -> plots -> writeup -> review
python launch_scientist_bfts.py \
  --load_ideas "ai_scientist/ideas/my_topic.json" \
  --load_code --add_dataset_ref \
  --model_writeup o1-preview-2024-09-12 \
  --model_citation gpt-4o-2024-11-20 \
  --model_review gpt-4o-2024-11-20 \
  --model_agg_plots o3-mini-2025-01-31 \
  --num_cite_rounds 20
```

Useful `launch_scientist_bfts.py` flags when iterating: `--skip_writeup` and `--skip_review` (stop after experiments), `--idea_idx N` (which idea in the JSON), `--writeup-type {normal,icbinb}` (8-page vs 4-page), `--load_code` (seed experiments with the `.py` file sharing the ideas filename).

### Required environment variables (by model provider)

`OPENAI_API_KEY` (OpenAI + Gemini-via-OpenAI), `GEMINI_API_KEY`, `S2_API_KEY` (Semantic Scholar; optional but avoids rate limits), `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`/`AWS_REGION_NAME` (Bedrock), `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `HUGGINGFACE_API_KEY`. The dispatcher that maps a model string to a client/provider is `create_client()` in `ai_scientist/llm.py` — add new providers there and to the `AVAILABLE_LLMS` list.

## Architecture

### Pipeline orchestration (`launch_scientist_bfts.py`)

The top-level script runs the whole experiment for one idea, in order:
1. Loads the idea JSON, creates a timestamped `experiments/<date>_<ideaname>_attempt_<id>/` run dir, and writes `idea.md` / `idea.json` into it. Optionally prepends `hf_dataset_reference.py` and a seed `.py` to the idea's `Code` field.
2. `edit_bfts_config_file()` copies `bfts_config.yaml` into the run dir and rewrites `desc_file`, `workspace_dir`, `data_dir`, `log_dir` to point inside it. **Each run gets its own config; the root `bfts_config.yaml` is a template.**
3. `perform_experiments_bfts()` → tree search (the heavy part).
4. `aggregate_plots()` → `perform_writeup()`/`perform_icbinb_writeup()` (LaTeX→PDF, with retries) → `perform_review()` + VLM image/caption review.
5. Token usage is dumped via the global `token_tracker` (`ai_scientist/utils/token_tracker.py`); the final block force-kills child/orphan processes by name.

### Tree search engine (`ai_scientist/treesearch/`) — the core

This is the most important subsystem and requires reading several files together to understand.

- **`agent_manager.py` — `AgentManager`**: the experiment manager agent. Drives a fixed 4-stage progression, each stage growing its own search tree (`Journal`): `1_preliminary` (initial implementation), `2_baseline_tuning`, `3_creative_research`, `4_ablation_studies`. Stages are split into substages (`1_`, `2_`, …). LLM-based `_evaluate_stage_*` checks decide when a stage is "complete" and transitions to the next, carrying the best node forward as the seed. Stage iteration caps come from `agent.stages.stage{1..4}_max_iters` in the config.
- **`parallel_agent.py`** (largest file, ~2.4k lines): the per-node agent loop — drafting code, executing it, parsing results, and deciding to debug vs. improve. Runs `num_workers` parallel exploration paths.
- **`journal.py` — `Journal` / `Node`**: the search tree data structure. A `Node` holds generated code, execution output, a parsed `metric`, buggy/good status, and parent/child links. `Journal` exposes `get_best_node(cfg)`, `draft_nodes`, `buggy_nodes`, `good_nodes`, and summary generation.
- **`interpreter.py`**: executes a node's `runfile.py` in a subprocess with the configured `exec.timeout`, capturing stdout/stderr/tracebacks for feedback.
- **`backend/`**: low-level LLM call wrappers (`backend_anthropic.py`, `backend_openai.py`) plus `compile_prompt_to_md` used to render structured prompts. This is the treesearch module's own LLM layer, distinct from the top-level `ai_scientist/llm.py`.
- **`log_summarization.py`**: `overall_summarize()` produces the draft/baseline/research/ablation summary JSONs at the end of a run.
- **`utils/config.py`**: OmegaConf loading (`load_cfg`), workspace prep (`prep_agent_workspace`), and run saving (`save_run`). **`utils/tree_export.py` + `utils/viz_templates/`** generate `unified_tree_viz.html` / `tree_plot.html` for inspecting the search.

Run output lives under `experiments/<run>/logs/0-run/`: the tree viz HTML, `experiment_results/`, per-stage notes, and the pickled `manager.pkl`.

### Writeup, review & plotting (top-level `ai_scientist/*.py`)

- `perform_writeup.py` / `perform_icbinb_writeup.py`: fill the LaTeX templates in `blank_icml_latex/` (8-page) and `blank_icbinb_latex/` (4-page ICBINB), compile to PDF, and reflect/retry. `gather_citations()` (in the icbinb module) collects citations over `--num_cite_rounds` using Semantic Scholar.
- `perform_llm_review.py`: text review of the generated paper. `perform_vlm_review.py` (+ `vlm.py`): vision-model review of figures, captions, and references.
- `perform_plotting.py` — `aggregate_plots()`: assembles final figures from `experiment_results`.
- `perform_ideation_temp_free.py`: standalone ideation entry point; uses `tools/semantic_scholar.py` for novelty checking.

### Shared layers

- **`ai_scientist/llm.py`**: top-level multi-provider LLM client. `create_client(model)` routes by model-name prefix (`claude-`, `bedrock/`, `vertex_ai/`, `ollama/`, `gpt`, `o1`/`o3`, `gemini`, etc.); `get_response_from_llm` / `get_batch_responses_from_llm` are the call helpers with `backoff` retry on rate limits. The canonical model list is `AVAILABLE_LLMS`.
- **`ai_scientist/tools/`**: agent-callable tools subclass `base_tool.py`; `semantic_scholar.py` is the literature-search tool.
- **`ai_scientist/utils/token_tracker.py`**: global `token_tracker` singleton + `@track_token_usage` decorator; wraps LLM calls to accumulate cost/usage written to `token_tracker*.json`.
- **`ai_scientist/fewshot_examples/`**: paper exemplars (json/txt/pdf) used as few-shot context during writeup/review.

## Conventions & gotchas

- **Config is layered:** the root `bfts_config.yaml` is a template that is *copied and mutated per run*. Edit the root for defaults; never assume a run reads the root directly. Loaded via OmegaConf, so `cfg.agent.code.model` style access and `cfg.agent.get(...)` for optionals.
- **Models are configured in two places:** experiment/coding/feedback models live in `bfts_config.yaml` (`agent.code`, `agent.feedback`, `agent.vlm_feedback`, `report`); writeup/citation/review/plot models are CLI args to `launch_scientist_bfts.py`. The default coding model is a Bedrock Claude 3.5 Sonnet.
- **`num_seeds` should equal `num_workers` when `num_workers < 3`, otherwise 3.** Per the config comments, `k_fold_validation`, `expose_prediction`, and `data_preview` are currently inert.
- An idea JSON is a *list*; `idea.json`/`idea.md` written into a run dir is the single selected idea (`--idea_idx`). Ideation output filename mirrors the input topic `.md`.
- Adding a new LLM provider means touching both `AVAILABLE_LLMS` and the `create_client` branch in `ai_scientist/llm.py` (and possibly the `treesearch/backend/` wrappers for the tree-search path).
- `experiments/` is gitignored run output — don't commit it.
