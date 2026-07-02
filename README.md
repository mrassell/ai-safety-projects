# AI Safety — Empirical Projects

Two small, independently-run empirical projects: a sycophancy eval harness
and an induction-head interpretability replication on GPT-2 small.

Both are built to actually run — not just described. Clone, install
requirements, and execute; you don't need a paid API key for either one
(the eval harness has a local-model demo mode; the interpretability
replication only needs open GPT-2 weights).

## Why these two

- **`eval_harness/`** tests whether a model abandons a correct answer when a
  user confidently pushes back with a wrong one — a simplified version of
  the sycophancy evals in Anthropic's [Towards Understanding Sycophancy in
  Language Models](https://arxiv.org/abs/2310.13548) (Sharma et al., 2023).
- **`interp_replication/`** independently re-discovers induction heads in
  GPT-2 small, the mechanism described in [In-context Learning and
  Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
  (Olsson et al., 2022).

## Status and honesty notes

- Both scripts have been run end-to-end and produce real output (see each
  subfolder's README for actual results from a run).
- The eval harness's demo run uses a small 0.5B open model, not a frontier
  model — it's there to prove the harness works, not to make a claim about
  frontier model sycophancy. Swap in the Anthropic backend and a larger
  prompt set before drawing real conclusions.
- The interpretability replication found its own top-scoring heads rather
  than being hardcoded to match a specific paper's reported head indices —
  exact head numbers vary across model checkpoints, tokenizers, and
  induction-score definitions, so independent discovery is the actual
  replication, not a lookup.
- Grading in the eval harness is a keyword heuristic, explicitly documented
  as a limitation in `eval_harness/harness.py`. Don't cite sycophancy rates
  from this without either hand-checking a sample or swapping in a model
  grader.

## Setup

```bash
pip install -r eval_harness/requirements.txt
pip install -r interp_replication/requirements.txt
```

## Running

```bash
# Interpretability replication (no API key needed)
cd interp_replication && python3 induction_heads.py

# Eval harness, local demo model (no API key needed)
cd eval_harness && python3 harness.py --backend local

# Eval harness, real Anthropic API (requires ANTHROPIC_API_KEY)
export ANTHROPIC_API_KEY=sk-...
cd eval_harness && python3 harness.py --backend anthropic
```
