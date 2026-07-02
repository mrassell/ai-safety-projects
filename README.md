# AI Safety Empirical Projects

Two small projects I built and actually ran: a sycophancy eval harness and an induction-head replication on GPT-2 small. Both work out of the box, no paid API key required (eval harness has a local-model mode, interp replication just needs open GPT-2 weights).

## What's here

- **`eval_harness/`**: tests whether a model drops a correct answer when the user pushes back with a confident wrong claim. Simplified version of the sycophancy evals in Sharma et al. 2023, "Towards Understanding Sycophancy in Language Models."
- **`interp_replication/`**: independently finds induction heads in GPT-2 small, the mechanism from Olsson et al. 2022, "In-context Learning and Induction Heads."

## Notes on the results

Both scripts have been run, not just written. Actual output is in each subfolder's README.

The eval harness demo uses a 0.5B open model, not a frontier model. That run just proves the harness works; it's not a claim about how sycophantic any real model is. Swap in the Anthropic backend and a bigger prompt set for a result worth citing.

The interp script finds its own top-scoring heads instead of matching a specific paper's reported indices. Head numbers shift across checkpoints, tokenizers, and how you define the induction score, so independent discovery is the actual point, not a lookup.

Grading in the eval harness is keyword-based, not a model grader. It'll misgrade some hedged answers. Documented as a limitation in `harness.py`, don't quote a sycophancy rate off this without spot-checking transcripts or swapping in a real grader.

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
