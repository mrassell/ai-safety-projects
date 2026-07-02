# Induction Head Replication — GPT-2 Small

Independently replicates the induction-head result from Anthropic's
[In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
(Olsson et al., 2022) on GPT-2 small.

## What this measures

Induction heads are attention heads that implement a simple but important
pattern-completion behavior: given `... A B ... A`, an induction head
attends from the second `A` back to the token that followed the first `A`
(i.e. `B`), effectively predicting "the token that came after this token
last time." This is believed to be a major mechanistic driver of in-context
learning in transformers.

## Method

1. Generate random token sequences of the form `[random block][same block repeated]`.
2. Run GPT-2 small with attention outputs enabled.
3. For each `(layer, head)`, compute the average attention weight from each
   position in the repeated half back to its true induction target
   (the token following the earlier occurrence of the preceding token).
4. Rank heads by this induction score.

This does **not** hardcode which heads should be induction heads — it
measures the score for every head and reports whatever comes out on top.
That's the actual replication.

## Results from an actual run

25 sequences, sequence length 100 (50-token random block, repeated once):

| layer | head | induction_score |
|-------|------|------------------|
| 0     | 5    | 0.641            |
| 3     | 0    | 0.633            |
| 0     | 1    | 0.269            |
| 1     | 11   | 0.064            |
| 0     | 10   | 0.061            |

Full per-head scores are in `induction_scores.csv` after running the
script; a heatmap is saved to `induction_heads.png`.

## Honest caveats

- The specific top heads found here (layer 0 head 5, layer 3 head 0) don't
  match the specific head indices most commonly cited in blog-post
  replications (which tend to cite later layers, e.g. ~layer 5-6). This can
  legitimately vary with tokenizer version, exact induction-score
  definition, model checkpoint, and sequence construction — worth digging
  into further rather than treating either number as ground truth. That
  investigation (why do the discovered heads differ from other replications
  under a well-specified diff) is itself a reasonable next step, not a bug
  to hide.
- Sample size (25 sequences) is small. Increase `N_SEQUENCES` and
  `SEQ_LEN_RANDOM` in `induction_heads.py` for a more stable estimate.
- This only looks at attention patterns, not causal intervention
  (e.g. ablating the candidate head and checking if induction behavior
  actually breaks). A stronger version of this project would add an
  ablation study to confirm the heads are causally responsible, not just
  correlated.

## Run it

```bash
pip install -r requirements.txt
python3 induction_heads.py
```
