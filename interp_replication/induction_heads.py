"""
Induction Head Replication on GPT-2 Small
===========================================

Replicates the "induction head" result from Anthropic's mechanistic
interpretability work (Olsson et al., 2022, "In-context Learning and
Induction Heads") on GPT-2 small.

WHAT AN INDUCTION HEAD IS
--------------------------
Given a repeated sequence like:
    ... A B ... A B
an induction head is an attention head that, when the model is at the
second "A", attends back to the token that followed the FIRST "A" (i.e. B)
and copies it forward. This is the mechanism believed to underlie a large
chunk of in-context learning in transformer language models.

METHOD
------
1. Generate random token sequences of the form [random tokens][same tokens repeated].
2. Run GPT-2 small over these sequences with attention outputs enabled.
3. For every (layer, head), compute an "induction score": the average
   attention weight paid from each token in the second half back to the
   token that immediately followed its previous occurrence.
4. Rank heads by induction score. The known result (per Anthropic / Neel
   Nanda's TransformerLens replications) is that GPT-2 small has strong
   induction heads at roughly layer 5 head 5 and layer 6 head 9 (0-indexed).
   This script does not hardcode that -- it independently discovers whatever
   heads score highest, which is the actual replication.

OUTPUT
------
- induction_scores.csv : per-(layer, head) score
- induction_heads.png  : heatmap of scores across all layers/heads
- Printed top-5 heads with their scores
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

MODEL_NAME = "gpt2"          # GPT-2 small: 12 layers, 12 heads, 768 dim
SEQ_LEN_RANDOM = 50           # length of the random prefix
N_REPEATS = 1                 # how many times to repeat the random block
N_SEQUENCES = 25                # number of independent random sequences to average over
SEED = 0


def build_repeated_sequences(vocab_size, n_sequences, seq_len, n_repeats, seed):
    """Build sequences of the form [random block][random block repeated].

    This is the classic synthetic setup used to detect induction heads:
    if the model has seen "A B" once, an induction head lets it predict
    "B" again the next time it sees "A".
    """
    rng = np.random.default_rng(seed)
    sequences = []
    for _ in range(n_sequences):
        block = rng.integers(low=1000, high=vocab_size - 1000, size=seq_len)  # avoid special/rare tokens
        full = np.concatenate([block] + [block] * n_repeats)
        sequences.append(full)
    return np.stack(sequences)  # [n_sequences, seq_len * (1 + n_repeats)]


def compute_induction_scores(model, tokenizer, sequences, device):
    """Returns array of shape [n_layers, n_heads] with average induction
    attention score for each head, averaged across sequences and positions
    in the second (repeated) half.
    """
    seq_len = sequences.shape[1]
    half = seq_len // 2

    input_ids = torch.tensor(sequences, dtype=torch.long, device=device)

    with torch.no_grad():
        out = model(input_ids, output_attentions=True)
    # out.attentions: tuple of length n_layers, each [batch, n_heads, seq, seq]
    attentions = out.attentions
    n_layers = len(attentions)
    n_heads = attentions[0].shape[1]

    scores = np.zeros((n_layers, n_heads))

    for layer_idx, attn in enumerate(attentions):
        attn = attn.cpu().numpy()  # [batch, heads, seq, seq]
        for b in range(sequences.shape[0]):
            seq = sequences[b]
            # For each position i in the second half, find the induction target:
            # the position right after the previous occurrence of seq[i]'s
            # PRECEDING token (standard induction-head definition: attend from
            # current position back to (position after earlier match of the
            # PREVIOUS token)).
            for i in range(half + 1, seq_len):
                prev_token = seq[i - 1]
                # find earlier occurrence of prev_token in [0, i-1)
                earlier_positions = np.where(seq[: i - 1] == prev_token)[0]
                if len(earlier_positions) == 0:
                    continue
                induction_target = earlier_positions[-1] + 1  # token that followed it
                if induction_target >= i:
                    continue
                for h in range(n_heads):
                    scores[layer_idx, h] += attn[b, h, i, induction_target]

    n_positions = (seq_len - (half + 1)) * sequences.shape[0]
    scores /= max(n_positions, 1)
    return scores


def main():
    print(f"Loading {MODEL_NAME} ...")
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME, attn_implementation="eager")
    model.eval()
    device = "cpu"
    model.to(device)

    vocab_size = tokenizer.vocab_size
    sequences = build_repeated_sequences(
        vocab_size, N_SEQUENCES, SEQ_LEN_RANDOM, N_REPEATS, SEED
    )
    print(f"Built {sequences.shape[0]} sequences of length {sequences.shape[1]}")

    print("Running forward pass with attention outputs ...")
    scores = compute_induction_scores(model, tokenizer, sequences, device)

    n_layers, n_heads = scores.shape
    rows = []
    for l in range(n_layers):
        for h in range(n_heads):
            rows.append({"layer": l, "head": h, "induction_score": scores[l, h]})
    df = pd.DataFrame(rows).sort_values("induction_score", ascending=False)
    df.to_csv("induction_scores.csv", index=False)

    print("\nTop 5 candidate induction heads:")
    print(df.head(5).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(scores, cmap="viridis", aspect="auto")
    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    ax.set_title(f"Induction score per head — {MODEL_NAME}")
    fig.colorbar(im, ax=ax, label="Induction score (avg attention to induction target)")
    fig.tight_layout()
    fig.savefig("induction_heads.png", dpi=150)
    print("\nSaved induction_scores.csv and induction_heads.png")


if __name__ == "__main__":
    main()
