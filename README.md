# speculative-decoding-tradeoffs

A small, dependency-light cost model for the **production tradeoffs** of
speculative decoding: when does a bigger draft model stop paying off, what is
the optimal draft length K, and how much does a cross-tokenizer pair lose to
re-encoding overhead?

This repo deliberately does **not** re-implement the draft/verify loop with
real models. Instead it answers the sizing questions you face before you
deploy: it combines a closed-form expression for expected tokens per
verification cycle with a Monte Carlo simulator that validates it.

## The model

Speculative decoding produces tokens in cycles: a drafter proposes K tokens,
the target verifies them all in one forward pass, and a truncated-geometric
prefix of them is accepted (plus one token the target always contributes —
either the correction at the first rejection or a bonus token when all K
pass). With per-token acceptance rate `alpha`:

```
E[tokens/cycle] = (1 - alpha^(K+1)) / (1 - alpha)
cycle cost      = K * draft_cost + 1 + reencode_overhead   (in target-pass units)
speedup         = E[tokens/cycle] / cycle cost
```

Three effects fall straight out of this model:

1. **Bigger drafters can lose.** A large drafter raises `alpha` but its
   per-pass cost grows faster; the small same-family drafter ends up with the
   higher net speedup, matching what public benchmarks report for small vs
   large drafters in the same model family.
2. **K has a sweet spot.** Speedup is not monotonic in K — beyond the optimum,
   extra draft tokens are mostly rejected but still billed.
3. **Same-tokenizer pairs win.** Cross-tokenizer speculation (text-level
   re-encoding) works but pays a fixed per-cycle tax, dropping it below the
   same-family setup.

Worst case (`alpha = 0`) each cycle still yields one target token, so output
quality is untouched and throughput never collapses below roughly standard
decoding.

## CODE MAP

| File | Responsibility |
| --- | --- |
| `tradeoffs.py` | Analytic model: `Drafter` config, expected tokens per cycle, cycle cost, speedup, optimal K, and illustrative drafter presets |
| `simulate.py` | Monte Carlo simulator of the accept/reject process; validates the closed-form numbers empirically |
| `main.py` | CLI entry point: drafter comparison table, K sweep, acceptance-rate sweep, optional `speedup_vs_k.png` plot |
| `requirements.txt` | numpy-free core; matplotlib only needed for `--plot` |

## Architecture

```mermaid
flowchart LR
    P[Drafter presets<br/>alpha, draft cost, re-encode tax] --> A[tradeoffs.py<br/>closed-form model]
    P --> S[simulate.py<br/>Monte Carlo cycles]
    A --> M[main.py]
    S --> M
    M --> T[comparison tables<br/>stdout]
    M -->|--plot| G[speedup_vs_k.png]
```

## Run it

```bash
pip install -r requirements.txt
python main.py          # tables only (stdlib)
python main.py --plot   # also writes speedup_vs_k.png
```

## Related open-source implementations

- Hugging Face Transformers assisted generation (`assistant_model=` in
  `model.generate`): https://github.com/huggingface/transformers
- vLLM speculative decoding: https://github.com/vllm-project/vllm
- EAGLE (draft head on target hidden states): https://github.com/SafeAILab/EAGLE
- Medusa (multiple prediction heads): https://github.com/FasterDecoding/Medusa
- LayerSkip (self-speculative decoding): https://github.com/facebookresearch/LayerSkip
