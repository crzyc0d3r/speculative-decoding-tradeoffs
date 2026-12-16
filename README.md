# Modeling the cost of speculative decoding

Compare draft length, token acceptance rate and tokenizer overhead
before selecting a speculative decoding configuration. The project
checks an analytical cost model against a Monte Carlo simulation.

## The model

A drafter proposes $`K`$ tokens and a target model verifies them in one
pass. The target emits a correction at the first rejection or a bonus
token if the entire draft passes. With a constant acceptance probability
$`\alpha`$ at each step, the expected number of output tokens per cycle is

```math
\mathbb{E}[N]=\sum_{j=0}^{K}\alpha^j
```

For $`\alpha\ne1`$, this equals $`(1-\alpha^{K+1})/(1-\alpha)`$.
When every proposal passes, the cycle emits $`K+1`$ tokens.

Measure cost in target passes. Let $`c`$ be the cost of one draft token
and $`h`$ the re-encoding overhead per cycle.

```math
C=1+Kc+h,\qquad \mathrm{speedup}=\frac{\mathbb{E}[N]}{C}
```

- A larger drafter can improve acceptance but lose throughput if its
  extra work costs more than the accepted tokens save.
- Each additional proposal costs another draft step even if an earlier
  rejection makes that proposal unusable.
- Re-encoding adds a fixed cost to every cycle for cross-tokenizer pairs.

At zero acceptance, the target still emits one token per cycle. The
speedup is then $`1/C`$, so drafting can be slower than ordinary decoding.

## Code map

| File | Responsibility |
| --- | --- |
| `tradeoffs.py` | Analytic model: `Drafter` config, expected tokens per cycle, cycle cost, speedup, optimal K, and illustrative drafter presets |
| `simulate.py` | Monte Carlo simulator of the accept/reject process; validates the closed-form numbers empirically |
| `main.py` | CLI entry point: drafter comparison table, K sweep, acceptance-rate sweep, optional `speedup_vs_k.png` plot |
| `requirements.txt` | numpy-free core; matplotlib only needed for `--plot` |

## Architecture

![Modeling the cost of speculative decoding · Architecture and data flow](docs/architecture.svg)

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
