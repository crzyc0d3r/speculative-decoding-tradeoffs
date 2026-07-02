"""Monte Carlo simulation that validates the analytic speculative-decoding model.

Each draft token is accepted independently with probability alpha (the
standard i.i.d. simplification). We simulate many draft/verify cycles and
measure empirical tokens-per-cycle and speedup, which should converge to
the closed-form values in tradeoffs.py.
"""

import random

from tradeoffs import Drafter, cycle_cost


def simulate(drafter: Drafter, k: int, n_tokens: int = 200_000, seed: int = 0) -> dict:
    """Simulate decoding until n_tokens are produced; return empirical stats."""
    rng = random.Random(seed)
    produced = 0
    total_cost = 0.0
    cycles = 0
    while produced < n_tokens:
        accepted = 0
        while accepted < k and rng.random() < drafter.acceptance_rate:
            accepted += 1
        produced += accepted + 1  # +1: target's correction or bonus token
        total_cost += cycle_cost(drafter, k)
        cycles += 1
    # Standard decoding would cost exactly one target pass per token.
    return {
        "tokens_per_cycle": produced / cycles,
        "speedup": produced / total_cost,
    }
