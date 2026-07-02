"""Analytic cost model for speculative decoding.

Speculative decoding runs in cycles:

1. A small draft model proposes K tokens autoregressively.
2. The large target model verifies all K tokens in one forward pass.
3. Draft tokens are accepted left-to-right until the first mismatch; the
   target contributes one extra token per cycle (either the correction at
   the first rejection, or a bonus K+1-th token when everything passes).

This module models the throughput consequences of the two knobs that matter
in production: the per-token acceptance rate (alpha) and the relative cost
of a draft forward pass (c, expressed as a fraction of one target pass).
A bigger drafter raises alpha but also raises c, and past a point the
drafting overhead eats the gains -- which is why a 1B drafter can beat an
8B drafter despite a lower acceptance rate.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Drafter:
    """A draft-model configuration, costs relative to one target forward pass."""

    name: str
    acceptance_rate: float  # alpha: probability a single draft token is accepted
    draft_cost: float       # cost of ONE draft forward pass (target pass = 1.0)
    reencode_overhead: float = 0.0  # per-cycle cost for cross-tokenizer re-encoding


def expected_accepted_tokens(alpha: float, k: int) -> float:
    """Expected tokens produced per verification cycle.

    The number of accepted draft tokens is a truncated geometric variable,
    and the target always adds one token of its own, so:

        E[tokens/cycle] = 1 + alpha + alpha^2 + ... + alpha^K
                        = (1 - alpha^(K+1)) / (1 - alpha)

    Worst case (alpha = 0) this is 1, identical to standard decoding.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("acceptance rate must be in [0, 1]")
    if alpha == 1.0:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def cycle_cost(drafter: Drafter, k: int) -> float:
    """Compute cost of one draft+verify cycle, in units of target forward passes."""
    return k * drafter.draft_cost + 1.0 + drafter.reencode_overhead


def speedup(drafter: Drafter, k: int) -> float:
    """Compute throughput multiple vs standard decoding (1 target pass per token)."""
    return expected_accepted_tokens(drafter.acceptance_rate, k) / cycle_cost(drafter, k)


def best_k(drafter: Drafter, k_max: int = 16) -> int:
    """Return the draft length K that maximizes throughput for this drafter."""
    return max(range(1, k_max + 1), key=lambda k: speedup(drafter, k))


# Illustrative presets. Acceptance rates and relative costs are stylized to
# match the pattern reported in public benchmarks: a small same-family
# drafter usually wins overall despite a lower acceptance rate, and
# cross-tokenizer pairs pay a re-encoding tax on every cycle.
PRESETS = [
    Drafter("small same-family drafter (~1B)", acceptance_rate=0.72, draft_cost=0.015),
    Drafter("large same-family drafter (~8B)", acceptance_rate=0.85, draft_cost=0.12),
    Drafter("small cross-tokenizer drafter", acceptance_rate=0.66, draft_cost=0.015,
            reencode_overhead=0.18),
]
