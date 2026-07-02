"""Run the speculative-decoding tradeoff analysis.

Usage:
    python main.py          # print tables
    python main.py --plot   # also save speedup_vs_k.png
"""

import argparse

from simulate import simulate
from tradeoffs import PRESETS, best_k, expected_accepted_tokens, speedup


def drafter_table() -> None:
    print("=" * 78)
    print("Drafter comparison (analytic model vs Monte Carlo, K = draft length)")
    print("=" * 78)
    header = f"{'drafter':<34} {'K*':>3} {'E[tok/cycle]':>13} {'speedup':>8} {'MC speedup':>11}"
    print(header)
    print("-" * len(header))
    for d in PRESETS:
        k = best_k(d)
        exp_tokens = expected_accepted_tokens(d.acceptance_rate, k)
        mc = simulate(d, k)
        print(f"{d.name:<34} {k:>3} {exp_tokens:>13.2f} "
              f"{speedup(d, k):>7.2f}x {mc['speedup']:>10.2f}x")
    print()
    print("Takeaway: the large drafter accepts more tokens per cycle, but its")
    print("per-pass cost eats the gains -- the small same-family drafter wins.")
    print("Cross-tokenizer pairs pay a re-encoding tax on every cycle.")
    print()


def k_sweep_table(k_values=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16)) -> None:
    print("=" * 78)
    print("Speedup as a function of draft length K")
    print("=" * 78)
    names = [d.name.split(" (")[0] for d in PRESETS]
    print(f"{'K':>3}  " + "  ".join(f"{n:>28}" for n in names))
    for k in k_values:
        row = "  ".join(f"{speedup(d, k):>27.2f}x" for d in PRESETS)
        print(f"{k:>3}  {row}")
    print()
    print("Speedup is not monotonic in K: past the sweet spot, extra draft")
    print("tokens are mostly rejected but still cost draft passes.")
    print()


def acceptance_sweep_table() -> None:
    print("=" * 78)
    print("How acceptance rate drives speedup (draft cost fixed at 0.02, K = 5)")
    print("=" * 78)
    from tradeoffs import Drafter

    print(f"{'alpha':>6} {'E[tok/cycle]':>13} {'speedup':>9}")
    for alpha in (0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95):
        d = Drafter("sweep", acceptance_rate=alpha, draft_cost=0.02)
        print(f"{alpha:>6.2f} {expected_accepted_tokens(alpha, 5):>13.2f} "
              f"{speedup(d, 5):>8.2f}x")
    print()
    print("Even at alpha = 0 the cycle still yields one target token, so the")
    print("worst case degrades to roughly standard decoding, never below it")
    print("by more than the drafting overhead.")
    print()


def save_plot(path: str = "speedup_vs_k.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = list(range(1, 17))
    fig, ax = plt.subplots(figsize=(8, 5))
    for d in PRESETS:
        ax.plot(ks, [speedup(d, k) for k in ks], marker="o", label=d.name)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="standard decoding")
    ax.set_xlabel("draft length K")
    ax.set_ylabel("throughput multiple vs standard decoding")
    ax.set_title("Speculative decoding: speedup vs draft length")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="save speedup_vs_k.png")
    args = parser.parse_args()

    drafter_table()
    k_sweep_table()
    acceptance_sweep_table()
    if args.plot:
        save_plot()


if __name__ == "__main__":
    main()
