"""Benchmark: shortlist-restricted serial correction (DSpruce-style).

Eight tables on synthetic logits (Zipf rank profile + noise):
exactness vs full softmax, tail mass, renormalize-in-shortlist error,
missed promotion, speculative acceptance, tail-hit sampling fallback,
op accounting, and inversion of the reported numbers.
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.shortlist_correction import (  # noqa: E402
    acceptance_prob,
    argmax,
    dspruce_probs,
    expected_accepted,
    full_correction_probs,
    implied_alpha,
    implied_fixed_fraction,
    make_logits,
    promotion_outcome,
    shortlist_renorm_probs,
    softmax,
    step_ops,
    tail_mass,
    top_m,
    total_variation,
    zipf_tail_mass,
)


def mean(xs):
    return sum(xs) / len(xs)


def main():
    start = time.time()
    print("== 1. Exactness: DSpruce vs full-vocabulary softmax ==")
    for vocab, m in [(1000, 8), (32000, 32), (128000, 32)]:
        logits = make_logits(vocab, spread=1.0, seed=1)
        shortlist = top_m(logits, m)
        rng = random.Random(0)
        deltas = {i: rng.gauss(0, 1.0) for i in shortlist}
        got = dspruce_probs(logits, shortlist, deltas)
        want = full_correction_probs(logits, deltas)
        print(f"V={vocab:6d} M={m:3d}  max|dp|={max(abs(a-b) for a,b in zip(got,want)):.2e}"
              f"  TV={total_variation(got, want):.2e}")

    print("\n== 2. Tail mass by spread / M (V=128000, noiseless Zipf) ==")
    print("spread | " + " | ".join(f"M={m}" for m in (4, 16, 64, 256)))
    for spread in (0.5, 0.8, 1.0, 1.3, 1.8):
        row = " | ".join(f"{zipf_tail_mass(128000, m, spread):.4f}"
                         for m in (4, 16, 64, 256))
        print(f"{spread:5.1f}  | {row}")

    print("\n== 3. Renormalize-in-shortlist error (= tail mass, KL=inf) ==")
    for spread in (0.8, 1.0, 1.3):
        for m in (8, 32, 128):
            tvs, infl = [], []
            for seed in range(8):
                logits = make_logits(32000, spread=spread, seed=seed)
                shortlist = top_m(logits, m)
                truth = dspruce_probs(logits, shortlist, {})
                renorm = shortlist_renorm_probs(logits, shortlist, {})
                tvs.append(total_variation(truth, renorm))
                infl.append(renorm[shortlist[0]] / truth[shortlist[0]])
            print(f"spread={spread} M={m:4d}  TV={mean(tvs):.4f}"
                  f"  top-prob inflation x{mean(infl):.3f}")

    print("\n== 4. Missed promotion: boost a token at base rank r ==")
    logits = make_logits(32000, spread=1.0, seed=3, noise=0.0)
    for m in (8, 32, 128):
        for rank in (4, 20, 60, 200, 1000):
            out = promotion_outcome(logits, m=m, target_rank=rank, boost=6.0)
            print(f"M={m:4d} rank={rank:5d} in={str(out['in_shortlist']):5s}"
                  f" oracle_argmax={str(out['oracle_argmax']):5s}"
                  f" dspruce_argmax={str(out['dspruce_argmax']):5s}"
                  f" p_oracle={out['oracle_prob']:.3f}"
                  f" p_dspruce={out['dspruce_prob']:.4f}")

    print("\n== 5. Speculative acceptance vs correction strength ==")
    print("True conditional boosts a conflict token + suppresses the parallel")
    print("favourite; draft strategies see only their channel.")
    for strength in (0.5, 1.0, 2.0, 3.0):
        for m in (4, 16, 64):
            acc = {"parallel": [], "renorm": [], "dspruce": [], "full": []}
            for seed in range(12):
                logits = make_logits(8000, spread=1.0, seed=seed)
                order = top_m(logits, 200)
                shortlist = order[:m]
                # Conflict: rank-30 token is the true continuation, the
                # parallel favourite (rank 0) is suppressed.
                true_deltas = {order[0]: -strength, order[1]: -0.5 * strength,
                               order[30]: strength}
                target = full_correction_probs(logits, true_deltas)
                seen = {i: d for i, d in true_deltas.items()
                        if i in set(shortlist)}
                drafts = {
                    "parallel": softmax(logits),
                    "renorm": shortlist_renorm_probs(logits, shortlist, seen),
                    "dspruce": dspruce_probs(logits, shortlist, seen),
                    "full": target,
                }
                for name, q in drafts.items():
                    acc[name].append(acceptance_prob(target, q))
            cells = "  ".join(f"{k}={mean(v):.3f}" for k, v in acc.items())
            print(f"strength={strength} M={m:3d}  {cells}"
                  f"  E[acc|block16,dspruce]="
                  f"{expected_accepted([mean(acc['dspruce'])] * 16):.2f}")

    print("\n== 6. Exact sampling: tail-hit fallback rate ==")
    for spread in (0.8, 1.0, 1.3):
        for m in (16, 64):
            hits = []
            for seed in range(8):
                logits = make_logits(32000, spread=spread, seed=seed)
                shortlist = top_m(logits, m)
                hits.append(tail_mass(softmax(logits), shortlist))
            print(f"spread={spread} M={m:3d}  tail-hit={mean(hits):.4f}"
                  f"  (expected fallback scans per 1000 samples:"
                  f" {1000 * mean(hits):.0f})")

    print("\n== 7. Op accounting per position (block=16) ==")
    for vocab in (32000, 128000, 256000):
        for branches in (1, 4, 16):
            ops = step_ops(vocab, m=32, block=16, branches=branches)
            print(f"V={vocab:6d} branches={branches:2d}  full={ops['full']:9d}"
                  f"  dspruce={ops['dspruce']:7d}  renorm={ops['renorm']:5d}"
                  f"  full/dspruce={ops['full'] / ops['dspruce']:.1f}x")

    print("\n== 8. Inverting the reported numbers ==")
    alpha = implied_alpha(12.0, 256)
    print(f"mean acceptance >12 at N=256 -> per-token alpha >= {alpha:.4f}"
          f" (E={expected_accepted([alpha] * 256):.2f});"
          f" alpha=0.90 gives E={expected_accepted([0.9] * 256):.2f},"
          f" alpha=0.95 gives E={expected_accepted([0.95] * 256):.2f}")
    for speedup in (11.4, 7.2, 6.5):
        for ratio in (0.01, 0.05, 0.10):
            print(f"speedup {speedup}x at draft-work ratio {ratio}:"
                  f" implied fixed share"
                  f" {implied_fixed_fraction(speedup, ratio):.3f}")
    print(f"\n({time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
