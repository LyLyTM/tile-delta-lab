"""Benchmarks for staged inference-time search (Inference-Scaling-style,
arXiv:2612.27736).  Run from repo root:
python3 benchmarks/bench_staged_search.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.staged_search import (
    SearchConfig,
    beam_search,
    best_of_n,
    evaluate,
    expected_single_accuracy,
    scoring_share,
    staged_search,
    staged_tokens,
    with_cfg,
)

CFG = SearchConfig()
PROBLEMS = 2000


def acc(strategy, cfg=CFG, seed=0):
    return evaluate(lambda rng: strategy(rng, cfg), PROBLEMS, seed)


def table_budget():
    print("== 1. Accuracy vs segment budget (stages=4, reward noise 0.5, "
          "internal signal corr 0.7) ==")
    print(f"single response accuracy (analytic): "
          f"{expected_single_accuracy(CFG):.3f}")
    print(f"{'budget':>7} {'BoN':>16} {'beam':>16} {'staged':>16} "
          f"{'staged no-anchor':>18}")
    rows = [
        # budget, bon n, beam (w,b), staged (w,m)
        (16, 4, (2, 2), (2, 1)),
        (32, 8, (4, 2), (2, 2)),
        (64, 16, (4, 4), (4, 2)),
        (128, 32, (4, 8), (8, 2)),
        (256, 64, (8, 8), (8, 4)),
    ]
    for budget, n, (bw, bb), (sw, sm) in rows:
        bon = acc(lambda r, c, n=n: best_of_n(r, c, n))
        beam = acc(lambda r, c, bw=bw, bb=bb: beam_search(r, c, bw, bb))
        staged = acc(lambda r, c, sw=sw, sm=sm: staged_search(r, c, sw, sm))
        noanchor = acc(lambda r, c, sw=sw, sm=sm:
                       staged_search(r, c, sw, sm, anchor=False))
        print(f"{budget:>7} {bon['accuracy']:.3f}@{bon['tokens']:.0f}tok"
              f"   {beam['accuracy']:.3f}@{beam['tokens']:.0f}tok"
              f"   {staged['accuracy']:.3f}@{staged['tokens']:.0f}tok"
              f"   {noanchor['accuracy']:.3f}@{noanchor['tokens']:.0f}tok"
              f"   pass@BoN {bon['pass_at']:.3f}")


def table_signal_corr():
    print("\n== 2. Internal prefix-signal alignment (beam 4x4 vs staged "
          "4x2, budget ~64) ==")
    print(f"{'signal_corr':>12} {'beam':>8} {'staged':>8} {'BoN-16':>8}")
    bon = acc(lambda r, c: best_of_n(r, c, 16))
    staged = acc(lambda r, c: staged_search(r, c, 4, 2))
    for kappa in (1.0, 0.7, 0.4, 0.0, -0.4):
        cfg = with_cfg(CFG, signal_corr=kappa)
        beam = acc(lambda r, c: beam_search(r, c, 4, 4), cfg)
        print(f"{kappa:>12.1f} {beam['accuracy']:>8.3f} "
              f"{staged['accuracy']:>8.3f} {bon['accuracy']:>8.3f}")


def table_reward_noise():
    print("\n== 3. Whole-response reward noise (budget ~64) ==")
    print(f"{'reward_noise':>13} {'BoN-16':>8} {'beam4x4':>8} "
          f"{'staged4x2':>10} {'no-anchor':>10}")
    for sigma in (0.0, 0.5, 1.0, 2.0):
        cfg = with_cfg(CFG, reward_noise=sigma)
        bon = acc(lambda r, c: best_of_n(r, c, 16), cfg)
        beam = acc(lambda r, c: beam_search(r, c, 4, 4), cfg)
        staged = acc(lambda r, c: staged_search(r, c, 4, 2), cfg)
        noanchor = acc(lambda r, c: staged_search(r, c, 4, 2, anchor=False),
                       cfg)
        print(f"{sigma:>13.1f} {bon['accuracy']:>8.3f} "
              f"{beam['accuracy']:>8.3f} {staged['accuracy']:>10.3f} "
              f"{noanchor['accuracy']:>10.3f}")


def table_width_vs_completions():
    print("\n== 4. Staged width vs base completions per prefix "
          "(near-fixed budget) ==")
    print(f"{'width':>6} {'compl':>6} {'tokens':>7} {'scoring%':>9} "
          f"{'accuracy':>9} {'prune-err':>10} {'p-regret':>9}")
    for width, compl in ((12, 1), (6, 1), (8, 1), (4, 2), (3, 3), (2, 4), (2, 8), (4, 4),
                         (8, 2)):
        r = acc(lambda rng, c, w=width, m=compl: staged_search(rng, c, w, m))
        print(f"{width:>6} {compl:>6} {staged_tokens(CFG, width, compl):>7} "
              f"{scoring_share(CFG, width, compl):>9.2f} "
              f"{r['accuracy']:>9.3f} {r['prune_error_rate']:>10.3f} "
              f"{r['p_regret_per_stage']:>9.3f}")


def table_stages_drift():
    print("\n== 5. Number of stages at near-fixed budget: drift and the "
          "anchor ==")
    print(f"{'stages':>7} {'staged cfg':>11} {'tokens':>7} {'anchor':>8} "
          f"{'no-anchor':>10} {'anchor used':>12} {'BoN':>8}")
    rows = [(1, 16, 1), (2, 8, 2), (4, 4, 2), (8, 2, 1), (8, 4, 1)]
    for stages, width, compl in rows:
        cfg = with_cfg(CFG, stages=stages)
        staged = acc(lambda r, c, w=width, m=compl: staged_search(r, c, w, m),
                     cfg)
        noanchor = acc(lambda r, c, w=width, m=compl:
                       staged_search(r, c, w, m, anchor=False), cfg)
        n = max(1, round(staged["tokens"] / stages))
        bon = acc(lambda r, c, n=n: best_of_n(r, c, n), cfg)
        print(f"{stages:>7} {f'{width}x{compl}':>11} "
              f"{staged['tokens']:>7.0f} {staged['accuracy']:>8.3f} "
              f"{noanchor['accuracy']:>10.3f} {staged['anchor_used']:>12.3f} "
              f"{bon['accuracy']:>8.3f} (n={n})")


def table_persistence():
    print("\n== 6. Prefix persistence: how much early quality determines "
          "the outcome (budget ~64) ==")
    print(f"{'persistence':>12} {'BoN-16':>8} {'beam4x4':>8} "
          f"{'staged4x2':>10} {'prune-err':>10}")
    for rho in (0.0, 0.4, 0.7, 0.95):
        cfg = with_cfg(CFG, persistence=rho)
        bon = acc(lambda r, c: best_of_n(r, c, 16), cfg)
        beam = acc(lambda r, c: beam_search(r, c, 4, 4), cfg)
        staged = acc(lambda r, c: staged_search(r, c, 4, 2), cfg)
        print(f"{rho:>12.2f} {bon['accuracy']:>8.3f} "
              f"{beam['accuracy']:>8.3f} {staged['accuracy']:>10.3f} "
              f"{staged['prune_error_rate']:>10.3f}")


def table_anchor_anatomy():
    print("\n== 7. Anchor anatomy (staged 4x2, stages=4) ==")
    r = acc(lambda rng, c: staged_search(rng, c, 4, 2))
    print(f"completions scored per problem : {r['completions']:.0f}")
    print(f"pass@completions (oracle pick) : {r['pass_at']:.3f}")
    print(f"anchor correct                 : {r['anchor_correct']:.3f}")
    print(f"final-stage best correct       : {r['final_correct']:.3f}")
    print(f"anchor actually returned       : {r['anchor_used']:.3f}")
    print(f"staged accuracy                : {r['accuracy']:.3f}")
    print(f"prune error rate / p-regret    : {r['prune_error_rate']:.3f} / "
          f"{r['p_regret_per_stage']:.3f} per stage")


def table_oracle_beam():
    print("\n== 8. Oracle prefix ranking: the ceiling of cheap-signal "
          "beam (4x4) ==")
    print(f"{'signal':>22} {'accuracy':>9}")
    for label, kwargs in (("internal corr 0.7", {}),
                          ("internal corr 1.0, noise 0",
                           {"signal_corr": 1.0, "signal_noise": 0.0}),
                          ("oracle true value", None)):
        if kwargs is None:
            r = acc(lambda rng, c: beam_search(rng, c, 4, 4, signal="oracle"))
        else:
            r = acc(lambda rng, c: beam_search(rng, c, 4, 4),
                    with_cfg(CFG, **kwargs))
        print(f"{label:>22} {r['accuracy']:>9.3f}")


def main():
    start = time.time()
    table_budget()
    table_signal_corr()
    table_reward_noise()
    table_width_vs_completions()
    table_stages_drift()
    table_persistence()
    table_anchor_anatomy()
    table_oracle_beam()
    print(f"\n({PROBLEMS} problems/cell, {time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
