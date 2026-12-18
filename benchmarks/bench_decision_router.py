"""Benchmark: calibration/abstention of a Nemotron-Decision-style router.

Synthetic states/questions with known true posterior; separate (accuracy)
vs shared (throughput) layout, temperature scaling, abstention thresholds,
option-count effects, correlated errors, position bias.  Pure Python.
"""

import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.decision_router import (  # noqa: E402
    DecisionConfig,
    abstain_by_score,
    abstain_metrics,
    apply_temperature,
    attention_cost,
    entropy,
    evaluate,
    fit_temperature,
    make_case,
    make_projection,
    margin,
    optimal_threshold,
    route_permutation_averaged,
    route_separate,
    route_shared,
)


def collect(cfg, n_cases, n_questions, seed):
    rng = random.Random(seed)
    cases = [make_case(rng, cfg, n_questions) for _ in range(n_cases)]
    labels = [q.label for c in cases for q in c.questions]
    return rng, cases, labels


def flat(fn, cases):
    return [p for c in cases for p in fn(c)]


def main() -> None:
    t0 = time.time()
    cfg = DecisionConfig()

    print("== 1. Separate vs shared bottleneck (dim=24, K=4, 2000 cases x 4 q) ==")
    rng, cases, labels = collect(cfg, 2000, 4, seed=11)
    sep = flat(lambda c: route_separate(rng, c, cfg), cases)
    m = evaluate(sep, labels)
    print(f"separate        acc {m.accuracy:.3f} brier {m.brier:.3f} "
          f"nll {m.nll:.3f} ece {m.ece:.3f} maxp {m.mean_max_prob:.3f}")
    for rank in (2, 4, 6, 8, 12, 16, 24):
        basis = make_projection(random.Random(100 + rank), cfg.dim, rank)
        shr = flat(lambda c: route_shared(rng, c, cfg, basis), cases)
        m = evaluate(shr, labels)
        print(f"shared rank {rank:2d}  acc {m.accuracy:.3f} brier {m.brier:.3f} "
              f"nll {m.nll:.3f} ece {m.ece:.3f} maxp {m.mean_max_prob:.3f}")
    print("  (shared includes common state noise sigma=0.35 even at rank 24)")

    print("\n== 2. Attention cost: shared/separate by question count ==")
    print("   state tokens 4096, question tokens 128 (quadratic attention pairs)")
    for q in (1, 2, 4, 8, 16, 32, 64):
        sep_c = attention_cost(4096, 128, q, shared=False)
        shr_c = attention_cost(4096, 128, q, shared=True)
        print(f"Q={q:2d}  separate {sep_c/1e6:8.1f}M  shared {shr_c/1e6:8.1f}M  "
              f"ratio {shr_c/sep_c:.3f}  speedup {sep_c/shr_c:.2f}x")
    for s in (512, 2048, 16384, 131072):
        sep_c = attention_cost(s, 128, 8, shared=False)
        shr_c = attention_cost(s, 128, 8, shared=True)
        print(f"Q=8 state={s:6d}  ratio {shr_c/sep_c:.3f}  speedup {sep_c/shr_c:.2f}x")

    print("\n== 3. Over/under-confidence and temperature scaling (fit on val) ==")
    rng_v, cases_v, labels_v = collect(cfg, 1000, 4, seed=21)
    rng_t, cases_t, labels_t = collect(cfg, 2000, 4, seed=22)
    for scale in (0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0):
        val = flat(lambda c: route_separate(rng_v, c, cfg, scale=scale), cases_v)
        test = flat(lambda c: route_separate(rng_t, c, cfg, scale=scale), cases_t)
        scores = [[math.log(max(p, 1e-12)) for p in probs] for probs in val]
        temp = fit_temperature(scores, labels_v)
        m_raw = evaluate(test, labels_t)
        m_fix = evaluate(apply_temperature(test, temp), labels_t)
        print(f"scale {scale:.1f}  acc {m_raw.accuracy:.3f}  "
              f"ece {m_raw.ece:.3f}->{m_fix.ece:.3f}  "
              f"brier {m_raw.brier:.3f}->{m_fix.brier:.3f}  "
              f"nll {m_raw.nll:.3f}->{m_fix.nll:.3f}  fitted T {temp:.2f}")

    print("\n== 4. Abstention: coverage / selective acc / expected cost ==")
    rng, cases, labels = collect(cfg, 2000, 4, seed=31)
    probs = flat(lambda c: route_separate(rng, c, cfg), cases)
    for thr in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        a = abstain_metrics(probs, labels, thr, cost_error=1.0, cost_abstain=0.2)
        print(f"thr {thr:.2f}  coverage {a.coverage:.3f}  "
              f"sel-acc {a.selective_accuracy:.3f}  cost {a.expected_cost:.3f}")
    print("  cost-optimal threshold by cost ratio (theory vs empirical argmin):")
    for c_err, c_abs in ((1.0, 0.5), (1.0, 0.2), (1.0, 0.1), (10.0, 1.0), (10.0, 0.2)):
        grid = [i / 100 for i in range(0, 100)]
        best = min(grid, key=lambda t: abstain_metrics(
            probs, labels, t, c_err, c_abs).expected_cost)
        a = abstain_metrics(probs, labels, best, c_err, c_abs)
        print(f"  C_err {c_err:g} C_abs {c_abs:g}  theory {optimal_threshold(c_err, c_abs):.2f}  "
              f"empirical {best:.2f}  coverage {a.coverage:.3f}  cost {a.expected_cost:.3f}")

    print("\n== 5. Miscalibration moves the effective abstain threshold ==")
    print("   nominal thr 0.80 (C_err=1, C_abs=0.2), scale = overconfidence")
    for scale in (0.5, 1.0, 1.5, 2.0, 3.0):
        rng_s, cases_s, labels_s = collect(cfg, 2000, 4, seed=41)
        p = flat(lambda c: route_separate(rng_s, c, cfg, scale=scale), cases_s)
        a = abstain_metrics(p, labels_s, 0.8, 1.0, 0.2)
        # recalibrate with temperature fitted on the same distribution
        rng_v2, cases_v2, labels_v2 = collect(cfg, 1000, 4, seed=42)
        val = flat(lambda c: route_separate(rng_v2, c, cfg, scale=scale), cases_v2)
        scores = [[math.log(max(x, 1e-12)) for x in probs_] for probs_ in val]
        temp = fit_temperature(scores, labels_v2)
        a_fix = abstain_metrics(apply_temperature(p, temp), labels_s, 0.8, 1.0, 0.2)
        print(f"scale {scale:.1f}  coverage {a.coverage:.3f}->{a_fix.coverage:.3f}  "
              f"sel-acc {a.selective_accuracy:.3f}->{a_fix.selective_accuracy:.3f}  "
              f"cost {a.expected_cost:.3f}->{a_fix.expected_cost:.3f}")

    print("\n== 6. Option count K: fixed max-prob thr vs entropy/margin ==")
    for k in (2, 4, 8, 16, 32):
        cfg_k = DecisionConfig(options=k)
        rng_k, cases_k, labels_k = collect(cfg_k, 1500, 4, seed=51)
        p = flat(lambda c: route_separate(rng_k, c, cfg_k), cases_k)
        m = evaluate(p, labels_k)
        a_fixed = abstain_metrics(p, labels_k, 0.8)
        # entropy threshold scaled by log K (keep normalised entropy <= 0.35)
        a_ent = abstain_by_score(
            p, labels_k, lambda pr: entropy(pr) / math.log(k), 0.35,
            higher_is_confident=False)
        a_mar = abstain_by_score(p, labels_k, margin, 0.5)
        print(f"K={k:2d}  acc {m.accuracy:.3f} maxp {m.mean_max_prob:.3f}  "
              f"thr0.8 cov {a_fixed.coverage:.3f}/sel {a_fixed.selective_accuracy:.3f}  "
              f"norm-ent cov {a_ent.coverage:.3f}/sel {a_ent.selective_accuracy:.3f}  "
              f"margin0.5 cov {a_mar.coverage:.3f}/sel {a_mar.selective_accuracy:.3f}")

    print("\n== 7. Correlated errors: shared common noise vs separate ==")
    print("   4000 states x 8 questions; batch = questions about one state")
    for name, make in (
        ("separate", lambda rng_, c: route_separate(rng_, c, cfg)),
        ("shared rank12 common", None),
        ("shared rank12 indep-noise", None),
        ("shared rank6 common", None),
    ):
        rng_b, cases_b, labels_b = collect(cfg, 4000, 8, seed=61)
        if name == "separate":
            per_case = [route_separate(rng_b, c, cfg) for c in cases_b]
        elif name == "shared rank12 common":
            basis = make_projection(random.Random(112), cfg.dim, 12)
            per_case = [route_shared(rng_b, c, cfg, basis) for c in cases_b]
        elif name == "shared rank12 indep-noise":
            basis = make_projection(random.Random(112), cfg.dim, 12)
            cfg_ind = DecisionConfig(state_noise=0.0,
                                     shared_noise=math.hypot(0.15, 0.35))
            per_case = [route_shared(rng_b, c, cfg_ind, basis) for c in cases_b]
        else:
            basis = make_projection(random.Random(106), cfg.dim, 6)
            per_case = [route_shared(rng_b, c, cfg, basis) for c in cases_b]
        batch_acc = []
        all_wrong = 0
        pair_both_wrong = 0
        pair_total = 0
        wrong_total = 0
        for case, probs_list in zip(cases_b, per_case):
            hits = []
            for probs_, q in zip(probs_list, case.questions):
                pred = max(range(len(probs_)), key=lambda i: probs_[i])
                hits.append(1 if pred == q.label else 0)
            batch_acc.append(sum(hits) / len(hits))
            if sum(hits) == 0:
                all_wrong += 1
            wrong_total += len(hits) - sum(hits)
            for i in range(len(hits)):
                for j in range(i + 1, len(hits)):
                    pair_total += 1
                    if hits[i] == 0 and hits[j] == 0:
                        pair_both_wrong += 1
        n_q = len(labels_b)
        err = wrong_total / n_q
        print(f"{name:26s} acc {1-err:.3f}  batch-acc sd {statistics.pstdev(batch_acc):.3f}  "
              f"P(all 8 wrong) {all_wrong/len(cases_b):.4f}  "
              f"P(pair both wrong) {pair_both_wrong/pair_total:.3f} "
              f"(indep would be {err*err:.3f})")

    # Related questions: same focus, near-identical prototypes (paraphrases
    # of one decision).  Now the common state misreading hits every question
    # the same way, so errors should correlate if the mechanism is real.
    print("   related questions (same focus/prototypes, paraphrase-like):")
    from tile_delta.decision_router import Case, Question, softmax
    for name, shared_layout in (("separate", False), ("shared rank12 common", True),
                                ("shared rank12 indep-noise", True)):
        rng_r = random.Random(62)
        cases_r = []
        for _ in range(4000):
            state = [rng_r.gauss(0, 1) for _ in range(cfg.dim)]
            focus = sorted(rng_r.sample(range(cfg.dim), cfg.focus))
            protos = [[rng_r.gauss(0, 1) / math.sqrt(cfg.focus)
                       for _ in range(cfg.focus)] for _ in range(cfg.options)]
            questions = []
            for _ in range(8):
                jittered = [[x + 0.05 * rng_r.gauss(0, 1) for x in p]
                            for p in protos]
                utils = [cfg.utility_scale * sum(
                    p[j] * state[focus[j]] for j in range(cfg.focus))
                    for p in jittered]
                probs_true = softmax(utils)
                r, acc_p, label = rng_r.random(), 0.0, cfg.options - 1
                for i, p_ in enumerate(probs_true):
                    acc_p += p_
                    if r < acc_p:
                        label = i
                        break
                questions.append(Question(utils, label, focus, jittered))
            cases_r.append(Case(state, questions))
        if not shared_layout:
            per_case = [route_separate(rng_r, c, cfg) for c in cases_r]
        elif name.endswith("common"):
            basis = make_projection(random.Random(112), cfg.dim, 12)
            per_case = [route_shared(rng_r, c, cfg, basis) for c in cases_r]
        else:
            basis = make_projection(random.Random(112), cfg.dim, 12)
            cfg_ind = DecisionConfig(state_noise=0.0,
                                     shared_noise=math.hypot(0.15, 0.35))
            per_case = [route_shared(rng_r, c, cfg_ind, basis) for c in cases_r]
        batch_acc, all_wrong, pair_bw, pair_tot, wrong = [], 0, 0, 0, 0
        for case, probs_list in zip(cases_r, per_case):
            hits = []
            for probs_, q in zip(probs_list, case.questions):
                pred = max(range(len(probs_)), key=lambda i: probs_[i])
                hits.append(1 if pred == q.label else 0)
            batch_acc.append(sum(hits) / len(hits))
            all_wrong += 1 if sum(hits) == 0 else 0
            wrong += len(hits) - sum(hits)
            for i in range(len(hits)):
                for j in range(i + 1, len(hits)):
                    pair_tot += 1
                    pair_bw += 1 if hits[i] == 0 and hits[j] == 0 else 0
        err = wrong / (4000 * 8)
        print(f"  {name:26s} acc {1-err:.3f}  batch-acc sd "
              f"{statistics.pstdev(batch_acc):.3f}  "
              f"P(all 8 wrong) {all_wrong/4000:.4f}  "
              f"P(pair both wrong) {pair_bw/pair_tot:.3f} "
              f"(indep would be {err*err:.3f})")

    print("\n== 8. Position bias and permutation averaging ==")
    for bias in (0.0, 0.5, 1.0, 1.5, 2.0):
        rng_p, cases_p, labels_p = collect(cfg, 1500, 4, seed=71)
        biased = flat(lambda c: route_separate(rng_p, c, cfg, position_bias=bias),
                      cases_p)
        fixed = flat(lambda c: route_permutation_averaged(rng_p, c, cfg, bias),
                     cases_p)
        m_b, m_f = evaluate(biased, labels_p), evaluate(fixed, labels_p)
        first = sum(1 for p in biased
                    if max(range(len(p)), key=lambda i: p[i]) == 0) / len(biased)
        print(f"bias {bias:.1f}  acc {m_b.accuracy:.3f}->{m_f.accuracy:.3f}  "
              f"ece {m_b.ece:.3f}->{m_f.ece:.3f}  "
              f"brier {m_b.brier:.3f}->{m_f.brier:.3f}  "
              f"option0 picked {first:.3f} (chance 0.250)  cost x{cfg.options}")

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
