"""Benchmark: One Flow-style simplex posterior recovery (arXiv:2612.28154).

Run: python3 benchmarks/bench_simplex_flow.py
Pure Python, fixed seeds, ~30-60 s.  Scale s=1 throughout, so sigma is
endpoint-prediction error in units of the simplex scale; per-coordinate
posterior noise is sigma/s.
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tile_delta.simplex_flow import (  # noqa: E402
    corrupt_mean,
    decode,
    dirichlet_posterior,
    evaluate_recovery,
    gram_condition,
    peaked_posterior,
    perturbed_centers,
    posterior_mean,
    project_simplex,
    random_centers,
    recover_least_squares,
    residual_norm,
    simplex_centers,
)

N = 4000


def draw_label(rng, p):
    """Label sampled from the posterior itself, so NLL/calibration are
    honest (the peaked class is not always the realised label)."""
    x, acc = rng.random(), 0.0
    for i, v in enumerate(p):
        acc += v
        if x < acc:
            return i
    return len(p) - 1


def samples_peaked(rng, k, top, n=N):
    out = []
    for _ in range(n):
        p, _ = peaked_posterior(rng, k, top)
        out.append((p, draw_label(rng, p)))
    return out


def run(samples, centers, rng, method="project", **corrupt):
    means = [corrupt_mean(posterior_mean(p, centers), rng, **corrupt)
             for p, _ in samples]
    return evaluate_recovery(samples, [decode(m, method=method) for m in means])


def table1_noise_vs_classes():
    print("\n== 1. Endpoint noise sigma vs number of classes "
          "(peaked posterior, top=0.5, projection decoder) ==")
    print(f"{'K':>5} {'sigma':>6} {'argmax':>7} {'label':>7} {'L1':>7} "
          f"{'NLL':>7} {'maxp':>7}")
    for k in (10, 100):
        rng = random.Random(101)
        samples = samples_peaked(rng, k, 0.5)
        centers = simplex_centers(k)
        for sigma in (0.0, 0.05, 0.1, 0.2, 0.4):
            m = run(samples, centers, random.Random(102), sigma=sigma)
            print(f"{k:>5} {sigma:>6.2f} {m.argmax_acc:>7.3f} "
                  f"{m.label_acc:>7.3f} {m.l1:>7.3f} {m.nll:>7.3f} "
                  f"{m.mean_max:>7.3f}")


def table2_decoders():
    print("\n== 2. Decoders for a noisy mean (K=10, top=0.5) ==")
    rng = random.Random(201)
    samples = samples_peaked(rng, 10, 0.5)
    centers = simplex_centers(10)
    print(f"{'sigma':>6} {'decoder':>16} {'argmax':>7} {'L1':>7} "
          f"{'NLL':>7} {'negmass':>8}")
    for sigma in (0.1, 0.2, 0.4):
        means = [corrupt_mean(posterior_mean(p, centers),
                              random.Random(202), sigma=sigma)
                 for p, _ in samples]
        # same means for every decoder: rebuild deterministically
        rng2 = random.Random(202)
        means = [corrupt_mean(posterior_mean(p, centers), rng2, sigma=sigma)
                 for p, _ in samples]
        for method, temp in (("linear", 1.0), ("clip", 1.0),
                             ("project", 1.0), ("sharpen", 0.7),
                             ("sharpen", 0.5), ("sharpen", 1.5)):
            name = method if method != "sharpen" else f"sharpen T={temp}"
            m = evaluate_recovery(
                samples, [decode(x, method=method, temperature=temp)
                          for x in means])
            print(f"{sigma:>6.2f} {name:>16} {m.argmax_acc:>7.3f} "
                  f"{m.l1:>7.3f} {m.nll:>7.3f} {m.neg_mass:>8.3f}")
        for eps in (0.01, 0.05):
            rec = [[(1 - eps) * x + eps / 10 for x in decode(m2)]
                   for m2 in means]
            m = evaluate_recovery(samples, rec)
            print(f"{sigma:>6.2f} {'project+eps=' + str(eps):>16} "
                  f"{m.argmax_acc:>7.3f} {m.l1:>7.3f} {m.nll:>7.3f} "
                  f"{m.neg_mass:>8.3f}")
    # quantised endpoint output (e.g. low-precision velocity head)
    for step in (0.01, 0.05, 0.1, 0.25):
        m = run(samples, centers, random.Random(203), quant_step=step)
        print(f"{'quant':>6} {'step=' + str(step):>16} {m.argmax_acc:>7.3f} "
              f"{m.l1:>7.3f} {m.nll:>7.3f} {m.neg_mass:>8.3f}")


def table3_shrinkage():
    print("\n== 3. Endpoint shrinkage m_hat = alpha*m (K=10, top=0.8, "
          "no noise) ==")
    rng = random.Random(301)
    samples = samples_peaked(rng, 10, 0.8)
    centers = simplex_centers(10)
    print(f"{'alpha':>6} {'argmax':>7} {'L1':>7} {'NLL':>7} {'maxp':>7}")
    for alpha in (1.0, 0.8, 0.5, 0.3, 0.1, 1.5, 2.0):
        m = run(samples, centers, random.Random(302), alpha=alpha)
        print(f"{alpha:>6.2f} {m.argmax_acc:>7.3f} {m.l1:>7.3f} "
              f"{m.nll:>7.3f} {m.mean_max:>7.3f}")
    print("-- class-dependent shrinkage: class 0 endpoint overfit x1.5, "
          "others x0.7 (bias toward class 0 in mean space) --")
    # favoured-class pull modelled as a constant bias along c0, on a
    # weaker posterior (top=0.4) where flips are reachable
    weak = samples_peaked(random.Random(304), 10, 0.4)
    c0 = centers[0]
    for pull in (0.0, 0.1, 0.2, 0.4):
        bias = [pull * x for x in c0]
        m = run(weak, centers, random.Random(303), alpha=0.7, bias=bias)
        print(f"{'pull':>6} {pull:>6.2f} argmax {m.argmax_acc:.3f} "
              f"label {m.label_acc:.3f} L1 {m.l1:.3f} NLL {m.nll:.3f}")


def table4_ambient_dim():
    print("\n== 4. Ambient dimension dilutes isotropic error, not "
          "class-aligned error (K=10, top=0.5, total error norm E=0.6) ==")
    rng = random.Random(401)
    samples = samples_peaked(rng, 10, 0.5)
    centers = simplex_centers(10)
    print(f"{'D':>6} {'iso sigma/coord':>16} {'argmax':>7} {'L1':>7}   "
          f"{'aligned argmax':>15} {'L1':>7}")
    for dim in (10, 32, 128, 512, 3072):
        sigma_iso = 0.6 / math.sqrt(dim)
        m_iso = run(samples, centers, random.Random(402), sigma=sigma_iso)
        sigma_aligned = 0.6 / math.sqrt(10)
        m_al = run(samples, centers, random.Random(402), sigma=sigma_aligned)
        print(f"{dim:>6} {sigma_iso:>16.4f} {m_iso.argmax_acc:>7.3f} "
              f"{m_iso.l1:>7.3f}   {m_al.argmax_acc:>15.3f} {m_al.l1:>7.3f}")


def table5_geometry():
    print("\n== 5. Centre geometry: simplex vs random vs drifted "
          "(K=10, top=0.5, sigma=0.1, least-squares recovery) ==")
    rng = random.Random(501)
    samples = samples_peaked(rng, 10, 0.5, n=2000)
    print(f"{'geometry':>22} {'cond(Gram)':>11} {'argmax':>7} {'L1':>7} "
          f"{'NLL':>7}")
    simplex = simplex_centers(10)
    for name, centers in (("simplex", simplex),):
        m = run(samples, centers, random.Random(502), sigma=0.1)
        print(f"{name:>22} {gram_condition(centers):>11.2f} "
              f"{m.argmax_acc:>7.3f} {m.l1:>7.3f} {m.nll:>7.3f}")
    for dim in (10, 20, 50, 200):
        conds, accs, l1s, nlls = [], [], [], []
        for trial in range(5):
            centers = random_centers(10, dim, random.Random(510 + trial))
            conds.append(gram_condition(centers))
            rng_n = random.Random(502)
            rec = []
            for p, _ in samples:
                mean = [x + rng_n.gauss(0, 0.1)
                        for x in posterior_mean(p, centers)]
                rec.append(project_simplex(
                    recover_least_squares(mean, centers)))
            m = evaluate_recovery(samples, rec)
            accs.append(m.argmax_acc); l1s.append(m.l1); nlls.append(m.nll)
        avg = lambda xs: sum(xs) / len(xs)  # noqa: E731
        print(f"{'random dim=' + str(dim):>22} {avg(conds):>11.2f} "
              f"{avg(accs):>7.3f} {avg(l1s):>7.3f} {avg(nlls):>7.3f}")
    for delta in (0.01, 0.03, 0.1):
        # true centres drifted; recovery still assumes the simplex
        drifted = perturbed_centers(simplex, delta, random.Random(520))
        rec = [decode(posterior_mean(p, drifted)) for p, _ in samples]
        m = evaluate_recovery(samples, rec)
        print(f"{'drifted delta=' + str(delta):>22} {'-':>11} "
              f"{m.argmax_acc:>7.3f} {m.l1:>7.3f} {m.nll:>7.3f}")


def table6_posterior_shape():
    print("\n== 6. Posterior shape decides what noise costs "
          "(K=10, sigma=0.15) ==")
    centers = simplex_centers(10)
    print(f"{'posterior':>22} {'true maxp':>10} {'argmax':>7} {'label':>7} "
          f"{'L1':>7} {'rec maxp':>9}")
    for name, maker in (
            ("Dirichlet a=0.3", lambda r: (dirichlet_posterior(r, 10, 0.3), 0)),
            ("Dirichlet a=1", lambda r: (dirichlet_posterior(r, 10, 1.0), 0)),
            ("Dirichlet a=5", lambda r: (dirichlet_posterior(r, 10, 5.0), 0)),
            ("peaked top=0.3", lambda r: peaked_posterior(r, 10, 0.3)),
            ("peaked top=0.5", lambda r: peaked_posterior(r, 10, 0.5)),
            ("peaked top=0.9", lambda r: peaked_posterior(r, 10, 0.9))):
        rng = random.Random(601)
        samples = []
        for _ in range(N):
            p, _ = maker(rng)
            label = draw_label(rng, p)
            samples.append((p, label))
        m = run(samples, centers, random.Random(602), sigma=0.15)
        true_max = sum(max(p) for p, _ in samples) / N
        print(f"{name:>22} {true_max:>10.3f} {m.argmax_acc:>7.3f} "
              f"{m.label_acc:>7.3f} {m.l1:>7.3f} {m.mean_max:>9.3f}")


def table7_open_set():
    print("\n== 7. Open set: novel class outside the simplex "
          "(K=10, sigma=0.05) ==")
    rng = random.Random(701)
    centers = simplex_centers(10)
    samples = samples_peaked(rng, 10, 0.8, n=2000)
    in_res, in_max = [], []
    rng_n = random.Random(702)
    for p, _ in samples:
        mean = corrupt_mean(posterior_mean(p, centers), rng_n, sigma=0.05)
        in_res.append(residual_norm(mean, centers))
        in_max.append(max(decode(mean)))
    # novel centre: same norm as a class centre, pushed off the hull
    # along the all-ones direction (orthogonal to every centred centre)
    for shift in (0.01, 0.02, 0.03, 0.05, 0.1):
        novel = [x + shift for x in centers[0]]
        res, maxp = [], []
        rng_n = random.Random(703)
        for _ in range(2000):
            mean = corrupt_mean(novel, rng_n, sigma=0.05)
            res.append(residual_norm(mean, centers))
            maxp.append(max(decode(mean)))
        thr = sorted(in_res)[int(0.99 * len(in_res))]
        detect = sum(r > thr for r in res) / len(res)
        print(f"shift {shift:.2f}: residual mean {sum(res)/len(res):.3f} "
              f"(in-class {sum(in_res)/len(in_res):.3f}), "
              f"detect@1%FPR {detect:.3f}, recovered maxp "
              f"{sum(maxp)/len(maxp):.3f} (in-class {sum(in_max)/len(in_max):.3f})")


def main():
    start = time.time()
    table1_noise_vs_classes()
    table2_decoders()
    table3_shrinkage()
    table4_ambient_dim()
    table5_geometry()
    table6_posterior_shape()
    table7_open_set()
    print(f"\n(total {time.time() - start:.1f} s)")


if __name__ == "__main__":
    main()
