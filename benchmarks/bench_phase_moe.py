"""Phase-MoE-style expert explosion: distinct experts per batch.

E=256 experts, k=8 per token, 16 denoising phases unless stated.  A request
contributes 32 routed tokens (a block's masked positions).  Regret is the
mean router score lost vs unrestricted routing -- the quality a trained
pool restriction would have to buy back.
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.phase_moe import (  # noqa: E402
    RouterConfig,
    evaluate_serving,
    expected_distinct_uniform,
    implied_load_share,
    kernel_latency,
    make_request,
    make_router,
    pool_overlap,
    route_request,
    simulate_scheduler,
)


def make_requests(router, n, tokens, rng, phase=None):
    return [make_request(router,
                         rng.randrange(router.cfg.phases) if phase is None else phase,
                         tokens, rng)
            for _ in range(n)]


def main():
    t0 = time.time()
    cfg = RouterConfig()
    router = make_router(cfg, random.Random(42))

    print("== 1. Explosion curve: distinct experts vs tokens in the batch ==")
    print("tokens  uniform-closed-form  same-phase  mixed-phase(FCFS)")
    for tokens in (32, 64, 128, 256, 512, 1024):
        rng = random.Random(100 + tokens)
        d_same = sum(len(route_request(router, make_request(router, 8, tokens, rng),
                                       rng)[0]) for _ in range(10)) / 10
        reqs = make_requests(router, tokens // 32, 32, rng)
        mixed = evaluate_serving(router, reqs, len(reqs), "fcfs", rng)
        print(f"{tokens:6d}  {expected_distinct_uniform(256, 8, tokens):19.1f}"
              f"  {d_same:10.1f}  {mixed.distinct:17.1f}")

    print("\n== 2. What bounds a single block? affinity width / noise ==")
    print("width token_sd content_sd  distinct(32 tok)  distinct(512 tok same phase)")
    for width, tsd, csd in ((1.5, 1.0, 0.7), (3.0, 1.0, 0.7), (6.0, 1.0, 0.7),
                            (3.0, 0.3, 0.7), (3.0, 2.0, 0.7), (3.0, 1.0, 0.0),
                            (3.0, 1.0, 1.5), (1e9, 1.0, 0.0)):
        r = make_router(RouterConfig(width=width, token_sd=tsd, content_sd=csd),
                        random.Random(42))
        rng = random.Random(7)
        d32 = sum(len(route_request(r, make_request(r, 8, 32, rng), rng)[0])
                  for _ in range(20)) / 20
        d512 = sum(len(route_request(r, make_request(r, 8, 512, rng), rng)[0])
                   for _ in range(5)) / 5
        print(f"{width:5.1f} {tsd:8.1f} {csd:10.1f}  {d32:16.1f}  {d512:27.1f}")

    print("\n== 3. Serving strategies: batch 16 requests x 32 tokens ==")
    rng = random.Random(123)
    reqs = make_requests(router, 256, 32, rng)
    rows = {}
    for name, strat, pool in (("FCFS free", "fcfs", None),
                              ("phase-grouped free", "phase", None),
                              ("FCFS + pool128", "fcfs", 128),
                              ("phase + pool128", "phase", 128),
                              ("phase + pool96", "phase", 96),
                              ("phase + pool64", "phase", 64),
                              ("phase + pool32", "phase", 32)):
        m = evaluate_serving(router, reqs, 16, strat, rng, pool_size=pool)
        rows[name] = m
        cut = 1 - m.distinct / rows["FCFS free"].distinct
        print(f"{name:20s} distinct {m.distinct:6.1f} ({m.distinct_frac:.3f} of pool)"
              f"  cut vs FCFS {cut:+.3f}  regret {m.regret:.3f}")
    print("paper: Top-128 -44.9% distinct, Top-96 -56.2% (trained restriction)")

    print("\n== 4. Pool overlap between phases (why grouping reuses weights) ==")
    for size in (32, 64, 96, 128):
        print(f"pool {size:3d}: overlap gap1 {pool_overlap(router, size, 1):.3f}"
              f"  gap2 {pool_overlap(router, size, 2):.3f}"
              f"  gap4 {pool_overlap(router, size, 4):.3f}"
              f"  gap8 {pool_overlap(router, size, 8):.3f}"
              f"  (random pools: {size / 256:.3f})")

    print("\n== 5. Scheduler: look-ahead window trades wait for coherence ==")
    print("window  distinct/batch  mean wait  max wait")
    for window in (16, 32, 64, 128, 256):
        rng = random.Random(55)
        arrivals = [make_requests(router, 24, 32, rng) for _ in range(40)]
        m = simulate_scheduler(router, arrivals, 16, window, rng)
        print(f"{window:6d}  {m.distinct:14.1f}  {m.mean_wait:9.2f}  {m.max_wait:8d}")

    print("\n== 6. Latency: when does the distinct cut pay? ==")
    print("load/compute  FCFS latency  phase+pool128  speedup")
    d_fcfs = rows["FCFS free"].distinct
    d_pool = rows["phase + pool128"].distinct
    for load in (0.5, 2.0, 5.0, 10.0, 20.0, 50.0):
        a = kernel_latency(d_fcfs, 512, 8, load)
        b = kernel_latency(d_pool, 512, 8, load)
        print(f"{load:12.1f}  {a:12.0f}  {b:13.0f}  {a / b:7.3f}x")
    print(f"paper inversion: -44.9% distinct -> -31.8% kernel latency implies"
          f" loading was {implied_load_share(0.449, 0.318):.3f} of the kernel;")
    print(f"                 -56.2% -> -38.5% implies"
          f" {implied_load_share(0.562, 0.385):.3f} (consistent)")

    print("\n== 7. Popularity skew: does concentration bound it for free? ==")
    print("popularity_sd  FCFS distinct  phase+pool128 distinct  regret")
    for psd in (0.0, 0.5, 1.0, 1.5, 2.0):
        r = make_router(RouterConfig(popularity_sd=psd), random.Random(42))
        rng = random.Random(99)
        reqs = make_requests(r, 256, 32, rng)
        a = evaluate_serving(r, reqs, 16, "fcfs", rng)
        b = evaluate_serving(r, reqs, 16, "phase", rng, pool_size=128)
        print(f"{psd:13.1f}  {a.distinct:13.1f}  {b.distinct:22.1f}  {b.regret:6.3f}")

    print(f"\n({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
