"""Benchmark: per-token kernel routing (Ark-style), 8 tables.

Run: python3 benchmarks/bench_ark_routing.py
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.ark_routing import (  # noqa: E402
    ROUTERS,
    ArkConfig,
    implied_retain_for_memory,
    implied_retain_for_speedup,
    layer_memory,
    linear_interference,
    memory_frac_formula,
    needle_ceiling,
    router_auc,
    run_many,
)

CFG = ArkConfig()


def show(res, names):
    print(f"{'router':<10} {'needle':>7} {'margin':>7} {'filler':>7} "
          f"{'nret':>6} {'mem':>6} {'decode':>7}")
    for s in names:
        m = res[s]
        print(f"{s:<10} {m.needle_acc:7.3f} {m.needle_margin:7.3f} "
              f"{m.filler_acc:7.3f} {m.needle_retained:6.3f} "
              f"{m.memory_frac:6.3f} {m.decode_frac:7.3f}")


print(f"== 1. Routers on identical streams (N={CFG.n_tokens}, "
      f"needle {CFG.needle_frac}, KV budget {CFG.retain_frac}) ==")
show(run_many(CFG, range(4)), ROUTERS)

print("\n== 2. KV budget sweep: routing vs shrinking ==")
for r in (0.02, 0.05, 0.10, 0.20, 0.40):
    res = run_many(replace(CFG, retain_frac=r), range(3),
                   ("oracle", "learned", "novelty", "random"))
    print(f"r={r:<5} " + "  ".join(
        f"{k} needle {v.needle_acc:.3f}/filler {v.filler_acc:.3f}"
        for k, v in res.items()))

print("\n== 3. Learned-router noise (AUC vs retained needles) ==")
for sigma in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
    m = run_many(replace(CFG, router_noise=sigma), range(3),
                 ("learned",))["learned"]
    print(f"sigma={sigma:<5} auc {router_auc(sigma):.3f}  "
          f"needle_retained {m.needle_retained:.3f}  "
          f"needle_acc {m.needle_acc:.3f}")

print("\n== 4. Mixing the two memories: fixed gamma vs cosine gate ==")
for gamma in (0.0, 0.3, 0.5, 0.7, 0.9, 1.0):
    res = run_many(replace(CFG, gamma=gamma), range(3),
                   ("oracle", "learned", "random"))
    print(f"gamma={gamma:<4} " + "  ".join(
        f"{k} {v.needle_acc:.3f}/{v.filler_acc:.3f}"
        for k, v in res.items()))
res = run_many(replace(CFG, gated=True), range(3),
               ("oracle", "learned", "random"))
print(f"gated    " + "  ".join(
    f"{k} {v.needle_acc:.3f}/{v.filler_acc:.3f}" for k, v in res.items()))

print("\n== 5. Stream length at fixed KV budget 10% ==")
for n in (400, 1600, 6400):
    res = run_many(replace(CFG, n_tokens=n), range(2),
                   ("oracle", "random", "linear"))
    print(f"N={n:<6} " + "  ".join(
        f"{k} needle {v.needle_acc:.3f}/filler {v.filler_acc:.3f}"
        f"/mem {v.memory_frac:.3f}" for k, v in res.items())
        + f"  interference {linear_interference(int(0.9 * n), CFG.dim):.1f}")

print("\n== 6. State dimension (linear capacity vs interference) ==")
for d in (8, 16, 32, 64, 128):
    res = run_many(replace(CFG, dim=d), range(2),
                   ("linear", "random", "oracle"))
    print(f"dim={d:<5} " + "  ".join(
        f"{k} needle {v.needle_acc:.3f}/filler {v.filler_acc:.3f}"
        for k, v in res.items())
        + f"  mem@r0.1 {memory_frac_formula(0.1, CFG.n_tokens, d):.3f}")

print("\n== 7. Needle density vs KV budget (oracle saturation) ==")
for f in (0.01, 0.05, 0.10, 0.20, 0.40):
    res = run_many(replace(CFG, needle_frac=f), range(2),
                   ("oracle", "learned", "random"))
    print(f"f={f:<5} ceiling {needle_ceiling(f, CFG.retain_frac):.2f}  "
          + "  ".join(f"{k} {v.needle_acc:.3f} (ret {v.needle_retained:.3f})"
                      for k, v in res.items()))

print("\n== 8. Per-layer routing + inverting the published numbers ==")
for layers in (8, 32):
    for shared in (0.0, 0.5, 0.9, 1.0):
        per, union = layer_memory(0.10, layers, shared)
        print(f"L={layers:<3} shared={shared:<4} per-layer {per:.3f}  "
              f"per-token union {union:.3f}  ratio {union / per:.2f}x")
for n, d in ((1600, 32), (65536, 128), (262144, 128)):
    print(f"N={n:<7} d={d:<4} 90% less memory -> retain "
          f"{implied_retain_for_memory(0.10, n, d):.3f}; "
          f"25-53% less than hybrid -> hybrid memory frac "
          f"{0.10 / 0.75:.3f}-{0.10 / 0.47:.3f} of full")
r38 = implied_retain_for_speedup(3.8, 65536, 128)
print(f"decode 3.8x vs FlashAttention-4 at 64K -> retained-equivalent "
      f"{r38:.3f} of tokens (if cost ~ bytes read)")
print(f"decode 1.8x vs GLA hybrid -> hybrid reads "
      f"{1.8 / 3.8:.3f} of full-softmax bytes per token")
