"""Benchmark: sealed-block offset subtraction + trellis KV quantization.

Synthetic key streams (drifting per-channel offset + imbalanced residual),
equal nominal rate, normalized MSE (MSE / residual variance) and needle
retrieval.  SealKV-style mechanism only; no LLM is run.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tile_delta.seal_kv import (  # noqa: E402
    effective_bits,
    generate_keys,
    mse,
    reconstruct,
    retrieval_accuracy,
    tail_fraction,
)

SEEDS = range(6)


def resid_var(st):
    vals = [st.keys[t][c] - st.offsets[t][c]
            for t in range(len(st.keys)) for c in range(len(st.keys[0]))]
    return sum(v * v for v in vals) / len(vals)


def nmse(bits=2, quantizer="scalar", offset_mode="sealed", block=64,
         window=None, **gen):
    out = []
    for seed in SEEDS:
        st = generate_keys(seed=seed, **gen)
        r = reconstruct(st, bits=bits, quantizer=quantizer,
                        offset_mode=offset_mode, block=block, window=window)
        out.append(mse(st, r) / resid_var(st))
    return sum(out) / len(out)


def main():
    t0 = time.time()
    print("== 1. Normalized MSE by quantizer x offset handling (offset=2, imb=1) ==")
    print(f"{'bits':>4} {'quantizer':>9} {'none':>7} {'causal':>7} {'sealed':>7} {'oracle':>7}")
    for bits in (2, 3):
        for q in ("scalar", "lloyd", "rotation", "trellis"):
            row = [nmse(bits=bits, quantizer=q, offset_mode=om)
                   for om in ("none", "causal", "sealed", "oracle")]
            print(f"{bits:>4} {q:>9} " + " ".join(f"{v:7.3f}" for v in row))

    print("\n== 2. Offset strength sweep (2-bit scalar / rotation) ==")
    print(f"{'offset':>6} {'scal-none':>9} {'scal-seal':>9} {'rot-none':>9} {'rot-seal':>9}")
    for off in (0.0, 0.5, 1.0, 2.0, 4.0):
        vals = [nmse(quantizer=q, offset_mode=om, offset_strength=off)
                for q, om in (("scalar", "none"), ("scalar", "sealed"),
                              ("rotation", "none"), ("rotation", "sealed"))]
        print(f"{off:6.1f} " + " ".join(f"{v:9.3f}" for v in vals))

    print("\n== 3. Sealed block size: drift vs offset overhead (2-bit scalar) ==")
    print(f"{'block':>5} {'drift.02':>8} {'drift.05':>8} {'drift.15':>8} {'effbits':>7} {'tail@64K':>8}")
    for block in (8, 16, 32, 64, 128, 256):
        vals = [nmse(block=block, drift=d) for d in (0.02, 0.05, 0.15)]
        print(f"{block:5d} " + " ".join(f"{v:8.3f}" for v in vals)
              + f" {effective_bits(2, block):7.3f} {tail_fraction(65536, block):8.5f}")

    print("\n== 4. Trellis window: shorter looks better, but buys rate ==")
    print(f"{'window(pairs)':>13} {'nmse':>7} {'effbits':>7}  (initial-state bits counted)")
    for w in (1, 2, 4, 8, 16, 64, None):
        v = nmse(quantizer="trellis", window=w, scale_imbalance=0.0,
                 offset_strength=0.0, drift=0.0)
        eff = 2 + (1.0 / w if w else 0.0)
        print(f"{str(w):>13} {v:7.3f} {eff:7.3f}")
    print("scalar uniform 2-bit nmse:",
          round(nmse(scale_imbalance=0.0, offset_strength=0.0, drift=0.0), 3),
          "| Lloyd 2-bit:",
          round(nmse(quantizer="lloyd", scale_imbalance=0.0,
                     offset_strength=0.0, drift=0.0), 3))

    print("\n== 5. Needle retrieval @2-bit (32 ch, noise 0.3, exact = ceiling-ish) ==")
    for imb in (0.0, 0.5, 1.0):
        st = generate_keys(channels=32, scale_imbalance=imb, seed=1)
        exact = retrieval_accuracy(st, [list(r) for r in st.keys], noise=0.3)
        cells = []
        for q, om in (("scalar", "none"), ("scalar", "causal"),
                      ("scalar", "sealed"), ("rotation", "none"),
                      ("rotation", "sealed"), ("trellis", "sealed")):
            r = reconstruct(st, bits=2, quantizer=q, offset_mode=om)
            cells.append(f"{q}-{om}={retrieval_accuracy(st, r, noise=0.3):.3f}")
        print(f"imb={imb}: exact={exact:.3f} " + " ".join(cells))

    print("\n== 6. Scale imbalance: rotation's real job (2-bit, sealed) ==")
    print(f"{'imb':>4} {'scalar':>7} {'lloyd':>7} {'rotation':>8} {'trellis':>7}")
    for imb in (0.0, 0.5, 1.0, 1.5):
        vals = [nmse(quantizer=q, scale_imbalance=imb)
                for q in ("scalar", "lloyd", "rotation", "trellis")]
        print(f"{imb:4.1f} " + " ".join(f"{v:7.3f}" for v in vals))

    print("\n== 7. Inverting the published shrink: 6.6x at 2 bits ==")
    print("BF16=16 bits; 16/6.6 =", round(16 / 6.6, 3), "effective bits")
    for block in (16, 32, 64, 128, 256):
        eff = effective_bits(2, block)
        print(f"block={block:4d} effbits={eff:.3f} shrink={16/eff:.2f}x")
    print("overhead budget for 6.6x:", round(16 / 6.6 - 2, 3),
          "bits/elem -> block >=", round(16 / (16 / 6.6 - 2)))

    print("\n== 8. Causal vs sealed gap by block (online penalty, 2-bit scalar) ==")
    for block in (16, 32, 64, 128):
        c = nmse(offset_mode="causal", block=block)
        s = nmse(offset_mode="sealed", block=block)
        print(f"block={block:4d} causal={c:.3f} sealed={s:.3f} ratio={c/s:.3f}")

    print(f"\n({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
