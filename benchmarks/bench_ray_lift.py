"""RayLift-style rank-one vs multi-head lifting on synthetic rays.

Run: python3 benchmarks/bench_ray_lift.py
Each cell: 4,000 rays, seed 0, 6 classes, dim 24 unless stated.
"""
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.ray_lift import RayConfig, lift_cost, run_decoder

N = 4000


def row(label, cfg, names):
    cells = []
    for name in names:
        m = run_decoder(name, cfg, count=N)
        cells.append(f"{name}: fg {m.foreground_acc:.3f} "
                     f"occ {m.occluded_acc:.3f} all {m.all_correct:.3f}")
    print(f"  {label:<28} " + " | ".join(cells))


def main():
    base = RayConfig()
    print("1. Leak: occluded signal inside the visible feature")
    for leak in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2):
        row(f"leak={leak}", dataclasses.replace(base, leak=leak),
            ("rank_one", "depth_aware", "multi_head"))

    print("\n2. Rank-one rescues: per-class bias / neighbour splat")
    for tail in (0.02, 0.15, 0.5):
        row(f"bias tail={tail}",
            dataclasses.replace(base, depth_tail=tail, bias_strength=0.2),
            ("rank_one_bias",))
    for vf in (0.0, 0.3, 0.45, 0.55, 0.65, 0.8):
        row(f"visible_frac={vf}",
            dataclasses.replace(base, visible_frac=vf), ("neighbours",))
    for nw in (0.25, 1.0, 4.0):
        row(f"vf=0.3 neighbour_w={nw}",
            dataclasses.replace(base, visible_frac=0.3, neighbour_weight=nw),
            ("neighbours",))

    print("\n3. Same-class rays and the depth-aware gate")
    for same in (0.0, 0.25, 0.5, 0.75, 1.0):
        row(f"same_class={same}",
            dataclasses.replace(base, same_class_frac=same),
            ("rank_one", "depth_aware"))
    for gate in (0.0, 0.2, 0.4, 0.6):
        row(f"same=0.5 gate={gate}",
            dataclasses.replace(base, same_class_frac=0.5,
                                depth_aware_gate=gate),
            ("depth_aware",))

    print("\n4. Multi-head: routing noise, head noise, layer spacing")
    for rn in (0.0, 1.0, 2.0, 3.0, 5.0):
        row(f"routing_noise={rn}",
            dataclasses.replace(base, routing_noise=rn), ("multi_head",))
    for hn in (0.0, 0.35, 0.7, 1.0, 1.4):
        row(f"head_noise={hn}",
            dataclasses.replace(base, head_noise=hn), ("multi_head",))
    for gap in (1, 2, 3, 4, 6, 10):
        row(f"depth_gap={gap}",
            dataclasses.replace(base, depth_gap=gap), ("multi_head",))
    for width in (0.5, 1.5, 3.0, 6.0):
        row(f"routing_width={width}",
            dataclasses.replace(base, routing_width=width), ("multi_head",))

    print("\n5. Heads vs layers (per-layer accuracy / all-correct)")
    for layers in (2, 3, 4):
        for heads in (1, 2, 3, 4):
            m = run_decoder("multi_head",
                            dataclasses.replace(base, layers=layers,
                                                heads=heads),
                            count=N)
            acc = " ".join(f"{a:.3f}" for a in m.layer_acc)
            print(f"  layers={layers} heads={heads}  [{acc}]  all {m.all_correct:.3f}")

    print("\n6. Similar classes (shared prototype component)")
    for corr in (0.0, 0.3, 0.5, 0.8, 0.95):
        row(f"prototype_corr={corr}",
            dataclasses.replace(base, prototype_corr=corr),
            ("rank_one", "depth_aware", "multi_head"))

    print("\n7. Lift cost per ray (relative)")
    for heads in (1, 2, 4, 8):
        c = lift_cost(base, heads)
        print(f"  heads={heads}: feature vectors {c['feature_vectors']:.0f}, "
              f"routing weights {c['routing_weights']:.0f}, "
              f"splat MACs/bin {c['splat_macs_per_bin']:.0f}")


if __name__ == "__main__":
    main()
