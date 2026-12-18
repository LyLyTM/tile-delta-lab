"""Benchmark: spherical patch geometry for panoramic ViTs (PanoViT-style).

Eight tables over deterministic equal-area Fibonacci sample points:
layouts at matched resolution, coverage by latitude band, resolution
sweep, patch-size tradeoff, polar budget, distortion closed forms,
2D-vs-3D positional encoding discontinuities, and an inversion of the
overlap / patch-count numbers reported by PanoViT (arXiv:2612.27824).
"""

import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.pano_patches import (
    analytic_mean_coverage,
    angular_distance,
    attention_pair_ratio,
    band_coverage,
    coverage_stats,
    direction,
    encode_2d,
    encode_3d,
    encoding_distance,
    equirect_area_ratio,
    equirect_patches,
    equirect_stretch,
    fibonacci_sphere,
    gnomonic_radial_scale,
    implied_patch_area_ratio,
    lat_lon,
    mean_coverage_from_redundant,
    patch_corner_angle,
    polar_area_share,
    polar_patch_share,
    pole_pair,
    seam_pair,
    tangent_adjusted_patches,
    tangent_legacy_patches,
)

POINTS = fibonacci_sphere(12000)


def fmt(stats):
    return (
        f"patches={stats.n_patches:5d} mean_cov={stats.mean:.3f} "
        f"covered={stats.covered:.4f} redundant={stats.redundant:.3f} "
        f"max={stats.max_count:2d} p95={stats.p95_count}"
    )


def main():
    start = time.time()

    print("== 1. Layouts at rows=16 (512 legacy centres, half-angle 5.625 deg) ==")
    layouts = [
        ("equirect rectangles", equirect_patches(16)),
        ("tangent legacy     ", tangent_legacy_patches(16)),
        ("tangent adjusted   ", tangent_adjusted_patches(16)),
        ("adjusted eq-area   ", tangent_adjusted_patches(16, equal_area_rows=True)),
    ]
    for name, patches in layouts:
        stats = coverage_stats(POINTS, patches)
        areas = [p.solid_angle() for p in patches]
        cv = statistics.pstdev(areas) / (sum(areas) / len(areas))
        print(f"{name} {fmt(stats)} analytic_mean="
              f"{analytic_mean_coverage(patches):.3f} area_cv={cv:.3f}")

    print("\n== 2. Mean coverage by |latitude| band (rows=16) ==")
    band_data = {
        name: band_coverage(POINTS, patches) for name, patches in layouts[:3]
    }
    print("band      equirect  legacy  adjusted")
    for i, (lo, hi, _, _) in enumerate(band_data["equirect rectangles"]):
        row = [band_data[name][i][2] for name, _ in layouts[:3]]
        print(f"{lo:3d}-{hi:<3d}   {row[0]:8.3f} {row[1]:7.3f} {row[2]:9.3f}")

    print("\n== 3. Resolution sweep (legacy mean -> pi/2; adjusted -> 1) ==")
    for rows in (8, 16, 32):
        legacy = tangent_legacy_patches(rows)
        adjusted = tangent_adjusted_patches(rows)
        ls = coverage_stats(POINTS, legacy)
        adj = coverage_stats(POINTS, adjusted)
        print(f"rows={rows:2d} legacy {fmt(ls)}")
        print(f"        adjusted {fmt(adj)} "
              f"count_ratio={len(adjusted)/len(legacy):.3f}")

    print("\n== 4. Patch size vs stride (rows=16): gaps trade against overlap ==")
    for scale in (0.8, 0.9, 1.0, 1.1, 1.25):
        legacy = coverage_stats(POINTS, tangent_legacy_patches(16, scale))
        adjusted = coverage_stats(POINTS, tangent_adjusted_patches(16, scale))
        print(f"scale={scale:.2f} legacy covered={legacy.covered:.4f} "
              f"redundant={legacy.redundant:.3f} | adjusted "
              f"covered={adjusted.covered:.4f} redundant={adjusted.redundant:.3f}")

    print("\n== 5. Polar budget (|lat| > 60 deg) ==")
    print(f"sphere area share          {polar_area_share(60.0):.3f}")
    for name, patches in layouts[:3]:
        print(f"{name} patch-centre share {polar_patch_share(patches):.3f}")

    print("\n== 6. Distortion closed forms ==")
    print("lat   equirect area ratio  equirect stretch")
    for lat_deg in (0, 30, 60, 75, 85):
        lat = math.radians(lat_deg)
        print(f"{lat_deg:3d}   {equirect_area_ratio(lat):.3f}                "
              f"{equirect_stretch(lat):.2f}x")
    for rows in (8, 16, 32):
        half = math.pi / (2 * rows)
        corner = patch_corner_angle(half)
        print(f"tangent rows={rows:2d} half-angle={math.degrees(half):.2f} deg "
              f"corner={math.degrees(corner):.2f} deg "
              f"gnomonic radial scale at corner="
              f"{gnomonic_radial_scale(corner):.4f}")

    print("\n== 7. Positional encoding distance for a 0.01 rad step ==")
    freq_sets = [
        ("geometric freqs", [16.0 * 10000.0 ** (-2.0 * i / 16.0)
                             for i in range(8)]),
        ("integer freqs  ", [1.0, 2.0, 4.0, 8.0, 16.0]),
    ]
    pairs = [
        ("equator step", (direction(0.0, 0.0), direction(0.0, 0.01))),
        ("seam step   ", seam_pair()),
        ("pole step   ", pole_pair()),
    ]
    for freq_name, freqs in freq_sets:
        for pair_name, (p, q) in pairs:
            lp, lq = lat_lon(p), lat_lon(q)
            d2 = encoding_distance(encode_2d(lp[0], lp[1], freqs),
                                   encode_2d(lq[0], lq[1], freqs))
            d3 = encoding_distance(encode_3d(p, freqs), encode_3d(q, freqs))
            print(f"{freq_name} {pair_name} angular="
                  f"{angular_distance(p, q):.4f} 2d={d2:.4f} 3d={d3:.4f}")

    print("\n== 8. Inverting the reported PanoViT numbers ==")
    print("authors: overlap 81.5% -> 1.3%, patches -36.1%")
    print(f"mean coverage implied by 81.5% redundant: "
          f"{mean_coverage_from_redundant(0.815):.3f}")
    print(f"mean coverage implied by 1.3% redundant:  "
          f"{mean_coverage_from_redundant(0.013):.3f}")
    print(f"per-patch area ratio implied at count ratio 0.639: "
          f"{implied_patch_area_ratio(0.815, 0.013, 0.639):.3f}")
    print(f"attention pair ratio at count ratio 0.639: "
          f"{attention_pair_ratio(0.639):.3f}")
    print("cos-row model here: count ratio 0.641 at rows=16, adjusted "
          "redundant 0.014 at rows=32, but legacy global redundant "
          "only ~0.36 (polar band 75-90 deg: ~0.87) -- so the reported "
          "81.5% is not the global redundant share at fixed patch area.")

    print(f"\n({time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
