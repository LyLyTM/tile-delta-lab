"""Spherical patch geometry for 360-degree panoramic ViTs (PanoViT-style).

PanoViT (arXiv:2612.27824) observes that tangent patches placed on the
original equirectangular grid keep the original locations and strides, so
patches near the poles oversample the same spherical area many times over
(authors report 81.5% overlap).  Adjusting the tangent-patch sampling --
fewer patches per latitude row as rows approach the poles -- cuts overlap
to 1.3% and the patch count by 36.1% in their experiments, and a 3D RoPE
encodes position from continuous spherical coordinates instead of the
discontinuous (longitude, latitude) chart.

This module isolates the pure geometry, with no images or model:

* deterministic equal-area Fibonacci sample points on the unit sphere,
* three patch layouts at the same nominal angular resolution --
  equirectangular rectangles (tile exactly, distort by cos(latitude)),
  tangent (gnomonic) squares on the legacy equirectangular centres
  (undistorted locally, massively overlapping near the poles), and
  latitude-adjusted tangent squares whose per-row count scales with
  cos(latitude),
* coverage counting: mean coverage, uncovered fraction, redundant share
  of sampled area, worst-case coverage, per-latitude-band redundancy,
* closed-form patch solid angles and distortion factors (equirectangular
  aspect/area vs gnomonic radial/tangential scale),
* 2D (lon/lat) vs 3D (xyz) rotary-style positional encodings, measured
  across the longitude seam and across the pole,
* inversion helpers that turn reported overlap / patch-count reductions
  into the mean coverage and patch-area ratios they imply under an
  explicit definition, so definitions can be checked for consistency.

Everything is dependency-free pure Python.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Sphere points
# --------------------------------------------------------------------------

def fibonacci_sphere(n: int) -> list[tuple[float, float, float]]:
    """``n`` near-uniform points on the unit sphere (equal area each).

    Deterministic: z = 1 - (2i+1)/n gives every point the same spherical
    area 4*pi/n, so plain counts are area fractions.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    golden = math.pi * (3.0 - math.sqrt(5.0))
    points = []
    for i in range(n):
        z = 1.0 - (2.0 * i + 1.0) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        points.append((r * math.cos(theta), r * math.sin(theta), z))
    return points


def lat_lon(p: tuple[float, float, float]) -> tuple[float, float]:
    """(latitude, longitude) in radians for a unit-sphere point."""
    x, y, z = p
    return math.asin(max(-1.0, min(1.0, z))), math.atan2(y, x)


def direction(lat: float, lon: float) -> tuple[float, float, float]:
    cl = math.cos(lat)
    return (cl * math.cos(lon), cl * math.sin(lon), math.sin(lat))


def angular_distance(p, q) -> float:
    dot = p[0] * q[0] + p[1] * q[1] + p[2] * q[2]
    return math.acos(max(-1.0, min(1.0, dot)))


# --------------------------------------------------------------------------
# Patch layouts
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Patch:
    """One patch: centre direction plus a footprint rule.

    ``kind`` is ``"equirect"`` (rectangle in lon/lat, half-extents
    ``half_lon``/``half_lat`` radians) or ``"tangent"`` (rectangle in the
    gnomonic tangent plane at the centre, half-extents ``half_u`` /
    ``half_v`` in tangent-plane units, i.e. tan of the half-angle).
    """

    lat: float
    lon: float
    kind: str
    half_lon: float = 0.0
    half_lat: float = 0.0
    half_u: float = 0.0
    half_v: float = 0.0

    @property
    def center(self) -> tuple[float, float, float]:
        return direction(self.lat, self.lon)

    def solid_angle(self) -> float:
        """Exact spherical area (steradians) of the footprint."""
        if self.kind == "equirect":
            top = min(math.pi / 2.0, self.lat + self.half_lat)
            bot = max(-math.pi / 2.0, self.lat - self.half_lat)
            return 2.0 * self.half_lon * (math.sin(top) - math.sin(bot))
        a, b = self.half_u, self.half_v
        # Solid angle of a rectangle seen from its centre:
        # 4*atan(ab / sqrt(1+a^2+b^2)); a=b=1 gives the cube face 2pi/3.
        return 4.0 * math.atan(a * b / math.sqrt(1.0 + a * a + b * b))

    def contains(self, p: tuple[float, float, float]) -> bool:
        if self.kind == "equirect":
            lat, lon = lat_lon(p)
            if abs(lat - self.lat) > self.half_lat:
                return False
            dlon = (lon - self.lon + math.pi) % (2.0 * math.pi) - math.pi
            return abs(dlon) <= self.half_lon
        c = self.center
        denom = p[0] * c[0] + p[1] * c[1] + p[2] * c[2]
        if denom <= 0.0:
            return False
        # East / north unit vectors at the centre.
        sl, cl = math.sin(self.lat), math.cos(self.lat)
        so, co = math.sin(self.lon), math.cos(self.lon)
        east = (-so, co, 0.0)
        north = (-sl * co, -sl * so, cl)
        u = (p[0] * east[0] + p[1] * east[1] + p[2] * east[2]) / denom
        if abs(u) > self.half_u:
            return False
        v = (p[0] * north[0] + p[1] * north[1] + p[2] * north[2]) / denom
        return abs(v) <= self.half_v


def row_latitudes(rows: int, equal_area: bool = False) -> list[float]:
    """Patch-row centre latitudes.

    Uniform in latitude by default (the equirectangular grid); with
    ``equal_area=True`` uniform in sin(latitude), so every row band has
    the same spherical area.
    """
    if rows <= 0:
        raise ValueError("rows must be positive")
    if equal_area:
        return [
            math.asin(-1.0 + (2.0 * i + 1.0) / rows) for i in range(rows)
        ]
    return [-math.pi / 2.0 + (i + 0.5) * math.pi / rows for i in range(rows)]


def equirect_patches(rows: int) -> list[Patch]:
    """Square-in-chart rectangles on a rows x 2*rows lon/lat grid.

    These tile the sphere exactly (coverage 1 everywhere) but a patch at
    latitude phi covers cos(phi) times the equatorial area and its
    spherical aspect ratio is cos(phi): the classic polar squeeze.
    """
    half = math.pi / (2.0 * rows)
    cols = 2 * rows
    return [
        Patch(lat=lat, lon=-math.pi + (j + 0.5) * 2.0 * math.pi / cols,
              kind="equirect", half_lon=half, half_lat=half)
        for lat in row_latitudes(rows)
        for j in range(cols)
    ]


def tangent_legacy_patches(rows: int, size_scale: float = 1.0) -> list[Patch]:
    """Tangent squares on the *legacy* equirectangular centres/strides.

    Same centres as :func:`equirect_patches`, same nominal angular size
    (half-angle pi/(2*rows), matching the equatorial stride), but each
    footprint is an undistorted square on the tangent plane.  Near the
    poles the centres crowd together in longitude while the footprints
    do not shrink, so coverage explodes -- the oversampling PanoViT
    removes.
    """
    half = math.tan(size_scale * math.pi / (2.0 * rows))
    cols = 2 * rows
    return [
        Patch(lat=lat, lon=-math.pi + (j + 0.5) * 2.0 * math.pi / cols,
              kind="tangent", half_u=half, half_v=half)
        for lat in row_latitudes(rows)
        for j in range(cols)
    ]


def tangent_adjusted_patches(
    rows: int,
    size_scale: float = 1.0,
    equal_area_rows: bool = False,
    min_cols: int = 4,
) -> list[Patch]:
    """Tangent squares with per-row count scaled by cos(latitude).

    The equatorial row keeps 2*rows patches; a row at latitude phi keeps
    round(2*rows*cos(phi)) (at least ``min_cols``), so the longitudinal
    centre spacing on the sphere stays near the patch size at every
    latitude.  Patch angular size is unchanged.
    """
    half = math.tan(size_scale * math.pi / (2.0 * rows))
    patches = []
    for lat in row_latitudes(rows, equal_area=equal_area_rows):
        cols = max(min_cols, round(2 * rows * math.cos(lat)))
        for j in range(cols):
            patches.append(
                Patch(lat=lat, lon=-math.pi + (j + 0.5) * 2.0 * math.pi / cols,
                      kind="tangent", half_u=half, half_v=half)
            )
    return patches


# --------------------------------------------------------------------------
# Coverage measurement
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Coverage:
    n_patches: int
    mean: float            # mean coverage count (= total area / 4pi)
    covered: float         # fraction of sphere covered at least once
    redundant: float       # share of sampled area that is re-sampling
    max_count: int
    p95_count: int


def coverage_counts(points, patches) -> list[int]:
    """How many patch footprints contain each sample point."""
    counts = [0] * len(points)
    # Precompute per-patch frames once; the inner loop is the hot path.
    frames = []
    for patch in patches:
        if patch.kind == "equirect":
            frames.append((patch, None))
        else:
            sl, cl = math.sin(patch.lat), math.cos(patch.lat)
            so, co = math.sin(patch.lon), math.cos(patch.lon)
            frames.append((patch, (
                (cl * co, cl * so, sl),          # centre
                (-so, co, 0.0),                  # east
                (-sl * co, -sl * so, cl),        # north
            )))
    for idx, p in enumerate(points):
        x, y, z = p
        total = 0
        plat = plon = None
        for patch, frame in frames:
            if frame is None:
                if plat is None:
                    plat, plon = lat_lon(p)
                if abs(plat - patch.lat) > patch.half_lat:
                    continue
                dlon = (plon - patch.lon + math.pi) % (2.0 * math.pi) - math.pi
                if abs(dlon) <= patch.half_lon:
                    total += 1
                continue
            (cx, cy, cz), (ex, ey, ez), (nx, ny, nz) = frame
            denom = x * cx + y * cy + z * cz
            if denom <= 0.0:
                continue
            if abs(x * ex + y * ey + z * ez) > patch.half_u * denom:
                continue
            if abs(x * nx + y * ny + z * nz) <= patch.half_v * denom:
                total += 1
        counts[idx] = total
    return counts


def coverage_stats(points, patches) -> Coverage:
    counts = coverage_counts(points, patches)
    n = len(counts)
    mean = sum(counts) / n
    covered = sum(1 for c in counts if c > 0) / n
    redundant = (mean - covered) / mean if mean > 0 else 0.0
    ordered = sorted(counts)
    return Coverage(
        n_patches=len(patches),
        mean=mean,
        covered=covered,
        redundant=redundant,
        max_count=ordered[-1],
        p95_count=ordered[min(n - 1, int(0.95 * n))],
    )


def band_coverage(points, patches, edges_deg=(0, 30, 60, 75, 90)):
    """Mean coverage per |latitude| band: [(lo, hi, mean, covered)]."""
    counts = coverage_counts(points, patches)
    bands = []
    for lo, hi in zip(edges_deg, edges_deg[1:]):
        sel = [
            c for p, c in zip(points, counts)
            if lo <= abs(math.degrees(lat_lon(p)[0])) < hi
            or (hi == 90 and abs(math.degrees(lat_lon(p)[0])) >= lo)
        ]
        if sel:
            bands.append((
                lo, hi, sum(sel) / len(sel),
                sum(1 for c in sel if c > 0) / len(sel),
            ))
    return bands


def analytic_mean_coverage(patches) -> float:
    """Total patch solid angle / 4pi -- exact mean coverage, no sampling."""
    return sum(p.solid_angle() for p in patches) / (4.0 * math.pi)


def polar_patch_share(patches, lat_deg: float = 60.0) -> float:
    """Fraction of patch centres with |lat| above ``lat_deg``."""
    return (
        sum(1 for p in patches if abs(math.degrees(p.lat)) > lat_deg)
        / len(patches)
    )


def polar_area_share(lat_deg: float = 60.0) -> float:
    """Fraction of sphere area with |lat| above ``lat_deg`` (closed form)."""
    return 1.0 - math.sin(math.radians(lat_deg))


# --------------------------------------------------------------------------
# Distortion closed forms
# --------------------------------------------------------------------------

def equirect_area_ratio(lat: float) -> float:
    """Spherical area of an equirect patch relative to the equator."""
    return math.cos(lat)


def equirect_stretch(lat: float) -> float:
    """Horizontal stretch a square-in-chart patch suffers: 1/cos(lat)."""
    return 1.0 / math.cos(lat)


def gnomonic_radial_scale(theta: float) -> float:
    """Tangent-plane radial scale at angular distance theta: sec^2."""
    return 1.0 / (math.cos(theta) ** 2)


def gnomonic_tangential_scale(theta: float) -> float:
    """Tangent-plane tangential scale at angular distance theta: sec."""
    return 1.0 / math.cos(theta)


def patch_corner_angle(half_angle: float) -> float:
    """Angular distance from centre to a tangent-square corner."""
    t = math.tan(half_angle)
    return math.atan(math.sqrt(2.0) * t)


# --------------------------------------------------------------------------
# 2D vs 3D rotary-style positional encodings
# --------------------------------------------------------------------------

def _rope_features(coords, freqs) -> list[float]:
    feats = []
    for c in coords:
        for f in freqs:
            feats.append(math.sin(f * c))
            feats.append(math.cos(f * c))
    return feats


def encode_2d(lat: float, lon: float, freqs) -> list[float]:
    """RoPE-style features from the (lon, lat) chart coordinates."""
    return _rope_features((lon, lat), freqs)


def encode_3d(p, freqs) -> list[float]:
    """RoPE-style features from continuous 3D direction coordinates."""
    return _rope_features(p, freqs)


def encoding_distance(a: list[float], b: list[float]) -> float:
    """RMS feature distance between two encodings."""
    return math.sqrt(
        sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)
    )


def seam_pair(eps: float = 0.01, lat: float = 0.0):
    """Two points eps radians apart across the lon = +/-pi seam."""
    return direction(lat, math.pi - eps / 2), direction(lat, -math.pi + eps / 2)


def pole_pair(eps: float = 0.01):
    """Two points eps radians apart across the north pole (lon 0 vs pi)."""
    return direction(math.pi / 2 - eps / 2, 0.0), direction(
        math.pi / 2 - eps / 2, math.pi
    )


# --------------------------------------------------------------------------
# Inverting reported numbers
# --------------------------------------------------------------------------

def mean_coverage_from_redundant(redundant: float) -> float:
    """Mean coverage implied by a redundant share, assuming full cover.

    redundant = (mean - 1)/mean  =>  mean = 1/(1 - redundant).
    """
    if not 0.0 <= redundant < 1.0:
        raise ValueError("redundant share must be in [0, 1)")
    return 1.0 / (1.0 - redundant)


def implied_patch_area_ratio(
    redundant_before: float,
    redundant_after: float,
    patch_count_ratio: float,
) -> float:
    """Per-patch area ratio implied by overlap + count changes.

    mean coverage = n_patches * patch_area / 4pi, so
    area_ratio = coverage_ratio / count_ratio.  If a paper reports a
    huge overlap drop with only a modest count drop, this exposes that
    either the patches also shrank or 'overlap' is not the global
    redundant share (e.g. it is a polar-region figure).
    """
    cov_ratio = (
        mean_coverage_from_redundant(redundant_after)
        / mean_coverage_from_redundant(redundant_before)
    )
    return cov_ratio / patch_count_ratio


def attention_pair_ratio(patch_count_ratio: float) -> float:
    """Self-attention pair count scales with the square of patch count."""
    return patch_count_ratio ** 2
