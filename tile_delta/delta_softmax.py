"""Key-selective erasure of full attention (Delta-Softmax-style).

Delta-Softmax Attention (arXiv:2612.20844) makes full softmax attention
erasable: a thresholded cosine kernel decays an old KV entry only when a
later key is similar to it (orthogonal keys decay by exactly zero), and
page-aligned erasure plus Survival-Time RoPE turn that soft decay into
physical page removal.  Reported: a frozen Qwen3.5-9B adapted with 0.38%
of parameters beats full memory on LongBench v2 (54.87% vs 53.28% in a
fixed 2048 MB pool) while shrinking 262K-token state 12.0x at 0.0 B/tok
marginal cost.

This module isolates the mechanism on synthetic fact streams with ground
truth.  Entities have unit keys (some in near-duplicate "twin" pairs);
the stream writes persistent facts once, overwrites state facts many
times, opens and closes drafts, and interleaves novel filler that is
never overwritten and never queried.  Strategies on identical streams:

* ``append``       -- keep everything (full memory);
* ``age_decay``    -- attention weight exp(-lam * age), physical removal
  once the weight falls below eps (content-blind);
* ``sliding``      -- keep only the last W tokens;
* ``delta_token``  -- survival s *= exp(-kappa * max(0, cos - tau)) at
  every later write; remove tokens with s < eps;
* ``delta_page``   -- same survival, but a page of P consecutive tokens
  is removed only when every token in it is dead (page-aligned);
* ``oracle``       -- keep only the latest write of each queried entity.

Measured: persistent-fact recall, latest-value accuracy, stale attention
mass on superseded writes, live tokens/pages, and the marginal bytes per
token implied by the live fraction.  Closed forms cover survival after m
overwrites, false erasure of a persistent fact by unrelated writes in
dimension d, and the inversion of the published 12.0x / 0.0 B/tok numbers.

Pure Python, no dependencies.  This is a mechanism model, not a trained
model: keys are prototypes, values are signs, and "attention" is a
softmax over cosine similarities with a survival multiplier.
"""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass

STRATEGIES = ("append", "age_decay", "sliding", "delta_token",
              "delta_page", "oracle")


@dataclass(frozen=True)
class StreamConfig:
    n_tokens: int = 4000
    dim: int = 32
    n_persistent: int = 40      # written once, early, queried at the end
    n_state: int = 40           # overwritten repeatedly, latest queried
    n_draft: int = 40           # opened, later closed (same key, value 0)
    twin_frac: float = 0.5      # fraction of entities in twin pairs
    twin_cos: float = 0.94      # cosine inside a twin pair
    filler_frac: float = 0.35   # novel, never overwritten, never queried
    draft_frac: float = 0.15    # share of non-filler writes that are drafts
    beta: float = 20.0          # attention inverse temperature on cosine


@dataclass(frozen=True)
class Entry:
    entity: int
    value: float     # +1 / -1, or 0 for a draft-close marker
    kind: str        # persistent / state / draft / filler
    pos: int


@dataclass
class Stream:
    entries: list[Entry]
    keys: list[list[float]]          # unit key per entity id
    cos: list[list[float]]           # entity-entity cosine matrix
    persistent: list[int]            # entity ids queried for recall
    state: list[int]                 # entity ids queried for latest value
    latest_value: dict[int, float]
    persistent_value: dict[int, float]
    filler_cos: dict[int, list[float]]  # filler id -> cos to each real entity


def _unit(rng: random.Random, dim: int) -> list[float]:
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _twin(rng: random.Random, base: list[float], rho: float) -> list[float]:
    """Unit vector with cosine exactly rho to base."""
    dim = len(base)
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    proj = sum(a * b for a, b in zip(v, base))
    v = [a - proj * b for a, b in zip(v, base)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    s = math.sqrt(max(0.0, 1.0 - rho * rho))
    return [rho * b + s * a / n for a, b in zip(v, base)]


def generate_stream(cfg: StreamConfig, seed: int,
                    clustered: bool = False) -> Stream:
    rng = random.Random(seed)
    n_ent = cfg.n_persistent + cfg.n_state + cfg.n_draft
    keys: list[list[float]] = []
    n_twin_pairs = int(cfg.twin_frac * n_ent) // 2
    for i in range(n_twin_pairs):
        base = _unit(rng, cfg.dim)
        keys.append(base)
        keys.append(_twin(rng, base, cfg.twin_cos))
    while len(keys) < n_ent:
        keys.append(_unit(rng, cfg.dim))
    persistent = list(range(cfg.n_persistent))
    state = list(range(cfg.n_persistent, cfg.n_persistent + cfg.n_state))
    draft = list(range(cfg.n_persistent + cfg.n_state, n_ent))
    # Filler entities get fresh ids beyond n_ent.  Only their cosines to
    # real entities matter; those are sampled ~ N(0, 1/dim), the exact
    # marginal for random unit keys (cross-correlations ignored).
    filler_cos: dict[int, list[float]] = {}
    sigma = 1.0 / math.sqrt(cfg.dim)

    entries: list[Entry] = []
    persistent_value: dict[int, float] = {}
    latest_value: dict[int, float] = {}
    # Persistent facts land in the first 5% of the stream.
    early = max(cfg.n_persistent, int(0.05 * cfg.n_tokens))
    slots = sorted(rng.sample(range(early), cfg.n_persistent))
    slot_set = {s: persistent[i] for i, s in enumerate(slots)}
    open_drafts: list[int] = []
    next_filler = n_ent
    state_value = {e: rng.choice((-1.0, 1.0)) for e in state}
    for pos in range(cfg.n_tokens):
        if pos in slot_set:
            e = slot_set[pos]
            v = rng.choice((-1.0, 1.0))
            persistent_value[e] = v
            entries.append(Entry(e, v, "persistent", pos))
            continue
        r = rng.random()
        if r < cfg.filler_frac:
            e = next_filler
            next_filler += 1
            filler_cos[e] = [rng.gauss(0.0, sigma) for _ in range(n_ent)]
            entries.append(Entry(e, rng.choice((-1.0, 1.0)), "filler", pos))
        elif r < cfg.filler_frac + cfg.draft_frac and draft:
            if open_drafts and rng.random() < 0.5:
                e = open_drafts.pop(rng.randrange(len(open_drafts)))
                entries.append(Entry(e, 0.0, "draft", pos))  # close marker
            else:
                e = rng.choice(draft)
                if e not in open_drafts:
                    open_drafts.append(e)
                entries.append(Entry(e, rng.choice((-1.0, 1.0)), "draft", pos))
        else:
            e = rng.choice(state)
            if rng.random() < 0.7:      # overwrites usually flip the value
                state_value[e] = -state_value[e]
            latest_value[e] = state_value[e]
            entries.append(Entry(e, state_value[e], "state", pos))
    if clustered:
        # Placement experiment: churn (state/draft) tokens occupy their own
        # region instead of interleaving with persistent/filler tokens, so
        # dead tokens share pages.  Within-kind order is preserved.
        rank = {"persistent": 0, "filler": 1, "draft": 2, "state": 3}
        entries = sorted(entries, key=lambda e: rank[e.kind])
        entries = [Entry(e.entity, e.value, e.kind, i)
                   for i, e in enumerate(entries)]
    cos = [[0.0] * n_ent for _ in range(n_ent)]
    for i in range(n_ent):
        cos[i][i] = 1.0
        for j in range(i + 1, n_ent):
            c = sum(a * b for a, b in zip(keys[i], keys[j]))
            cos[i][j] = cos[j][i] = c
    return Stream(entries, keys, cos, persistent, state,
                  latest_value, persistent_value, filler_cos)


# ---------------------------------------------------------------- survival

def hinge(cos: float, tau: float) -> float:
    return max(0.0, cos - tau)


def survival_after(cos: float, tau: float, kappa: float, m: int) -> float:
    """Survival of an entry after m later writes with the given cosine."""
    return math.exp(-kappa * hinge(cos, tau) * m)


def overwrites_to_kill(cos: float, tau: float, kappa: float,
                       eps: float = 0.01) -> float:
    """Later writes needed to push survival below eps (inf if cos <= tau)."""
    h = hinge(cos, tau)
    if h <= 0.0 or kappa <= 0.0:
        return math.inf
    return math.log(1.0 / eps) / (kappa * h)


def entry_survivals(stream: Stream, tau: float, kappa: float) -> list[float]:
    """Final survival of every entry under key-selective erasure.

    Reverse scan: later-write counts per real entity plus the accumulated
    hinge mass of later filler writes.  Filler-filler erasure is ignored
    (cosines ~ N(0, 1/dim) almost never clear a high tau).
    """
    n_ent = len(stream.keys)
    neighbours: list[list[tuple[int, float]]] = []
    for i in range(n_ent):
        row = stream.cos[i]
        neighbours.append([(j, row[j] - tau) for j in range(n_ent)
                           if row[j] > tau])
    later = [0] * n_ent
    filler_hinge = [0.0] * n_ent
    out = [0.0] * len(stream.entries)
    for idx in range(len(stream.entries) - 1, -1, -1):
        e = stream.entries[idx]
        if e.entity < n_ent:
            exponent = filler_hinge[e.entity] + sum(
                h * later[j] for j, h in neighbours[e.entity])
            out[idx] = math.exp(-kappa * exponent)
            later[e.entity] += 1
        else:
            cosines = stream.filler_cos[e.entity]
            exponent = sum((c - tau) * later[j]
                           for j, c in enumerate(cosines) if c > tau)
            out[idx] = math.exp(-kappa * exponent)
            for j, c in enumerate(cosines):
                if c > tau:
                    filler_hinge[j] += c - tau
    return out


def false_erasure_rate(dim: int, tau: float, kappa: float) -> float:
    """Expected log-survival loss per unrelated write, E[(cos - tau)+].

    Cosine of two random unit vectors in dim d is ~ N(0, 1/d); the
    expectation is integrated numerically.  Multiply by kappa and by the
    number of unrelated writes for the total exponent.
    """
    sigma = 1.0 / math.sqrt(dim)
    # Simpson integration over [tau, tau + 8 sigma].
    lo, hi, steps = tau, min(1.0, tau + 8.0 * sigma), 400
    if hi <= lo:
        return 0.0
    h = (hi - lo) / steps
    total = 0.0
    for i in range(steps + 1):
        x = lo + i * h
        pdf = math.exp(-0.5 * (x / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
        w = 1 if i in (0, steps) else (4 if i % 2 else 2)
        total += w * (x - tau) * pdf
    return kappa * total * h / 3.0


def capacity_writes(dim: int, tau: float, kappa: float,
                    floor: float = 0.5) -> float:
    """Unrelated writes before a persistent fact's survival hits floor."""
    rate = false_erasure_rate(dim, tau, kappa)
    if rate <= 0.0:
        return math.inf
    return math.log(1.0 / floor) / rate


# ---------------------------------------------------------------- evaluate

@dataclass
class Metrics:
    strategy: str
    persistent_recall: float   # fraction answered with the right sign
    latest_accuracy: float     # fraction of state entities at latest value
    stale_mass: float          # attention mass on superseded writes
    live_tokens: float
    live_frac: float
    persistent_survival: float  # mean weight of the persistent entries


def evaluate(stream: Stream, cfg: StreamConfig, strategy: str,
             kappa: float = 20.0, tau: float = 0.9, lam: float = 0.002,
             window: int = 1000, page: int = 64,
             eps: float = 0.01) -> Metrics:
    entries = stream.entries
    n = len(entries)
    surv = entry_survivals(stream, tau, kappa)
    weights = [0.0] * n
    live = [False] * n
    if strategy == "append":
        weights = [1.0] * n
        live = [True] * n
    elif strategy == "age_decay":
        for i, e in enumerate(entries):
            w = math.exp(-lam * (n - 1 - e.pos))
            weights[i] = w
            live[i] = w >= eps
    elif strategy == "sliding":
        for i, e in enumerate(entries):
            live[i] = e.pos >= n - window
            weights[i] = 1.0 if live[i] else 0.0
    elif strategy == "delta_token":
        for i in range(n):
            weights[i] = surv[i]
            live[i] = surv[i] >= eps
    elif strategy == "delta_page":
        for start in range(0, n, page):
            chunk = range(start, min(start + page, n))
            page_live = any(surv[i] >= eps for i in chunk)
            for i in chunk:
                live[i] = page_live
                # Inside a live page the soft survival still applies.
                weights[i] = surv[i] if page_live else 0.0
    elif strategy == "oracle":
        latest_pos: dict[int, int] = {}
        for i, e in enumerate(entries):
            if e.kind in ("persistent", "state"):
                latest_pos[e.entity] = i
        for i in latest_pos.values():
            live[i] = True
            weights[i] = 1.0
    else:
        raise ValueError(strategy)

    # Aggregate weights per entity once; queries then run over entities.
    agg_w: dict[int, float] = {}
    agg_s: dict[int, float] = {}
    agg_stale: dict[int, float] = {}
    for i, e in enumerate(entries):
        if weights[i] <= 0.0:
            continue
        agg_w[e.entity] = agg_w.get(e.entity, 0.0) + weights[i]
        agg_s[e.entity] = agg_s.get(e.entity, 0.0) + weights[i] * e.value
        if e.kind == "state" and e.value != stream.latest_value.get(e.entity, 0.0):
            agg_stale[e.entity] = agg_stale.get(e.entity, 0.0) + weights[i]
    n_ent = len(stream.keys)

    def answer(entity: int) -> tuple[float, float]:
        """(signed read-out, stale mass) for a query on entity."""
        num = den = stale = 0.0
        row = stream.cos[entity]
        for ent, w in agg_w.items():
            c = row[ent] if ent < n_ent else stream.filler_cos[ent][entity]
            a = math.exp(cfg.beta * (c - 1.0))
            if a < 1e-12:
                continue
            den += a * w
            num += a * agg_s[ent]
            if ent == entity:
                stale += a * agg_stale.get(ent, 0.0)
        if den == 0.0:
            return 0.0, 0.0
        return num / den, stale / den

    rec = [answer(e)[0] * stream.persistent_value[e] > 0
           for e in stream.persistent]
    lat, stale = [], []
    for e in stream.state:
        if e not in stream.latest_value:
            continue
        val, st = answer(e)
        lat.append(val * stream.latest_value[e] > 0)
        stale.append(st)
    pers_w = [weights[i] for i, e in enumerate(entries)
              if e.kind == "persistent"]
    live_tokens = sum(live)
    return Metrics(
        strategy=strategy,
        persistent_recall=sum(rec) / len(rec) if rec else 0.0,
        latest_accuracy=sum(lat) / len(lat) if lat else 0.0,
        stale_mass=sum(stale) / len(stale) if stale else 0.0,
        live_tokens=float(live_tokens),
        live_frac=live_tokens / n if n else 0.0,
        persistent_survival=sum(pers_w) / len(pers_w) if pers_w else 0.0,
    )


def run_many(cfg: StreamConfig, seeds: range, clustered: bool = False,
             **kw) -> dict[str, Metrics]:
    """Average metrics per strategy over seeds (same streams for all)."""
    acc: dict[str, list[Metrics]] = {s: [] for s in STRATEGIES}
    for seed in seeds:
        stream = generate_stream(cfg, seed, clustered=clustered)
        for s in STRATEGIES:
            acc[s].append(evaluate(stream, cfg, s, **kw))
    out = {}
    for s, ms in acc.items():
        k = len(ms)
        out[s] = Metrics(
            strategy=s,
            persistent_recall=sum(m.persistent_recall for m in ms) / k,
            latest_accuracy=sum(m.latest_accuracy for m in ms) / k,
            stale_mass=sum(m.stale_mass for m in ms) / k,
            live_tokens=sum(m.live_tokens for m in ms) / k,
            live_frac=sum(m.live_frac for m in ms) / k,
            persistent_survival=sum(m.persistent_survival for m in ms) / k,
        )
    return out


# ---------------------------------------------------------------- inversion

def implied_live_frac(shrink: float) -> float:
    """State shrink factor -> fraction of tokens still resident."""
    return 1.0 / shrink


def implied_overwritten_frac(shrink: float, filler_frac: float) -> float:
    """Share of non-filler tokens that must be erasable for a shrink.

    Novel filler is never overwritten, so key-selective erasure cannot
    remove it: live_frac >= filler_frac, and the erasable part must
    shrink to (1/shrink - filler) / (1 - filler) of itself.
    """
    live = implied_live_frac(shrink)
    if filler_frac >= live:
        return math.inf
    return 1.0 - (live - filler_frac) / (1.0 - filler_frac)


def marginal_bytes_per_token(live_frac: float, bytes_per_token: float) -> float:
    return live_frac * bytes_per_token
