"""Forecast-overlap KV restore for tool-calling agents (ToolKV-style).

ToolKV (arXiv:2612.27994) targets programmatic tool-calling agents:
inference alternates with long, variable tool waits, and the reusable
KV cache either squats in GPU memory (blocking other requests) or is
offloaded and must be restored before the next turn.  ToolKV uses the
evolving tool program to forecast when the cache will be needed again
and the appended suffix tokens to decide how much restoration can
overlap computation, then restores in two stages -- partial bulk
prefetch during tool execution, layerwise transfer during suffix
prefill.  Reported: mean model-serving time down 34.1-47.9% vs
Continuum across four arrival rates (vLLM + LMCache).

This module isolates the scheduling mechanism in a discrete-event
simulation with known ground truth.  Jobs arrive Poisson, run several
turns; each turn is suffix prefill + decode on one of C compute slots,
then a lognormal tool wait.  KV size grows per turn; restoring it
takes kv / bandwidth.  Policies compared on identical job streams
(common random numbers):

* ``retain``   -- KV stays in GPU memory through the tool wait;
* ``offload``  -- KV freed immediately, restored serially on return;
* ``forecast`` -- offload, but bulk-prefetch a fraction ``bulk_frac``
  timed by a noisy forecast of the tool wait, the remainder
  layerwise-overlapped with suffix prefill;
* ``forecast_update`` -- same, but the forecast is revised halfway
  (program progress) with halved error before prefetch starts;
* ``oracle``   -- forecast with zero error (upper bound of timing).

GPU memory is a hard cap: retained/prefetched KV and running turns
compete for it, so retaining is free for the owner and expensive for
everyone else.  Measured: mean/p95 model-serving time per turn
(ready -> compute end, tool wait excluded), job latency, throughput,
memory occupancy, queue wait, exposed (non-overlapped) restore time,
and wasted prefetch residency (memory held idle because the tool ran
longer than forecast).

Pure Python, no dependencies.  This is a mechanism model, not a
serving system: no batching dynamics, no bandwidth contention between
concurrent transfers, no recompute alternative.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Turn:
    decode: float        # decode time on a compute slot
    suffix_prefill: float  # prefill time for appended tool-result tokens
    kv: float            # KV size (memory units) at this turn
    tool_wait: float     # wait after this turn (0 on the last)
    forecast_noise: float  # lognormal multiplier noise for the forecast
    update_noise: float    # noise for the mid-wait forecast revision


@dataclass(frozen=True)
class Job:
    arrival: float
    turns: tuple[Turn, ...]


def make_jobs(
    n_jobs: int = 240,
    arrival_rate: float = 0.9,
    turns: int = 6,
    decode_mean: float = 1.0,
    suffix_mean: float = 0.35,
    kv_start: float = 6.0,
    kv_growth: float = 0.8,
    tool_median: float = 6.0,
    tool_spread: float = 0.8,
    forecast_sigma: float = 0.5,
    seed: int = 11,
) -> list[Job]:
    """Synthetic agent jobs; identical streams across policies."""
    rng = random.Random(seed)
    jobs: list[Job] = []
    t = 0.0
    for _ in range(n_jobs):
        t += rng.expovariate(arrival_rate)
        job_turns = []
        for i in range(turns):
            job_turns.append(
                Turn(
                    decode=decode_mean * math.exp(rng.gauss(0.0, 0.25)),
                    suffix_prefill=suffix_mean * math.exp(rng.gauss(0.0, 0.4)),
                    kv=kv_start + kv_growth * i,
                    tool_wait=(
                        tool_median * math.exp(rng.gauss(0.0, tool_spread))
                        if i < turns - 1
                        else 0.0
                    ),
                    forecast_noise=math.exp(rng.gauss(0.0, forecast_sigma)),
                    update_noise=math.exp(rng.gauss(0.0, forecast_sigma / 2)),
                )
            )
        jobs.append(Job(t, tuple(job_turns)))
    return jobs


@dataclass
class Metrics:
    policy: str
    mean_serving: float = 0.0    # ready -> compute end, per turn
    p95_serving: float = 0.0
    mean_job_latency: float = 0.0
    throughput: float = 0.0      # jobs per time unit (makespan based)
    mean_queue: float = 0.0      # ready -> admitted, per turn
    mean_exposed_restore: float = 0.0  # non-overlapped restore per return
    mem_occupancy: float = 0.0   # time-averaged fraction of cap used
    idle_prefetch: float = 0.0   # memory-time held by early prefetch / job
    evictions: float = 0.0       # retained/prefetched KV evicted per job
    blocked_turns: float = 0.0   # fraction of turns that queued > 0


@dataclass
class _State:
    job: int
    turn: int = 0
    ready_at: float = 0.0
    held_kv: float = 0.0         # KV bytes currently resident
    restored_frac: float = 1.0   # fraction of KV resident at ready time
    tool_start: float = 0.0
    tool_end: float = 0.0
    prefetch_start: float = -1.0
    prefetch_done_at: float = -1.0
    prefetch_token: int = 0
    pending_prefetch: bool = False
    evicted: bool = False
    waiting_tool: bool = False
    admitted_at: float = 0.0


def exposed_restore(restore: float, suffix_prefill: float, overlapped: bool) -> float:
    """Restore time that cannot hide behind suffix prefill.

    Serial restore exposes all of it; layerwise restore pipelines
    against prefill, so the turn pays max(prefill, restore) instead of
    prefill + restore -- exposed = max(0, restore - prefill).
    """
    if restore <= 0:
        return 0.0
    if not overlapped:
        return restore
    return max(0.0, restore - suffix_prefill)


def implied_exposed_share(reduction: float, eliminated: float = 1.0) -> float:
    """Invert a serving-time reduction into a baseline cost share.

    If a policy eliminates fraction ``eliminated`` of the exposed
    restore+queue cost and total serving time falls by ``reduction``,
    that cost was ``reduction / eliminated`` of baseline serving time.
    """
    if eliminated <= 0:
        raise ValueError("eliminated must be positive")
    return reduction / eliminated


def simulate(
    jobs: list[Job],
    policy: str = "forecast",
    memory_cap: float = 160.0,
    compute_slots: int = 16,
    bandwidth: float = 6.0,      # KV units per time unit
    bulk_frac: float = 0.7,
    workspace: float = 2.0,      # extra memory while computing
) -> Metrics:
    """Discrete-event run of one placement policy on a job stream."""
    if policy not in ("retain", "offload", "forecast", "forecast_update", "oracle"):
        raise ValueError(f"unknown policy {policy!r}")
    states = [_State(job=i) for i in range(len(jobs))]
    events: list[tuple[float, int, str, int, int]] = []
    seq = 0

    def push(when: float, kind: str, job: int, token: int = 0) -> None:
        nonlocal seq
        heapq.heappush(events, (when, seq, kind, job, token))
        seq += 1

    for i, job in enumerate(jobs):
        push(job.arrival, "arrival", i)

    mem_used = 0.0
    mem_area = 0.0
    last_t = 0.0
    running = 0
    ready_queue: list[int] = []       # job ids waiting for admission
    pending_prefetch: list[int] = []  # job ids whose prefetch awaits memory
    serving: list[float] = []
    queue_waits: list[float] = []
    exposed: list[float] = []
    job_latency: list[float] = []
    idle_prefetch_total = 0.0
    nonlocal_evictions = [0]
    makespan = 0.0

    def try_admit(now: float) -> None:
        nonlocal mem_used, running
        admitted = True
        while admitted and running < compute_slots:
            admitted = False
            for jid in list(ready_queue):
                if running >= compute_slots:
                    break
                st = states[jid]
                turn = jobs[jid].turns[st.turn]
                need = (turn.kv - st.held_kv) + workspace
                if mem_used + need <= memory_cap + 1e-9:
                    ready_queue.remove(jid)
                    mem_used += need
                    st.held_kv = turn.kv
                    st.admitted_at = now
                    running += 1
                    admitted = True
                    restore = (1.0 - st.restored_frac) * turn.kv / bandwidth
                    overlap = policy in ("forecast", "forecast_update", "oracle")
                    exp = exposed_restore(restore, turn.suffix_prefill, overlap)
                    if st.turn > 0:
                        exposed.append(exp)
                    duration = turn.suffix_prefill + turn.decode + exp
                    push(now + duration, "compute_end", jid)
        # Memory-pressure eviction: if nobody could be admitted, evict
        # the waiting-tool KV whose return is furthest away (it becomes
        # an offloaded cache that must restore serially / re-prefetch).
        # Without this, retain deadlocks: every byte held by waiters,
        # no slot can start.  Real systems evict under pressure too.
        nonlocal_evictions[0] += evict_for_admission(now)

    def evict_for_admission(now: float) -> int:
        nonlocal mem_used
        if not ready_queue or running >= compute_slots:
            return 0
        # only evict if the head cannot fit
        head = states[ready_queue[0]]
        hturn = jobs[ready_queue[0]].turns[head.turn]
        if mem_used + (hturn.kv - head.held_kv) + workspace <= memory_cap + 1e-9:
            return 0
        candidates = [states[i] for i in range(len(jobs))
                      if states[i].waiting_tool and states[i].held_kv > 0]
        if not candidates:
            return 0
        victim = max(candidates, key=lambda s: s.tool_end)
        mem_used -= victim.held_kv
        victim.held_kv = 0.0
        victim.evicted = True
        victim.prefetch_start = -1.0
        victim.prefetch_done_at = -1.0
        return 1

    def try_prefetch(now: float) -> None:
        nonlocal mem_used
        for jid in list(pending_prefetch):
            st = states[jid]
            turn = jobs[jid].turns[st.turn]  # turn that just finished
            amount = bulk_frac * turn.kv
            if st.held_kv > 0:
                pending_prefetch.remove(jid); st.pending_prefetch = False
            elif mem_used + amount <= memory_cap + 1e-9:
                pending_prefetch.remove(jid)
                st.pending_prefetch = False
                mem_used += amount
                st.held_kv = amount
                st.prefetch_start = now
                st.prefetch_done_at = now + amount / bandwidth
                push(st.prefetch_done_at, "prefetch_done", jid, st.prefetch_token)

    while events:
        now, _, kind, jid, token = heapq.heappop(events)
        mem_area += mem_used * (now - last_t)
        last_t = now
        st = states[jid]
        job = jobs[jid]

        if kind == "arrival":
            st.ready_at = now
            st.restored_frac = 1.0  # first turn: nothing to restore
            ready_queue.append(jid)
            try_admit(now)

        elif kind == "compute_end":
            turn = job.turns[st.turn]
            running -= 1
            mem_used -= workspace
            serving.append(now - st.ready_at)
            queue_waits.append(st.admitted_at - st.ready_at)
            if st.turn == len(job.turns) - 1:
                mem_used -= st.held_kv
                st.held_kv = 0.0
                job_latency.append(now - job.arrival)
                makespan = max(makespan, now)
            else:
                st.waiting_tool = True
                st.evicted = False
                st.tool_start = now
                st.tool_end = now + turn.tool_wait
                st.turn += 1
                push(st.tool_end, "tool_end", jid)
                if policy == "retain":
                    pass  # KV stays resident, held_kv unchanged
                else:
                    mem_used -= st.held_kv
                    st.held_kv = 0.0
                    st.restored_frac = 0.0
                    st.prefetch_start = -1.0
                    st.prefetch_done_at = -1.0
                    if policy != "offload":
                        if policy == "oracle":
                            predicted = turn.tool_wait
                        else:
                            predicted = turn.tool_wait * turn.forecast_noise
                        bulk_time = bulk_frac * turn.kv / bandwidth
                        start = now + max(0.0, predicted - bulk_time)
                        st.prefetch_token += 1
                        push(start, "prefetch_start", jid, st.prefetch_token)
                        if policy == "forecast_update":
                            push(now + 0.5 * predicted, "forecast_update",
                                 jid, st.prefetch_token)
            try_admit(now)
            try_prefetch(now)

        elif kind == "forecast_update":
            if (token != st.prefetch_token or st.prefetch_start >= 0
                    or st.pending_prefetch or st.held_kv > 0):
                continue
            prev_turn = job.turns[st.turn - 1]
            elapsed = now - st.tool_start
            remaining_true = max(0.0, st.tool_end - now)
            predicted_total = elapsed + remaining_true * prev_turn.update_noise
            bulk_time = bulk_frac * prev_turn.kv / bandwidth
            start = st.tool_start + max(0.0, predicted_total - bulk_time)
            st.prefetch_token += 1
            push(max(now, start), "prefetch_start", jid, st.prefetch_token)

        elif kind == "prefetch_start":
            if (token != st.prefetch_token or now >= st.tool_end
                    or st.prefetch_start >= 0 or st.held_kv > 0):
                continue
            st.pending_prefetch = True
            if jid not in pending_prefetch:
                pending_prefetch.append(jid)
            try_prefetch(now)

        elif kind == "prefetch_done":
            pass  # residency already accounted; fraction set at tool_end

        elif kind == "tool_end":
            prev_turn = job.turns[st.turn - 1]
            turn = job.turns[st.turn]
            st.waiting_tool = False
            if st.evicted:
                st.restored_frac = 0.0
            elif policy == "retain":
                st.restored_frac = 1.0
            elif policy == "offload":
                st.restored_frac = 0.0
            else:
                if st.pending_prefetch:
                    st.pending_prefetch = False
                    if jid in pending_prefetch:
                        pending_prefetch.remove(jid)
                    st.restored_frac = 0.0
                elif st.prefetch_start >= 0:
                    done_by = min(now, st.prefetch_done_at)
                    transferred = max(0.0, (done_by - st.prefetch_start)) * bandwidth
                    st.restored_frac = min(1.0, transferred / turn.kv)
                    # memory held idle between prefetch completion and return
                    idle = max(0.0, now - st.prefetch_done_at)
                    idle_prefetch_total += idle * st.held_kv
                else:
                    st.restored_frac = 0.0
            st.ready_at = now
            ready_queue.append(jid)
            try_admit(now)
            try_prefetch(now)

    serving_sorted = sorted(serving)
    p95 = serving_sorted[min(len(serving_sorted) - 1,
                              int(0.95 * len(serving_sorted)))] if serving else 0.0
    return Metrics(
        policy=policy,
        mean_serving=sum(serving) / len(serving) if serving else 0.0,
        p95_serving=p95,
        mean_job_latency=sum(job_latency) / len(job_latency) if job_latency else 0.0,
        throughput=len(jobs) / makespan if makespan else 0.0,
        mean_queue=sum(queue_waits) / len(queue_waits) if queue_waits else 0.0,
        mean_exposed_restore=sum(exposed) / len(exposed) if exposed else 0.0,
        mem_occupancy=mem_area / (memory_cap * makespan) if makespan else 0.0,
        idle_prefetch=idle_prefetch_total / len(jobs) if jobs else 0.0,
        evictions=nonlocal_evictions[0] / len(jobs) if jobs else 0.0,
        blocked_turns=(sum(1 for q in queue_waits if q > 1e-9) / len(queue_waits)
                       if queue_waits else 0.0),
    )


def compare_policies(jobs: list[Job], **kwargs) -> dict[str, Metrics]:
    return {
        p: simulate(jobs, policy=p, **kwargs)
        for p in ("retain", "offload", "forecast", "forecast_update", "oracle")
    }
