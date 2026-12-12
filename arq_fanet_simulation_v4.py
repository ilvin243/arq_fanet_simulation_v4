"""
arq_fanet_simulation_v4.py
==========================
Event-driven link-level simulation of ARQ schemes for a paced video stream
over a FANET link with burst losses and a time-varying round-trip time (RTT).

Version 4 differs from version 3 in three points, introduced so that lost
frames really compete for retransmission:
  * the source is paced: one frame every `frame_interval` slots;
  * the channel is a two-state (Gilbert-Elliott) burst channel: short link
    breaks during which almost every packet and ACK is lost;
  * the frame deadline is counted from the generation of the frame.

Schemes (all on the same engine, same channel, same metrics):
    Stop-and-Wait          W = 1, fixed timeout
    Go-Back-N              window W, fixed timeout, cumulative ACK
    Selective Repeat       window W, fixed timeout
    SR-HARQ                Selective Repeat + HARQ-IR soft combining
    DT-ERT                 Selective Repeat + adaptive timeout (Eqs. 1-3)
    DT-ERT + priority      + scheduler of Eqs. (11)-(12), limits of Eq. (13),
                             deadline-aware dropping
    Joint (proposed)       DT-ERT + priority + HARQ-IR

Model
-----
* One frame per packet, one transmission per slot, at most W unacknowledged
  frames in flight. Retransmissions are served before new frames.
* One-way delay d(t) = Tp * (1 + A sin(2 pi t / P + phi)) + Exp(jitter);
  RTT = 1 + d_forward + d_backward.
* Channel state: good (packet error rate per_good) or bad (per_bad), with
  exponentially distributed sojourn times; the mean bad period is
  `burst_len` slots and the share of bad time is chosen so that the average
  packet error rate equals `per`. With burst_len = 0 losses are independent.
  ACKs are lost with probability ack_per in the good state and per_bad in
  the bad state. Feedback is ACK-only; loss is detected by timeout. ACKs echo
  the index of the transmission they acknowledge (unambiguous RTT samples).
* HARQ-IR: the receiver keeps all copies; with PER(gamma) = exp(-k gamma)
  the decoding attempt after m copies fails with probability p_1 ... p_m
  (Eqs. 9-10), p_i being the error rate at the time of the i-th copy.
* In the prioritised schemes Eq. (12) ranks all frames that wait for the
  transmitter: lost frames and new frames not yet sent (schedule_new).
* frame_interval = 0 gives a saturated source with the lifetime counted from
  the first transmission (used for the validation of the analytical model).
* A frame is decodable if it and all frames it depends on (the I-frame and
  the preceding P-frames of its GOP) arrived before their deadlines.
"""

import bisect
import heapq
import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================================================================
# 1. CONFIGURATION
# =========================================================================

TYPE_WEIGHT = {"I": 3.0, "P": 2.0, "B": 1.0}
N_MAX = {"I": 5, "P": 3, "B": 1}             # Eq. (13)


@dataclass(frozen=True)
class SimConfig:
    num_packets:    int   = 3000
    frame_interval: float = 1.5      # slots between frames (0 = saturated source)
    per:            float = 0.15     # average data packet error rate p
    per_good:       float = 0.05     # packet error rate in the good state
    per_bad:        float = 0.90     # packet error rate in the bad state (link break)
    burst_len:      float = 12.0     # mean duration of a link break, slots (0 = independent losses)
    ack_per:        float = 0.05     # ACK error rate p_a (good state)
    tp:             float = 5.0      # nominal one-way delay, slots
    rtt_amp:        float = 0.6      # relative amplitude A of the delay variation
    rtt_period:     float = 2000.0   # period P of the delay variation, slots
    jitter:         float = 0.5      # mean one-way queueing jitter, slots
    fixed_timeout:  float = 20.0     # slots
    window:         int   = 16
    max_retx:       int   = 2        # uniform limit of non-prioritised schemes
    lifetime:       float = 100.0    # frame lifetime D, slots
    gop:            int   = 15
    ewma_alpha:     float = 1.0 / 8.0
    ewma_beta:      float = 1.0 / 4.0
    w_type:         float = 0.5      # alpha of Eq. (11)
    w_urgency:      float = 0.3      # beta  of Eq. (11)
    w_impact:       float = 0.2      # gamma of Eq. (11)
    eps:            float = 10.0     # epsilon of Eq. (11), slots
    fifo_order:     bool  = False    # ablation: keep Eq. (13) and deadlines, retransmit oldest first
    schedule_new:   bool  = True     # Eq. (12) ranks waiting new frames together with lost frames
    uniform_caps:   bool  = False    # ablation: scheduler uses the uniform limit instead of Eq. (13)
    psnr_ok:        float = 42.0     # PSNR of a decodable frame, dB
    psnr_conceal:   float = 22.0     # PSNR of a concealed frame, dB
    seed:           int   = 42
    num_runs:       int   = 30


# =========================================================================
# 2. VIDEO SEQUENCE
# =========================================================================

def generate_video_frames(n, gop=15):
    """Synthetic H.264-style frame-type sequence, I : P : B = 1 : 7 : 7."""
    frames = []
    while len(frames) < n:
        frames.append("I")
        pattern = ["P", "P", "B", "B"]
        for _ in range(gop - 1):
            frames.append(pattern[len(frames) % len(pattern)])
    return frames[:n]


def loss_impact(frames, gop):
    """Number of later frames in the GOP that cannot be decoded without f."""
    n = len(frames)
    impact = [0] * n
    for i, ft in enumerate(frames):
        if ft != "B":
            impact[i] = min(n, (i // gop + 1) * gop) - i - 1
    return impact


def decodable(frames, on_time, gop):
    """A frame is decodable if it and its reference chain arrived on time."""
    n = len(frames)
    dec = np.zeros(n, dtype=bool)
    for g in range(0, n, gop):
        chain_ok = True
        for i in range(g, min(g + gop, n)):
            if frames[i] == "B":
                dec[i] = chain_ok and on_time[i]
            else:
                chain_ok = chain_ok and on_time[i]
                dec[i] = chain_ok
    return dec


# =========================================================================
# 3. CHANNEL
# =========================================================================

class Channel:
    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self.phase = rng.uniform(0.0, 2.0 * math.pi)
        self.bursty = cfg.burst_len > 0
        if self.bursty:
            share_bad = (cfg.per - cfg.per_good) / (cfg.per_bad - cfg.per_good)
            share_bad = min(max(share_bad, 1e-6), 0.95)
            self.mean_bad = cfg.burst_len
            self.mean_good = cfg.burst_len * (1.0 - share_bad) / share_bad
            self.switch = [0.0]                      # state changes; state is good on [switch[0], switch[1])
            self.first_bad = rng.random() < share_bad

    def _bad(self, t):
        if not self.bursty:
            return False
        while self.switch[-1] <= t:
            k = len(self.switch) - 1                 # index of the interval being closed
            bad = (k % 2 == 0) == self.first_bad
            self.switch.append(self.switch[-1] + self.rng.exponential(self.mean_bad if bad else self.mean_good))
        k = bisect.bisect_right(self.switch, t) - 1
        return (k % 2 == 0) == self.first_bad

    def per(self, t):
        if not self.bursty:
            return self.cfg.per
        return self.cfg.per_bad if self._bad(t) else self.cfg.per_good

    def one_way(self, t):
        c = self.cfg
        d = c.tp * (1.0 + c.rtt_amp * math.sin(2.0 * math.pi * t / c.rtt_period + self.phase))
        if c.jitter > 0:
            d += self.rng.exponential(c.jitter)
        return d

    def ack_ok(self, t):
        loss = self.cfg.per_bad if self._bad(t) else self.cfg.ack_per
        return self.rng.random() > loss


# =========================================================================
# 4. SELECTIVE-REPEAT ENGINE (Stop-and-Wait, SR, HARQ, DT-ERT, joint)
# =========================================================================

ACK, TIMEOUT = 0, 1


def simulate_sr(cfg, ch, frames, *, window, adaptive=False, priority=False,
                harq=False, trace=None):
    n = cfg.num_packets
    paced = cfg.frame_interval > 0
    impact = loss_impact(frames, cfg.gop)
    gen = [i * cfg.frame_interval for i in range(n)]

    first_tx = [None] * n
    deadline = [(g + cfg.lifetime) if paced else math.inf for g in gen]
    deliver  = [None] * n
    resolved = [False] * n
    retx     = [0] * n
    tx_count = [0] * n
    soft     = [1.0] * n        # HARQ: product of the error rates of the copies received so far
    acks_in_flight = [0] * n
    send_time = [[] for _ in range(n)]

    lost_set = set()            # L: timed-out frames waiting for retransmission
    events, order = [], 0
    t, tx_free = 0.0, 0.0
    in_flight, next_new, n_resolved = 0, 0, 0
    waiting = set()             # generated frames not yet transmitted
    total_tx, spurious = 0, 0
    sched_total, sched_multi = 0, 0     # scheduling decisions / those with more than one candidate
    srtt, rttvar, timeout = None, None, cfg.fixed_timeout

    def drop(f):
        nonlocal in_flight, n_resolved
        resolved[f] = True
        n_resolved += 1
        in_flight -= 1
        lost_set.discard(f)

    def priority_weight(f):                                   # Eq. (11)
        return (cfg.w_type * TYPE_WEIGHT[frames[f]] / 3.0
                + cfg.w_urgency * cfg.eps / (max(deadline[f] - t, 0.0) + cfg.eps)
                + cfg.w_impact * impact[f] / (cfg.gop - 1))

    while n_resolved < n:
        # ---- events due now
        while events and events[0][0] <= t + 1e-9:
            te, _, kind, f, a = heapq.heappop(events)
            if kind == ACK:
                acks_in_flight[f] -= 1
                if adaptive:                                   # Eqs. (1)-(3)
                    sample = te - send_time[f][a]
                    if srtt is None:
                        srtt, rttvar = sample, sample / 2.0
                    else:
                        rttvar = (1 - cfg.ewma_beta) * rttvar + cfg.ewma_beta * abs(sample - srtt)
                        srtt = (1 - cfg.ewma_alpha) * srtt + cfg.ewma_alpha * sample
                    timeout = srtt + 4.0 * rttvar
                    if trace is not None:
                        trace.append((te, sample, timeout))
                if not resolved[f]:
                    resolved[f] = True
                    n_resolved += 1
                    in_flight -= 1
                    lost_set.discard(f)
            else:                                              # TIMEOUT
                if resolved[f] or a != tx_count[f] - 1 or f in lost_set:
                    continue
                if acks_in_flight[f] > 0:
                    spurious += 1
                limit = N_MAX[frames[f]] if (priority and not cfg.uniform_caps) else cfg.max_retx   # Eq. (13)
                if retx[f] >= limit:
                    drop(f)
                else:
                    lost_set.add(f)

        # ---- transmitter
        while next_new < n and gen[next_new] <= t + 1e-9:       # frames produced by the source so far
            waiting.add(next_new)
            next_new += 1
        if t >= tx_free - 1e-9:
            f = None
            one_way_est = srtt / 2.0 if srtt is not None else cfg.tp
            if priority:
                # deadline awareness: a frame that can no longer arrive in time is dropped
                for g in [g for g in lost_set if t + 1.0 + one_way_est > deadline[g]]:
                    drop(g)
                for g in [g for g in waiting if t + 1.0 + one_way_est > deadline[g]]:
                    waiting.discard(g)                          # never transmitted
                    resolved[g] = True
                    n_resolved += 1
                new_ok = bool(waiting) and in_flight < window
                if cfg.schedule_new:
                    cand = set(lost_set)
                    if new_ok:
                        cand |= waiting
                else:
                    cand = set(lost_set) if lost_set else (waiting if new_ok else set())
                if cand:
                    sched_total += 1
                    sched_multi += len(cand) > 1
                    if cfg.fifo_order:
                        f = min(lost_set) if lost_set else min(cand)
                    elif not cfg.schedule_new and not lost_set:
                        f = min(cand)                           # new frames in order of generation
                    else:
                        f = max(cand, key=lambda g: (priority_weight(g), -g))       # Eq. (12)
            else:
                if lost_set:
                    f = min(lost_set)                           # oldest lost frame first
                elif waiting and in_flight < window:
                    f = min(waiting)
            if f is not None:
                waiting.discard(f)
            if f is not None:
                a = tx_count[f]
                tx_count[f] += 1
                if a == 0:
                    first_tx[f] = t
                    if not paced:
                        deadline[f] = t + cfg.lifetime
                    in_flight += 1
                else:
                    retx[f] += 1
                    lost_set.discard(f)
                send_time[f].append(t)
                total_tx += 1
                arrival = t + 1.0 + ch.one_way(t)
                p_now = ch.per(t)
                if harq:
                    soft[f] *= p_now                            # Eq. (10)
                    ok = ch.rng.random() > soft[f]
                else:
                    ok = ch.rng.random() > p_now
                if ok:
                    if deliver[f] is None:
                        deliver[f] = arrival
                    if ch.ack_ok(arrival):
                        acks_in_flight[f] += 1
                        order += 1
                        heapq.heappush(events, (arrival + ch.one_way(arrival), order, ACK, f, a))
                order += 1
                heapq.heappush(events, (t + timeout, order, TIMEOUT, f, a))
                tx_free = t + 1.0
                continue

        # ---- advance time
        nxt = events[0][0] if events else math.inf
        if t < tx_free - 1e-9:
            nxt = min(nxt, tx_free)
        if next_new < n and gen[next_new] > t + 1e-9:
            nxt = min(nxt, gen[next_new])
        if nxt == math.inf:
            # nothing in flight and nothing left to generate: remaining waiting frames cannot be sent
            if waiting and in_flight < window:
                continue
            break
        t = max(t, nxt)

    return {"gen": gen, "first_tx": first_tx, "deadline": deadline, "deliver": deliver,
            "total_tx": total_tx, "spurious": spurious, "time": t,
            "sched_total": sched_total, "sched_multi": sched_multi}


# =========================================================================
# 5. GO-BACK-N ENGINE
# =========================================================================

def simulate_gbn(cfg, ch, frames):
    """Go-Back-N: in-order receiver, cumulative ACK, timer on the oldest frame."""
    n, W, T = cfg.num_packets, cfg.window, cfg.fixed_timeout
    paced = cfg.frame_interval > 0
    gen = [i * cfg.frame_interval for i in range(n)]
    first_tx = [None] * n
    deadline = [(g + cfg.lifetime) if paced else math.inf for g in gen]
    deliver  = [None] * n
    retx     = [0] * n
    last_sent = [None] * n

    events, order = [], 0
    t, tx_free = 0.0, 0.0
    base, nxt_seq, expected = 0, 0, 0
    total_tx = 0

    while base < n:
        while events and events[0][0] <= t + 1e-9:
            _, _, ack_n = heapq.heappop(events)
            if ack_n > base:
                base = ack_n
                nxt_seq = max(nxt_seq, base)
        if base >= n:
            break

        timer = (last_sent[base] + T) if (base < nxt_seq and last_sent[base] is not None) else None
        if timer is not None and t >= timer - 1e-9:
            if retx[base] >= cfg.max_retx:
                if expected <= base:                # receiver is told to skip the dropped frame
                    expected = base + 1
                base += 1
            else:
                retx[base] += 1
            nxt_seq = base                          # go back
            continue

        can_send = nxt_seq < min(base + W, n) and gen[nxt_seq] <= t + 1e-9
        if t >= tx_free - 1e-9 and can_send:
            f = nxt_seq
            nxt_seq += 1
            if first_tx[f] is None:
                first_tx[f] = t
                if not paced:
                    deadline[f] = t + cfg.lifetime
            last_sent[f] = t
            total_tx += 1
            arrival = t + 1.0 + ch.one_way(t)
            if ch.rng.random() > ch.per(t):
                if f == expected:
                    if deliver[f] is None:
                        deliver[f] = arrival
                    expected += 1
                if ch.ack_ok(arrival):              # cumulative ACK
                    order += 1
                    heapq.heappush(events, (arrival + ch.one_way(arrival), order, expected))
            tx_free = t + 1.0
            continue

        nxt = events[0][0] if events else math.inf
        if timer is not None:
            nxt = min(nxt, timer)
        if nxt_seq < min(base + W, n):
            nxt = min(nxt, max(tx_free, gen[nxt_seq]))
        if nxt == math.inf:
            break
        t = max(t, nxt)

    return {"gen": gen, "first_tx": first_tx, "deadline": deadline, "deliver": deliver,
            "total_tx": total_tx, "spurious": 0, "time": t, "sched_total": 0, "sched_multi": 0}


# =========================================================================
# 6. SCHEMES AND METRICS
# =========================================================================

SCHEMES = {
    "Stop-and-Wait":     lambda c, ch, fr: simulate_sr(c, ch, fr, window=1),
    "Go-Back-N":         simulate_gbn,
    "Selective Repeat":  lambda c, ch, fr: simulate_sr(c, ch, fr, window=c.window),
    "SR-HARQ":           lambda c, ch, fr: simulate_sr(c, ch, fr, window=c.window, harq=True),
    "DT-ERT":            lambda c, ch, fr: simulate_sr(c, ch, fr, window=c.window, adaptive=True),
    "DT-ERT + priority": lambda c, ch, fr: simulate_sr(c, ch, fr, window=c.window, adaptive=True, priority=True),
    "Joint (proposed)":  lambda c, ch, fr: simulate_sr(c, ch, fr, window=c.window, adaptive=True, priority=True, harq=True),
}
MAIN = list(SCHEMES)
# used only as the "no scheduler" reference of the joint framework in the ablation
SCHEMES["DT-ERT + HARQ"] = lambda c, ch, fr: simulate_sr(c, ch, fr, window=c.window, adaptive=True, harq=True)
METRICS = ["throughput", "ontime_pct", "mean_delay", "tx_per_frame", "retx", "spurious",
           "i_loss_pct", "p_loss_pct", "b_loss_pct", "dfr_pct", "psnr", "multi_pct"]


def compute_metrics(res, cfg, frames):
    n = cfg.num_packets
    paced = cfg.frame_interval > 0
    on_time = np.array([d is not None and d <= dl for d, dl in zip(res["deliver"], res["deadline"])])
    start = res["gen"] if paced else res["first_tx"]
    delays = np.array([d - s for d, s, ok in zip(res["deliver"], start, on_time) if ok])
    types = np.array(frames)
    dec = decodable(frames, on_time, cfg.gop)
    q = float(dec.mean())
    loss = lambda ft: float(100.0 * (1.0 - on_time[types == ft].mean()))
    sent = sum(1 for x in res["first_tx"] if x is not None)
    return {
        "throughput":   float(on_time.sum() / max(res["time"], n * cfg.frame_interval, 1.0)),
        "ontime_pct":   float(100.0 * on_time.mean()),
        "mean_delay":   float(delays.mean()) if len(delays) else 0.0,
        "tx_per_frame": res["total_tx"] / n,
        "retx":         res["total_tx"] - sent,
        "spurious":     res["spurious"],
        "i_loss_pct":   loss("I"),
        "p_loss_pct":   loss("P"),
        "b_loss_pct":   loss("B"),
        "dfr_pct":      100.0 * q,
        "psnr":         q * cfg.psnr_ok + (1.0 - q) * cfg.psnr_conceal,
        "multi_pct":    100.0 * res["sched_multi"] / max(res["sched_total"], 1),
    }


def run_raw(cfg, schemes=None):
    schemes = schemes or MAIN
    frames = generate_video_frames(cfg.num_packets, cfg.gop)
    rows = []
    for k in range(cfg.num_runs):
        for name in schemes:
            rng = np.random.default_rng(cfg.seed + k)
            m = compute_metrics(SCHEMES[name](cfg, Channel(cfg, rng), frames), cfg, frames)
            m["scheme"], m["run"] = name, k
            rows.append(m)
    return pd.DataFrame(rows)


def run_experiments(cfg, schemes=None):
    """Mean and standard deviation of every metric over cfg.num_runs seeds."""
    schemes = schemes or MAIN
    g = run_raw(cfg, schemes).groupby("scheme")
    df = g[METRICS].mean().loc[schemes]
    for col in ("throughput", "mean_delay", "psnr", "dfr_pct", "ontime_pct"):
        df[col + "_std"] = g[col].std().loc[schemes]
    return df.reset_index()


# =========================================================================
# 7. ANALYTICAL MODEL (Section 2) AND ITS VALIDATION
# =========================================================================

def model(p, pa, W, R, T, n_max):
    """Closed-form values for constant RTT R and timeout T (Eqs. 4-8)."""
    q = 1.0 - (1.0 - p) * (1.0 - pa)        # per-attempt failure seen by the sender
    return {
        "thr_sw":  1.0 / (R + T * q / (1.0 - q)),                         # Eq. (6)
        "thr_gbn": 1.0 / (max(1.0, R / W) + T * p / (1.0 - p)),           # Eq. (7)
        "thr_sr":  min(1.0 - q, W / (R + T * q / (1.0 - q))),             # Eq. (8)
        "n_tx":    (1.0 - q ** (n_max + 1)) / (1.0 - q),                  # Eq. (5)
        "p_loss":  p ** (n_max + 1),                                      # Eq. (4)
    }


def validate_model(cfg, W=8):
    """Saturated source, independent losses, constant RTT, no deadline."""
    rows = []
    for p in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        base = replace(cfg, per=p, frame_interval=0.0, burst_len=0.0, rtt_amp=0.0, jitter=0.0,
                       lifetime=math.inf, window=W, num_runs=10)
        R = 1.0 + 2.0 * cfg.tp
        unlimited = run_experiments(replace(base, max_retx=10 ** 6),
                                    ["Stop-and-Wait", "Go-Back-N", "Selective Repeat"]).set_index("scheme")
        limited = run_experiments(base, ["Selective Repeat"]).set_index("scheme")
        m = model(p, cfg.ack_per, W, R, cfg.fixed_timeout, cfg.max_retx)
        tl = limited.loc["Selective Repeat", ["i_loss_pct", "p_loss_pct", "b_loss_pct"]]
        sim_loss = float((tl["i_loss_pct"] * 1 + tl["p_loss_pct"] * 7 + tl["b_loss_pct"] * 7) / 15) / 100
        rows.append({
            "per": p,
            "thr_sw_model": m["thr_sw"],   "thr_sw_sim":  unlimited.loc["Stop-and-Wait", "throughput"],
            "thr_gbn_model": m["thr_gbn"], "thr_gbn_sim": unlimited.loc["Go-Back-N", "throughput"],
            "thr_sr_model": m["thr_sr"],   "thr_sr_sim":  unlimited.loc["Selective Repeat", "throughput"],
            "n_tx_model": m["n_tx"],       "n_tx_sim":    limited.loc["Selective Repeat", "tx_per_frame"],
            "p_loss_model": m["p_loss"],   "p_loss_sim":  sim_loss,
        })
    return pd.DataFrame(rows)


def priority_ablation(cfg):
    """Step-by-step ablation of the scheduler of Section 3.3 and of the terms of Eq. (11)."""
    full = dict(w_type=0.5, w_urgency=0.3, w_impact=0.2)
    variants = [("No scheduler",          None),                                   # adaptive timeout (and HARQ) only
                ("Deadline check only",   dict(fifo_order=True, uniform_caps=True)),
                ("Oldest first",          dict(fifo_order=True)),                  # + limits of Eq. (13)
                ("Lost frames only",      dict(schedule_new=False, **full)),
                ("Type only",             dict(w_type=1.0, w_urgency=0.0, w_impact=0.0)),
                ("Urgency only",          dict(w_type=0.0, w_urgency=1.0, w_impact=0.0)),
                ("Impact only",           dict(w_type=0.0, w_urgency=0.0, w_impact=1.0)),
                ("Type + urgency",        dict(w_type=0.625, w_urgency=0.375, w_impact=0.0)),
                ("Type + impact",         dict(w_type=5 / 7, w_urgency=0.0, w_impact=2 / 7)),
                ("Full Eq. (11)",         full)]
    conditions = [("p = 0.15, T_f = 2.0", 0.15, 2.0), ("p = 0.36, T_f = 2.0", 0.36, 2.0),
                  ("p = 0.15, T_f = 1.5", 0.15, 1.5), ("p = 0.36, T_f = 1.5", 0.36, 1.5)]
    base_of = {"DT-ERT + priority": "DT-ERT", "Joint (proposed)": "DT-ERT + HARQ"}
    rows = []
    for cname, per, interval in conditions:
        for scheme in ("DT-ERT + priority", "Joint (proposed)"):
            res = {}
            for vname, w in variants:
                c = replace(cfg, per=per, frame_interval=interval, **(w or {}))
                res[vname] = run_raw(c, [base_of[scheme] if w is None else scheme])
            ref = res["Oldest first"]["dfr_pct"].values
            for vname, runs in res.items():
                diff = runs["dfr_pct"].values - ref                              # paired, same seeds
                row = {"condition": cname, "scheme": scheme, "variant": vname}
                row.update({m: runs[m].mean() for m in METRICS})
                row.update({"dfr_diff": diff.mean(), "dfr_diff_se": diff.std(ddof=1) / math.sqrt(len(diff))})
                rows.append(row)
    return pd.DataFrame(rows)


# =========================================================================
# 8. PLOTS
# =========================================================================

def plot_timeout_trace(cfg, out):
    rng = np.random.default_rng(cfg.seed)
    frames = generate_video_frames(cfg.num_packets, cfg.gop)
    trace = []
    simulate_sr(cfg, Channel(cfg, rng), frames, window=cfg.window, adaptive=True, trace=trace)
    tr = np.array(trace)
    tr = tr[tr[:, 0] <= 2.0 * cfg.rtt_period]
    plt.figure(figsize=(8, 4.5))
    plt.plot(tr[:, 0], tr[:, 1], ".", ms=2.5, color="0.55", label="Measured RTT samples")
    plt.plot(tr[:, 0], tr[:, 2], color="tab:red", lw=1.2, label="Adaptive timeout, Eq. (3)")
    plt.axhline(cfg.fixed_timeout, color="tab:blue", ls="--", lw=1.4, label="Fixed timeout")
    plt.xlabel("Time (slots)")
    plt.ylabel("Slots")
    plt.title("Adaptive timeout tracking the round-trip time")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def plot_validation(v, out):
    plt.figure(figsize=(8, 5))
    for key, label, c in (("sw", "Stop-and-Wait", "tab:blue"), ("gbn", "Go-Back-N", "tab:orange"),
                          ("sr", "Selective Repeat", "tab:green")):
        plt.plot(v["per"], v[f"thr_{key}_model"], "-", color=c, label=f"{label}, model")
        plt.plot(v["per"], v[f"thr_{key}_sim"], "o", color=c, mfc="none", label=f"{label}, simulation")
    plt.xlabel("Packet error rate p")
    plt.ylabel("Throughput (frames per slot)")
    plt.title("Analytical model and simulation")
    plt.legend(ncol=3, fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def plot_quality(df, out):
    plt.figure(figsize=(8, 5))
    colors = ["steelblue"] * (len(df) - 1) + ["darkorange"]
    plt.bar(df["scheme"], df["dfr_pct"], yerr=df["dfr_pct_std"], capsize=3, color=colors, edgecolor="black")
    plt.ylabel("Decodable frames (%)")
    plt.title("Share of decodable frames")
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def plot_sweep(sweep, column, ylabel, title, out, schemes):
    plt.figure(figsize=(8, 5))
    for s in schemes:
        d = sweep[sweep["scheme"] == s]
        plt.plot(d["nodes"], d[column], marker="o", label=s,
                 lw=2.2 if s == "Joint (proposed)" else 1.4)
    plt.xlabel("Number of FANET nodes")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


# =========================================================================
# 9. MAIN
# =========================================================================

def main():
    cfg = SimConfig()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["scheme", "ontime_pct", "dfr_pct", "mean_delay", "retx", "spurious",
            "i_loss_pct", "p_loss_pct", "b_loss_pct", "psnr", "multi_pct"]

    print("=== Table 2: main comparison ===")
    df = run_experiments(cfg)
    df.to_csv("results_table.csv", index=False)
    print(df[show + ["dfr_pct_std"]].round(3).to_string())

    print("\n=== Model validation (saturated source, independent losses, constant RTT) ===")
    v = validate_model(cfg)
    v.to_csv("results_validation.csv", index=False)
    print(v.round(4).to_string())

    print("\n=== Sensitivity ===")
    rows = []
    for lim in (1, 2, 3, 4):
        s = run_experiments(replace(cfg, max_retx=lim), ["DT-ERT", "DT-ERT + priority"])
        s["parameter"], s["value"] = "uniform_limit", lim
        rows.append(s)
    for T in (15, 20, 25, 30):
        s = run_experiments(replace(cfg, fixed_timeout=float(T)), ["Selective Repeat", "DT-ERT"])
        s["parameter"], s["value"] = "fixed_timeout", T
        rows.append(s)
    for D in (50, 100, 150):
        s = run_experiments(replace(cfg, lifetime=float(D)),
                            ["Selective Repeat", "SR-HARQ", "DT-ERT", "DT-ERT + priority", "Joint (proposed)"])
        s["parameter"], s["value"] = "lifetime", D
        rows.append(s)
    for B in (0, 6, 12, 24):
        s = run_experiments(replace(cfg, burst_len=float(B)),
                            ["Selective Repeat", "SR-HARQ", "DT-ERT", "DT-ERT + priority", "Joint (proposed)"])
        s["parameter"], s["value"] = "burst_len", B
        rows.append(s)
    for Tf in (2.5, 2.0, 1.5, 1.25):
        s = run_experiments(replace(cfg, frame_interval=Tf),
                            ["Selective Repeat", "SR-HARQ", "DT-ERT", "DT-ERT + priority", "Joint (proposed)"])
        s["parameter"], s["value"] = "frame_interval", Tf
        rows.append(s)
    sens = pd.concat(rows)
    sens.to_csv("results_sensitivity.csv", index=False)
    print(sens[["parameter", "value"] + show].round(3).to_string())

    print("\n=== Ablation of Eq. (11) ===")
    ab = priority_ablation(cfg)
    ab.to_csv("results_priority_ablation.csv", index=False)
    print(ab[["condition", "scheme", "variant", "dfr_pct", "ontime_pct", "retx", "i_loss_pct", "p_loss_pct",
              "b_loss_pct", "multi_pct", "dfr_diff", "dfr_diff_se"]].round(3).to_string())

    print("\n=== Node sweep ===")
    rows = []
    for nodes in range(10, 81, 10):
        per = min(0.45, cfg.per + 0.003 * (nodes - 10))
        s = run_experiments(replace(cfg, per=per))
        s["nodes"], s["per"] = nodes, per
        rows.append(s)
    sweep = pd.concat(rows)
    sweep.to_csv("results_node_sweep.csv", index=False)
    print(sweep[["nodes", "per"] + show].round(3).to_string())

    plot_timeout_trace(cfg, "fig4_timeout_tracking.png")
    plot_validation(v, "fig3_model_validation.png")
    plot_quality(df, "fig5_decodable.png")
    curves = ["Selective Repeat", "SR-HARQ", "DT-ERT", "DT-ERT + priority", "Joint (proposed)"]
    plot_sweep(sweep, "mean_delay", "Mean delivery delay (slots)",
               "Delivery delay versus number of nodes", "fig6_delay_vs_nodes.png", curves)
    plot_sweep(sweep, "dfr_pct", "Decodable frames (%)",
               "Video quality versus number of nodes", "fig7_quality_vs_nodes.png", curves)
    print("\nDone.")


if __name__ == "__main__":
    main()
