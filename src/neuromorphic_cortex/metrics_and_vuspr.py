"""Vectorized VUS-PR, latency/jitter, steady-state energy, EDP, and wake-up breakeven metrics."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple
import numpy as np


def compute_latency_stats_ms(latencies_ms: Sequence[float] | np.ndarray) -> Dict[str, float]:
    """Compute p50, p95, p99, mean, and J_{99-50} tail jitter from latency samples in ms."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("latencies_ms cannot be empty")
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return {
        "p50_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "jitter_99_50_ms": round(float(p99 - p50), 4),
    }


def compute_steady_state_energy_and_edp(
    *,
    delta_p_w: float,
    t_sec: float,
    n_inferences: int,
    latency_p50_ms: float,
    latency_p99_ms: float,
    p_total_w: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """Compute steady-state per-inference energy (mJ) and Energy-Delay Product (mJ*ms)."""
    if t_sec <= 0.0:
        raise ValueError("t_sec must be strictly positive")
    if n_inferences <= 0:
        raise ValueError("n_inferences must be strictly positive")
    if delta_p_w < 0.0:
        raise ValueError("delta_p_w cannot be negative")

    e_inf_active_mj = (float(delta_p_w) * float(t_sec) * 1000.0) / float(n_inferences)
    e_inf_total_mj: Optional[float] = None
    if p_total_w is not None:
        if p_total_w < 0.0:
            raise ValueError("p_total_w cannot be negative")
        e_inf_total_mj = round((float(p_total_w) * float(t_sec) * 1000.0) / float(n_inferences), 6)

    return {
        "e_inf_active_mj": round(e_inf_active_mj, 6),
        "e_inf_total_mj": e_inf_total_mj,
        "edp_p50_mj_ms": round(e_inf_active_mj * float(latency_p50_ms), 6),
        "edp_p99_mj_ms": round(e_inf_active_mj * float(latency_p99_ms), 6),
    }


def compute_breakeven_wur(
    *,
    e_gpu_mj: float,
    e_npu_mj: float,
    e_wake_mj: float = 0.0,
    e_guard_mj: float = 0.0,
    e_crypto_mj: float = 0.0,
) -> float:
    """Compute breakeven Tier-1 wake-up rate WUR* clamped to [0, 1].

    WUR* = (E_GPU - E_NPU) / (E_GPU + E_wake + E_guard + E_crypto)
    where E_wake is the P8->P0 GPU wake-up transition penalty, E_guard is guardrail
    verification energy, and E_crypto is SHA-256/Merkle receipt energy.
    """
    if min(e_gpu_mj, e_npu_mj, e_wake_mj, e_guard_mj, e_crypto_mj) < 0.0:
        raise ValueError("Energy terms for WUR* must be non-negative")
    denom = float(e_gpu_mj) + float(e_wake_mj) + float(e_guard_mj) + float(e_crypto_mj)
    if denom <= 0.0 or e_gpu_mj <= e_npu_mj:
        return 0.0
    raw = (float(e_gpu_mj) - float(e_npu_mj)) / denom
    return round(float(np.clip(raw, 0.0, 1.0)), 6)


def compute_wakeup_and_detection_rates(
    *,
    y_true: Sequence[int] | np.ndarray,
    tier0_wake: Sequence[int] | np.ndarray,
    tier2_escalated: Sequence[int] | np.ndarray | None = None,
    stream_hours: float = 1.0,
) -> Dict[str, float]:
    """Compute WUR_1, WUR_2, FWPH (false wake-ups/hour), and FNR."""
    yt = np.asarray(y_true, dtype=np.int64) > 0
    w1 = np.asarray(tier0_wake, dtype=np.int64) > 0
    if yt.shape != w1.shape or yt.ndim != 1 or yt.size == 0:
        raise ValueError("y_true and tier0_wake must be non-empty 1D arrays of equal length")
    if stream_hours <= 0.0:
        raise ValueError("stream_hours must be positive")

    n = float(yt.size)
    wur_1 = float(np.sum(w1)) / n
    if tier2_escalated is not None:
        w2 = np.asarray(tier2_escalated, dtype=np.int64) > 0
        if w2.shape != yt.shape:
            raise ValueError("tier2_escalated must match y_true shape")
        wur_2 = float(np.sum(w2)) / n
    else:
        wur_2 = 0.0

    fp = int(np.sum(w1 & (~yt)))
    tp = int(np.sum(w1 & yt))
    fn = int(np.sum((~w1) & yt))
    fwph = float(fp) / float(stream_hours)
    fnr = float(fn) / float(tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "wur_1": round(wur_1, 6),
        "wur_2": round(wur_2, 6),
        "fwph": round(fwph, 4),
        "fnr": round(fnr, 6),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def _extract_contiguous_intervals(binary_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return inclusive-start, exclusive-end index arrays for contiguous 1-runs."""
    if binary_mask.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    padded = np.empty(binary_mask.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = binary_mask.astype(np.int8)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return starts, ends


def _build_buffered_existence_weights(length: int, buffer_len: int, y_bool: np.ndarray) -> np.ndarray:
    """Build sloped buffer label profile y_l in [0, 1] for range-tolerant VUS-PR."""
    profile = y_bool.astype(np.float64).copy()
    if buffer_len <= 0 or not np.any(y_bool):
        return profile
    starts, ends = _extract_contiguous_intervals(y_bool)
    half = buffer_len // 2
    if half <= 0:
        return profile
    slope = np.linspace(0.0, 1.0, half + 2, dtype=np.float64)[1:-1]
    for s, e in zip(starts, ends):
        left_start = max(0, int(s) - half)
        left_count = int(s) - left_start
        if left_count > 0:
            profile[left_start:int(s)] = np.maximum(profile[left_start:int(s)], slope[-left_count:])
        right_end = min(length, int(e) + half)
        right_count = right_end - int(e)
        if right_count > 0:
            profile[int(e):right_end] = np.maximum(
                profile[int(e):right_end], slope[::-1][:right_count]
            )
    return profile


def compute_vus_pr(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    max_buffer: int = 20,
    buffer_step: int = 5,
    num_thresholds: int = 100,
) -> Dict[str, object]:
    """Compute vectorized Volume Under Surface for Precision-Recall (VUS-PR).

    Evaluates existence-adjusted range recall and buffered precision across a
    documented threshold grid (num_thresholds points over observed score range)
    and buffer lengths l in [0, max_buffer] stepped by buffer_step, integrated via
    trapezoidal quadrature in pure numpy.
    """
    yt = np.asarray(y_true, dtype=np.int64) > 0
    sc = np.asarray(scores, dtype=np.float64)
    if yt.shape != sc.shape or yt.ndim != 1 or yt.size == 0:
        raise ValueError("y_true and scores must be non-empty 1D arrays of equal length")
    if num_thresholds < 2:
        raise ValueError("num_thresholds must be >= 2")
    if max_buffer < 0 or buffer_step <= 0:
        raise ValueError("max_buffer must be >= 0 and buffer_step > 0")

    if not np.any(yt):
        return {
            "vus_pr": 0.0,
            "auprc_l0": 0.0,
            "grid_thresholds": int(num_thresholds),
            "buffer_lengths": [0],
        }

    s_min = float(np.min(sc))
    s_max = float(np.max(sc))
    if s_max <= s_min:
        thresholds = np.linspace(s_min - 1e-6, s_max + 1e-6, num_thresholds, dtype=np.float64)
    else:
        thresholds = np.linspace(s_min, s_max, num_thresholds, dtype=np.float64)

    # Vectorized predictions across all thresholds: shape (T, N)
    preds = sc[None, :] >= thresholds[:, None]
    pred_counts = np.sum(preds, axis=1).astype(np.float64)

    starts, ends = _extract_contiguous_intervals(yt)
    num_events = len(starts)
    # Precompute interval hit matrix (T, E) via cumulative sums in O(T * E)
    csum = np.cumsum(preds.astype(np.int64), axis=1)
    padded_csum = np.concatenate([np.zeros((num_thresholds, 1), dtype=np.int64), csum], axis=1)
    event_hits = np.empty((num_thresholds, num_events), dtype=np.float64)
    for idx, (s, e) in enumerate(zip(starts, ends)):
        hits = (padded_csum[:, int(e)] - padded_csum[:, int(s)]) > 0
        event_hits[:, idx] = hits.astype(np.float64)
    existence_recall = np.mean(event_hits, axis=1)

    buffers = list(range(0, max_buffer + 1, buffer_step))
    if buffers[-1] != max_buffer:
        buffers.append(max_buffer)

    denom_gt = float(np.sum(yt))
    pr_aucs: list[float] = []
    for buf in buffers:
        y_buf = _build_buffered_existence_weights(yt.size, buf, yt)
        # Vectorized TP weight across all thresholds: (T, N) @ (N,) -> (T,)
        tp_buf = preds @ y_buf
        point_recall = np.minimum(1.0, tp_buf / max(1e-12, denom_gt))
        # Combined range recall blends event-existence and buffered overlap
        recall = 0.5 * (existence_recall + point_recall)
        precision = np.where(pred_counts > 0.0, np.minimum(1.0, tp_buf / np.maximum(1.0, pred_counts)), 1.0)

        # Anchor endpoints (0, 1) and (1, base_rate) and break ties at equal recall by descending precision
        r_ext = np.concatenate(([0.0], recall, [1.0]))
        p_ext = np.concatenate(([1.0], precision, [float(np.mean(y_buf))]))
        order = np.lexsort((-p_ext, r_ext))
        r_sorted = r_ext[order]
        p_sorted = p_ext[order]
        auc_l = float(np.trapezoid(p_sorted, r_sorted) if hasattr(np, "trapezoid") else np.trapz(p_sorted, r_sorted))
        pr_aucs.append(float(np.clip(auc_l, 0.0, 1.0)))

    if len(buffers) == 1:
        vus_pr = pr_aucs[0]
    else:
        buf_arr = np.asarray(buffers, dtype=np.float64)
        span = float(buf_arr[-1] - buf_arr[0])
        integral = float(np.trapezoid(pr_aucs, buf_arr) if hasattr(np, "trapezoid") else np.trapz(pr_aucs, buf_arr))
        vus_pr = float(np.clip(integral / span, 0.0, 1.0))

    return {
        "vus_pr": round(vus_pr, 6),
        "auprc_l0": round(pr_aucs[0], 6),
        "grid_thresholds": int(num_thresholds),
        "buffer_lengths": buffers,
    }
