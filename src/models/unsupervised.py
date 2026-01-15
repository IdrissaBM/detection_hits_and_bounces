"""
Unsupervised event detection for hit/bounce segmentation.

This module implements a heuristic pipeline that:
- Parses tracking data and computes discrete derivatives and geometric features
- Detects candidate events from peaks in acceleration and angular change signals
- Applies non-maximum suppression and percentile filtering
- Classifies candidates into ``hit`` vs ``bounce`` using robust, MAD-normalized scores
- Enforces tennis-like sequence constraints (e.g., at most one bounce between hits)
"""

from typing import Dict, Any, Optional, Tuple, List, Set, Callable

import numpy as np
from scipy.signal import find_peaks

import tools
import physic

def peaks_max_and_min(
    signal: np.ndarray,
    prominence: float,
    distance: int,
    width: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return indices of local maxima and minima of a 1D signal.

    Parameters
    ----------
    signal:
        Input 1D array.
    prominence, distance, width:
        Parameters forwarded to ``scipy.signal.find_peaks``.

    Returns
    -------
    (peaks_max, peaks_min)
        - peaks_max: indices of local maxima in ``signal``
        - peaks_min: indices of local minima in ``signal`` (peaks in ``-signal``)
    """
    signal = np.asarray(signal, dtype=float)

    peaks_max, _ = find_peaks(signal, prominence=prominence, distance=distance, width=width)
    peaks_min, _ = find_peaks(-signal, prominence=prominence, distance=distance, width=width)

    return peaks_max.astype(int), peaks_min.astype(int)

def mad(x: np.ndarray) -> float:
    """
    Compute the Median Absolute Deviation (MAD) of an array (NaN-aware).
    """
    x = np.asarray(x, dtype=float)
    m = np.nanmedian(x)
    return float(np.nanmedian(np.abs(x - m)) + 1e-9)

def union_peaks(*peak_arrays: np.ndarray) -> np.ndarray:
    """
    Return the sorted union of multiple peak index arrays.
    """
    s = set()
    for arr in peak_arrays:
        for i in np.asarray(arr, dtype=int).tolist():
            s.add(int(i))
    return np.array(sorted(s), dtype=int)

def nms_by_score(indices: np.ndarray, scores: np.ndarray, min_sep: int) -> np.ndarray:
    """
    Non-maximum suppression over candidate indices using per-index scores.

    Parameters
    ----------
    indices:
        Candidate indices.
    scores:
        Score array defined over the full timeline (length T).
    min_sep:
        Minimum separation (in samples) between retained indices.

    Returns
    -------
    np.ndarray
        Sorted array of retained indices.
    """
    indices = np.asarray(indices, dtype=int)
    if len(indices) == 0:
        return indices

    order = indices[np.argsort(scores[indices])[::-1]]
    kept = []
    suppressed = np.zeros_like(scores, dtype=bool)

    for i in order:
        if suppressed[i]:
            continue
        kept.append(int(i))
        lo = max(0, i - min_sep)
        hi = min(len(scores), i + min_sep + 1)
        suppressed[lo:hi] = True
        suppressed[i] = False

    return np.array(sorted(kept), dtype=int)

# --- MODIF 1 : max local au lieu de min local (y vers le bas) ---
def is_local_max(arr: np.ndarray, i: int, W: int = 3, eps = 1) -> bool:
    """
    Check whether ``arr[i]`` is a (approximate) local maximum within a window.

    Parameters
    ----------
    arr:
        1D array.
    i:
        Index to test.
    W:
        Half-window size.
    eps:
        Tolerance below the maximum in the window.

    Returns
    -------
    bool
        True if ``arr[i]`` is within ``eps`` of the maximum in the window.
    """
    if i < W or i + W >= len(arr):
        return False
    window = arr[i - W : i + W + 1]
    return arr[i] >= np.max(window) - eps

# --- MODIF 2 : bounce gate adapté à y vers le bas ---
def bounce_gate_physics(
    y: np.ndarray,
    vy: np.ndarray,
    ay: np.ndarray,
    i: int,
    W_max: int = 3,
    ay_thr: Optional[float] = None,
) -> bool:
    """
    Physics-inspired bounce gate for a downward-oriented y-axis.

    Heuristic conditions:
    - ``y[i]`` is a local maximum (ball reaches lowest point in image coordinates)
    - The vertical velocity inverts sign around ``i`` (descending then ascending)
    - Optionally, the vertical acceleration magnitude exceeds a threshold

    Parameters
    ----------
    y, vy, ay:
        Arrays of position, velocity, and acceleration in the y direction.
    i:
        Candidate index.
    W_max:
        Window size used for local maximum and velocity sign checks.
    ay_thr:
        Optional threshold on ``|ay[i]|``.

    Returns
    -------
    bool
        True if the candidate satisfies bounce-like kinematic conditions.
    """
    if not is_local_max(y, i, W=W_max):
        return False
    if i - 1 < 0 or i + 1 >= len(vy):
        return False
    if not (np.nanmedian(vy[i-W_max:i]) > 0 and np.nanmedian(vy[i+1:i+W_max+1]) < 0):
        return False
    if ay_thr is not None and abs(ay[i]) < ay_thr:
        return False
    return True

def predict_unsupervised_actions(
    ball_data: Dict[Any, Dict[str, Any]],
    add_extrapolate_pts: bool = False,
    # --- Candidats (hit OU bounce) ---
    cand_mad_mult: float = 4.0,
    ay_distance: int = 10,
    ay_width: int = 2,
    dtheta_distance: int = 10,
    dtheta_width: int = 2,
    cand_min_sep: int = 6,  # NMS sur candidats
    cand_filter_pctl: float = 75.0,  # garde si |ay|>=pctl(|ay|) OR |dtheta|>=pctl(|dtheta|)
    # --- Bounce gate physique ---
    bounce_max_window: int = 3,
    bounce_ay_pctl: float = 90.0,
    # --- Classification par score ---
    w_b_ay: float = 1.2,
    w_b_dtheta: float = 0.25,
    w_h_ax: float = 1.0,
    w_h_dspeed: float = 0.7,
    w_h_dtheta: float = 0.35,
    bounce_margin: float = 1.0,
    # --- Contraintes séquence tennis-like ---
    enforce_one_bounce_between_hits: bool = True,
    insert_missing_bounce: bool = False,  # agressif recall bounce
    # --- Sortie ---
    pred_key: str = "pred_unsup_action",
) -> Tuple[Dict[Any, Dict[str, Any]], Dict[str, Any]]:
    """
    Detect ``hit`` and ``bounce`` events without supervision.

    The algorithm:
    1) Parse the input data, compute derivatives and geometric features.
    2) Generate candidate events from peaks in robust signals (|ay|, |dtheta|, |ax|, |dspeed|).
    3) Apply NMS and percentile filtering to reduce duplicates and noise.
    4) Classify each candidate into bounce vs hit using weighted, MAD-normalized scores,
       optionally using a physics gate for bounce detection.
    5) Enforce sequence constraints (e.g., no consecutive bounces except at the end).

    Parameters
    ----------
    ball_data:
        Frame-indexed ball tracking data.
    add_extrapolate_pts:
        Forwarded to parsing/feature extraction.
    pred_key:
        Output key for predicted labels.

    Other parameters
    ----------------
    A number of thresholds and weights control candidate detection, filtering, bounce
    gating, and sequence constraints. See the function signature for details.

    Returns
    -------
    (enriched_ball_data, debug)
        - enriched_ball_data: dict with per-frame prediction stored under ``pred_key``
        - debug: intermediate signals, candidate indices, scores, thresholds, and outputs
    """

    # --- Parse ---
    parsed = tools.parse_ball_json(
        ball_data,
        visible_only=False,
        require_xy=True,
        add_extrapolate_pts=add_extrapolate_pts,
    )
    frames = parsed["frames"]
    x = parsed["x"]
    y = parsed["y"]
    visible = parsed["visible"]

    # --- Dérivées + features ---
    deriv = physic.compute_discrete_derivatives(frames, x, y)
    vx, vy, ax, ay = deriv["vx"], deriv["vy"], deriv["ax"], deriv["ay"]

    geom = physic.compute_geometric_features(frames, vx, vy, ax, ay)
    speed = geom["speed"]
    theta = geom["theta"]
    dtheta = geom["dtheta"]
    curvature = geom["curvature"]

    frames_f = frames.astype(float)
    dspeed = np.gradient(speed, frames_f) if len(frames) >= 3 else np.full_like(speed, np.nan)

    # --- MADs ---
    ay_m = mad(ay)
    dt_m = mad(dtheta)
    ax_m = mad(ax)
    ds_m = mad(dspeed)

    # --- 1) Candidats via pics sur |ay| et |dtheta| ---
    ay_prom = cand_mad_mult * ay_m
    dt_prom = cand_mad_mult * dt_m

    ay_peaks, _ = find_peaks(np.abs(ay), prominence=ay_prom, distance=ay_distance, width=ay_width)
    dt_peaks, _ = find_peaks(np.abs(dtheta), prominence=dt_prom, distance=dtheta_distance, width=dtheta_width)
    ax_peaks = find_peaks(np.abs(ax), prominence = 4*mad(ax), distance=ay_distance, width=ay_width)
    ds_peaks = find_peaks(np.abs(dspeed), prominence = 4*mad(dspeed), distance=ay_distance, width=ay_width)

    candidates = union_peaks(ay_peaks, dt_peaks, ax_peaks[0], ds_peaks[0])
    candidates = np.array([i for i in candidates if 0 <= i < len(frames) and bool(visible[i])], dtype=int)

    # --- 2) NMS cross-signal ---
    score_event = (
    np.abs(ay) / (mad(ay) + 1e-9)
    + np.abs(dtheta) / (mad(dtheta) + 1e-9)
    + 0.8 * np.abs(ax) / (mad(ax) + 1e-9)
    + 0.8 * np.abs(dspeed) / (mad(dspeed) + 1e-9)
    )
    candidates = nms_by_score(candidates, score_event, min_sep=cand_min_sep)

    # --- 3) Filtre percentile ---
    vis_idx = np.where(visible)[0]
    if len(vis_idx) > 0:
        ay_thr_c = np.percentile(np.abs(ay[vis_idx]), cand_filter_pctl)
        dt_thr_c = np.percentile(np.abs(dtheta[vis_idx]), cand_filter_pctl)
        candidates = np.array(
            [i for i in candidates if (abs(ay[i]) >= ay_thr_c or abs(dtheta[i]) >= dt_thr_c)],
            dtype=int,
        )
    else:
        ay_thr_c = np.nan
        dt_thr_c = np.nan

    # --- 4) Scores classification (MAD-normalisés) ---
    bounce_score = (
        w_b_ay * (np.abs(ay) / (ay_m + 1e-9)) +
        w_b_dtheta * (np.abs(dtheta) / (dt_m + 1e-9))
    )
    hit_score = (
        w_h_ax * (np.abs(ax) / (ax_m + 1e-9)) +
        w_h_dspeed * (np.abs(dspeed) / (ds_m + 1e-9)) +
        w_h_dtheta * (np.abs(dtheta) / (dt_m + 1e-9))
    )

    # seuil ay pour bounce gate
    if len(vis_idx) > 0:
        ay_thr_bounce = float(np.percentile(np.abs(ay[vis_idx]), bounce_ay_pctl))
    else:
        ay_thr_bounce = None

    # --- 5) Prédiction initiale sur candidats ---
    pred = np.array(["air"] * len(frames), dtype=object)
    pred_hit_idx: List[int] = []
    pred_bounce_idx: List[int] = []

    for i in candidates.tolist():
        if not visible[i]:
            continue

        # MODIF 2 : bounce gate = max local y + inversion vy (descend puis remonte)
        if bounce_gate_physics(y, vy, ay, i, W_max=bounce_max_window, ay_thr=ay_thr_bounce):
            pred[i] = "bounce"
            pred_bounce_idx.append(i)
            continue

        # Sinon score-based
        if bounce_score[i] >= bounce_margin * hit_score[i]:
            pred[i] = "bounce"
            pred_bounce_idx.append(i)
        else:
            pred[i] = "hit"
            pred_hit_idx.append(i)

    pred_hit_idx.sort()
    pred_bounce_idx.sort()

    # --- 6) Contraintes / post-traitement séquence ---
    pred[~visible] = "air"

    events = [(i, pred[i]) for i in range(len(frames)) if pred[i] in ("hit", "bounce")]
    events.sort(key=lambda t: t[0])

    hit_positions = np.array([i for i, a in events if a == "hit"], dtype=int)

    def has_hit_after(idx: int) -> bool:
        return bool(len(hit_positions) > 0 and np.any(hit_positions > idx))

    # 6b) Pas de bounce consécutifs sauf fin
    keep = np.ones(len(events), dtype=bool)
    for k in range(len(events) - 1):
        i1, a1 = events[k]
        i2, a2 = events[k + 1]
        if a1 == "bounce" and a2 == "bounce" and has_hit_after(i2):
            if bounce_score[i1] >= bounce_score[i2]:
                keep[k + 1] = False
            else:
                keep[k] = False
    events = [events[k] for k in range(len(events)) if keep[k]]

    # 6c) Au plus 1 bounce entre 2 hits (+ insertion optionnelle)
    if enforce_one_bounce_between_hits:
        hit_idx = [i for i, a in events if a == "hit"]
        bounce_idx = [i for i, a in events if a == "bounce"]

        new_events = []
        for h_pos in range(len(hit_idx) - 1):
            h1 = hit_idx[h_pos]
            h2 = hit_idx[h_pos + 1]
            new_events.append((h1, "hit"))

            between = [b for b in bounce_idx if h1 < b < h2]
            if len(between) == 0:
                if insert_missing_bounce:
                    # MODIF 3 : insertion bounce au MAX de y (y vers le bas)
                    lo, hi = h1 + 1, h2
                    cand_range = [t for t in range(lo, hi) if visible[t]]
                    if len(cand_range) > 0:
                        b_ins = max(cand_range, key=lambda t: y[t])
                        new_events.append((b_ins, "bounce"))
                continue

            best_b = max(between, key=lambda t: bounce_score[t])
            new_events.append((best_b, "bounce"))

        if len(hit_idx) > 0:
            new_events.append((hit_idx[-1], "hit"))

        # bounces après dernier hit
        last_hit = hit_idx[-1] if len(hit_idx) > 0 else None
        tail_bounces = [(b, "bounce") for b in bounce_idx if (last_hit is None or b > last_hit)]

        merged = new_events + tail_bounces
        merged.sort(key=lambda t: t[0])

        dedup = {}
        for i, a in merged:
            if i not in dedup:
                dedup[i] = a
            else:
                if dedup[i] != a:
                    dedup[i] = "bounce"
        events = sorted(dedup.items(), key=lambda t: t[0])

    # rebuild pred from events
    pred = np.array(["air"] * len(frames), dtype=object)
    pred[~visible] = "air"
    for i, a in events:
        if visible[i]:
            pred[i] = a

    pred_hit_idx = [i for i, a in events if a == "hit"]
    pred_bounce_idx = [i for i, a in events if a == "bounce"]

    # --- 7) Enrichir le dict ---
    enriched = {}
    for f in frames.tolist():
        key = str(int(f))
        d = dict(ball_data.get(key, ball_data.get(int(f), {})))
        d[pred_key] = "air"
        enriched[key] = d

    for idx, f in enumerate(frames.tolist()):
        key = str(int(f))
        enriched[key][pred_key] = str(pred[idx])

    debug = {
        "frames": frames,
        "x": x, "y": y, "visible": visible,
        "vx": vx, "vy": vy, "ax": ax, "ay": ay,
        "speed": speed, "theta": theta, "dtheta": dtheta, "curvature": curvature,
        "dspeed": dspeed,
        "candidates_idx": candidates,
        "pred_hit_idx": np.array(pred_hit_idx, dtype=int),
        "pred_bounce_idx": np.array(pred_bounce_idx, dtype=int),
        "pred_actions": pred,
        "score_event": score_event,
        "bounce_score": bounce_score,
        "hit_score": hit_score,
        "thresholds": {
            "ay_prom": ay_prom,
            "dt_prom": dt_prom,
            "cand_filter_pctl": cand_filter_pctl,
            "ay_thr_cand": ay_thr_c,
            "dt_thr_cand": dt_thr_c,
            "bounce_ay_pctl": bounce_ay_pctl,
            "ay_thr_bounce": ay_thr_bounce,
        },
        "mads": {"ay": ay_m, "dtheta": dt_m, "ax": ax_m, "dspeed": ds_m},
    }

    return enriched, debug
