import json
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd
import os

import physic
import params


def load_point(point_id: int, data_dir: str = params.DATA_DIR):
    """Load one point JSON as dict."""
    with open(os.path.join(data_dir, f"ball_data_{point_id}.json"), "r", encoding="utf-8") as f:
        return json.load(f)

def parse_ball_json(
    ball_data: Dict[Any, Dict[str, Any]],
    visible_only: bool = True,
    require_xy: bool = True,
    add_extrapolate_pts: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Build sorted arrays (frames, x, y, visible, action) from an already-loaded JSON dictionary.

    Additional parameter
    --------------------
    add_extrapolate_pts : bool
        If True, keep all frames (visible_only is ignored) and fill missing x/y values for
        non-visible frames (or frames without x/y) using linear interpolation between visible
        anchor points. At the boundaries (before the first visible anchor and after the last),
        perform linear extrapolation using the first/last two anchor points.

    Notes
    -----
    - The `visible` field is always preserved (observed vs. not observed).
    - An `interpolated` boolean mask is also returned to indicate where x/y were filled in.
    """
    # Normalize frame keys to int
    data_int: Dict[int, Dict[str, Any]] = {}
    for k, v in ball_data.items():
        try:
            frame = int(k)
        except Exception:
            continue
        data_int[frame] = v

    frames_sorted = np.array(sorted(data_int.keys()), dtype=int)

    # To interpolate/extrapolate non-visible points, we must keep the full set of frames
    if add_extrapolate_pts:
        visible_only = False

    x_list, y_list, vis_list, act_list, fr_list = [], [], [], [], []

    for f in frames_sorted:
        d = data_int[f]
        vis = bool(d.get("visible", False))
        x = d.get("x", None)
        y = d.get("y", None)
        action = d.get("action", None)

        x_ok = (x is not None) and (y is not None) if require_xy else True

        if visible_only:
            if vis and x_ok:
                fr_list.append(f)
                x_list.append(float(x))
                y_list.append(float(y))
                vis_list.append(True)
                act_list.append(action)
        else:
            fr_list.append(f)
            vis_list.append(vis)
            act_list.append(action)
            if x_ok:
                x_list.append(float(x))
                y_list.append(float(y))
            else:
                x_list.append(np.nan)
                y_list.append(np.nan)

    frames_arr = np.asarray(fr_list, dtype=int)
    x_arr = np.asarray(x_list, dtype=float)
    y_arr = np.asarray(y_list, dtype=float)
    vis_arr = np.asarray(vis_list, dtype=bool)
    act_arr = np.asarray(act_list, dtype=object)

    interpolated_mask = np.zeros_like(vis_arr, dtype=bool)

    if add_extrapolate_pts and len(frames_arr) > 0:
        # Points "finis"
        finite_mask = np.isfinite(x_arr) & np.isfinite(y_arr)

        # Prefer visible anchors (typically more reliable)
        anchor_mask = vis_arr & finite_mask

        # If there are not enough visible anchors, fall back to any point with available x/y
        if np.sum(anchor_mask) < 2:
            anchor_mask = finite_mask

        # Fill x and y
        x_filled, x_was_filled = _linear_interp_with_linear_extrapolation(frames_arr, x_arr, anchor_mask)
        y_filled, y_was_filled = _linear_interp_with_linear_extrapolation(frames_arr, y_arr, anchor_mask)

        x_arr = x_filled
        y_arr = y_filled
        interpolated_mask = x_was_filled | y_was_filled

    return {
        "frames": frames_arr,
        "x": x_arr,
        "y": y_arr,
        "visible": vis_arr,
        "action": act_arr,
        "interpolated": interpolated_mask,  # new: useful for debugging / feature engineering
    }

def _safe_nanmedian(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if np.all(~np.isfinite(x)):
        return 0.0
    return float(np.nanmedian(x))

def _safe_get(d: Dict[str, Any], path: List[str], default=np.nan):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def json_to_df(point_id: int):
    ball_data = load_point(point_id=point_id)
    data_int = {}
    for k, v in ball_data.items():
        try:
            frame = int(k)
        except Exception:
            continue
        data_int[frame] = v
    
    data_int = dict(sorted(data_int.items(), key=lambda elm: elm[0]))
    df_res = pd.DataFrame(list(data_int.values()), index=data_int.keys())
    return df_res
    

def extract_hit_bounce_frames(ball_data: Dict[Any, Dict[str, Any]]) -> Tuple[List[int], List[int]]:
    """
    Return sorted lists of 'hit' and 'bounce' frame indices from the raw JSON dict.
    """
    hits, bounces = [], []
    for k, v in ball_data.items():
        try:
            f = int(k)
        except Exception:
            continue
        a = v.get("action", None)
        if a == "hit":
            hits.append(f)
        elif a == "bounce":
            bounces.append(f)
    return sorted(hits), sorted(bounces)


def _linear_interp_with_linear_extrapolation(
    t: np.ndarray,
    y: np.ndarray,
    anchor_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fill a 1D signal `y` (containing NaNs) using linear interpolation over anchor points, and
    linear extrapolation on both ends (before the first anchor and after the last).

    Returns
    -------
    y_filled : np.ndarray
        The filled signal.
    filled_mask : np.ndarray of bool
        True where y was non-finite and has been filled.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    filled_mask = ~np.isfinite(y)
    idx = np.where(anchor_mask & np.isfinite(y))[0]

    # Degenerate cases
    if len(idx) == 0:
        return y.copy(), np.zeros_like(filled_mask, dtype=bool)

    if len(idx) == 1:
        y_filled = y.copy()
        y_filled[filled_mask] = y[idx[0]]
        return y_filled, filled_mask

    # Linear interpolation (np.interp) for the interior
    t_known = t[idx]
    y_known = y[idx]
    y_filled = np.interp(t, t_known, y_known)  # note: np.interp extrapolates as a constant by default

    # Replace constant edge extrapolation with linear extrapolation (boundaries)
    # Left boundary
    i0, i1 = idx[0], idx[1]
    t0, t1 = t[i0], t[i1]
    y0, y1 = y[i0], y[i1]
    if t1 != t0:
        slope_left = (y1 - y0) / (t1 - t0)
        left_mask = t < t0
        y_filled[left_mask] = y0 + slope_left * (t[left_mask] - t0)

    # Right boundary
    i_2, i_1 = idx[-2], idx[-1]
    t_2, t_1 = t[i_2], t[i_1]
    y_2, y_1r = y[i_2], y[i_1]
    if t_1 != t_2:
        slope_right = (y_1r - y_2) / (t_1 - t_2)
        right_mask = t > t_1
        y_filled[right_mask] = y_1r + slope_right * (t[right_mask] - t_1)

    return y_filled, filled_mask


def train_test_split_points(points, train_ratio=0.8, seed=0):
    """
    Random split at the "point" level (not frame level) to avoid data leakage.
    """
    n = len(points)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)

    n_train = int(round(train_ratio * n))
    train_idx = idx[:n_train]
    test_idx = idx[n_train:]

    train_points = [points[i] for i in train_idx]
    test_points = [points[i] for i in test_idx]

    return train_points, test_points, train_idx, test_idx


def build_frame_features_and_labels(
    ball_data: Dict[Any, Dict[str, Any]],
    add_extrapolate_pts: bool = True,
    label_key: str = "action",   # vrai label
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], np.ndarray]:
    """
    Build frame-level features and labels for a single point.

    Returns
    -------
    X : np.ndarray, shape (N, D)
        Feature matrix.
    y : np.ndarray, shape (N,)
        Frame-level labels in {"air", "hit", "bounce"}.
    frames : np.ndarray, shape (N,)
        Frame indices aligned with X/y.
    feature_names : list[str]
        Column names for X.
    visible_mask : np.ndarray, shape (N,)
        Visibility mask aligned with frames (True if observed).
    """
    parsed = parse_ball_json(
        ball_data,
        visible_only=False,
        require_xy=True,
        add_extrapolate_pts=add_extrapolate_pts,
    )
    frames = parsed["frames"]
    x = parsed["x"]
    y_pos = parsed["y"]
    visible = parsed["visible"]

    deriv = physic.compute_discrete_derivatives(frames, x, y_pos)
    vx, vy, ax, ay = deriv["vx"], deriv["vy"], deriv["ax"], deriv["ay"]

    geom = physic.compute_geometric_features(frames, vx, vy, ax, ay)
    speed = geom["speed"]
    theta = geom["theta"]
    dtheta = geom["dtheta"]
    kappa = geom["curvature"]

    frames_f = frames.astype(float)
    dspeed = np.gradient(speed, frames_f) if len(frames) >= 3 else np.full_like(speed, np.nan)

    # Extra features (often useful)
    acc_mag = np.sqrt(ax**2 + ay**2)
    # jerk
    jx = np.gradient(ax, frames_f) if len(frames) >= 3 else np.full_like(ax, np.nan)
    jy = np.gradient(ay, frames_f) if len(frames) >= 3 else np.full_like(ay, np.nan)
    jerk_mag = np.sqrt(jx**2 + jy**2)

    # vy sign change (image y-axis points downward: descent vy>0, ascent vy<0)
    vy_prev = np.r_[np.nan, vy[:-1]]
    vy_next = np.r_[vy[1:], np.nan]
    vy_sign_flip = ((vy_prev > 0) & (vy_next < 0)).astype(float)

    # Feature matrix
    feature_names = [
        "x", "y",
        "vx", "vy", "ax", "ay",
        "speed", "theta", "dtheta", "kappa",
        "dspeed",
        "acc_mag",
        "jx", "jy", "jerk_mag",
        "vy_sign_flip",
        "visible",
    ]
    X = np.column_stack([
        x, y_pos,
        vx, vy, ax, ay,
        speed, theta, dtheta, kappa,
        dspeed,
        acc_mag,
        jx, jy, jerk_mag,
        vy_sign_flip,
        visible.astype(float),
    ])

    # Labels frame-level
    # Normalize keys to int to retrieve the per-frame label
    data_int = {}
    for k, v in ball_data.items():
        try:
            fi = int(k)
        except Exception:
            continue
        data_int[fi] = v

    y_lbl = []
    for f in frames.tolist():
        info = data_int.get(int(f), {})
        a = info.get(label_key, None)
        if not visible[np.where(frames == f)[0][0]]:  # non visible => air
            y_lbl.append("air")
        else:
            if a == "hit":
                y_lbl.append("hit")
            elif a == "bounce":
                y_lbl.append("bounce")
            else:
                y_lbl.append("air")

    y_lbl = np.array(y_lbl, dtype=object)
    return X, y_lbl, frames.astype(int), feature_names, visible


# ---------- Feature builder (should match the RF features if possible) ----------
def build_frame_features(
    ball_data: Dict[Any, Dict[str, Any]],
    add_extrapolate_pts: bool = True,
) -> Dict[str, Any]:
    """
    Build frame-level features for a single point.

    The returned dict contains:
    - frames, x, y, visible
    - X (N, D) and feature_names

    It relies on the project's helper functions:
    parse_ball_json, compute_discrete_derivatives, compute_geometric_features.
    """
    parsed = parse_ball_json(
        ball_data,
        visible_only=False,
        require_xy=True,
        add_extrapolate_pts=add_extrapolate_pts,
    )
    frames = parsed["frames"]
    x = parsed["x"]
    y_pos = parsed["y"]
    visible = parsed["visible"]

    deriv = physic.compute_discrete_derivatives(frames, x, y_pos)
    vx, vy, ax, ay = deriv["vx"], deriv["vy"], deriv["ax"], deriv["ay"]

    geom = physic.compute_geometric_features(frames, vx, vy, ax, ay)
    speed = geom["speed"]
    theta = geom["theta"]
    dtheta = geom["dtheta"]
    kappa = geom["curvature"]

    frames_f = frames.astype(float)
    dspeed = np.gradient(speed, frames_f) if len(frames) >= 3 else np.full_like(speed, np.nan)

    acc_mag = np.sqrt(ax**2 + ay**2)
    jx = np.gradient(ax, frames_f) if len(frames) >= 3 else np.full_like(ax, np.nan)
    jy = np.gradient(ay, frames_f) if len(frames) >= 3 else np.full_like(ay, np.nan)
    jerk_mag = np.sqrt(jx**2 + jy**2)

    vy_prev = np.r_[np.nan, vy[:-1]]
    vy_next = np.r_[vy[1:], np.nan]
    vy_sign_flip = ((vy_prev > 0) & (vy_next < 0)).astype(float)  # y vers le bas

    feature_names = [
        "x", "y",
        "vx", "vy", "ax", "ay",
        "speed", "theta", "dtheta", "kappa",
        "dspeed",
        "acc_mag",
        "jx", "jy", "jerk_mag",
        "vy_sign_flip",
        "visible",
    ]

    X = np.column_stack([
        x, y_pos,
        vx, vy, ax, ay,
        speed, theta, dtheta, kappa,
        dspeed,
        acc_mag,
        jx, jy, jerk_mag,
        vy_sign_flip,
        visible.astype(float),
    ])

    return {
        "frames": frames.astype(int),
        "x": x, "y": y_pos, "visible": visible.astype(bool),
        "X": X.astype(float),
        "feature_names": feature_names,
    }


def collapse_event_segments(
    pred_labels: np.ndarray,
    label_scores: Optional[Dict[str, np.ndarray]] = None,
    labels_to_collapse: Tuple[str, ...] = ("hit", "bounce"),
    break_mask: Optional[np.ndarray] = None,
    mode: str = "max_score",      # {"max_score", "center"}
    min_segment_len: int = 1,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Collapse contiguous label segments (e.g., "hit" spanning multiple frames) into a single event.

    For each contiguous segment of labels_to_collapse, exactly one frame is kept as the event and
    all other frames in the segment are relabeled as "air".

    Parameters
    ----------
    pred_labels : (T,) array-like of str
        Frame-level labels (e.g., "air", "hit", "bounce").
    label_scores : dict[str, (T,) float], optional
        Per-frame score/probability for each label (at least for hit/bounce). Used when
        mode="max_score" to select the best frame within a segment. If None (or if the label
        is missing), the selection falls back to the segment center.
    labels_to_collapse : tuple[str]
        Labels to collapse (typically ("hit", "bounce")).
    break_mask : (T,) bool, optional
        If break_mask[t] is True, a segment is forcibly broken at t. A common choice is
        break_mask = ~visible to prevent segments from spanning non-visible regions.
    mode : {"max_score", "center"}
        Selection rule within each segment:
        - "max_score": keep the frame with maximum label score inside the segment.
        - "center": keep the segment center frame.
    min_segment_len : int
        Ignore segments shorter than this length.

    Returns
    -------
    collapsed_labels : (T,) np.ndarray
        Same length as pred_labels, with at most one "hit" per hit-segment and one "bounce" per
        bounce-segment.
    events_idx : dict[str, np.ndarray]
        {"hit": array([...]), "bounce": array([...])}
        Indices (0..T-1) of kept event frames.
    """
    pred_labels = np.asarray(pred_labels, dtype=object)
    T = len(pred_labels)

    if break_mask is None:
        break_mask = np.zeros(T, dtype=bool)
    else:
        break_mask = np.asarray(break_mask, dtype=bool)

    collapsed = pred_labels.copy()
    # Reset everything to "air", then restore only the kept event frames
    collapsed[:] = "air"

    events = {lab: [] for lab in labels_to_collapse}

    def choose_index(lab: str, start: int, end: int) -> int:
        # segment = [start, end) (end exclus)
        if mode == "center":
            return (start + end - 1) // 2
        # mode max_score
        if label_scores is not None and lab in label_scores:
            seg_scores = label_scores[lab][start:end]
            if np.all(~np.isfinite(seg_scores)):
                return (start + end - 1) // 2
            return int(start + np.nanargmax(seg_scores))
        return (start + end - 1) // 2

    for lab in labels_to_collapse:
        i = 0
        while i < T:
            if pred_labels[i] != lab:
                i += 1
                continue

            # segment start
            start = i
            i += 1
            while i < T and pred_labels[i] == lab and (not break_mask[i]):
                i += 1
            end = i

            seg_len = end - start
            if seg_len < min_segment_len:
                continue

            keep = choose_index(lab, start, end)
            collapsed[keep] = lab
            events[lab].append(keep)

    events_idx = {lab: np.array(sorted(events[lab]), dtype=int) for lab in labels_to_collapse}
    return collapsed, events_idx


# ---------- Helper: labels frame-level (air/hit/bounce) ----------
def extract_frame_labels_from_ball_data(
    ball_data: Dict[Any, Dict[str, Any]],
    frames: np.ndarray,
    visible: np.ndarray,
    label_key: str = "action",
) -> np.ndarray:
    """
    Build frame-level labels y_t in {"air", "hit", "bounce"} aligned with `frames`.

    - If visible=False => "air"
    - Else if action=="hit"/"bounce" => corresponding label
    - Else => "air"
    """
    # Normalize dict keys as int -> info
    data_int = {}
    for k, v in ball_data.items():
        try:
            data_int[int(k)] = v
        except Exception:
            continue

    y = np.empty(len(frames), dtype=object)
    for i, f in enumerate(frames.tolist()):
        if not bool(visible[i]):
            y[i] = "air"
            continue
        info = data_int.get(int(f), {})
        a = info.get(label_key, None)
        if a == "hit":
            y[i] = "hit"
        elif a == "bounce":
            y[i] = "bounce"
        else:
            y[i] = "air"
    return y


def fit_median_imputer(X: np.ndarray) -> np.ndarray:
    """
    Return a (D,) vector of per-feature medians to impute NaN/inf values.
    """
    X = np.asarray(X, dtype=float)
    D = X.shape[1]
    meds = np.zeros(D, dtype=float)
    for j in range(D):
        col = X[:, j]
        col = col[np.isfinite(col)]
        meds[j] = _safe_nanmedian(col) if len(col) else 0.0
    return meds


def apply_median_imputer(X: np.ndarray, meds: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float).copy()
    bad = ~np.isfinite(X)
    if np.any(bad):
        X[bad] = np.take(meds, np.where(bad)[1])
    return X


def downsample_air(
    X: np.ndarray,
    y: np.ndarray,
    keep_air_ratio: float = 3.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Keep all hits/bounces and downsample the "air" class.

    keep_air_ratio = number of "air" samples kept per event (hit + bounce).
    Example: ratio=3 keeps roughly 3 * (#events) "air" frames (capped by the available air frames).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    y = np.asarray(y, dtype=object)
    idx_hit = np.where(y == "hit")[0]
    idx_bounce = np.where(y == "bounce")[0]
    idx_air = np.where(y == "air")[0]

    n_events = len(idx_hit) + len(idx_bounce)
    if n_events == 0:
        return X, y

    n_air_keep = int(min(len(idx_air), keep_air_ratio * n_events))
    if n_air_keep <= 0:
        keep_idx = np.r_[idx_hit, idx_bounce]
    else:
        keep_air = rng.choice(idx_air, size=n_air_keep, replace=False)
        keep_idx = np.r_[idx_hit, idx_bounce, keep_air]

    keep_idx = np.array(keep_idx, dtype=int)
    rng.shuffle(keep_idx)
    return X[keep_idx], y[keep_idx]