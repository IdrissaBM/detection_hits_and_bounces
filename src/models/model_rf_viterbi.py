"""
RandomForest emissions smoothed by a Viterbi decoder.

This module combines frame-level RandomForest probabilities (emissions) with a
Markov transition model learned from labeled data. A Viterbi decoder is then used
to find the most likely state sequence. The implementation supports additional
weighting of emissions vs transitions and optional segment collapsing.
"""

from typing import Dict, Any, Tuple, List, Optional, Callable
import numpy as np
import json

import tools

def learn_transition_matrix_from_points(
    points: List[Dict[Any, Dict[str, Any]]],
    states: List[str] = ("air", "hit", "bounce"),
    add_extrapolate_pts: bool = True,
    label_key: str = "action",
    smoothing: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Learn initial and transition probabilities from labeled sequences.

    Parameters
    ----------
    points:
        List of point identifiers, each loaded via ``tools.load_point``.
    states:
        Ordered list of possible states.
    add_extrapolate_pts:
        Forwarded to feature extraction.
    label_key:
        Label field to extract at frame level.
    smoothing:
        Additive (Laplace) smoothing applied to counts to avoid zeros.

    Returns
    -------
    (trans_probs, start_probs, state2id)
        - trans_probs: array (K, K) with ``P(s_{t+1} | s_t)``
        - start_probs: array (K,) with ``P(s_0)``
        - state2id: mapping from state label to integer id
    """
    state2id = {s: i for i, s in enumerate(states)}
    K = len(states)

    trans_counts = np.full((K, K), smoothing, dtype=float)
    start_counts = np.full(K, smoothing, dtype=float)

    for point in points:
        bd = tools.load_point(point_id=point)
        feat = tools.build_frame_features(bd, add_extrapolate_pts=add_extrapolate_pts)
        frames = feat["frames"]
        visible = feat["visible"]
        y = tools.extract_frame_labels_from_ball_data(bd, frames, visible, label_key=label_key)

        ids = np.array([state2id[yy] for yy in y], dtype=int)
        start_counts[ids[0]] += 1.0
        for t in range(len(ids) - 1):
            trans_counts[ids[t], ids[t+1]] += 1.0

    # Normalisation
    start_probs = start_counts / np.sum(start_counts)
    trans_probs = trans_counts / np.sum(trans_counts, axis=1, keepdims=True)

    return trans_probs, start_probs, state2id

def viterbi_decode_log(
    log_emissions: np.ndarray,     # (T,K) log P(obs_t | state)
    log_trans: np.ndarray,         # (K,K) log P(state_{t+1} | state_t)
    log_start: Optional[np.ndarray] = None,  # (K,)
) -> np.ndarray:
    """
    Run Viterbi decoding on log-probabilities.

    Parameters
    ----------
    log_emissions:
        Array (T, K) containing ``log P(obs_t | state)``.
    log_trans:
        Array (K, K) containing ``log P(state_{t+1} | state_t)``.
    log_start:
        Optional array (K,) containing ``log P(state_0)``. If None, a uniform prior
        is assumed.

    Returns
    -------
    np.ndarray
        Most likely state id path of shape (T,).
    """
    T, K = log_emissions.shape
    if log_start is None:
        log_start = np.full(K, -np.log(K), dtype=float)

    dp = np.full((T, K), -np.inf, dtype=float)
    back = np.zeros((T, K), dtype=int)

    dp[0] = log_start + log_emissions[0]
    back[0] = 0

    for t in range(1, T):
        # dp[t, j] = max_i dp[t-1,i] + log_trans[i,j] + log_emiss[t,j]
        scores = dp[t-1][:, None] + log_trans  # (K,K)
        back[t] = np.argmax(scores, axis=0)
        dp[t] = scores[back[t], np.arange(K)] + log_emissions[t]

    path = np.zeros(T, dtype=int)
    path[T-1] = int(np.argmax(dp[T-1]))
    for t in range(T-2, -1, -1):
        path[t] = int(back[t+1, path[t+1]])
    return path

def predict_rf_viterbi_actions(
    ball_data: Dict[Any, Dict[str, Any]],
    model_bundle: Dict[str, Any],               # {"model": clf, "imputer_medians": ...}
    trans_probs: np.ndarray,                    # (K,K)
    start_probs: Optional[np.ndarray] = None,   # (K,)
    states: List[str] = ("air", "hit", "bounce"),
    add_extrapolate_pts: bool = True,
    pred_key: str = "pred_rf_viterbi_action",
    min_conf: float = 0.0,                      # si <min_conf => air (avant Viterbi)
    enforce_nonvisible_air: bool = True,

    # --- NEW: équilibre emissions/transitions ---
    beta_emission: float = 2.0,                 # >1 => plus de poids aux émissions RF
    alpha_trans: float = 0.3,                   # <1 => transitions moins dominantes

    # --- NEW: collapse segments (vérité terrain 1 frame) ---
    collapse_segments_enabled: bool = True,
    collapse_mode: str = "max_score",           # "max_score" ou "center"
    min_segment_len: int = 1,
) -> Tuple[Dict[Any, Dict[str, Any]], Dict[str, Any]]:
    """
    Predict actions using RF emissions and a Viterbi sequence model.

    Steps:
    1) Compute RandomForest probabilities per frame and align them to ``states``.
    2) Optionally enforce visibility and/or a minimum confidence threshold.
    3) Decode the most likely sequence with Viterbi using learned transitions.
    4) Optionally collapse contiguous event segments into single-frame events.

    Parameters
    ----------
    ball_data:
        Frame-indexed ball tracking data.
    model_bundle:
        RandomForest bundle with keys ``model`` and ``imputer_medians``.
    trans_probs, start_probs:
        Markov model probabilities (see ``learn_transition_matrix_from_points``).
    states:
        Ordered list of states used for alignment and decoding.
    add_extrapolate_pts:
        Forwarded to feature extraction.
    pred_key:
        Output key for predicted labels.
    min_conf:
        If > 0, frames whose max RF probability is below this threshold are forced to ``air``.
    enforce_nonvisible_air:
        If True, non-visible frames are forced to ``air`` before decoding.

    Weighting / post-processing
    ---------------------------
    beta_emission:
        Multiplier applied to log-emissions; >1 increases RF influence.
    alpha_trans:
        Multiplier applied to log-transitions; <1 reduces transition dominance.
    collapse_segments_enabled, collapse_mode, min_segment_len:
        Segment collapsing controls.

    Returns
    -------
    (enriched_ball_data, debug)
        - enriched_ball_data: dict with per-frame prediction stored under ``pred_key``
        - debug: probabilities, decoded path, predicted event indices, and parameters
    """
    clf = model_bundle["model"]
    meds = model_bundle["imputer_medians"]

    feat = tools.build_frame_features(ball_data, add_extrapolate_pts=add_extrapolate_pts)
    frames = feat["frames"]
    x = feat["x"]; y = feat["y"]; visible = feat["visible"]
    X = tools.apply_median_imputer(feat["X"], meds)

    # --- 1) Probas RF (N,C) ---
    proba = clf.predict_proba(X)
    classes = list(clf.classes_)

    K = len(states)
    P = np.full((len(frames), K), 1e-12, dtype=float)
    for k, s in enumerate(states):
        if s in classes:
            P[:, k] = proba[:, classes.index(s)]
        else:
            P[:, k] = 1e-12

    # --- Contraintes visibilité / min_conf ---
    if enforce_nonvisible_air:
        air_k = states.index("air")
        P[~visible, :] = 1e-12
        P[~visible, air_k] = 1.0

    if min_conf > 0:
        conf = np.max(P, axis=1)
        air_k = states.index("air")
        low = conf < min_conf
        P[low, :] = 1e-12
        P[low, air_k] = 1.0

    # --- 2) Viterbi avec pondération emissions/transitions ---
    # log emissions / transitions
    log_em = np.log(P + 1e-12)
    log_trans = np.log(trans_probs + 1e-12)
    log_start = None if start_probs is None else np.log(start_probs + 1e-12)

    # Pondérations : (indispensable sur des transitions frame-level dominées par air->air)
    if beta_emission is not None:
        log_em = float(beta_emission) * log_em
    if alpha_trans is not None:
        log_trans = float(alpha_trans) * log_trans

    path_ids = viterbi_decode_log(log_em, log_trans, log_start=log_start)
    pred = np.array([states[i] for i in path_ids], dtype=object)

    # sécurité: non visible => air (après viterbi aussi)
    pred[~visible] = "air"

    # --- 3) Collapse segments (hit/bounce) ---
    if collapse_segments_enabled:
        # Utiliser proba RF comme score par label (très robuste)
        hit_k = states.index("hit") if "hit" in states else None
        bounce_k = states.index("bounce") if "bounce" in states else None

        label_scores = {}
        if hit_k is not None:
            label_scores["hit"] = P[:, hit_k].astype(float)
        if bounce_k is not None:
            label_scores["bounce"] = P[:, bounce_k].astype(float)

        # break_mask = ~visible => pas de segment traversant une zone non visible
        pred_collapsed, events_idx = tools.collapse_event_segments(
            pred_labels=pred,
            label_scores=label_scores,
            labels_to_collapse=("hit", "bounce"),
            break_mask=~visible,
            mode=collapse_mode,
            min_segment_len=min_segment_len,
        )
        pred = pred_collapsed
        pred_hit_idx = events_idx["hit"]
        pred_bounce_idx = events_idx["bounce"]
    else:
        pred_hit_idx = np.where(pred == "hit")[0].astype(int)
        pred_bounce_idx = np.where(pred == "bounce")[0].astype(int)

    # --- 4) Enrich dict ---
    enriched = {}
    data_int = {}
    for k, v in ball_data.items():
        try:
            data_int[int(k)] = v
        except Exception:
            continue

    for f in frames.tolist():
        key = str(int(f))
        d = dict(data_int.get(int(f), {}))
        d[pred_key] = "air"
        enriched[key] = d

    for i, f in enumerate(frames.tolist()):
        enriched[str(int(f))][pred_key] = str(pred[i])

    debug = {
        "frames": frames,
        "x": x, "y": y, "visible": visible,
        "pred_actions": pred,
        "pred_hit_idx": np.asarray(pred_hit_idx, dtype=int),
        "pred_bounce_idx": np.asarray(pred_bounce_idx, dtype=int),
        "proba_rf": P,
        "states": list(states),
        "trans_probs": trans_probs,
        "start_probs": start_probs,
        "viterbi_params": {
            "beta_emission": float(beta_emission),
            "alpha_trans": float(alpha_trans),
            "collapse_segments_enabled": bool(collapse_segments_enabled),
            "collapse_mode": str(collapse_mode),
            "min_segment_len": int(min_segment_len),
            "min_conf": float(min_conf),
        },
    }
    return enriched, debug