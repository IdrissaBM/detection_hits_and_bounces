"""
CRF-based action tagging with RandomForest probability stacking.

This module trains and applies a Conditional Random Field (CRF) sequence tagger to
classify each frame into one of the tennis-like action states: ``air``, ``hit``,
or ``bounce``. The CRF is trained on physics-derived frame features augmented with
per-class probabilities produced by an upstream RandomForest model (stacking).

The implementation includes windowed training to mitigate severe class imbalance
and optional context features (t-1 / t+1, etc.) for better temporal consistency.
"""

from typing import Dict, Any, Optional, Tuple, List, Set, Callable
import numpy as np
import sklearn_crfsuite
import tools_divers
import numpy as np
from typing import Dict, Any, List, Tuple, Optional



# ----------- Ajout des probas RF comme features -----------
def rf_proba_aligned(
    X: np.ndarray,
    rf_bundle: Dict[str, Any],
    states: Tuple[str, ...] = ("air", "hit", "bounce"),
) -> np.ndarray:
    """
    Return a probability matrix aligned to a fixed state order.

    Parameters
    ----------
    X:
        Feature matrix of shape (T, D).
    rf_bundle:
        Dictionary containing a fitted RandomForest-like classifier under key ``"model"``.
    states:
        Target state order. Any missing classes in the classifier are filled with a
        small epsilon.

    Returns
    -------
    np.ndarray
        Array of shape (T, K) where ``K = len(states)`` and column ``k`` corresponds
        to ``states[k]``.
    """
    clf = rf_bundle["model"]
    proba = clf.predict_proba(X)
    classes = list(clf.classes_)

    K = len(states)
    P = np.full((X.shape[0], K), 1e-12, dtype=float)
    for k, s in enumerate(states):
        if s in classes:
            P[:, k] = proba[:, classes.index(s)]
    return P


def augment_X_with_rf_proba(
    X_base: np.ndarray,
    feature_names: List[str],
    rf_bundle: Dict[str, Any],
    states: Tuple[str, ...] = ("air", "hit", "bounce"),
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    Augment base features with RandomForest class probabilities.

    Parameters
    ----------
    X_base:
        Base feature matrix of shape (T, D).
    feature_names:
        Names of the base features (length D).
    rf_bundle:
        RandomForest bundle (see ``rf_proba_aligned``).
    states:
        State order used to align probabilities.

    Returns
    -------
    (X_aug, feature_names_aug, P)
        - X_aug: augmented feature matrix of shape (T, D + K)
        - feature_names_aug: base feature names plus ``rf_p_<state>`` columns
        - P: probability matrix of shape (T, K)
    """
    P = rf_proba_aligned(X_base, rf_bundle, states=states)
    X_aug = np.column_stack([X_base, P])
    fn_aug = feature_names + [f"rf_p_{s}" for s in states]
    return X_aug, fn_aug, P


# ----------- Fenêtrage pour train CRF (anti-déséquilibre) -----------
def build_training_windows(
    y: np.ndarray,
    visible: np.ndarray,
    W: int = 15,
    neg_windows_per_point: int = 2,
    neg_min_gap: int = 10,
    rng: Optional[np.random.RandomState] = None,
) -> List[Tuple[int, int]]:
    """
    Build sub-sequence windows for CRF training.

    The training data is highly imbalanced (many ``air`` frames). This helper creates:
    - Positive windows centered around each visible ``hit``/``bounce`` frame.
    - A limited number of negative windows around visible ``air`` frames that are
      sufficiently far from any event (optional).

    Parameters
    ----------
    y:
        Frame-level labels (length T), expected values in {air, hit, bounce}.
    visible:
        Boolean visibility mask (length T).
    W:
        Half-window size. Each window is roughly ``[i-W, i+W]``.
    neg_windows_per_point:
        Maximum number of negative windows to sample.
    neg_min_gap:
        Minimum distance (in frames) between a negative window center and any event.
    rng:
        Optional NumPy RandomState for reproducibility.

    Returns
    -------
    list[tuple[int, int]]
        Sorted list of unique windows as ``(lo, hi)`` slices, where ``hi`` is exclusive.
    """
    if rng is None:
        rng = np.random.RandomState(0)

    T = len(y)
    windows: List[Tuple[int, int]] = []

    event_idx = np.where((y == "hit") | (y == "bounce"))[0]
    event_idx = [i for i in event_idx.tolist() if bool(visible[i])]

    # fenêtres positives
    for i in event_idx:
        lo = max(0, i - W)
        hi = min(T, i + W + 1)
        windows.append((lo, hi))

    # indices air "loin" des événements (pour fenêtres négatives)
    if len(event_idx) > 0:
        dist_to_event = np.full(T, 10**9, dtype=int)
        for i in event_idx:
            dist_to_event = np.minimum(dist_to_event, np.abs(np.arange(T) - i))
        neg_candidates = np.where((y == "air") & visible & (dist_to_event >= neg_min_gap))[0]
    else:
        neg_candidates = np.where((y == "air") & visible)[0]

    neg_candidates = neg_candidates.tolist()
    rng.shuffle(neg_candidates)

    # fenêtres négatives
    n_add = min(neg_windows_per_point, len(neg_candidates))
    for c in neg_candidates[:n_add]:
        lo = max(0, c - W)
        hi = min(T, c + W + 1)
        windows.append((lo, hi))

    # option: fusion / dédoublonnage simple
    windows = sorted(set(windows), key=lambda t: (t[0], t[1]))
    return windows

def _to_crf_sequence_features(
    X: np.ndarray,
    feature_names: List[str],
    context_window: int = 1,
) -> List[Dict[str, float]]:
    """
    Convert a (T, D) array into CRF feature dicts with context.

    Each frame is converted to a dictionary containing:
    - A constant bias term
    - One entry per feature
    - Optional contextual features from previous/next frames (``_m1``, ``_p1``, ...)

    Parameters
    ----------
    X:
        Feature matrix of shape (T, D).
    feature_names:
        Feature names (length D).
    context_window:
        Number of past/future steps to include.

    Returns
    -------
    list[dict[str, float]]
        Sequence of per-frame feature dictionaries compatible with ``sklearn-crfsuite``.
    """
    T, D = X.shape
    seq = []
    for t in range(T):
        feats = {"bias": 1.0}
        for j, name in enumerate(feature_names):
            feats[name] = float(X[t, j])

        for w in range(1, context_window + 1):
            if t - w >= 0:
                for j, name in enumerate(feature_names):
                    feats[f"{name}_m{w}"] = float(X[t - w, j])
            if t + w < T:
                for j, name in enumerate(feature_names):
                    feats[f"{name}_p{w}"] = float(X[t + w, j])

        seq.append(feats)
    return seq


def train_crf_model_stacked(
    train_points: List[int],
    data_dir: str,
    rf_bundle: Dict[str, Any],
    add_extrapolate_pts: bool = True,
    label_key: str = "action",
    states: Tuple[str, ...] = ("air", "hit", "bounce"),

    # fenêtrage
    window_W: int = 15,
    neg_windows_per_point: int = 2,
    neg_min_gap: int = 10,

    # CRF
    context_window: int = 1,
    c1: float = 0.1,
    c2: float = 0.1,
    max_iterations: int = 200,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Train a stacked CRF model (physics features + RF probabilities).

    For each training point:
    1) Build physics features per frame.
    2) Fit a median imputer on all training frames (physics features only).
    3) Augment physics features with RandomForest per-class probabilities.
    4) Build windowed sequences to reduce imbalance.
    5) Train a CRF (LBFGS) on the resulting sequences.

    Parameters
    ----------
    train_points:
        Identifiers of training points to load from ``data_dir``.
    data_dir:
        Root directory used by ``load_ball_data_from_point_id``.
    rf_bundle:
        A fitted RandomForest bundle used for probability stacking.
    add_extrapolate_pts:
        Forwarded to feature extraction.
    label_key:
        Key used to extract frame labels from the underlying data.
    states:
        List/tuple of possible states.

    Windowing parameters
    --------------------
    window_W, neg_windows_per_point, neg_min_gap:
        See ``build_training_windows``.

    CRF parameters
    --------------
    context_window, c1, c2, max_iterations, seed:
        Standard CRF hyperparameters (L1/L2 regularization, iterations, etc.).

    Returns
    -------
    dict
        A bundle containing the trained CRF, preprocessing artifacts, feature names,
        and training hyperparameters.
    """
    try:
        import sklearn_crfsuite
    except ImportError as e:
        raise ImportError("Installez sklearn-crfsuite: pip install sklearn-crfsuite") from e

    rng = np.random.RandomState(seed)

    # 1) fit imputer medians sur toutes les frames train (features physiques uniquement)
    X_all = []
    feature_names_ref = None
    cached = []

    for pid in train_points:
        bd = load_ball_data_from_point_id(pid, data_dir)
        feat = tools_divers.build_frame_features(bd, add_extrapolate_pts=add_extrapolate_pts)
        if feature_names_ref is None:
            feature_names_ref = feat["feature_names"]
        X_all.append(feat["X"])
        cached.append((pid, bd, feat))

    X_all = np.vstack(X_all)
    meds = tools_divers.fit_median_imputer(X_all)

    # 2) construire dataset CRF : liste de séquences (fenêtres)
    seq_feats = []
    seq_labels = []

    for pid, bd, feat in cached:
        frames = feat["frames"]
        visible = feat["visible"]

        # labels frame-level
        y = tools_divers.extract_frame_labels_from_ball_data(
            bd, frames, visible, label_key=label_key
        )

        # X physique imputé
        X_base = tools_divers.apply_median_imputer(feat["X"], meds)

        # stack probas RF
        X_aug, fn_aug, _ = augment_X_with_rf_proba(X_base, feature_names_ref, rf_bundle, states=states)

        # fenêtres
        windows = build_training_windows(
            y=y,
            visible=visible,
            W=window_W,
            neg_windows_per_point=neg_windows_per_point,
            neg_min_gap=neg_min_gap,
            rng=rng,
        )

        for lo, hi in windows:
            Xw = X_aug[lo:hi]
            yw = y[lo:hi]

            # IMPORTANT : on ne garde que les frames visibles pour le CRF ? -> non, on garde la séquence,
            # mais on force label "air" quand visible=False (cohérent avec vos règles).
            yw = np.array(yw, dtype=object)
            yw[~visible[lo:hi]] = "air"

            seq_feats.append(_to_crf_sequence_features(Xw, fn_aug, context_window=context_window))
            seq_labels.append([str(v) for v in yw.tolist()])

    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=c1,
        c2=c2,
        max_iterations=max_iterations,
        all_possible_transitions=True,
    )
    crf.fit(seq_feats, seq_labels)

    return {
        "model": crf,
        "imputer_medians": meds,
        "feature_names_base": feature_names_ref,
        "feature_names_aug": fn_aug,
        "context_window": context_window,
        "states": list(states),
        "rf_bundle": rf_bundle,  # stacking à l'inférence aussi
        "train_params": {
            "window_W": window_W,
            "neg_windows_per_point": neg_windows_per_point,
            "neg_min_gap": neg_min_gap,
            "c1": c1,
            "c2": c2,
            "max_iterations": max_iterations,
            "context_window": context_window,
        },
    }

def predict_actions_crf_stacked(
    ball_data: Dict[Any, Dict[str, Any]],
    crf_bundle: Dict[str, Any],
    add_extrapolate_pts: bool = True,
    pred_key: str = "pred_crf_action",

    # post-traitements
    collapse_segments_enabled: bool = True,
    collapse_mode: str = "max_score",
    min_segment_len: int = 1,
) -> Tuple[Dict[Any, Dict[str, Any]], Dict[str, Any]]:
    """
    Predict per-frame actions using a stacked CRF bundle.

    This applies the same preprocessing used during training:
    - physics feature extraction
    - median imputation
    - RF probability stacking
    - CRF inference

    Optionally, contiguous ``hit``/``bounce`` segments can be collapsed to a single
    representative frame using RF probabilities as scores.

    Parameters
    ----------
    ball_data:
        Frame-indexed dictionary describing ball tracking data.
    crf_bundle:
        Bundle returned by ``train_crf_model_stacked``.
    add_extrapolate_pts:
        Forwarded to feature extraction.
    pred_key:
        Key under which to store predictions in the enriched output.

    Post-processing parameters
    -------------------------
    collapse_segments_enabled, collapse_mode, min_segment_len:
        Forwarded to the segment-collapsing utility.

    Returns
    -------
    (enriched_ball_data, debug)
        - enriched_ball_data: dict with per-frame prediction stored under ``pred_key``
        - debug: auxiliary arrays (frames, visibility, predictions, RF probabilities, etc.)
    """

    crf = crf_bundle["model"]
    meds = crf_bundle["imputer_medians"]
    fn_base = crf_bundle["feature_names_base"]
    fn_aug = crf_bundle["feature_names_aug"]
    context_window = crf_bundle["context_window"]
    states = tuple(crf_bundle["states"])
    rf_bundle = crf_bundle["rf_bundle"]

    feat = tools_divers.build_frame_features(ball_data, add_extrapolate_pts=add_extrapolate_pts)
    frames = feat["frames"]
    x = feat["x"]; y = feat["y"]; visible = feat["visible"]

    # X physique -> imputer
    X_base = tools_divers.apply_median_imputer(feat["X"], meds)

    # stack probas RF
    X_aug, _, P = augment_X_with_rf_proba(X_base, fn_base, rf_bundle, states=states)

    # features CRF
    X_seq = _to_crf_sequence_features(X_aug, fn_aug, context_window=context_window)

    # prédiction CRF
    y_pred_seq = crf.predict_single(X_seq)
    pred = np.array(y_pred_seq, dtype=object)

    # règle métier: non visible => air
    pred[~visible] = "air"

    # scores pour collapse : on utilise probas RF (robuste)
    if collapse_segments_enabled:
        hit_k = states.index("hit")
        bounce_k = states.index("bounce")
        label_scores = {
            "hit": P[:, hit_k].astype(float),
            "bounce": P[:, bounce_k].astype(float),
        }

        pred_collapsed, events_idx = tools_divers.collapse_event_segments(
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

    # enrich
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
        "rf_proba": P,
    }
    return enriched, debug
