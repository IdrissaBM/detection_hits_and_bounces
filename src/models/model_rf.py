"""
RandomForest baselines and cross-validation utilities.

This module provides:
- A multi-class RandomForest classifier for frame-level prediction
  (``air``, ``hit``, ``bounce``)
- Simple sequence-level post-processing constraints
- K-fold cross-validation at the point level, with metrics aggregation support
"""

from typing import Dict, Any, Tuple, List, Optional, Callable
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import inspect

import tools
import metrics



def train_random_forest_model(
    ball_data_list: List[Dict[Any, Dict[str, Any]]],
    add_extrapolate_pts: bool = True,
    keep_air_ratio: float = 3.0,
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 2,
    random_state: int = 0,
) -> Dict[str, Any]:
    """
    Train a multi-class RandomForest classifier on frame-level features.

    The classifier is trained to predict one of: ``{"air", "hit", "bounce"}``.
    The function also:
    - Fits a median imputer on the full training set
    - Optionally downsamples the ``air`` class to reduce imbalance

    Parameters
    ----------
    ball_data_list:
        List of point identifiers, each loaded via ``tools.load_point``.
    add_extrapolate_pts:
        Forwarded to feature extraction.
    keep_air_ratio:
        Ratio controlling how many ``air`` examples are kept during downsampling.
    n_estimators, max_depth, min_samples_leaf, random_state:
        RandomForest hyperparameters.

    Returns
    -------
    dict
        A bundle with keys:
        - ``model``: fitted classifier
        - ``feature_names``: list of feature names
        - ``imputer_medians``: fitted median imputer values
        - ``classes``: classifier class labels
    """
    if RandomForestClassifier is None:
        raise ImportError("scikit-learn n'est pas disponible. Installez sklearn pour utiliser RandomForestClassifier.")

    X_all = []
    y_all = []
    feature_names = None

    for point_id in ball_data_list:
        ball_data = tools.load_point(point_id=point_id)
        X, y, frames, fnames, vis = tools.build_frame_features_and_labels(
            ball_data,
            add_extrapolate_pts=add_extrapolate_pts,
            label_key="action",
        )
        if feature_names is None:
            feature_names = fnames
        X_all.append(X)
        y_all.append(y)

    X_all = np.vstack(X_all)
    y_all = np.concatenate(y_all)

    # Imputer (fit sur train)
    meds = tools.fit_median_imputer(X_all)
    X_all = tools.apply_median_imputer(X_all, meds)

    # Downsample air
    rng = np.random.default_rng(random_state)
    X_train, y_train = tools.downsample_air(X_all, y_all, keep_air_ratio=keep_air_ratio, rng=rng)

    # Modèle
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    clf.fit(X_train, y_train)

    return {
        "model": clf,
        "feature_names": feature_names,
        "imputer_medians": meds,
        "classes": clf.classes_.tolist(),
    }

def postprocess_sequence_constraints(
    pred: np.ndarray,
    visible: np.ndarray,
    enforce_no_consecutive_bounce: bool = True,
    enforce_one_bounce_between_hits: bool = False,
) -> np.ndarray:
    """
    Apply lightweight sequence constraints to RF predictions.

    Rules:
    - Non-visible frames are forced to ``air``.
    - Optionally remove consecutive ``bounce`` events (except at sequence end).
    - Optionally enforce at most one ``bounce`` between two ``hit`` events.

    Parameters
    ----------
    pred:
        Predicted labels array of shape (T,).
    visible:
        Visibility mask of shape (T,).
    enforce_no_consecutive_bounce:
        If True, prunes bounce-bounce patterns when a future hit exists.
    enforce_one_bounce_between_hits:
        If True, keeps at most one bounce between hits.

    Returns
    -------
    np.ndarray
        Post-processed label sequence of shape (T,).
    """
    pred = pred.astype(object).copy()
    pred[~visible] = "air"

    events = [(i, pred[i]) for i in range(len(pred)) if pred[i] in ("hit", "bounce")]
    events.sort(key=lambda t: t[0])

    hit_positions = np.array([i for i, a in events if a == "hit"], dtype=int)

    def has_hit_after(idx: int) -> bool:
        return bool(len(hit_positions) > 0 and np.any(hit_positions > idx))

    if enforce_no_consecutive_bounce:
        keep = np.ones(len(events), dtype=bool)
        for k in range(len(events) - 1):
            i1, a1 = events[k]
            i2, a2 = events[k + 1]
            if a1 == "bounce" and a2 == "bounce" and has_hit_after(i2):
                # garder le premier (simple). Variante: garder celui avec meilleur score si vous le passez en argument.
                keep[k + 1] = False
        events = [events[k] for k in range(len(events)) if keep[k]]

    if enforce_one_bounce_between_hits:
        hit_idx = [i for i, a in events if a == "hit"]
        bounce_idx = [i for i, a in events if a == "bounce"]

        new_events = []
        for h_pos in range(len(hit_idx) - 1):
            h1 = hit_idx[h_pos]
            h2 = hit_idx[h_pos + 1]
            new_events.append((h1, "hit"))
            between = [b for b in bounce_idx if h1 < b < h2]
            if between:
                # garder le premier (simple). Variante: garder bounce au max de y ou au meilleur score.
                new_events.append((between[0], "bounce"))
        if hit_idx:
            new_events.append((hit_idx[-1], "hit"))
        # bounces après dernier hit
        last_hit = hit_idx[-1] if hit_idx else None
        for b in bounce_idx:
            if last_hit is None or b > last_hit:
                new_events.append((b, "bounce"))
        events = sorted(dict(new_events).items(), key=lambda t: t[0])

    # rebuild
    out = np.array(["air"] * len(pred), dtype=object)
    out[~visible] = "air"
    for i, a in events:
        if visible[i]:
            out[i] = a
    return out


def predict_supervised_actions_rf(
    ball_data: Dict[Any, Dict[str, Any]],
    model_bundle: Dict[str, Any],
    add_extrapolate_pts: bool = True,
    pred_key: str = "pred_sup_action",
    min_conf: float = 0.45,  # seuil sur proba max pour décider hit/bounce vs air
    enforce_no_consecutive_bounce: bool = True,
    enforce_one_bounce_between_hits: bool = False,
) -> Tuple[Dict[Any, Dict[str, Any]], Dict[str, Any]]:
    """
    Run RandomForest inference with confidence thresholding and constraints.

    Steps:
    1) Extract per-frame features and apply the trained median imputer.
    2) Compute per-class probabilities.
    3) Apply a confidence threshold: low-confidence predictions become ``air``.
    4) Enforce visibility and optional sequence constraints.

    Parameters
    ----------
    ball_data:
        Frame-indexed ball tracking data.
    model_bundle:
        Bundle returned by ``train_random_forest_model``.
    add_extrapolate_pts:
        Forwarded to feature extraction.
    pred_key:
        Output key for predicted labels.
    min_conf:
        Minimum max-probability required to predict an event class.
    enforce_no_consecutive_bounce, enforce_one_bounce_between_hits:
        Sequence constraint flags.

    Returns
    -------
    (enriched_ball_data, debug)
        - enriched_ball_data: dict with per-frame prediction stored under ``pred_key``
        - debug: frames, probabilities, confidences, indices of predicted events, etc.
    """
    clf = model_bundle["model"]
    meds = model_bundle["imputer_medians"]

    X, y_true, frames, feature_names, visible = tools.build_frame_features_and_labels(
        ball_data,
        add_extrapolate_pts=add_extrapolate_pts,
        label_key="action",
    )
    X = tools.apply_median_imputer(X, meds)

    proba = clf.predict_proba(X)  # (N, C)
    classes = list(clf.classes_)

    # prédiction brute
    pred_class = np.array([classes[int(np.argmax(p))] for p in proba], dtype=object)
    pred_conf = np.max(proba, axis=1)

    # seuil confiance: si pas assez sûr => air
    pred_class = pred_class.copy()
    pred_class[pred_conf < min_conf] = "air"

    # non visible => air
    pred_class[~visible] = "air"

    # contraintes séquence
    pred_class = postprocess_sequence_constraints(
        pred_class,
        visible=visible,
        enforce_no_consecutive_bounce=enforce_no_consecutive_bounce,
        enforce_one_bounce_between_hits=enforce_one_bounce_between_hits,
    )

    pred_hit_idx = np.where(pred_class == "hit")[0].astype(int)
    pred_bounce_idx = np.where(pred_class == "bounce")[0].astype(int)

    # enrichir dict
    enriched = {}
    # normaliser clés int/str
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
        enriched[str(int(f))][pred_key] = str(pred_class[i])

    debug = {
        "frames": frames,
        "visible": visible,
        "X": X,
        "proba": proba,
        "pred_conf": pred_conf,
        "pred_actions": pred_class,
        "pred_hit_idx": pred_hit_idx,
        "pred_bounce_idx": pred_bounce_idx,
        "feature_names": feature_names,
        "classes": classes,
    }
    return enriched, debug



def _kfold_indices(n: int, k: int, seed: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generate shuffled K-fold splits for point indices.

    Parameters
    ----------
    n:
        Total number of points.
    k:
        Number of folds.
    seed:
        RNG seed.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        List of (train_idx, val_idx) arrays for each fold.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)

    splits = []
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        splits.append((train_idx, val_idx))
    return splits



def rf_kfold_cv_by_point(
    points: List[Dict[Any, Dict[str, Any]]],
    param_grid: List[Dict[str, Any]],
    k: int = 5,
    seed: int = 0,
    tol_frames: int = 5,
    add_extrapolate_pts: bool = True,
    score_key: str = "overall.micro_f1_mean_hit_bounce",  # critère de ranking
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run point-level K-fold cross-validation for RandomForest configurations.

    Each configuration can specify:
    - Training hyperparameters (e.g., ``n_estimators``, ``keep_air_ratio``)
    - Inference/post-processing hyperparameters (e.g., ``min_conf`` and constraints)
    The function trains on K-1 folds, evaluates on the held-out fold using the
    provided metrics aggregation utilities, and returns a ranked summary.

    Parameters
    ----------
    points:
        List of point identifiers.
    param_grid:
        List of hyperparameter dictionaries.
    k:
        Number of folds.
    seed:
        RNG seed for fold shuffling and downsampling.
    tol_frames:
        Temporal tolerance (in frames) used by metrics aggregation.
    add_extrapolate_pts:
        Forwarded to feature extraction.
    score_key:
        Key path selecting the metric used for ranking configurations.
    verbose:
        If True, prints progress.

    Returns
    -------
    dict
        Contains:
        - ``results``: a pandas DataFrame (if pandas is available) or list of dicts
        - ``fold_details``: per-fold metrics
        - ``best_config``: top-ranked configuration summary
    """
    n = len(points)
    splits = _kfold_indices(n, k, seed=seed)

    # introspection pour supporter vos deux versions (avec ou sans predict_kwargs=...)
    agg_sig = inspect.signature(metrics.aggregate_precision_recall_metrics)
    agg_has_predict_kwargs = "predict_kwargs" in agg_sig.parameters

    results_rows = []
    fold_details = []

    for cfg_id, cfg in enumerate(param_grid):
        # --- séparer params train vs inference ---
        train_params = dict(cfg)
        infer_params = dict(cfg)

        # clés attendues train
        train_keys = {"keep_air_ratio", "n_estimators", "max_depth", "min_samples_leaf", "random_state"}
        infer_keys = {"min_conf", "enforce_no_consecutive_bounce", "enforce_one_bounce_between_hits", "pred_key"}

        train_params = {k: train_params[k] for k in train_params.keys() if k in train_keys}
        infer_params = {k: infer_params[k] for k in infer_params.keys() if k in infer_keys}

        # defaults inference raisonnables
        infer_params.setdefault("min_conf", 0.45)
        infer_params.setdefault("enforce_no_consecutive_bounce", True)
        infer_params.setdefault("enforce_one_bounce_between_hits", False)
        infer_params.setdefault("pred_key", "pred_sup_action")

        fold_metrics = []

        for fold_i, (train_idx, val_idx) in enumerate(splits):
            train_points = [points[i] for i in train_idx.tolist()]
            val_points   = [points[i] for i in val_idx.tolist()]

            # ----- TRAIN -----
            bundle = train_random_forest_model(
                train_points,
                add_extrapolate_pts=add_extrapolate_pts,
                keep_air_ratio=train_params.get("keep_air_ratio", 3.0),
                n_estimators=train_params.get("n_estimators", 300),
                max_depth=train_params.get("max_depth", None),
                min_samples_leaf=train_params.get("min_samples_leaf", 2),
                random_state=train_params.get("random_state", seed),
            )

            # predict_fn RF
            predict_fn = lambda bd, **kw: predict_supervised_actions_rf(
                bd, model_bundle=bundle, **kw
            )

            agg = metrics.aggregate_precision_recall_metrics(
                points=val_points,
                predict_fn=predict_fn,
                tol_frames=tol_frames,
                add_extrapolate_pts=add_extrapolate_pts,
                verbose=False,
                k_worst=0,
                **infer_params,
                )


            fold_metrics.append(agg)

            # stocker quelques infos fold-level
            fold_details.append({
                "cfg_id": cfg_id,
                "fold": fold_i,
                "n_train_points": int(len(train_points)),
                "n_val_points": int(len(val_points)),
                "config": cfg,
                "metrics": agg,
            })

        # ----- AGRÉGATION SUR LES K FOLDS POUR CETTE CONFIG -----
        def extract_score(agg_dict, score_key: str):
            # ex: "overall.micro_f1_mean_hit_bounce"
            path = score_key.split(".")
            return float(tools._safe_get(agg_dict, path, default=np.nan))

        scores = np.array([extract_score(m, score_key) for m in fold_metrics], dtype=float)

        # quelques métriques utiles à moyenner
        hit_micro_f1 = np.array([tools._safe_get(m, ["hit","micro","f1"]) for m in fold_metrics], dtype=float)
        bounce_micro_f1 = np.array([tools._safe_get(m, ["bounce","micro","f1"]) for m in fold_metrics], dtype=float)
        hit_micro_prec = np.array([tools._safe_get(m, ["hit","micro","precision"]) for m in fold_metrics], dtype=float)
        hit_micro_rec = np.array([tools._safe_get(m, ["hit","micro","recall"]) for m in fold_metrics], dtype=float)
        bounce_micro_prec = np.array([tools._safe_get(m, ["bounce","micro","precision"]) for m in fold_metrics], dtype=float)
        bounce_micro_rec = np.array([tools._safe_get(m, ["bounce","micro","recall"]) for m in fold_metrics], dtype=float)

        row = {
            "cfg_id": cfg_id,
            # hyperparams (vous les verrez dans le tableau)
            **{f"hp_{k}": v for k, v in cfg.items()},
            # score de sélection
            "score_mean": float(np.nanmean(scores)),
            "score_std": float(np.nanstd(scores)),
            # détails hits/bounces (micro)
            "hit_micro_f1_mean": float(np.nanmean(hit_micro_f1)),
            "hit_micro_f1_std": float(np.nanstd(hit_micro_f1)),
            "bounce_micro_f1_mean": float(np.nanmean(bounce_micro_f1)),
            "bounce_micro_f1_std": float(np.nanstd(bounce_micro_f1)),
            "hit_micro_precision_mean": float(np.nanmean(hit_micro_prec)),
            "hit_micro_recall_mean": float(np.nanmean(hit_micro_rec)),
            "bounce_micro_precision_mean": float(np.nanmean(bounce_micro_prec)),
            "bounce_micro_recall_mean": float(np.nanmean(bounce_micro_rec)),
            # settings
            "k": k,
            "tol_frames": tol_frames,
        }
        results_rows.append(row)

        if verbose:
            print(f"[cfg {cfg_id}/{len(param_grid)-1}] score_mean={row['score_mean']:.4f} (+/- {row['score_std']:.4f})")

    # tri desc sur score_mean
    results_rows_sorted = sorted(results_rows, key=lambda r: r["score_mean"], reverse=True)
    best = results_rows_sorted[0] if results_rows_sorted else None

    # DataFrame si dispo
    try:
        import pandas as pd
        results_df = pd.DataFrame(results_rows_sorted)
        # rendre le tableau plus lisible: colonnes clés en premier
        first_cols = ["cfg_id", "score_mean", "score_std",
                      "hit_micro_f1_mean", "bounce_micro_f1_mean",
                      "hit_micro_precision_mean", "hit_micro_recall_mean",
                      "bounce_micro_precision_mean", "bounce_micro_recall_mean",
                      "k", "tol_frames"]
        other_cols = [c for c in results_df.columns if c not in first_cols]
        results_df = results_df[first_cols + other_cols]
        results_obj = results_df
    except Exception:
        results_obj = results_rows_sorted

    return {
        "results": results_obj,
        "fold_details": fold_details,
        "best_config": best,
        "score_key": score_key,
    }
