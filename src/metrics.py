from typing import Dict, Any, Tuple, List, Optional, Callable
import numpy as np

import tools



def match_events_with_tolerance(
    true_frames: List[int],
    pred_frames: List[int],
    tol: int = 3,
) -> Tuple[int, int, int, Dict[str, List[Tuple[int, int]]]]:
    """
    Match predicted and ground-truth events with a frame-level tolerance.

    Matching rules
    --------------
    - A prediction is counted as a true positive (TP) if it can be matched to a ground-truth event
      within a distance <= tol frames.
    - One-to-one matching: each ground-truth event can be matched at most once.
    - Greedy strategy: iterate predictions in chronological order and match each prediction to the
      closest available ground-truth event within tolerance.

    Returns
    -------
    tp, fp, fn, details
        details["matches"] = [(pred_frame, true_frame), ...]
        details["unmatched_pred"] = [pred_frame, ...]
        details["unmatched_true"] = [true_frame, ...]
    """
    true_arr = np.array(sorted(true_frames), dtype=int)
    pred_arr = np.array(sorted(pred_frames), dtype=int)

    used_true = np.zeros(len(true_arr), dtype=bool)
    matches: List[Tuple[int, int]] = []

    for p in pred_arr:
        if len(true_arr) == 0:
            break
        dists = np.abs(true_arr - p)
        # candidates within tolerance and not already used
        candidates = np.where((dists <= tol) & (~used_true))[0]
        if len(candidates) == 0:
            continue
        # pick the closest match
        j = candidates[np.argmin(dists[candidates])]
        used_true[j] = True
        matches.append((int(p), int(true_arr[j])))

    tp = len(matches)
    fp = int(len(pred_arr) - tp)
    fn = int(len(true_arr) - tp)

    unmatched_pred = [int(p) for p in pred_arr if all(p != m[0] for m in matches)]
    unmatched_true = [int(t) for i, t in enumerate(true_arr) if not used_true[i]]

    details = {
        "matches": matches,
        "unmatched_pred": unmatched_pred,
        "unmatched_true": unmatched_true,
    }
    return tp, fp, fn, details

def precision_recall_f1(
    true_frames: List[int],
    pred_frames: List[int],
    tol: int = 5,
) -> Dict[str, float]:
    """
    Compute precision, recall, and F1 using one-to-one matching within ±tol frames.

    In addition to the classification metrics, the function reports the mean absolute timing error
    (in frames) computed over true positives.
    """
    tp, fp, fn, details = match_events_with_tolerance(true_frames, pred_frames, tol=tol)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    if tp > 0:
        mae = float(np.mean([abs(p - t) for p, t in details["matches"]]))
    else:
        mae = float("nan")

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_abs_error_frames": mae,
        "n_true": float(len(true_frames)),
        "n_pred": float(len(pred_frames)),
    }

def evaluate_point_precision_recall_generic(
    test_point: int,
    predict_fn,
    tol_frames: int = 3,
    **predict_kwargs,
) -> Dict[str, Dict[str, float]]:
    ball_data = tools.load_point(point_id=test_point)
    true_hits, true_bounces = tools.extract_hit_bounce_frames(ball_data)

    _, debug = predict_fn(ball_data, **predict_kwargs)

    frames = debug["frames"]
    pred_hits = [int(frames[i]) for i in debug["pred_hit_idx"].tolist()]
    pred_bounces = [int(frames[i]) for i in debug["pred_bounce_idx"].tolist()]

    hit_metrics = precision_recall_f1(true_hits, pred_hits, tol=tol_frames)
    bounce_metrics = precision_recall_f1(true_bounces, pred_bounces, tol=tol_frames)

    return {"hit": hit_metrics, "bounce": bounce_metrics}

def aggregate_precision_recall_metrics(
    points: List[Dict[Any, Dict[str, Any]]],
    predict_fn,
    tol_frames: int = 3,
    add_extrapolate_pts: bool = True,
    verbose: bool = False,
    point_ids: Optional[List[Any]] = None,
    k_worst: int = 10,
    worst_by: str = "macro_f1_mean",
    **predict_kwargs,
) -> Dict[str, Any]:
    """
    Aggregate per-point hit/bounce precision-recall metrics over a dataset.

    """
    if point_ids is not None and len(point_ids) != len(points):
        raise ValueError("Si point_ids est fourni, il doit avoir la même longueur que points.")

    per_point_metrics = []
    for idx, bd in enumerate(points):
        m = evaluate_point_precision_recall_generic(
            bd,
            predict_fn=predict_fn,
            tol_frames=tol_frames,
            add_extrapolate_pts=add_extrapolate_pts,
            **predict_kwargs,
        )
        per_point_metrics.append(m)
        if verbose and (idx % 25 == 0):
            print(f"[{idx}/{len(points)}] done")

    def _aggregate_class(class_name: str) -> Dict[str, Any]:
        tps = np.array([pp[class_name]["tp"] for pp in per_point_metrics], dtype=float)
        fps = np.array([pp[class_name]["fp"] for pp in per_point_metrics], dtype=float)
        fns = np.array([pp[class_name]["fn"] for pp in per_point_metrics], dtype=float)

        precs = np.array([pp[class_name]["precision"] for pp in per_point_metrics], dtype=float)
        recs  = np.array([pp[class_name]["recall"] for pp in per_point_metrics], dtype=float)
        f1s   = np.array([pp[class_name]["f1"] for pp in per_point_metrics], dtype=float)

        maes = np.array([pp[class_name]["mean_abs_error_frames"] for pp in per_point_metrics], dtype=float)

        TP = float(np.nansum(tps)); FP = float(np.nansum(fps)); FN = float(np.nansum(fns))
        micro_prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        micro_rec  = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        micro_f1   = (2 * micro_prec * micro_rec / (micro_prec + micro_rec)) if (micro_prec + micro_rec) > 0 else 0.0

        macro_prec = float(np.nanmean(precs)) if len(precs) else 0.0
        macro_rec  = float(np.nanmean(recs)) if len(recs) else 0.0
        macro_f1   = float(np.nanmean(f1s)) if len(f1s) else 0.0

        maes_valid = maes[np.isfinite(maes)]
        timing = {
            "mae_mean": float(np.mean(maes_valid)) if len(maes_valid) else float("nan"),
            "mae_median": float(np.median(maes_valid)) if len(maes_valid) else float("nan"),
            "n_points_with_tp": float(len(maes_valid)),
        }

        n_true_total = float(np.nansum([pp[class_name]["n_true"] for pp in per_point_metrics]))
        n_pred_total = float(np.nansum([pp[class_name]["n_pred"] for pp in per_point_metrics]))
        ratio_pred_true = (n_pred_total / n_true_total) if n_true_total > 0 else float("nan")

        dist = {
            "f1_median": float(np.median(f1s)) if len(f1s) else 0.0,
            "f1_p25": float(np.percentile(f1s, 25)) if len(f1s) else 0.0,
            "f1_p75": float(np.percentile(f1s, 75)) if len(f1s) else 0.0,
        }

        return {
            "micro": {"tp": TP, "fp": FP, "fn": FN, "precision": micro_prec, "recall": micro_rec, "f1": micro_f1},
            "macro": {"precision": macro_prec, "recall": macro_rec, "f1": macro_f1},
            "timing": timing,
            "volume": {"n_true_total": n_true_total, "n_pred_total": n_pred_total, "pred_true_ratio": ratio_pred_true},
            "distribution": dist,
        }

    hit_agg = _aggregate_class("hit")
    bounce_agg = _aggregate_class("bounce")

    overall = {
        "macro_f1_mean_hit_bounce": float((hit_agg["macro"]["f1"] + bounce_agg["macro"]["f1"]) / 2.0),
        "micro_f1_mean_hit_bounce": float((hit_agg["micro"]["f1"] + bounce_agg["micro"]["f1"]) / 2.0),
    }

    # worst points
    worst_rows = []
    for i, pp in enumerate(per_point_metrics):
        pid = point_ids[i] if point_ids is not None else i
        hit = pp["hit"]; bounce = pp["bounce"]
        worst_rows.append({
            "point_id": pid,
            "hit_f1": float(hit["f1"]),
            "bounce_f1": float(bounce["f1"]),
            "macro_f1_mean": float((hit["f1"] + bounce["f1"]) / 2.0),
            "hit_precision": float(hit["precision"]),
            "hit_recall": float(hit["recall"]),
            "bounce_precision": float(bounce["precision"]),
            "bounce_recall": float(bounce["recall"]),
            "hit_tp": float(hit["tp"]), "hit_fp": float(hit["fp"]), "hit_fn": float(hit["fn"]),
            "bounce_tp": float(bounce["tp"]), "bounce_fp": float(bounce["fp"]), "bounce_fn": float(bounce["fn"]),
            "hit_n_true": float(hit["n_true"]), "hit_n_pred": float(hit["n_pred"]),
            "bounce_n_true": float(bounce["n_true"]), "bounce_n_pred": float(bounce["n_pred"]),
        })

    if worst_by not in {"macro_f1_mean", "hit_f1", "bounce_f1"}:
        raise ValueError("worst_by doit être dans {'macro_f1_mean','hit_f1','bounce_f1'}")

    worst_rows_sorted = sorted(worst_rows, key=lambda r: (r[worst_by], r["macro_f1_mean"]))
    worst_points = worst_rows_sorted[: min(k_worst, len(worst_rows_sorted))]

    return {
        "settings": {
            "n_points": len(points),
            "tol_frames": tol_frames,
            "add_extrapolate_pts": add_extrapolate_pts,
            "predict_kwargs": dict(predict_kwargs),
            "worst_by": worst_by,
            "k_worst": k_worst,
        },
        "hit": hit_agg,
        "bounce": bounce_agg,
        "overall": overall,
        "worst_points": worst_points,
    }
