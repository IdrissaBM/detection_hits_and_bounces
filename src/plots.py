from typing import Dict, Any, Optional, Tuple, List, Callable

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tools
import physic

# Deduplicate legends
def dedup_legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    uniq = {}
    for h, l in zip(handles, labels):
        if l not in uniq:
            uniq[l] = h
    ax.legend(list(uniq.values()), list(uniq.keys()), loc="upper left")

def plot_point_timeseries(point_ID: int):
    ball_data = tools.load_point(point_id=point_ID)
    # Ground-truth events
    true_hits, true_bounces = tools.extract_hit_bounce_frames(ball_data)

    # Parse full timeline (keep non-visible frames; x/y may be NaN)
    parsed = tools.parse_ball_json(
        ball_data, visible_only=False, require_xy=True, add_extrapolate_pts=True
    )
    frames = parsed["frames"]
    x = parsed["x"]
    y = parsed["y"]
    visible = parsed["visible"]

    # Plot x(t) and y(t) for visible frames (to keep the plot readable)
    mask = visible & np.isfinite(x) & np.isfinite(y)
    frames_plot = frames[mask]
    x_plot = x[mask]
    y_plot = y[mask]

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax_x, ax_y = axes

    ax_x.plot(frames_plot, x_plot, marker="o", linestyle="-", label="x (pixels)")
    ax_y.plot(frames_plot, y_plot, marker="o", linestyle="-", label="y (pixels)")

    ax_x.set_ylabel("x (pixels)")
    ax_y.set_ylabel("y (pixels)")
    ax_y.set_xlabel("Frame")

    # Add vertical lines for ground-truth hits/bounces
    for h in true_hits:
        ax_x.axvline(h, linestyle="--", alpha=0.7, label="True Hit", color="g")
        ax_y.axvline(h, linestyle="--", alpha=0.7, label="True Hit", color="g")

    for b in true_bounces:
        ax_x.axvline(b, linestyle="--", alpha=0.7, label="True Bounce", color="r")
        ax_y.axvline(b, linestyle="--", alpha=0.7, label="True Bounce", color="r")

    dedup_legend(ax_x)
    dedup_legend(ax_y)

    plt.tight_layout()
    plt.show()
# -----------------------------
# 4) Plot vx, vy, ax, ay for a given point (inspired by the original helper)
# -----------------------------
def plot_derivatives_timeseries(
    point_ID: int,
    folder_path_back: str,
    visible_only: bool = True,
    show_events: bool = True,
) -> None:
    """
    Load point data, parse the trajectory, compute vx/vy/ax/ay, and plot the four resulting time series.

    If show_events=True, vertical markers for ground-truth hits/bounces are overlaid.
    """

    ball_data = tools.load_point(point_id=point_ID)

    # Extract hits/bounces from the raw JSON (even if we later filter with visible_only)
    hits, bounces = tools.extract_hit_bounce_frames(ball_data)

    parsed = tools.parse_ball_json(ball_data, visible_only=visible_only, require_xy=True)
    frames = parsed["frames"]
    x = parsed["x"]
    y = parsed["y"]

    if len(frames) < 3:
        print(f"[plot_derivatives_timeseries] Pas assez de points visibles pour point_ID={point_ID}.")
        return

    deriv = physic.compute_discrete_derivatives(frames, x, y)
    vx, vy, ax, ay = deriv["vx"], deriv["vy"], deriv["ax"], deriv["ay"]

    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    ax_vx, ax_vy, ax_ax, ax_ay = axes

    ax_vx.plot(frames, vx, marker="o", linestyle="-", label="vx (px/frame)")
    ax_vy.plot(frames, vy, marker="o", linestyle="-", label="vy (px/frame)")
    ax_ax.plot(frames, ax, marker="o", linestyle="-", label="ax (px/frame²)")
    ax_ay.plot(frames, ay, marker="o", linestyle="-", label="ay (px/frame²)")

    ax_vx.set_ylabel("vx")
    ax_vy.set_ylabel("vy")
    ax_ax.set_ylabel("ax")
    ax_ay.set_ylabel("ay")
    ax_ay.set_xlabel("Frame")

    for a in axes:
        a.legend(loc="upper left")

    if show_events:
        for h in hits:
            for a in axes:
                a.axvline(h, color="g", linestyle="--", alpha=0.6, label="Hit")
        for b in bounces:
            for a in axes:
                a.axvline(b, color="r", linestyle="--", alpha=0.6, label="Bounce")
    

    # Consistent x-axis limits
    all_frames_for_limits = frames.tolist()
    if show_events:
        all_frames_for_limits += hits + bounces
    if all_frames_for_limits:
        x_min = min(all_frames_for_limits) - 5
        x_max = max(all_frames_for_limits) + 5
        ax_vx.set_xlim(x_min, x_max)
    for ax in axes :
        dedup_legend(ax)

    plt.tight_layout()
    plt.legend()


def plot_geometric_timeseries(
    point_ID: int,
    folder_path_back: str,
    visible_only: bool = True,
    show_events: bool = True,
) -> None:
    """
    Plot four geometric time series as a function of frame index:

    - speed v
    - angle theta
    - dtheta (angular change rate)
    - curvature kappa

    If show_events=True, ground-truth hits (green) and bounces (red) are overlaid.
    """

    ball_data = tools.load_point(point_id=point_ID)

    hits, bounces = tools.extract_hit_bounce_frames(ball_data)

    parsed = tools.parse_ball_json(ball_data, visible_only=visible_only, require_xy=True)
    frames = parsed["frames"]
    x = parsed["x"]
    y = parsed["y"]

    if len(frames) < 3:
        print(f"[plot_geometric_timeseries] Pas assez de points visibles pour point_ID={point_ID}.")
        return

    deriv = physic.compute_discrete_derivatives(frames, x, y)
    geom = physic.compute_geometric_features(
        frames=frames,
        vx=deriv["vx"],
        vy=deriv["vy"],
        ax=deriv["ax"],
        ay=deriv["ay"],
    )

    speed = geom["speed"]
    theta = geom["theta"]
    dtheta = geom["dtheta"]
    kappa = geom["curvature"]

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    ax_v, ax_th, ax_dth, ax_k = axes

    ax_v.plot(frames, speed, marker="o", linestyle="-", label="speed v (px/frame)")
    ax_th.plot(frames, theta, marker="o", linestyle="-", label="theta (rad)")
    ax_dth.plot(frames, dtheta, marker="o", linestyle="-", label="dtheta (rad/frame)")
    ax_k.plot(frames, kappa, marker="o", linestyle="-", label="curvature kappa (1/px)")

    ax_v.set_ylabel("v")
    ax_th.set_ylabel("theta")
    ax_dth.set_ylabel("dtheta")
    ax_k.set_ylabel("kappa")
    ax_k.set_xlabel("Frame")

    for ax in axes:
        ax.legend(loc="upper left")

    if show_events:
        for h in hits:
            for ax in axes:
                ax.axvline(h, color="g", linestyle="--", alpha=0.6, label="Hit")
        for b in bounces:
            for ax in axes:
                ax.axvline(b, color="r", linestyle="--", alpha=0.6, label="Bounce")

    # Consistent x-axis limits
    all_frames_for_limits = frames.tolist()
    if show_events:
        all_frames_for_limits += hits + bounces
    if all_frames_for_limits:
        x_min = min(all_frames_for_limits) - 5
        x_max = max(all_frames_for_limits) + 5
        ax_v.set_xlim(x_min, x_max)

    for ax in axes :
        dedup_legend(ax)

    plt.tight_layout()
    plt.legend()
    plt.show()


def plot_xy_with_true_and_pred_events_generic(
    point_ID: int,
    folder_path_back: str,
    predict_fn: Callable[..., Tuple[Dict[Any, Dict[str, Any]], Dict[str, Any]]],
    predict_kwargs: Optional[Dict[str, Any]] = None,
    add_extrapolate_pts: bool = True,
    show_only_visible_xy: bool = True,
    title: Optional[str] = None,
) -> None:
    """
    Load point data, run an injected prediction function, and plot x(t) and y(t) with events:

    - On the x subplot: ground-truth hit/bounce markers.
    - On the y subplot: predicted hit/bounce markers.

    Prediction function contract
    ----------------------------
    predict_fn(ball_data, **kwargs) must return (enriched, debug) where debug contains at least:
    - "frames"
    - "pred_hit_idx"
    - "pred_bounce_idx"

    Optional debug keys:
    - "x", "y", "visible" (if absent, the function re-parses the JSON).
    """
    if predict_kwargs is None:
        predict_kwargs = {}


    ball_data = tools.load_point(point_id=point_ID)

    # --- Ground-truth events (via the adapted extract_hit_bounce_frames) ---
    true_hits, true_bounces = tools.extract_hit_bounce_frames(ball_data)

    # --- Predict ---
    _, debug = predict_fn(ball_data, **predict_kwargs)

    # --- Get timeline arrays ---
    frames = debug.get("frames", None)
    if frames is None:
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
    else:
        x = debug.get("x", None)
        y = debug.get("y", None)
        visible = debug.get("visible", None)
        if x is None or y is None or visible is None:
            parsed = tools.parse_ball_json(
                ball_data,
                visible_only=False,
                require_xy=True,
                add_extrapolate_pts=add_extrapolate_pts,
            )
            x = parsed["x"]
            y = parsed["y"]
            visible = parsed["visible"]

    # --- Pred events: indices -> frames ---
    pred_hit_idx = np.asarray(debug.get("pred_hit_idx", []), dtype=int)
    pred_bounce_idx = np.asarray(debug.get("pred_bounce_idx", []), dtype=int)

    pred_hits_frames = [int(frames[i]) for i in pred_hit_idx.tolist() if 0 <= i < len(frames)]
    pred_bounces_frames = [int(frames[i]) for i in pred_bounce_idx.tolist() if 0 <= i < len(frames)]

    # --- Mask for plotting x/y ---
    if show_only_visible_xy:
        mask = (visible.astype(bool)) & np.isfinite(x) & np.isfinite(y)
        frames_plot = frames[mask]
        x_plot = x[mask]
        y_plot = y[mask]
    else:
        frames_plot = frames
        x_plot = x
        y_plot = y

    # --- Plot ---
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax_x, ax_y = axes

    ax_x.plot(frames_plot, x_plot, marker="o", linestyle="-", label="x (pixels)")
    ax_y.plot(frames_plot, y_plot, marker="o", linestyle="-", label="y (pixels)")

    ax_x.set_ylabel("x (pixels)")
    ax_y.set_ylabel("y (pixels)")
    ax_y.set_xlabel("Frame")

    # --- Vertical lines: True (ONLY on ax_x) ---
    for h in true_hits:
        ax_x.axvline(h, color="g", linestyle="--", alpha=0.7, label="True Hit")
    for b in true_bounces:
        ax_x.axvline(b, color="r", linestyle="--", alpha=0.7, label="True Bounce")

    # --- Vertical lines: Pred (ONLY on ax_y) ---
    for h in pred_hits_frames:
        ax_y.axvline(h, color="g", linestyle=":", alpha=0.9, label="Pred Hit")
    for b in pred_bounces_frames:
        ax_y.axvline(b, color="r", linestyle=":", alpha=0.9, label="Pred Bounce")

    dedup_legend(ax_x)
    dedup_legend(ax_y)

    # --- Limits ---
    all_frames_for_limits = (
        frames_plot.tolist()
        + true_hits + true_bounces
        + pred_hits_frames + pred_bounces_frames
    )
    if all_frames_for_limits:
        ax_x.set_xlim(min(all_frames_for_limits) - 5, max(all_frames_for_limits) + 5)

    if title is None:
        title = f"Point {point_ID} — True events (x) vs Pred events (y)"
    fig.suptitle(title)

    plt.tight_layout()
    plt.show()

def plot_overall_metrics_barchart(
    overall_by_model: Dict[str, Dict[str, float]],
    metrics_to_plot: List[str] = ("macro_f1_mean_hit_bounce", "micro_f1_mean_hit_bounce"),
    title: str = "Test-set performance comparison (overall metrics)"
):
    """
    Parameters
    ----------
    overall_by_model:
        Example:
        {
          "RF": {"macro_f1_mean_hit_bounce": 0.66, "micro_f1_mean_hit_bounce": 0.67},
          "RF+Viterbi": {...},
          ...
        }
    metrics_to_plot:
        Keys extracted from each overall dict.
    """
    model_names = list(overall_by_model.keys())
    if len(model_names) == 0:
        print("Nothing to plot.")
        return

    # Build a compact summary table
    rows = []
    for name in model_names:
        row = {"model": name}
        for met in metrics_to_plot:
            row[met] = float(overall_by_model[name].get(met, np.nan))
        rows.append(row)

    df = pd.DataFrame(rows).set_index("model")

    # Grouped bar chart
    x = np.arange(len(model_names))
    n_met = len(metrics_to_plot)
    width = 0.8 / max(n_met, 1)

    fig, ax = plt.subplots(figsize=(10, 4))
    for j, met in enumerate(metrics_to_plot):
        vals = df[met].values
        ax.bar(x + (j - (n_met - 1) / 2) * width, vals, width, label=met)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.show()
