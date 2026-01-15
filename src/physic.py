from typing import Dict

import numpy as np
import pandas as pd

def compute_discrete_derivatives(
    frames: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute discrete derivatives vx, vy, ax, ay while accounting for potentially irregular time steps
    (non-consecutive frames). The implementation relies on np.gradient with `frames` as the time axis.

    """
    frames = np.asarray(frames, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(frames) < 3:
        # Not enough points for stable derivatives
        nan = np.full_like(x, np.nan, dtype=float)
        return {"vx": nan.copy(), "vy": nan.copy(), "ax": nan.copy(), "ay": nan.copy()}

    # First derivative
    vx = np.gradient(x, frames)
    vy = np.gradient(y, frames)

    # Second derivative
    ax = np.gradient(vx, frames)
    ay = np.gradient(vy, frames)

    return {"vx": vx, "vy": vy, "ax": ax, "ay": ay}


# -----------------------------
# 3) Geometric features: speed, angular change, curvature
# -----------------------------
def wrap_to_pi(angle: np.ndarray) -> np.ndarray:
    """
    Wrap an angle in radians to the interval (-pi, pi].
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi


def compute_geometric_features(
    frames: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    eps: float = 1e-9,
) -> Dict[str, np.ndarray]:
    """
    Compute geometric motion features from first- and second-order derivatives:

    - speed: v = ||v||
    - angle: theta = atan2(vy, vx)
    - dtheta: angular change rate (per frame), robust to angle wrapping
    - curvature: kappa = |x' y'' - y' x''| / (x'^2 + y'^2)^(3/2)

    Notes
    -----
    - dtheta is computed via unwrap + gradient for numerical stability.
    - curvature is set to 0 when the speed is too small (to avoid unstable divisions).
    """
    frames_f = np.asarray(frames, dtype=float)
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)
    ax = np.asarray(ax, dtype=float)
    ay = np.asarray(ay, dtype=float)

    speed = np.sqrt(vx**2 + vy**2)

    theta = np.arctan2(vy, vx)
    theta_unwrapped = np.unwrap(theta)

    if len(frames_f) >= 3:
        dtheta = np.gradient(theta_unwrapped, frames_f)
    else:
        dtheta = np.full_like(theta, np.nan, dtype=float)

    # Curvature
    num = np.abs(vx * ay - vy * ax)
    den = (vx**2 + vy**2) ** 1.5
    kappa = np.zeros_like(num, dtype=float)
    stable = den > eps
    kappa[stable] = num[stable] / den[stable]
    kappa[~stable] = 0.0

    return {
        "speed": speed,
        "theta": theta,
        "dtheta": dtheta,
        "curvature": kappa,
    }
