"""
BiLSTM sequence tagger for frame-level action classification.

This module trains a bidirectional LSTM to label each frame as ``air``, ``hit``,
or ``bounce`` using physics-derived features. It includes:
- Median imputation for missing values
- Standard scaling (mean/std) fit on training data
- Padded batching with an ignore index for variable-length sequences
- Optional post-processing to collapse contiguous event segments
"""

import numpy as np
from typing import Dict, Any, Tuple, List, Optional, Callable
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import tools

def fit_standard_scaler(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-feature mean and standard deviation (NaN-aware).

    Parameters
    ----------
    X:
        Input matrix of shape (N, D). NaNs are ignored when computing statistics.

    Returns
    -------
    (mean, std)
        Arrays of shape (D,). Standard deviations below ``1e-8`` are clipped to 1.0.
    """
    X = np.asarray(X, dtype=float)
    mean = np.nanmean(X, axis=0)
    std = np.nanstd(X, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std

def apply_standard_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """
    Apply standard scaling using precomputed statistics.

    Parameters
    ----------
    X:
        Input matrix of shape (N, D).
    mean, std:
        Arrays of shape (D,) as returned by ``fit_standard_scaler``.

    Returns
    -------
    np.ndarray
        Scaled matrix of shape (N, D).
    """
    X = np.asarray(X, dtype=float)
    return (X - mean) / std


def train_lstm_model(
    train_points: List[Dict[Any, Dict[str, Any]]],
    add_extrapolate_pts: bool = True,
    label_key: str = "action",
    hidden_size: int = 64,
    num_layers: int = 1,
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 15,
    batch_size: int = 16,
    class_weight_air: float = 0.2,   # réduire le poids de "air" (souvent utile)
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Train a bidirectional LSTM model for sequence labeling.

    The training pipeline:
    1) Load each point and extract per-frame features and labels.
    2) Fit a median imputer and a standard scaler on all training frames.
    3) Build variable-length sequences (one per point).
    4) Train a BiLSTM with a linear head using cross-entropy with optional class
       weighting (typically down-weighting the ``air`` class).

    Parameters
    ----------
    train_points:
        List of point identifiers. Each is resolved via ``tools.load_point``.
    add_extrapolate_pts:
        Forwarded to feature extraction.
    label_key:
        Label field to extract at frame level.
    hidden_size, num_layers, dropout:
        LSTM architecture parameters.
    lr, weight_decay:
        Optimizer hyperparameters (AdamW).
    epochs, batch_size:
        Training loop parameters.
    class_weight_air:
        Relative weight for the ``air`` class in the loss.
    device:
        Torch device string (e.g., ``"cpu"`` or ``"cuda"``). If None, auto-select.

    Returns
    -------
    dict
        A bundle containing the trained model, preprocessing statistics, and metadata
        required for inference.
    """

    states = ["air", "hit", "bounce"]
    state2id = {s: i for i, s in enumerate(states)}

    # 1) fit imputer + scaler sur toutes les frames train
    X_all = []
    feats_cache = []
    labels_cache = []
    for point in train_points:
        bd = tools.load_point(point_id=point)
        feat = tools.build_frame_features(bd, add_extrapolate_pts=add_extrapolate_pts)
        frames = feat["frames"]
        visible = feat["visible"]
        y = tools.extract_frame_labels_from_ball_data(bd, frames, visible, label_key=label_key)
        feats_cache.append(feat)
        labels_cache.append(y)
        X_all.append(feat["X"])
    X_all = np.vstack(X_all)
    meds = tools.fit_median_imputer(X_all)
    X_all_imp = tools.apply_median_imputer(X_all, meds)
    mean, std = fit_standard_scaler(X_all_imp)

    # 2) construire séquences (list of arrays)
    X_seqs = []
    y_seqs = []
    for feat, y in zip(feats_cache, labels_cache):
        X = tools.apply_median_imputer(feat["X"], meds)
        X = apply_standard_scaler(X, mean, std)
        y_ids = np.array([state2id[str(v)] for v in y.tolist()], dtype=int)
        X_seqs.append(X.astype(np.float32))
        y_seqs.append(y_ids.astype(np.int64))

    # dataset + collate padding
    class SeqDataset(Dataset):
        def __init__(self, Xs, Ys):
            self.Xs = Xs
            self.Ys = Ys
        def __len__(self):
            return len(self.Xs)
        def __getitem__(self, i):
            return self.Xs[i], self.Ys[i]

    def collate_fn(batch):
        # batch: list[(X(T,D), y(T))]
        lengths = [b[0].shape[0] for b in batch]
        T_max = max(lengths)
        D = batch[0][0].shape[1]

        X_pad = np.zeros((len(batch), T_max, D), dtype=np.float32)
        y_pad = np.full((len(batch), T_max), fill_value=-100, dtype=np.int64)  # ignore_index
        mask = np.zeros((len(batch), T_max), dtype=np.float32)

        for i, (X, y) in enumerate(batch):
            T = X.shape[0]
            X_pad[i, :T, :] = X
            y_pad[i, :T] = y
            mask[i, :T] = 1.0

        return (
            torch.from_numpy(X_pad),
            torch.from_numpy(y_pad),
            torch.from_numpy(mask),
            torch.tensor(lengths, dtype=torch.long),
        )

    ds = SeqDataset(X_seqs, y_seqs)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    # modèle
    class BiLSTMTagger(nn.Module):
        def __init__(self, input_dim, hidden_size, num_layers, dropout, n_classes):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=True,
                batch_first=True,
            )
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(2 * hidden_size, n_classes)

        def forward(self, x, lengths):
            # pack/pad pour efficacité
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            out_packed, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
            out = self.dropout(out)
            logits = self.fc(out)  # (B,T,K)
            return logits

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = BiLSTMTagger(
        input_dim=X_seqs[0].shape[1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        n_classes=len(states),
    ).to(device)

    # loss avec poids de classes (air moins important)
    weights = torch.tensor([class_weight_air, 1.0, 1.0], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for ep in range(epochs):
        losses = []
        for Xb, yb, mask, lengths in dl:
            Xb = Xb.to(device)
            yb = yb.to(device)
            lengths = lengths.to(device)

            optim.zero_grad()
            logits = model(Xb, lengths)             # (B,T,K)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
            loss.backward()
            optim.step()
            losses.append(float(loss.item()))
        print(f"[LSTM] epoch {ep+1}/{epochs} loss={np.mean(losses):.4f}")

    return {
        "model": model,
        "device": device,
        "states": states,
        "state2id": state2id,
        "imputer_medians": meds,
        "scaler_mean": mean,
        "scaler_std": std,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": dropout,
    }

def predict_actions_lstm(
    ball_data: Dict[Any, Dict[str, Any]],
    lstm_bundle: Dict[str, Any],
    add_extrapolate_pts: bool = True,
    pred_key: str = "pred_lstm_action",
    min_conf: float = 0.35,
    collapse_segments_enabled: bool = True,
    collapse_mode: str = "max_score",
    min_segment_len: int = 1,
) -> Tuple[Dict[Any, Dict[str, Any]], Dict[str, Any]]:
    """
    Predict per-frame actions using a trained LSTM bundle.

    The function applies the bundle's preprocessing (median imputation + scaling),
    runs the model to obtain softmax probabilities, applies an optional confidence
    threshold (low-confidence frames default to ``air``), enforces visibility rules,
    and optionally collapses contiguous event segments.

    Parameters
    ----------
    ball_data:
        Frame-indexed dictionary describing ball tracking data.
    lstm_bundle:
        Bundle returned by ``train_lstm_model``.
    add_extrapolate_pts:
        Forwarded to feature extraction.
    pred_key:
        Output key for the predicted label in the enriched data.
    min_conf:
        Minimum required max-probability to predict an event class.
    collapse_segments_enabled, collapse_mode, min_segment_len:
        Parameters forwarded to the segment-collapsing utility.

    Returns
    -------
    (enriched_ball_data, debug)
        - enriched_ball_data: dict with per-frame prediction stored under ``pred_key``
        - debug: auxiliary arrays (frames, visibility, predictions, probabilities, etc.)
    """

    model = lstm_bundle["model"]
    device = lstm_bundle["device"]
    states = lstm_bundle["states"]
    meds = lstm_bundle["imputer_medians"]
    mean = lstm_bundle["scaler_mean"]
    std = lstm_bundle["scaler_std"]

    feat = tools.build_frame_features(ball_data, add_extrapolate_pts=add_extrapolate_pts)
    frames = feat["frames"]
    x = feat["x"]; y = feat["y"]; visible = feat["visible"]

    X = tools.apply_median_imputer(feat["X"], meds)
    X = apply_standard_scaler(X, mean, std).astype(np.float32)

    model.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(X[None, :, :]).to(device)  # (1,T,D)
        lengths = torch.tensor([X.shape[0]], dtype=torch.long, device=device)
        logits = model(Xt, lengths)[0]                   # (T,K)
        probs = F.softmax(logits, dim=-1).cpu().numpy()  # (T,K)

    pred_ids = np.argmax(probs, axis=1).astype(int)
    conf = np.max(probs, axis=1)

    air_id = states.index("air")
    if min_conf > 0:
        pred_ids[conf < min_conf] = air_id

    pred = np.array([states[i] for i in pred_ids], dtype=object)
    pred[~visible] = "air"

    if collapse_segments_enabled:
        hit_id = states.index("hit") if "hit" in states else None
        bounce_id = states.index("bounce") if "bounce" in states else None

        label_scores = {}
        if hit_id is not None:
            label_scores["hit"] = probs[:, hit_id].astype(float)
        if bounce_id is not None:
            label_scores["bounce"] = probs[:, bounce_id].astype(float)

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
        "pred_hit_idx": pred_hit_idx,
        "pred_bounce_idx": pred_bounce_idx,
        "probs": probs,
        "conf": conf,
    }
    if collapse_segments_enabled:
        debug["label_scores"] = {"hit": probs[:, states.index("hit")] if "hit" in states else None,
                                "bounce": probs[:, states.index("bounce")] if "bounce" in states else None}
    return enriched, debug
