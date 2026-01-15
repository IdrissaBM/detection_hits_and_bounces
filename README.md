# Project Documentation (English)

This repository implements multiple approaches to **frame-level action tagging** for ball tracking sequences.
Each frame is labeled as one of:

- `air`: no event
- `hit`: racket hit
- `bounce`: ball bounce

The codebase provides supervised models (RandomForest, BiLSTM, CRF stacking, RF+Viterbi) and an unsupervised
heuristic baseline.

## Modules covered in this update


- `model_rf.py`: RandomForest baseline + point-level K-fold CV
- `model_rf_viterbi.py`: RandomForest emissions smoothed by Viterbi decoding with learned transitions
- `model_lstm.py`: BiLSTM sequence tagger (PyTorch)
- `model_crf.py`: CRF sequence tagger stacked on top of RF probabilities (sklearn-crfsuite)
- `unsupervised.py`: Unsupervised peak-based event detector

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

### 1) RandomForest baseline

- Train: `train_random_forest_model(...)`
- Predict: `predict_supervised_actions_rf(...)`

### 2) RF + Viterbi decoding

- Learn transitions: `learn_transition_matrix_from_points(...)`
- Predict with Viterbi: `predict_rf_viterbi_actions(...)`

### 3) BiLSTM

- Train: `train_lstm_model(...)`
- Predict: `predict_actions_lstm(...)`

### 4) CRF stacked on RF probabilities

- Train CRF: `train_crf_model_stacked(...)`
- Predict: `predict_actions_crf_stacked(...)`

### 5) Unsupervised baseline

- Predict: `predict_unsupervised_actions(...)`

Each `predict_*` function returns:
1. An **enriched** per-frame dictionary that includes a prediction field (`pred_key`)
2. A **debug** dictionary with intermediate arrays (frames, visibility masks, scores, etc.)

