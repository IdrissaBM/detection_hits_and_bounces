import os
import sys

#Path and Data directory
ROOT = os.getcwd()
SRC_DIR = os.path.join(ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

DATA_DIR = os.path.join(ROOT, "../tracking_data", "per_point_v2")

#Param grid for the GridSearcg

param_grid = [
    # baseline
    {"keep_air_ratio": 3.0, "n_estimators": 400, "max_depth": None, "min_samples_leaf": 2, "min_conf": 0.45},
    # more conservative (fewer false positives)
    {"keep_air_ratio": 2.0, "n_estimators": 400, "max_depth": None, "min_samples_leaf": 2, "min_conf": 0.55},
    # more permissive (higher recall)
    {"keep_air_ratio": 5.0, "n_estimators": 400, "max_depth": None, "min_samples_leaf": 1, "min_conf": 0.35},
    # regularized
    {"keep_air_ratio": 3.0, "n_estimators": 600, "max_depth": 12, "min_samples_leaf": 3, "min_conf": 0.45},
    ]