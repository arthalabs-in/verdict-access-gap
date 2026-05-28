from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression


@dataclass
class StandardizedRiskModel:
    mean: np.ndarray
    scale: np.ndarray
    base_model: LogisticRegression
    calibrated_model: Any | None = None

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x.astype(np.float32) - self.mean[None, :]) / self.scale[None, :]).astype(np.float32)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_std = self.transform(x)
        model = self.calibrated_model or self.base_model
        return model.predict_proba(x_std)[:, 1].astype(np.float64)

    def predict_logit(self, x: np.ndarray) -> np.ndarray:
        probs = np.clip(self.predict_proba(x), 1e-9, 1 - 1e-9)
        return np.log(probs / (1.0 - probs))


def _safe_standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.std(x, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    return mean, scale


def fit_risk_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    cal_x: np.ndarray | None = None,
    cal_y: np.ndarray | None = None,
    c: float = 1.0,
    max_iter: int = 4000,
    calibration_method: str = "sigmoid",
) -> StandardizedRiskModel:
    mean, scale = _safe_standardize_fit(train_x)
    x_train = ((train_x.astype(np.float32) - mean[None, :]) / scale[None, :]).astype(np.float32)
    clf = LogisticRegression(max_iter=int(max_iter), class_weight="balanced", C=float(c))
    clf.fit(x_train, train_y.astype(np.int32))
    calibrated_model = None
    if cal_x is not None and cal_y is not None and len(cal_x) and np.unique(cal_y).size > 1:
        x_cal = ((cal_x.astype(np.float32) - mean[None, :]) / scale[None, :]).astype(np.float32)
        calibrator = CalibratedClassifierCV(clf, method=str(calibration_method), cv="prefit")
        calibrator.fit(x_cal, cal_y.astype(np.int32))
        calibrated_model = calibrator
    return StandardizedRiskModel(mean=mean, scale=scale, base_model=clf, calibrated_model=calibrated_model)


def sequential_logit_update(prior_logit: np.ndarray | float, current_logit: np.ndarray | float, previous_logit: np.ndarray | float) -> np.ndarray:
    prior_logit = np.asarray(prior_logit, dtype=np.float64)
    current_logit = np.asarray(current_logit, dtype=np.float64)
    previous_logit = np.asarray(previous_logit, dtype=np.float64)
    return prior_logit + (current_logit - previous_logit)


def entropy_from_prob(p: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
