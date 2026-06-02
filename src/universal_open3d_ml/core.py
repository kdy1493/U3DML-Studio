from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class PointCloudSample:
    """Normalized point cloud sample used by the project."""

    points: np.ndarray
    features: np.ndarray | None = None
    labels: np.ndarray | None = None
    name: str | None = None
    source: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = _as_2d_float(self.points, "points", width=3)
        if self.features is not None:
            self.features = _as_2d_float(self.features, "features")
            if len(self.features) != len(self.points):
                raise ValueError("features must have the same number of rows as points")
        if self.labels is not None:
            self.labels = np.asarray(self.labels).reshape(-1)
            if len(self.labels) != len(self.points):
                raise ValueError("labels must have the same number of rows as points")

    @property
    def count(self) -> int:
        return int(self.points.shape[0])

    def to_ml3d_dict(self) -> dict[str, np.ndarray]:
        data: dict[str, np.ndarray] = {"point": self.points.astype(np.float32, copy=False)}
        if self.features is not None:
            data["feat"] = self.features.astype(np.float32, copy=False)
        if self.labels is not None:
            data["label"] = self.labels.astype(np.int32, copy=False)
        return data

    def save_npz(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"points": self.points}
        if self.features is not None:
            payload["features"] = self.features
        if self.labels is not None:
            payload["labels"] = self.labels
        np.savez_compressed(target, **payload)


def merge_samples(samples: list[PointCloudSample], name: str | None = None) -> PointCloudSample:
    if not samples:
        raise ValueError("no samples to merge")
    points = np.concatenate([sample.points for sample in samples], axis=0)
    features = _merge_optional([sample.features for sample in samples])
    labels = _merge_optional([sample.labels for sample in samples])
    return PointCloudSample(points=points, features=features, labels=labels, name=name)


def _merge_optional(values: list[np.ndarray | None]) -> np.ndarray | None:
    if any(value is None for value in values):
        return None
    return np.concatenate([value for value in values if value is not None], axis=0)


def _as_2d_float(array: np.ndarray, label: str, width: int | None = None) -> np.ndarray:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError(f"{label} must be a 2D array")
    if width is not None and value.shape[1] != width:
        raise ValueError(f"{label} must have shape (N, {width})")
    return value
