from pathlib import Path

import numpy as np

from universal_open3d_ml.io import load_any


def test_load_npy_points(tmp_path: Path) -> None:
    path = tmp_path / "points.npy"
    np.save(path, np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32))

    sample = load_any(path)

    assert sample.points.shape == (2, 3)
    assert sample.features is None


def test_load_npz_aliases(tmp_path: Path) -> None:
    path = tmp_path / "sample.npz"
    np.savez(path, point=np.ones((3, 3), dtype=np.float32), label=np.array([0, 1, 2]))

    sample = load_any(path)

    assert sample.points.shape == (3, 3)
    assert sample.labels.tolist() == [0, 1, 2]
