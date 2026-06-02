from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from .core import PointCloudSample, merge_samples

Loader = Callable[[Path], PointCloudSample]

_LOADERS: dict[str, Loader] = {}


def register_loader(*suffixes: str) -> Callable[[Loader], Loader]:
    def decorator(func: Loader) -> Loader:
        for suffix in suffixes:
            _LOADERS[suffix.lower()] = func
        return func

    return decorator


def supported_suffixes() -> list[str]:
    return sorted(_LOADERS)


def load_any(path: str | Path, recursive: bool = True) -> PointCloudSample:
    source = Path(path)
    if source.is_dir():
        return load_directory(source, recursive=recursive)
    suffix = source.suffix.lower()
    if suffix not in _LOADERS:
        raise ValueError(f"unsupported input suffix {suffix!r}; supported: {', '.join(supported_suffixes())}")
    return _LOADERS[suffix](source)


def load_directory(path: Path, recursive: bool = True) -> PointCloudSample:
    pattern = "**/*" if recursive else "*"
    files = [p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in _LOADERS]
    if not files:
        raise ValueError(f"no supported 3D files found in {path}")
    samples = [load_any(file, recursive=False) for file in sorted(files)]
    return merge_samples(samples, name=path.name)


@register_loader(".ply", ".pcd")
def _load_open3d_point_cloud(path: Path) -> PointCloudSample:
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(path))
    points = np.asarray(pcd.points, dtype=np.float32)
    features = None
    if pcd.has_colors():
        features = np.asarray(pcd.colors, dtype=np.float32)
    elif pcd.has_normals():
        features = np.asarray(pcd.normals, dtype=np.float32)
    return PointCloudSample(points=points, features=features, name=path.stem, source=path)


@register_loader(".obj", ".stl", ".off", ".gltf", ".glb")
def _load_mesh_as_points(path: Path) -> PointCloudSample:
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_vertices():
        raise ValueError(f"mesh has no vertices: {path}")
    points = np.asarray(mesh.vertices, dtype=np.float32)
    features = np.asarray(mesh.vertex_colors, dtype=np.float32) if mesh.has_vertex_colors() else None
    return PointCloudSample(points=points, features=features, name=path.stem, source=path, metadata={"input_type": "mesh_vertices"})


@register_loader(".npz")
def _load_npz(path: Path) -> PointCloudSample:
    data = np.load(path)
    points = _first_existing(data, "points", "point", "xyz", "pos")
    features = _first_existing(data, "features", "feat", "colors", "rgb", required=False)
    labels = _first_existing(data, "labels", "label", "semantic_label", required=False)
    return PointCloudSample(points=points, features=features, labels=labels, name=path.stem, source=path)


@register_loader(".npy")
def _load_npy(path: Path) -> PointCloudSample:
    array = np.load(path)
    return _array_to_sample(array, path)


@register_loader(".xyz", ".xyzn", ".xyzrgb", ".pts", ".csv", ".txt")
def _load_text_points(path: Path) -> PointCloudSample:
    delimiter = "," if path.suffix.lower() == ".csv" else None
    array = np.loadtxt(path, delimiter=delimiter, dtype=np.float32)
    return _array_to_sample(array, path)


def _array_to_sample(array: np.ndarray, path: Path) -> PointCloudSample:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] < 3:
        raise ValueError(f"{path} must contain a 2D array with at least 3 columns")
    points = value[:, :3]
    features = value[:, 3:] if value.shape[1] > 3 else None
    return PointCloudSample(points=points, features=features, name=path.stem, source=path)


def _first_existing(data: np.lib.npyio.NpzFile, *keys: str, required: bool = True) -> np.ndarray | None:
    for key in keys:
        if key in data:
            return data[key]
    if required:
        raise ValueError(f"npz file must include one of: {', '.join(keys)}")
    return None
