from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .io import load_any
from .registry import build_object, import_object


def get_backend_module(backend: str) -> Any:
    normalized = backend.lower()
    if normalized == "torch":
        import open3d.ml.torch as ml3d
    elif normalized in {"tf", "tensorflow"}:
        import open3d.ml.tf as ml3d
    else:
        raise ValueError("backend must be 'torch' or 'tf'")
    return ml3d


def build_from_config(config: dict[str, Any]) -> tuple[Any, Any | None, Any]:
    backend = str(config.get("backend", "torch"))
    ml3d = get_backend_module(backend)

    dataset = _build_component(config.get("dataset"), ml3d, "datasets")
    model = _build_component(config["model"], ml3d, "models")
    pipeline = _build_component(config["pipeline"], ml3d, "pipelines", model=model, dataset=dataset)
    ckpt_path = config.get("checkpoint")
    if ckpt_path and hasattr(pipeline, "load_ckpt"):
        pipeline.load_ckpt(ckpt_path=str(ckpt_path))
    return model, dataset, pipeline


def train(config_path: str | Path) -> None:
    config = load_config(config_path)
    _, _, pipeline = build_from_config(config)
    pipeline.run_train()


def infer(config_path: str | Path, input_path: str | Path, output_path: str | Path | None = None) -> Any:
    config = load_config(config_path)
    _, _, pipeline = build_from_config(config)
    sample = load_any(input_path)

    if hasattr(pipeline, "run_inference"):
        result = pipeline.run_inference(sample.to_ml3d_dict())
        if output_path is not None:
            save_prediction(output_path, result)
        return result
    if hasattr(pipeline, "run_test"):
        result = pipeline.run_test(sample.to_ml3d_dict())
        if output_path is not None:
            save_prediction(output_path, result)
        return result
    raise AttributeError("configured pipeline does not expose run_inference or run_test")


def save_prediction(path: str | Path, result: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(result, dict):
        payload = {key: np.asarray(value) for key, value in result.items() if _is_array_like(value)}
        if payload:
            np.savez_compressed(target, **payload)
            return
    np.save(target, np.asarray(result, dtype=object), allow_pickle=True)


def _is_array_like(value: Any) -> bool:
    return isinstance(value, (list, tuple, np.ndarray)) or hasattr(value, "shape")


def _build_component(spec: dict[str, Any] | None, ml3d: Any, namespace: str, **extra_kwargs: Any) -> Any | None:
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError(f"{namespace} spec must be a mapping")

    kwargs = spec.get("kwargs", {})
    if not isinstance(kwargs, dict):
        raise ValueError(f"{namespace} spec 'kwargs' must be a mapping")
    kwargs = {**kwargs, **extra_kwargs}

    class_name = str(spec["class"])
    if "." in class_name or ":" in class_name:
        cls = import_object(class_name)
    else:
        cls = getattr(getattr(ml3d, namespace), class_name)
    return cls(**kwargs)


def build_custom(spec: dict[str, Any]) -> Any:
    return build_object(spec)
