from __future__ import annotations

import importlib
from typing import Any


def import_object(path: str) -> Any:
    if ":" in path:
        module_name, object_name = path.split(":", 1)
    else:
        module_name, object_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, object_name)


def build_object(spec: dict[str, Any]) -> Any:
    if "class" not in spec:
        raise ValueError("object spec must include a 'class' key")
    cls = import_object(str(spec["class"]))
    kwargs = spec.get("kwargs", {})
    if not isinstance(kwargs, dict):
        raise ValueError("object spec 'kwargs' must be a mapping")
    return cls(**kwargs)
