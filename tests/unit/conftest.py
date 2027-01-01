"""Minimal stand-ins for the ComfyUI modules imported at module load time.

Only ``comfy_api.latest`` is needed: ``folder_paths`` and ``comfy.*`` are imported
lazily by ``ComfyBackend`` and tests substitute a fake backend instead.
"""

import sys
import types
from typing import Any


class _Recorder:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


def _comfy_type(io_type: str) -> type:
    return type(io_type, (), {"io_type": io_type, "Input": _Recorder, "Output": _Recorder})


def _module(name: str, **attributes: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    vars(module).update(attributes)
    return module


class _ComfyNode:
    pass


class _NodeOutput:
    def __init__(self, *args: Any, ui: Any = None) -> None:
        self.args = args
        self.ui = ui


class _ComfyExtension:
    async def on_load(self) -> None:
        pass


def _install_comfy_api_stub() -> None:
    io = _module(
        "comfy_api.latest.io",
        ComfyNode=_ComfyNode,
        NodeOutput=_NodeOutput,
        Schema=_Recorder,
        Model=_comfy_type("MODEL"),
        Clip=_comfy_type("CLIP"),
        String=_comfy_type("STRING"),
    )

    latest = _module("comfy_api.latest", io=io, ComfyExtension=_ComfyExtension)
    comfy_api = _module("comfy_api", latest=latest)

    sys.modules.update(
        {"comfy_api": comfy_api, "comfy_api.latest": latest, "comfy_api.latest.io": io}
    )


if "comfy_api" not in sys.modules:
    _install_comfy_api_stub()
