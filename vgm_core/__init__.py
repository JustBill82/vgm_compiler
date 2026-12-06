"""Standalone VGM / VGM2, Forma 0.4+, and VORK 0.6+ core engine package."""

import importlib

__all__ = ["forma_engine", "vgm_engine", "vork_engine"]


def __getattr__(name: str):
    if name in __all__:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
