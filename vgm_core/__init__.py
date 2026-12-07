"""Standalone VGM / VGM2, Pixel-Canvas 2.5D HD-2D Unfolding, Optical Photo-Sensor,
Forma 0.4+, VORK 0.6+, and Polite HTTP Provenance core engine package."""

import importlib

__all__ = [
    "forma_engine",
    "http_polite",
    "photo_sensor",
    "pixel_canvas",
    "vgm_engine",
    "vork_engine",
]


def __getattr__(name: str):
    if name in __all__:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
