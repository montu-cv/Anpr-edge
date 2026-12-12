"""Reference components for an ANPR pipeline targeting NVIDIA Orin NX.

The modules here are dependency-free on purpose: they hold the logic that the
assignment asks to unit-test (parsers, metrics, post-processing, inference
shapes) separately from the deep-learning code that needs a GPU stack.
"""

__all__ = ["data", "eval", "postprocess", "tracking"]
