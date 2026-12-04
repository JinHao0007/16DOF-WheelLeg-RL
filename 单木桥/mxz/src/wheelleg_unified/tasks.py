"""Explicit registration, isolated from legacy robot's eager entry point.

Import wheelleg_unified.tasks before using mjlab's registry CLI/API. This avoids
an import cycle when mjlab auto-discovers the historical `robot` entry point.
"""
from .examples import register_examples

register_examples()
