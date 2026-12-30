"""Compatibility name for the single bounded-export implementation.

Selection and inventory now live together in export.py, so diagnostics cannot be
lost by an independent extension-based sampler.
"""
from .export import DEFAULT_MAX_BYTES,build_bundle
__all__=['DEFAULT_MAX_BYTES','build_bundle']
