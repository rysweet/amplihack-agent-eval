"""Shared quorum policy for semantic grading."""

from __future__ import annotations


def median_label(successful: int, requested: int) -> str:
    """Require a strict majority before reporting a multi-vote grade."""
    if not successful:
        raise RuntimeError("All grading votes failed")
    if successful <= requested // 2:
        raise RuntimeError(f"Insufficient grading votes: {successful}/{requested} succeeded, need {requested // 2 + 1}")
    if successful < requested:
        return f"[{successful}-vote median, {requested - successful} failed]"
    return f"[{successful}-vote median]"
