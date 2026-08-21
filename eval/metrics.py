"""
Metric computation.

- IoU: volumetric overlap between the edit result and the reference
- parse rate
- reference-break rate (G3)
- defect recall & false-positive (G4)

Corresponds to proposal §4.2 quantitative targets G1–G6.
All metrics are measured only on held-out real parts.
"""

from __future__ import annotations

from typing import Any


class MetricError(Exception):
    """A metric could not be computed on the inputs given.

    Distinct from CompileError: the model produced something, and it is the measurement
    that failed. Folding the two together would let a scoring failure be counted as an
    edit failure, which would flatter the model.
    """


def iou(result_solid: Any, reference_solid: Any) -> float:
    """Volumetric IoU: |A ∩ B| / |A ∪ B|, computed exactly with kernel booleans.

    The original plan was to voxelise with trimesh. Both sides here are B-rep solids from
    `dsl/compiler.py`, so OCCT can intersect and unite them directly and the answer is
    exact rather than quantised to a grid — a 0.93 target is not something to measure with
    a voxel size nobody has justified. A mesh path would be needed only if a reference ever
    arrives as a mesh instead of a solid, and that should be a deliberate choice, because
    swapping the metric silently changes what every recorded score means.

    Returns 0.0 for disjoint solids and 1.0 for identical ones.
    """
    for label, solid in (("result", result_solid), ("reference", reference_solid)):
        if solid is None or not hasattr(solid, "Volume"):
            raise MetricError(f"{label} is not a solid: {solid!r}")
        if not solid.isValid():
            raise MetricError(f"{label} is not a valid solid, so its volume is meaningless")

    try:
        intersection = result_solid.common(reference_solid).Volume
        union = result_solid.fuse(reference_solid).Volume
    except Exception as exc:
        # OCCT booleans can fail on near-tangent geometry. Better to say the score is
        # unavailable than to return a number that looks like a bad edit.
        raise MetricError(f"the kernel could not intersect these solids: {exc}") from exc

    if union <= 0:
        # A backstop, not a reachable path: a solid with no volume fails isValid() above.
        # Kept so a future kernel that reports an empty shape as valid cannot divide by zero.
        raise MetricError("both solids are empty, so IoU is undefined")
    return intersection / union


def parse_rate(results: list[bool]) -> float:
    return sum(results) / len(results) if results else 0.0


def reference_break_rate(broken: int, total: int) -> float:
    """Share of chain steps whose references stopped resolving (target < 5% at 5 steps, G3)."""
    return broken / total if total else 0.0


def defect_recall(detected: int, injected: int) -> float:
    """Injected-defect recall (target ≥95%, G4)."""
    return detected / injected if injected else 0.0


def false_positive_rate(false_alarms: int, clean: int) -> float:
    """Share of sound models the verification loop flags anyway (target ≤10%, G4)."""
    return false_alarms / clean if clean else 0.0
