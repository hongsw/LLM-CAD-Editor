"""
VLM visual review — stage 3 of the four-stage loop.

Hands the before/after render images to a VLM to judge whether the
instruction was satisfied and whether the edit over-reached.
This turns prior work's "VLM for evaluation" into a stage of the
operating loop itself.

No VLM is wired up yet. `check` therefore refuses rather than guessing, and the loop in
`repair.py` records the stage as NOT RUN. That distinction is the whole point: a stage
that cannot run must not be counted as a stage that passed, or defect recall (G4) is
measured against a loop that was only partly there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class StageUnavailable(Exception):
    """This stage has no backend, so it can neither pass nor fail a model."""


class VisualJudge(Protocol):
    """What `check` needs: something that scores an edit 1-5 and says why."""

    def score(self, before_png: bytes, after_png: bytes, instruction: str) -> tuple[int, str]: ...


@dataclass
class VisualResult:
    ok: bool
    score: int  # 1~5
    reason: str = ""


def check(
    before_png: bytes,
    after_png: bytes,
    instruction: str,
    cfg: dict,
    judge: Any | None = None,
) -> VisualResult:
    """Score the edit visually. Raises StageUnavailable when no judge is supplied."""
    if judge is None:
        raise StageUnavailable(
            "no VLM is configured; visual review cannot pass or fail this edit. "
            "The whole system runs offline, so the model has to be a local one."
        )
    threshold = int(cfg.get("verify", {}).get("visual", {}).get("vlm_pass_score", 4))
    score, reason = judge.score(before_png, after_png, instruction)
    if not 1 <= score <= 5:
        raise StageUnavailable(f"the judge returned {score}, which is outside the 1-5 scale")
    return VisualResult(ok=score >= threshold, score=score, reason=reason)
