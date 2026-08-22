"""
Type-preservation check — stage 4 of the four-stage loop (a unique
contribution of this work).

Reuses the "stage 1 of the evolution roadmap" part classifier to confirm,
e.g., that an edited shaft is still a shaft and an edited bracket is still
a bracket. Only holds under this roadmap's cumulative structure; absent
from prior work.

The classifier lives on the intranet with the real part data and is not available here, so
`check` refuses rather than guessing. As with visual review, a stage that cannot run is
recorded as NOT RUN rather than counted as a pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from verify.visual import StageUnavailable


class PartClassifier(Protocol):
    """What `check` needs: something that names the kind of part a solid is."""

    def classify(self, solid: Any) -> str: ...


@dataclass
class TypeResult:
    ok: bool
    before_type: str
    after_type: str


def check(before_solid: Any, after_solid: Any, classifier: Any | None = None) -> TypeResult:
    """Confirm the edit did not turn the part into a different kind of thing."""
    if classifier is None:
        raise StageUnavailable(
            "no part classifier is configured; type preservation cannot pass or fail this "
            "edit. The classifier comes from the prior project stage and lives with the "
            "real part data."
        )
    before_type = classifier.classify(before_solid)
    after_type = classifier.classify(after_solid)
    return TypeResult(ok=before_type == after_type, before_type=before_type, after_type=after_type)
