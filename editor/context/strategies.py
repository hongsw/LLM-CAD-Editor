"""
Three context strategies — RQ2 controlled comparison.

Compared on the same edit chain to measure the degradation curve:
1. Full history: replay the full DSL history
2. Current only: current-state DSL only
3. Summarized: feature-tree summary + relevant subtree excerpt
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class ContextStrategy(ABC):
    #: Stable identifier for this arm of the RQ2 comparison. It appears in the prompt as
    #: `<<<CONTEXT strategy=...>>>` and in the training record, so it must not be
    #: `type(self).__name__` — a refactor that renames the class would silently rename the
    #: experimental condition in every record already written.
    name: str = "unspecified"

    @abstractmethod
    def build(self, history: list[str], current_dsl: str) -> str:
        """Build the context fed to the model."""
        ...


class FullHistory(ContextStrategy):
    name = "full_history"

    def build(self, history, current_dsl):
        # TODO(M8): concatenate full history
        raise NotImplementedError


class CurrentOnly(ContextStrategy):
    name = "current_only"

    def build(self, history, current_dsl):
        return current_dsl


class SummarizedSubtree(ContextStrategy):
    name = "summarized"

    def build(self, history, current_dsl):
        # TODO(M8): feature-tree summary + relevant subtree excerpt
        raise NotImplementedError
