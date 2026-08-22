"""
Single-edit inference.

Input: an NL instruction + the current part's DSL + (optionally)
retrieved similar edit examples.
Output: an edited DSL draft (not yet verified).

Corresponds to the "LLM generates edit draft" step in Figure 6, stage 3
of the prior work's roadmap.

The prompt template is `docs/prompt-template.md` and it is rendered by `editor/prompt.py`,
not here. That split is the point: the training-data path (`data/synth/examples.py`) imports
the same renderer, so the training data and the inference path cannot disagree about what a
prompt is — the failure the original `_build_prompt` TODO warned about.
"""

from __future__ import annotations

from editor.context.strategies import ContextStrategy, CurrentOnly
from editor.prompt import PromptError, render_edit_prompt, render_repair_prompt

from .model import EditBackend


def edit_once(
    instruction: str | dict,
    current_dsl: str,
    model: EditBackend,
    retrieved_examples: list[str] | None = None,
    valid_refs: list[str] | None = None,
    *,
    history: list[str] | None = None,
    strategy: ContextStrategy | None = None,
) -> str:
    """Produce an edit draft (pre-verification).

    The backend returns DSL with the envelope already removed (see `editor/prompt.py` §5 and
    `EditBackend.generate`'s contract), so the value is passed through unchanged: only the
    backend sees the raw decode, which is the one place truncation is detectable.
    """
    prompt = _build_prompt(
        instruction,
        current_dsl,
        retrieved_examples,
        history=history,
        strategy=strategy,
        valid_refs=valid_refs,
    )
    return model.generate(prompt, valid_refs=valid_refs)


def _build_prompt(
    instruction,
    current_dsl,
    examples,
    *,
    history: list[str] | None = None,
    strategy: ContextStrategy | None = None,
    valid_refs: list[str] | None = None,
) -> str:
    """Assemble the edit prompt (docs/prompt-template.md §3).

    `strategy` defaults to `CurrentOnly`, which is what this function did implicitly before
    it had a strategy at all; it is recorded in the prompt as `<<<CONTEXT strategy=...>>>`
    so an RQ2 comparison is between two prompts that differ in exactly that span and its
    body. An unimplemented strategy (`FullHistory`, `SummarizedSubtree`) raises
    `NotImplementedError` from `build`, before any prompt string exists.
    """
    strategy = strategy or CurrentOnly()
    name = getattr(strategy, "name", None)
    if not isinstance(name, str) or not name:
        raise PromptError(
            f"{type(strategy).__name__} has no stable `name`; an RQ2 prompt must declare "
            "which context strategy produced it"
        )
    context = strategy.build(list(history or []), current_dsl)
    return render_edit_prompt(
        instruction,
        context,
        strategy_name=name,
        examples=tuple(examples or ()),
        valid_refs=valid_refs,
    )


def build_repair_prompt(dsl: str, instruction: dict, feedback: str) -> str:
    """Prompt for a second attempt: the rejected program plus why it was rejected.

    Separate from `_build_prompt` because the inputs differ — a repair has no few-shot
    examples and does have the verification loop's reasons, which `verify/repair.py`
    already formats for a reader and which are inserted here verbatim.
    """
    return render_repair_prompt(dsl, instruction, feedback)
