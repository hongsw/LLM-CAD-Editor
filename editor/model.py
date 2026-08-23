"""
Model wrapper for the 7~14B LoRA fine-tuned model.

A unified load/inference interface that isolates the underlying
transformers+peft details. See deploy/quantize.py for quantized
inference (single 24GB GPU, int4).

`EditBackend` is the contract, and it exists because the repo was calling a method that
did not exist. `verify/repair.py` invokes `model.repair(...)`; `EditModel` offered only
`generate(...)`. Nothing failed, because the only implementations of `repair` were two
fakes inside a test file — so the interface the verification loop depends on was being
defined by accident, by its own test doubles, and a real backend was free to disagree with
it silently.

The shape follows `verify/visual.py`: name the capability in a Protocol, inject it, and
raise a specific error when it is absent, so an unavailable model can neither pass nor fail
an edit. Absent is a state, not a hole.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class ModelUnavailable(Exception):
    """No usable model backend, so this call can neither succeed nor legitimately fail.

    The sibling of `verify.visual.StageUnavailable`: a capability that is not present must
    be reported as absent rather than counted as a verdict.
    """


@runtime_checkable
class EditBackend(Protocol):
    """Everything the repo actually asks a model to do.

    Two methods, because two are called: `editor/infer.py` needs `generate`, and
    `verify/repair.py` needs `repair`. Keep this list exactly as long as the call sites
    justify — a Protocol that promises more than is used cannot be checked against reality.

    Both methods return **clean DSL**: the prompt envelope (docs/prompt-template.md §5) is
    already removed, and a decode that was not terminated by `<<<END>>>` has already been
    reported as `editor.prompt.PromptError` rather than returned as a shorter program. This
    was previously unstated, yet `verify/repair.py` takes `repair(...)`'s return value
    straight into `_compile`, so it must hold. Extraction belongs to the backend because only
    the backend sees the raw decode, which is where truncation is detectable at all. Test
    doubles that already return bare DSL are correct as they are and must not be passed
    through the extractor.
    """

    def generate(self, prompt: str, valid_refs: list[str] | None = None) -> str:
        """Emit edited DSL for a prompt, envelope already stripped."""
        ...

    def repair(self, dsl: str, instruction: dict, feedback: str) -> str:
        """Re-emit `dsl` given why the verification loop rejected it, envelope stripped."""
        ...


def require_backend(model: object) -> EditBackend:
    """Check a model satisfies the contract before the loop leans on it.

    Without this the mismatch surfaces as `AttributeError: 'X' object has no attribute
    'repair'` from inside the repair loop, several frames from the cause.
    """
    if model is None:
        raise ModelUnavailable("no model was supplied")
    missing = [name for name in ("generate", "repair") if not callable(getattr(model, name, None))]
    if missing:
        raise ModelUnavailable(
            f"{type(model).__name__} does not satisfy EditBackend: missing {', '.join(missing)}. "
            "A backend must provide generate(prompt, valid_refs) and repair(dsl, instruction, feedback)."
        )
    return model  # type: ignore[return-value]


class EditModel:
    """The transformers + peft backend. Not loaded yet; see TODO(M3).

    Constructing it is deliberately cheap and always succeeds, so configuration can be
    wired and inspected without a model present. The failure arrives at the point of use,
    named, rather than at import time.
    """

    def __init__(self, base: str, lora_path: str | None = None, quantized: bool = False):
        self.base = base
        self.lora_path = lora_path
        self.quantized = quantized
        self._loaded = False
        # TODO(M3): transformers load + peft LoRA attach + optional bitsandbytes quantization.
        # Unproven here and needing the GPU host: LoRA target_modules matching the base's
        # module names, memory fit at max_ctx, and every hyperparameter.

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise ModelUnavailable(
                f"no weights are loaded for {self.base!r}; transformers/peft loading is TODO(M3). "
                "The verification loop treats this as a model that cannot answer, not as a failed edit."
            )

    def generate(self, prompt: str, valid_refs: list[str] | None = None) -> str:
        """Emit edited DSL.

        When valid_refs is non-empty, constrained decoding is enabled,
        forbidding generation of references that no longer exist (RQ2).
        """
        self._require_loaded()
        # TODO(M3): implement generation; valid_refs → logit constraints or post-hoc filtering
        raise NotImplementedError

    def repair(self, dsl: str, instruction: dict, feedback: str) -> str:
        """Re-emit `dsl` given the verification loop's reasons for rejecting it.

        Expressed through `generate` on purpose: a repair is an edit whose prompt carries the
        rejected program and the feedback, so a backend only ever has to implement one thing.
        """
        self._require_loaded()
        from editor.infer import build_repair_prompt

        return self.generate(build_repair_prompt(dsl, instruction, feedback))
