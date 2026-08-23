"""The model interface the rest of the repo depends on (`editor.model.EditBackend`).

These exist because of a defect that had no test to catch it. `verify/repair.py` called
`model.repair(...)`; `EditModel` provided only `generate(...)`. The only implementations of
`repair` were two fakes inside a test file, so the interface the verification loop leans on
was defined by accident — by its own test doubles — and a real backend was free to disagree
with it silently.

Deferring the model layer did not keep that assumption out of the repo. It moved it
somewhere nothing checked.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from editor.model import EditBackend, EditModel, ModelUnavailable, require_backend
from verify.repair import run

# The contract itself needs no kernel — those tests are exactly the ones that would have
# caught the original defect, so they must keep running in CI. Only the tests that drive
# the loop end to end compile a program.
needs_kernel = pytest.mark.skipif(
    importlib.util.find_spec("FreeCAD") is None,
    reason="drives the repair loop, which compiles a program",
)

CFG = yaml.safe_load(Path("config/default.yaml").read_text())
SOUND = "sk = sketch(plane=XY, rect=[w=40, h=40]);\nb = extrude(profile=sk, length=10);"
UNBUILDABLE = "b = extrude(profile=nothing, length=1);"


class Complete:
    """A backend implementing the whole contract."""

    def __init__(self, answer=SOUND):
        self.answer = answer
        self.repairs = 0

    def generate(self, prompt, valid_refs=None):
        return self.answer

    def repair(self, dsl, instruction, feedback):
        self.repairs += 1
        return self.answer


class GenerateOnly:
    """What `EditModel` used to be: half the contract."""

    def generate(self, prompt, valid_refs=None):
        return SOUND


# --- the contract exists and is exactly as long as the call sites ------------------


def test_the_contract_names_every_method_the_repo_calls():
    """`editor/infer.py` calls generate; `verify/repair.py` calls repair. Both, no more.

    A Protocol that promises more than is used cannot be checked against reality, and one
    that promises less is how the original defect happened.
    """
    declared = {
        name for name, value in vars(EditBackend).items() if callable(value) and not name.startswith("_")
    }
    assert declared == {"generate", "repair"}


def test_the_real_backend_satisfies_its_own_contract():
    """The regression: EditModel had no `repair`, so this assertion would have failed."""
    model = EditModel(base=CFG["model"]["base"])
    assert isinstance(model, EditBackend)
    assert require_backend(model) is model


def test_a_partial_backend_is_named_at_the_boundary():
    """The mismatch used to surface as an AttributeError deep inside the repair loop."""
    with pytest.raises(ModelUnavailable, match="missing repair"):
        require_backend(GenerateOnly())


def test_no_model_at_all_is_reported_as_such():
    with pytest.raises(ModelUnavailable, match="no model was supplied"):
        require_backend(None)


def test_a_complete_backend_passes_the_check():
    backend = Complete()
    assert require_backend(backend) is backend


# --- absent is a state, not a hole ------------------------------------------------


def test_constructing_the_model_never_fails():
    """Configuration can be wired and inspected without weights present.

    The failure belongs at the point of use, named, not at import or construction.
    """
    model = EditModel(base="Qwen2.5-Coder-7B", lora_path="checkpoints/run1", quantized=True)
    assert (model.base, model.lora_path, model.quantized) == (
        "Qwen2.5-Coder-7B",
        "checkpoints/run1",
        True,
    )


@pytest.mark.parametrize("call", ["generate", "repair"])
def test_using_an_unloaded_model_says_so_rather_than_crashing(call):
    """`ModelUnavailable` is the sibling of `StageUnavailable`: absent, not failed."""
    model = EditModel(base="Qwen2.5-Coder-7B")
    with pytest.raises(ModelUnavailable, match="no weights are loaded"):
        if call == "generate":
            model.generate("anything")
        else:
            model.repair(SOUND, {}, "some feedback")


def test_the_unavailable_message_points_at_the_milestone_that_would_fix_it():
    model = EditModel(base="Qwen2.5-Coder-7B")
    with pytest.raises(ModelUnavailable) as excinfo:
        model.generate("x")
    assert "TODO(M3)" in str(excinfo.value)


# --- the loop honours the contract ------------------------------------------------


def test_the_repair_loop_rejects_a_backend_that_cannot_repair():
    """Checked once at the boundary, before any verification work is done."""
    with pytest.raises(ModelUnavailable, match="does not satisfy EditBackend"):
        run(UNBUILDABLE, {}, GenerateOnly(), CFG)


@needs_kernel
def test_the_repair_loop_still_accepts_no_model():
    """`model=None` means verify only, escalate on failure — it is not a contract breach."""
    outcome = run(UNBUILDABLE, {}, None, CFG)
    assert outcome.escalated_to_human
    assert not outcome.resolved


@needs_kernel
def test_a_complete_backend_drives_the_loop():
    backend = Complete(answer=SOUND)
    outcome = run(UNBUILDABLE, {}, backend, CFG)
    assert outcome.resolved
    assert backend.repairs == 1


@needs_kernel
def test_a_model_that_abstains_escalates_rather_than_failing_the_edit():
    """An unloaded model has not rejected the edit; it has declined to answer.

    Counting that as a failed repair would blame the edit for the model's absence.
    """

    class Abstains:
        def generate(self, prompt, valid_refs=None):
            raise ModelUnavailable("no weights are loaded")

        def repair(self, dsl, instruction, feedback):
            raise ModelUnavailable("no weights are loaded")

    outcome = run(UNBUILDABLE, {}, Abstains(), CFG)
    assert outcome.escalated_to_human
    assert not outcome.resolved
    assert any("model unavailable" in line for line in outcome.failure_log)


def test_the_test_doubles_in_the_verify_suite_satisfy_the_real_contract():
    """The original defect in miniature: fakes that were not backends.

    Both doubles in tests/test_verify_loop.py implemented only `repair`, so they type-checked
    against nothing and quietly certified an interface the real class did not have.
    """
    import tests.test_verify_loop as suite

    source = Path(suite.__file__).read_text()
    assert source.count("def repair(") == source.count("def generate("), (
        "every model double must implement the whole EditBackend contract"
    )
