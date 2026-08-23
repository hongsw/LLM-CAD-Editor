"""The four-stage verification loop (M6, proposal §4.2 G4).

Two of the four stages need a local VLM and the part classifier from the prior project
stage, and neither exists here. The tests that matter most are therefore the ones proving
an unavailable stage is recorded as NOT RUN rather than counted as a pass: a loop that
silently treated them as satisfied would report a defect recall for a four-stage loop while
running two.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from verify import kernel as kernel_stage
from verify import rules as rules_stage
from verify import type_check as type_stage
from verify import visual as visual_stage
from verify.repair import RepairOutcome, Verdict, feedback, run
from verify.visual import StageUnavailable

pytest.importorskip("FreeCAD")

import FreeCAD  # noqa: E402
import Part  # noqa: E402

CFG = yaml.safe_load(Path("config/default.yaml").read_text())

PLATE = "sk = sketch(plane=XY, rect=[w=40, h=40]);\nb = extrude(profile=sk, length=10);"
SOUND = PLATE + "\nh = pocket(on=b.face_top, circle=[center=b.axis, r=5], depth=5);"
UNBUILDABLE = "b = extrude(profile=nothing, length=1);"


@pytest.fixture(autouse=True)
def close_freecad_documents():
    before = set(FreeCAD.listDocuments())
    yield
    for name in set(FreeCAD.listDocuments()) - before:
        FreeCAD.closeDocument(name)


@pytest.fixture
def doc():
    document = FreeCAD.newDocument("VerifyTest")
    yield document
    FreeCAD.closeDocument(document.Name)


def plate_with_holes(doc, *centres, radius=5):
    solid = Part.makeBox(40, 40, 10)
    for x, y in centres:
        solid = solid.cut(Part.makeCylinder(radius, 20, FreeCAD.Vector(x, y, -5)))
    return solid


# --- stage 1: kernel --------------------------------------------------------------


def test_a_sound_program_passes_the_kernel_stage():
    result = kernel_stage.check(SOUND, CFG)
    assert result.ok and result.executable
    assert not result.open_shell


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("this is not a program", "ParseError"),
        (UNBUILDABLE, "ReferenceError"),
        (PLATE + "\ne = fillet(on=b.edge_top, radius=500);", "CompileError"),
    ],
)
def test_the_kernel_stage_names_the_layer_that_rejected_the_program(source, expected):
    """A model cannot act on "invalid"; it can act on which layer said no and why."""
    result = kernel_stage.check(source, CFG)
    assert not result.ok
    assert not result.executable
    assert result.message.startswith(expected)


def test_the_kernel_stage_rejects_a_malformed_solid(doc):
    """Exercised through `inspect`, because nothing reaching `check` is ever broken.

    `dsl/compiler.py` asserts validity in `finish()`, so a program that compiles always
    yields a sound solid. Testing this only through DSL text would leave the B-rep
    validation itself unexercised while looking covered.
    """
    inside_out = Part.makeCylinder(2, -4)
    assert not inside_out.isValid()
    result = kernel_stage.inspect(inside_out, CFG)
    assert not result.ok
    assert result.executable, "it was built; it is the geometry that is wrong"
    assert result.message, "the kernel's own diagnosis has to survive to the caller"


def test_the_kernel_stage_rejects_an_open_shell(doc):
    shell = Part.Shell(Part.makeBox(10, 10, 10).Faces[:5])
    result = kernel_stage.inspect(shell, CFG)
    assert not result.ok
    assert result.open_shell
    assert "not closed" in result.message


def test_an_open_shell_can_be_allowed_by_configuration(doc):
    """The threshold lives in config, so the check has to read it rather than hard-code it."""
    shell = Part.Shell(Part.makeBox(10, 10, 10).Faces[:5])
    permissive = {"verify": {"kernel": {"allow_open_shell": True}}}
    assert kernel_stage.inspect(shell, permissive).ok
    assert kernel_stage.inspect(shell, permissive).open_shell, "still reported, just not fatal"


def test_a_sound_solid_passes_inspection(doc):
    result = kernel_stage.inspect(Part.makeBox(10, 10, 10), CFG)
    assert result.ok
    assert not result.open_shell
    assert result.message == ""


# --- stage 2: rules ---------------------------------------------------------------


def test_a_hole_with_room_around_it_passes(doc):
    result = rules_stage.check(plate_with_holes(doc, (20, 20)), {}, CFG)
    assert result.ok
    assert result.measurements["hole_edge_dist_mm"] == pytest.approx(15.0)


def test_a_hole_too_close_to_the_edge_is_caught(doc):
    """One of the two failure classes the stage exists for."""
    result = rules_stage.check(plate_with_holes(doc, (6, 20)), {}, CFG)
    assert not result.ok
    assert result.measurements["hole_edge_dist_mm"] == pytest.approx(1.0)
    assert "comes within 1.000 mm of a wall" in result.violations[0]


def test_a_hole_that_breaks_out_of_the_boundary_is_caught(doc):
    """The other named failure class: the boundary-crossing half-circle hole."""
    result = rules_stage.check(plate_with_holes(doc, (2, 20)), {}, CFG)
    assert not result.ok
    assert result.measurements["hole_edge_dist_mm"] == pytest.approx(0.0)


def test_a_thin_wall_between_two_holes_is_caught(doc):
    result = rules_stage.check(plate_with_holes(doc, (17, 20), (27.5, 20)), {}, CFG)
    assert not result.ok
    assert result.measurements["wall_thickness_mm"] == pytest.approx(0.5)
    assert any("wall between two holes" in v for v in result.violations)


def test_two_holes_with_an_adequate_wall_pass(doc):
    result = rules_stage.check(plate_with_holes(doc, (14, 20), (26, 20)), {}, CFG)
    assert result.ok
    assert result.measurements["wall_thickness_mm"] == pytest.approx(2.0)


def test_a_bore_is_never_measured_against_itself(doc):
    """FreeCAD's Face equality does not identify the same face.

    Comparing with `in` rather than hashCode made every clearance come out as zero, which
    reads as a violation on every part — the stage would have been useless and loud.
    """
    result = rules_stage.check(plate_with_holes(doc, (20, 20)), {}, CFG)
    assert result.measurements["hole_edge_dist_mm"] > 0


def test_the_outer_wall_of_a_round_part_is_not_mistaken_for_a_hole(doc):
    """A shaft has a cylindrical face too; measuring it as a bore would flag every rod."""
    rod = Part.makeCylinder(10, 30)
    assert rules_stage.bores(rod) == []
    tube = rod.cut(Part.makeCylinder(4, 40, FreeCAD.Vector(0, 0, -5)))
    assert [round(f.Surface.Radius, 1) for f in rules_stage.bores(tube)] == [4.0]


def test_a_part_with_no_holes_has_nothing_to_measure(doc):
    result = rules_stage.check(Part.makeBox(40, 40, 10), {}, CFG)
    assert result.ok
    assert result.measurements == {}


def test_an_instructed_dimension_is_compared_against_the_result(doc):
    box = Part.makeBox(40, 40, 10)
    assert rules_stage.check(box, {"expected_bbox": [40, 40, 10]}, CFG).ok
    off = rules_stage.check(box, {"expected_bbox": [40, 40, 12]}, CFG)
    assert not off.ok
    assert "z extent" in off.violations[0]


# --- stages 3 and 4: present but unavailable --------------------------------------


def test_visual_review_refuses_rather_than_guessing():
    with pytest.raises(StageUnavailable, match="no VLM is configured"):
        visual_stage.check(b"", b"", "make it longer", CFG)


def test_type_preservation_refuses_rather_than_guessing():
    with pytest.raises(StageUnavailable, match="no part classifier is configured"):
        type_stage.check(None, None, None)


def test_visual_review_scores_against_the_configured_threshold():
    """With a judge supplied the stage works; the threshold comes from config (4 of 5)."""

    class Judge:
        def __init__(self, score):
            self._score = score

        def score(self, before, after, instruction):
            return self._score, "because"

    assert visual_stage.check(b"", b"", "x", CFG, judge=Judge(4)).ok
    assert not visual_stage.check(b"", b"", "x", CFG, judge=Judge(3)).ok


def test_type_preservation_compares_before_and_after():
    class Classifier:
        def __init__(self, *answers):
            self._answers = list(answers)

        def classify(self, solid):
            return self._answers.pop(0)

    assert type_stage.check(None, None, Classifier("shaft", "shaft")).ok
    changed = type_stage.check(None, None, Classifier("shaft", "bracket"))
    assert not changed.ok
    assert (changed.before_type, changed.after_type) == ("shaft", "bracket")


# --- the loop ---------------------------------------------------------------------


def test_a_sound_edit_resolves_without_a_model():
    outcome = run(SOUND, {}, None, CFG)
    assert outcome.resolved
    assert outcome.rounds == 0
    assert not outcome.escalated_to_human


def test_resolved_is_not_the_same_claim_as_fully_verified():
    """The decision this module exists to get right.

    Two stages cannot run here. `resolved` says nothing we could check objected;
    `fully_verified` says all four ran and passed. Conflating them is how a partial loop
    comes to look like a complete one, and G4 gets measured against something that was
    never there.
    """
    outcome = run(SOUND, {}, None, CFG)
    assert outcome.resolved is True
    assert outcome.fully_verified is False
    assert outcome.stages_run == ["kernel", "rules"]
    assert outcome.stages_skipped == ["visual", "type"]


def test_a_stage_that_cannot_run_never_blocks():
    """NOT RUN decides nothing, in either direction."""
    outcome = run(SOUND, {}, None, CFG)
    assert outcome.resolved, "an unavailable stage must not fail an otherwise sound edit"


def test_later_stages_are_skipped_when_there_is_no_sound_solid():
    """Measuring a solid the kernel rejected would report a second, invented failure."""
    outcome = run(UNBUILDABLE, {}, None, CFG)
    assert outcome.stages_run == ["kernel"]
    assert set(outcome.stages_skipped) == {"rules", "visual", "type"}


def test_an_unfixable_edit_goes_to_a_human():
    outcome = run(UNBUILDABLE, {}, None, CFG)
    assert not outcome.resolved
    assert outcome.escalated_to_human
    assert "dangling reference" in outcome.failure_log[0]


def test_the_loop_stops_repairing_at_the_configured_limit():
    class Stubborn:
        """A backend that answers, but never usefully. Implements the whole contract."""

        def __init__(self):
            self.calls = 0

        def generate(self, prompt, valid_refs=None):
            return UNBUILDABLE

        def repair(self, dsl, instruction, message):
            self.calls += 1
            return UNBUILDABLE

    model = Stubborn()
    outcome = run(UNBUILDABLE, {}, model, CFG)
    limit = CFG["verify"]["repair"]["max_self_repair"]
    assert model.calls == limit
    assert outcome.rounds == limit
    assert outcome.escalated_to_human


def test_a_model_that_fixes_the_edit_ends_the_loop_early():
    class Eventually:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, valid_refs=None):
            return SOUND

        def repair(self, dsl, instruction, message):
            self.calls += 1
            return UNBUILDABLE if self.calls < 2 else SOUND

    model = Eventually()
    outcome = run(UNBUILDABLE, {}, model, CFG)
    assert outcome.resolved
    assert outcome.rounds == 2
    assert model.calls == 2
    assert outcome.final_dsl == SOUND


def test_the_feedback_names_the_stage_and_what_it_measured():
    """ "Invalid" tells a model nothing about which part of its program to change."""
    from verify.repair import StageReport

    message = feedback(
        [
            StageReport("kernel", Verdict.PASS),
            StageReport("rules", Verdict.FAIL, "a hole comes within 1.000 mm of a wall"),
            StageReport("visual", Verdict.NOT_RUN, "no VLM"),
        ]
    )
    assert "rules:" in message
    assert "1.000 mm" in message
    assert "visual" not in message, "a stage that did not run is not a reason for rejection"


def test_no_failures_means_no_feedback():
    from verify.repair import StageReport

    assert feedback([StageReport("kernel", Verdict.PASS)]) == ""


def test_the_outcome_carries_what_a_reviewer_needs():
    outcome = run(UNBUILDABLE, {}, None, CFG)
    assert isinstance(outcome, RepairOutcome)
    assert outcome.final_dsl == UNBUILDABLE
    assert outcome.failure_log
