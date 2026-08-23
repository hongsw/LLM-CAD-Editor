"""Compound edit-pair synthesis and the IoU metric (M3, proposal §4.2).

The filter is what these tests are really about. A synthesized pair whose `after` does not
build is not a hard example, it is a wrong label — the model would be taught to emit a
program the compiler rejects.
"""

from __future__ import annotations

import json
import math
import random

import pytest

from data.synth.synthesize import GENERATORS, EditPair, generate, synthesize_pairs, verify_pair
from dsl.compiler import FreeCADBackend, compile_program
from dsl.parser import parse
from eval.metrics import (
    MetricError,
    defect_recall,
    false_positive_rate,
    iou,
    parse_rate,
    reference_break_rate,
)

pytest.importorskip("FreeCAD")

import FreeCAD  # noqa: E402
import Part  # noqa: E402


@pytest.fixture(autouse=True)
def close_freecad_documents():
    before = set(FreeCAD.listDocuments())
    yield
    for name in set(FreeCAD.listDocuments()) - before:
        FreeCAD.closeDocument(name)


@pytest.fixture
def doc():
    """Part booleans need an initialised App layer, which opening a document guarantees."""
    document = FreeCAD.newDocument("MetricTest")
    yield document
    FreeCAD.closeDocument(document.Name)


def build(source: str):
    backend = FreeCADBackend()
    try:
        return compile_program(parse(source), backend)
    finally:
        backend.close()


# --- IoU --------------------------------------------------------------------------


def test_identical_solids_score_one(doc):
    box = Part.makeBox(10, 10, 10)
    assert iou(box, box.copy()) == pytest.approx(1.0)


def test_disjoint_solids_score_zero(doc):
    here = Part.makeBox(10, 10, 10)
    far = Part.makeBox(10, 10, 10, FreeCAD.Vector(500, 0, 0))
    assert iou(here, far) == pytest.approx(0.0)


def test_half_overlapping_boxes_score_the_exact_ratio(doc):
    """Two unit boxes offset by half: intersection 500, union 1500, so exactly 1/3.

    Computed with kernel booleans rather than a voxel grid, so this is the true value
    and not a function of some sampling resolution.
    """
    a = Part.makeBox(10, 10, 10)
    b = Part.makeBox(10, 10, 10, FreeCAD.Vector(5, 0, 0))
    assert iou(a, b) == pytest.approx(500 / 1500)


def test_iou_is_symmetric(doc):
    a = Part.makeBox(10, 20, 30)
    b = Part.makeBox(15, 15, 15, FreeCAD.Vector(3, 3, 3))
    assert iou(a, b) == pytest.approx(iou(b, a))


def test_a_shrunken_solid_scores_the_volume_ratio(doc):
    """A box wholly inside another: the intersection is the small one, the union the big."""
    outer = Part.makeBox(10, 10, 10)
    inner = Part.makeBox(5, 5, 5, FreeCAD.Vector(1, 1, 1))
    assert iou(outer, inner) == pytest.approx(125 / 1000)


def test_the_metric_refuses_inputs_it_cannot_measure(doc):
    """A scoring failure must not be reportable as a bad edit."""
    with pytest.raises(MetricError, match="not a solid"):
        iou(None, Part.makeBox(1, 1, 1))
    with pytest.raises(MetricError, match="not a valid solid"):
        iou(Part.makeCylinder(0.0000000001, 1), Part.makeBox(1, 1, 1))


def test_iou_distinguishes_a_real_edit_from_a_cosmetic_one(doc):
    """The metric has to separate the edit classes, or it cannot grade them."""
    plate = "sk = sketch(plane=XY, rect=[w=60, h=60]);\nb = extrude(profile=sk, length=20);"
    plain = build(plate)
    chamfered = build(plate + "\ne1 = chamfer(on=b.edge_top, dist=2);")
    doubled = build("sk = sketch(plane=XY, rect=[w=60, h=60]);\nb = extrude(profile=sk, length=40);")

    cosmetic = iou(plain, chamfered)
    structural = iou(plain, doubled)
    assert 0.9 < cosmetic < 1.0, "a small chamfer is a near-identical model"
    assert structural == pytest.approx(0.5), "doubling the length halves the overlap"
    assert structural < cosmetic


# --- synthesis --------------------------------------------------------------------


KINDS = {generator(random.Random(0))[0] for generator in GENERATORS}


def test_every_generator_produces_a_pair_the_kernel_accepts():
    """Each generator gets its own assertion, so a broken one cannot hide behind the others."""
    for generator in GENERATORS:
        kind, before, after = generator(random.Random(7))
        assert build(before).isValid(), f"{kind}: `before` does not build"
        assert build(after).isValid(), f"{kind}: `after` does not build"


def test_generation_yields_the_requested_count_and_covers_every_kind():
    pairs = list(generate(9, seed=3))
    assert len(pairs) == 9
    assert {p.kind for p in pairs} == KINDS


def test_every_kept_pair_records_the_evidence_that_it_builds():
    for pair in generate(6, seed=5):
        assert isinstance(pair, EditPair)
        assert pair.before_volume > 0
        assert pair.after_volume > 0
        assert 0.0 <= pair.iou < 1.0


def test_a_kept_pair_must_actually_change_the_model():
    """An edit that compiles to the same geometry is a wrong label, not a hard example.

    The instruction attached to it would describe a change that did not happen. Recomputing
    the overlap from the recorded programs, rather than trusting the stored figure, is what
    makes this a check on the filter instead of a check on its bookkeeping.
    """
    for pair in generate(6, seed=11):
        recomputed = iou(build(pair.before), build(pair.after))
        assert recomputed == pytest.approx(pair.iou)
        assert recomputed < 0.9999


def test_generation_is_reproducible_from_its_seed():
    """A dataset nobody can regenerate is not evidence of anything."""
    first = [(p.kind, p.before, p.after) for p in generate(6, seed=42)]
    second = [(p.kind, p.before, p.after) for p in generate(6, seed=42)]
    other = [(p.kind, p.before, p.after) for p in generate(6, seed=43)]
    assert first == second
    assert first != other


def test_asking_for_nothing_produces_nothing():
    assert list(generate(0)) == []
    assert list(generate(-1)) == []


def test_synthesize_pairs_writes_readable_jsonl(tmp_path):
    kept = synthesize_pairs(6, str(tmp_path), seed=2)
    assert kept == 6

    rows = [json.loads(line) for line in (tmp_path / "pairs.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    assert {"kind", "before", "after", "before_volume", "after_volume", "iou"} == set(rows[0])
    # Every recorded program is one the compiler still accepts.
    for row in rows:
        assert build(row["after"]).isValid()


# --- what the filter must throw away ----------------------------------------------

PLATE = "sk = sketch(plane=XY, rect=[w=40, h=40]);\nb = extrude(profile=sk, length=10);"


def test_the_filter_keeps_a_pair_that_builds_and_changes():
    """The positive case, so the rejections below are not vacuously passing."""
    pair = verify_pair("probe", PLATE, PLATE.replace("length=10", "length=20"))
    assert pair is not None
    assert pair.iou == pytest.approx(0.5)


def test_the_filter_rejects_an_edit_that_changed_nothing():
    """`after` identical to `before` is a wrong label: the instruction would describe a
    change that did not happen, and the model would learn to emit a no-op."""
    assert verify_pair("probe", PLATE, PLATE) is None


def test_the_filter_rejects_a_cosmetically_different_but_identical_program():
    """Whitespace is not an edit. The filter compares geometry, not source text."""
    assert verify_pair("probe", PLATE, PLATE.replace(";\n", ";\n\n")) is None


def test_the_filter_rejects_a_pair_whose_after_does_not_build():
    """The central claim of this module: an unbuildable `after` is a wrong label.

    Training on it would teach the model to emit a program the compiler rejects.
    """
    assert verify_pair("probe", PLATE, PLATE + "\ne = fillet(on=b.edge_top, radius=500);") is None
    assert verify_pair("probe", PLATE, "b = extrude(profile=nothing, length=1);") is None
    assert verify_pair("probe", PLATE, "this is not a program") is None


def test_the_filter_rejects_a_pair_whose_before_does_not_build():
    assert verify_pair("probe", "b = extrude(profile=nothing, length=1);", PLATE) is None


def test_a_generator_bug_is_not_silently_filtered():
    """Only parse, reference and compile failures count as "the kernel said no".

    Anything else is a bug in a generator, and swallowing it would report a shortfall
    instead of a traceback.
    """
    from dsl.compiler import CompileError
    from dsl.parser import ParseError
    from dsl.registry import ReferenceError

    with pytest.raises(Exception) as excinfo:  # noqa: B017 — the type is the assertion
        verify_pair("probe", None, PLATE)
    assert not isinstance(excinfo.value, (ParseError, ReferenceError, CompileError)), (
        "a generator handing over a non-program must surface, not be filtered as a rejection"
    )


# --- the simple rate metrics ------------------------------------------------------


def test_the_rate_metrics_handle_an_empty_denominator():
    """Scoring an empty run must return 0, not divide by zero mid-evaluation."""
    assert parse_rate([]) == 0.0
    assert reference_break_rate(0, 0) == 0.0
    assert defect_recall(0, 0) == 0.0
    assert false_positive_rate(0, 0) == 0.0


def test_the_rate_metrics_compute_the_obvious_thing():
    assert parse_rate([True, True, False, True]) == pytest.approx(0.75)
    assert reference_break_rate(1, 20) == pytest.approx(0.05)
    assert defect_recall(19, 20) == pytest.approx(0.95)
    assert false_positive_rate(1, 10) == pytest.approx(0.1)


def test_a_cylinder_and_its_bounding_prism_overlap_by_pi_over_four(doc):
    """A sanity anchor with a known closed form, so the metric is checked against maths.

    A cylinder inscribed in its bounding square prism: the intersection is the cylinder,
    the union is the prism, so IoU is pi/4.
    """
    cylinder = Part.makeCylinder(10, 30)
    prism = Part.makeBox(20, 20, 30, FreeCAD.Vector(-10, -10, 0))
    assert iou(cylinder, prism) == pytest.approx(math.pi / 4, rel=1e-6)
