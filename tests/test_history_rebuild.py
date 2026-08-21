"""Feature-history rebuild: `edit` and `replace` against the real kernel (grammar.md §4.1, §6).

`edit` is the project's primary operation — the README's motivating example is "extend the
shaft to 250" — and every parameter-level metric depends on it. It could not run against the
kernel at all until the backend kept a history it could replay.

Replaying rather than patching is the point: each downstream statement re-resolves its
references against the rebuilt geometry, so a hole cut into `b.face_top` moves when `b` gets
longer instead of being left behind.
"""

from __future__ import annotations

import math

import pytest

from dsl.compiler import CompileError, FreeCADBackend, compile_program
from dsl.parser import parse

pytest.importorskip("FreeCAD")

import FreeCAD  # noqa: E402


@pytest.fixture(autouse=True)
def close_freecad_documents():
    before = set(FreeCAD.listDocuments())
    yield
    for name in set(FreeCAD.listDocuments()) - before:
        FreeCAD.closeDocument(name)


ROD = "sk = sketch(plane=XY, circle=[center=origin, r=20]);\nbody = extrude(profile=sk, length=200);"


def built(source: str) -> FreeCADBackend:
    backend = FreeCADBackend()
    compile_program(parse(source), backend)
    return backend


def bore_of(shape):
    """The single small cylindrical face — the pocket wall, not the outer surface."""
    bores = [f for f in shape.Faces if type(f.Surface).__name__ == "Cylinder" and f.BoundBox.XLength < 20]
    assert len(bores) == 1
    return bores[0]


# --- edit -------------------------------------------------------------------------


def test_edit_changes_the_parameter_and_rebuilds():
    """The README's example: extend the shaft to 250."""
    before = built(ROD).objects["body"].Shape
    after = built(ROD + "\nedit(target=body, set=length, value=250);").objects["body"].Shape

    assert before.Volume == pytest.approx(math.pi * 20**2 * 200)
    assert after.Volume == pytest.approx(math.pi * 20**2 * 250)
    assert after.BoundBox.ZMax == pytest.approx(250.0)


def test_a_downstream_pocket_follows_the_edit():
    """The whole reason to replay rather than patch.

    The pocket is 50 deep from `body.face_top`. Lengthening the body moves that face, and
    the hole moves with it. Patching the body's shape alone would leave the hole where the
    old surface used to be, floating inside the solid.
    """
    chain = ROD + "\nh1 = pocket(on=body.face_top, circle=[center=body.axis, r=6], depth=50);"

    before = bore_of(built(chain).objects["body"].Shape)
    assert (before.BoundBox.ZMin, before.BoundBox.ZMax) == pytest.approx((150.0, 200.0))

    after = bore_of(built(chain + "\nedit(target=body, set=length, value=250);").objects["body"].Shape)
    assert (after.BoundBox.ZMin, after.BoundBox.ZMax) == pytest.approx((200.0, 250.0))


def test_edit_leaves_the_model_volume_exactly_right():
    shape = (
        built(
            ROD + "\nh1 = pocket(on=body.face_top, circle=[center=body.axis, r=6], depth=50);"
            "\nedit(target=body, set=length, value=250);"
        )
        .objects["body"]
        .Shape
    )
    assert shape.Volume == pytest.approx(math.pi * 20**2 * 250 - math.pi * 6**2 * 50)


def test_two_edits_in_a_row_both_apply():
    shape = (
        built(ROD + "\nedit(target=body, set=length, value=250);\nedit(target=body, set=length, value=90);")
        .objects["body"]
        .Shape
    )
    assert shape.Volume == pytest.approx(math.pi * 20**2 * 90)


def test_editing_a_field_the_operation_does_not_have_names_the_ones_it_has():
    with pytest.raises(CompileError, match="has no depth to edit"):
        built(ROD + "\nedit(target=body, set=depth, value=5);")


@pytest.mark.parametrize("length", [200, 40, 1])
def test_shortening_past_the_pocket_depth_turns_it_into_a_through_hole(length):
    """Not a failure: the cut simply runs out the far side, and the volume says so.

    Worth pinning, because "the edit made the hole deeper than the part" is the kind of
    thing that could plausibly have been a crash instead.
    """
    shape = (
        built(
            ROD + "\nh1 = pocket(on=body.face_top, circle=[center=body.axis, r=6], depth=50);"
            f"\nedit(target=body, set=length, value={length});"
        )
        .objects["body"]
        .Shape
    )
    assert shape.isValid()
    assert shape.Volume == pytest.approx(math.pi * 20**2 * length - math.pi * 6**2 * min(length, 50))


def test_an_edit_that_makes_a_downstream_feature_unbuildable_is_reported():
    """The failure surfaces during the replay, not at the statement that caused it.

    A 15 mm blend fits a 200 mm body and cannot fit a 5 mm one, so the message has to be
    about the operation that could not be rebuilt rather than about the edit.
    """
    filleted = ROD + "\ne1 = fillet(on=body.edge_top, radius=15);"
    built(filleted)  # fine at the original length

    with pytest.raises(CompileError, match="fillet of 15 on body could not be built"):
        built(filleted + "\nedit(target=body, set=length, value=5);")


# --- replace ----------------------------------------------------------------------


def test_replace_swaps_the_operation_behind_the_name():
    shape = built(ROD + "\nreplace(target=body, with=extrude(profile=sk, length=300));").objects["body"].Shape
    assert shape.Volume == pytest.approx(math.pi * 20**2 * 300)


def test_replace_can_change_the_profile_shape_entirely():
    """A cylinder becomes a box — the case grammar.md §6 calls out as forcing re-binding."""
    source = (
        "sk = sketch(plane=XY, circle=[center=origin, r=20]);\n"
        "sk2 = sketch(plane=XY, rect=[w=40, h=40]);\n"
        "body = extrude(profile=sk, length=200);\n"
        "replace(target=body, with=extrude(profile=sk2, length=300));"
    )
    shape = built(source).objects["body"].Shape
    assert shape.Volume == pytest.approx(40 * 40 * 300)
    assert len(shape.Faces) == 6


def test_a_downstream_pocket_re_resolves_against_the_replacement():
    """The reference survives the body being restructured, not merely resized."""
    source = (
        "sk = sketch(plane=XY, circle=[center=origin, r=20]);\n"
        "sk2 = sketch(plane=XY, rect=[w=40, h=40]);\n"
        "body = extrude(profile=sk, length=200);\n"
        "h1 = pocket(on=body.face_top, circle=[center=body.axis, r=6], depth=50);\n"
        "replace(target=body, with=extrude(profile=sk2, length=300));"
    )
    shape = built(source).objects["body"].Shape
    assert shape.Volume == pytest.approx(40 * 40 * 300 - math.pi * 6**2 * 50)
    # The hole is cut into the new top face, not left at the old one.
    assert bore_of(shape).BoundBox.ZMax == pytest.approx(300.0)


def test_replace_cannot_reach_forward_to_a_later_feature():
    """The history replays in source order (grammar.md §3), so a forward reference cannot build.

    The registry accepts it — by the time the `replace` statement runs, `sk2` exists — but
    the replay reaches `body` before `sk2` has been built. Saying that plainly beats the
    confusing "profile is not a compiled sketch" it produces otherwise.
    """
    source = (
        "sk = sketch(plane=XY, circle=[center=origin, r=20]);\n"
        "body = extrude(profile=sk, length=200);\n"
        "sk2 = sketch(plane=XY, rect=[w=40, h=40]);\n"
        "replace(target=body, with=extrude(profile=sk2, length=300));"
    )
    with pytest.raises(CompileError, match="declared after body"):
        built(source)


# --- the history itself -----------------------------------------------------------


def test_the_history_records_constructive_statements_only():
    """`edit` and `replace` change the history; they are not themselves replayed."""
    backend = built(ROD + "\nedit(target=body, set=length, value=250);")
    assert [r["op"] for r in backend.history] == ["sketch", "extrude"]
    assert backend.history[1]["args"]["length"].value == pytest.approx(250.0)


def test_a_rebuild_leaves_no_orphaned_document_objects():
    """Replaying onto a dirty document would accumulate a copy per edit."""
    backend = built(
        ROD + "\nedit(target=body, set=length, value=250);\nedit(target=body, set=length, value=90);"
    )
    assert [obj.Name for obj in backend.doc.Objects] == ["body"]


def test_reset_clears_the_history_so_a_reused_backend_starts_clean():
    backend = FreeCADBackend()
    compile_program(parse(ROD), backend)
    compile_program(
        parse("a = sketch(plane=XY, rect=[w=2, h=2]);\nc = extrude(profile=a, length=2);"), backend
    )
    assert [r["name"] for r in backend.history] == ["a", "c"]
    backend.close()
