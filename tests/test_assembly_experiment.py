"""An assembly built from real parts, and what it takes to certify it (#24).

`tests/test_assembly_mates.py` checks that two *declarations* agree. It says so, and pins
the gap: an interface claiming `d=8` on a 7.9 mm face passes every check there. This file
is the other half — parts built by the kernel, measured, placed, and checked against what
their declarations claim.

The experiment is a bolted joint: two plates clamped by an M8 bolt into an M8 nut. It is
assembled three ways — sound, declaration-lying, and geometrically colliding — because a
check that only ever sees good input proves nothing about what it would reject.

Where the parts have to be placed with `translate` rather than said in the DSL, that is
not a shortcut: the language has no part or placement concept at all, which is the third
open item in #24.
"""

from __future__ import annotations

import math

import pytest

from assembly import geometry as geom
from assembly.mates import Interface, Thread, check_clearance, check_grip, check_threaded
from dsl.compiler import FreeCADBackend, compile_program
from dsl.parser import parse

pytest.importorskip("FreeCAD")

import FreeCAD  # noqa: E402


@pytest.fixture(autouse=True)
def close_freecad_documents():
    before = set(FreeCAD.listDocuments())
    yield
    for name in set(FreeCAD.listDocuments()) - before:
        FreeCAD.closeDocument(name)


def build(source: str):
    backend = FreeCADBackend()
    try:
        return compile_program(parse(source), backend)
    finally:
        backend.close()


# --- the parts, as DSL programs ---------------------------------------------------


def shank(radius: float = 4.0, length: float = 40.0) -> str:
    return (
        f"sk = sketch(plane=XY, circle=[center=origin, r={radius}]);\n"
        f"shank = extrude(profile=sk, length={length});"
    )


def nut(bore: float = 4.0, across: float = 13.0, height: float = 6.5) -> str:
    return (
        f"sq = sketch(plane=XY, rect=[w={across}, h={across}]);\n"
        f"body = extrude(profile=sq, length={height});\n"
        f"bore = pocket(on=body.face_top, circle=[center=body.axis, r={bore}], depth={height * 2});"
    )


def plate(hole: float = 4.5, side: float = 60.0, thickness: float = 12.0) -> str:
    return (
        f"pl = sketch(plane=XY, rect=[w={side}, h={side}]);\n"
        f"plate = extrude(profile=pl, length={thickness});\n"
        f"hole = pocket(on=plate.face_top, circle=[center=plate.axis, r={hole}], depth={thickness * 2});"
    )


M8_EXTERNAL = Thread("M", 8, 1.25, "right", "6g")
M8_INTERNAL = Thread("M", 8, 1.25, "right", "6H")
BOLT = Interface("bolt", "male_thread", on="shank.wall", thread=M8_EXTERNAL, engage=25)
NUT = Interface("nut", "female_thread", on="bore.wall", thread=M8_INTERNAL, engage=6.5)
CLEARANCE = Interface("plate_hole", "clearance_hole", on="hole.wall", d=9.0)


# --- the parts really are what they claim -----------------------------------------


def test_each_part_builds_and_measures_as_declared():
    """Every interface in the joint is checked against the solid that implements it."""
    for interface, source, expected in (
        (BOLT, shank(), 8.0),
        (NUT, nut(), 8.0),
        (CLEARANCE, plate(), 9.0),
    ):
        measured = geom.check_declaration(interface, build(source))
        assert measured.diameter == pytest.approx(expected)


def test_a_shaft_is_measured_as_a_shaft_and_a_hole_as_a_hole():
    """The nut has both an outer form and a bore; only the bore answers a female interface."""
    body = build(nut())
    assert geom.measure(body, "female_thread").diameter == pytest.approx(8.0)
    with pytest.raises(geom.MeasurementError, match="no shaft to measure"):
        geom.measure(body, "male_thread")

    rod = build(shank())
    assert geom.measure(rod, "male_thread").diameter == pytest.approx(8.0)
    with pytest.raises(geom.MeasurementError, match="no hole to measure"):
        geom.measure(rod, "female_thread")


def test_the_shank_length_is_measured_along_its_own_axis():
    assert geom.measure(build(shank(length=55)), "male_thread").length == pytest.approx(55.0)


# --- the gap this file exists to close --------------------------------------------


def test_a_declaration_that_lies_about_its_geometry_is_caught():
    """The headline. `mates.py` passes this pair; the solid says otherwise.

    A 7.9 mm shank declared as M8 satisfies every declaration-level rule, because those
    rules never look at a solid. Only measuring the part exposes it.
    """
    lying = build(shank(radius=3.95))

    # The mating check is perfectly happy — it compares declarations, and they agree.
    check_threaded(BOLT, NUT)

    with pytest.raises(geom.DeclarationMismatch, match=r"declares 8 mm but the solid measures 7\.9"):
        geom.check_declaration(BOLT, lying)


def test_a_nut_bored_to_the_wrong_size_is_caught_the_same_way():
    with pytest.raises(geom.DeclarationMismatch, match="the solid measures 10"):
        geom.check_declaration(NUT, build(nut(bore=5.0)))


def test_measuring_and_disagreeing_are_different_outcomes():
    """ "We could not look" must never be recorded as "we looked and it was fine"."""
    plain = build("sq = sketch(plane=XY, rect=[w=10, h=10]);\nb = extrude(profile=sq, length=10);")
    with pytest.raises(geom.MeasurementError):
        geom.check_declaration(BOLT, plain)
    assert not issubclass(geom.MeasurementError, geom.DeclarationMismatch)
    assert not issubclass(geom.DeclarationMismatch, geom.MeasurementError)


def test_an_ambiguous_part_refuses_rather_than_picking_a_face():
    """Two bores and no way to say which: measuring one would depend on face order."""
    two_holes = (
        "pl = sketch(plane=XY, rect=[w=60, h=60]);\nplate = extrude(profile=pl, length=12);\n"
        "mk = sketch(plane=XY, rect=[w=20, h=20]);\nmark = extrude(profile=mk, length=1);\n"
        "h1 = pocket(on=plate.face_top, circle=[center=plate.axis, r=4.5], depth=20);\n"
        "h2 = pocket(on=plate.face_top, circle=[center=mark.axis, r=4.5], depth=20);"
    )
    with pytest.raises(geom.MeasurementError, match="2 candidate holes"):
        geom.measure(build(two_holes), "clearance_hole")


# --- the assembly itself ----------------------------------------------------------

STACK = (12.0, 12.0)  # two plates
NUT_HEIGHT = 6.5


# The plates are corner-anchored at the origin, so their holes already sit on (30, 30).
# Only the fastener, built about the origin, has to travel to the joint's axis.
JOINT_AXIS = (30.0, 30.0)


def stacked(part, z: float):
    """A plate, lifted to its level in the stack. Its hole is already on the axis."""
    placed = part.copy()
    placed.translate(FreeCAD.Vector(0.0, 0.0, z))
    return placed


def on_axis(part, z: float):
    """A fastener, moved from the origin onto the joint axis."""
    placed = part.copy()
    placed.translate(FreeCAD.Vector(JOINT_AXIS[0], JOINT_AXIS[1], z))
    return placed


def test_the_joint_assembles_when_every_check_passes():
    """Declarations agree, each part matches its declaration, and nothing collides."""
    bolt, first, second, fastener = (
        build(shank(length=40)),
        build(plate()),
        build(plate()),
        build(nut()),
    )

    check_threaded(BOLT, NUT)
    check_clearance(BOLT, CLEARANCE)
    check_grip(40.0, list(STACK), NUT_HEIGHT)
    for interface, part in ((BOLT, bolt), (NUT, fastener), (CLEARANCE, first)):
        geom.check_declaration(interface, part)

    lower = stacked(first, z=0)
    upper = stacked(second, z=12)
    pin = on_axis(bolt, z=-14)

    assert geom.interference(lower, upper) == pytest.approx(0.0)
    assert geom.interference(lower, pin) == pytest.approx(0.0)
    assert geom.interference(upper, pin) == pytest.approx(0.0)


def test_an_oversized_fastener_collides_with_the_hole_it_passes_through():
    """The geometric half `mates.py` cannot do: paper-compatible, physically not.

    A Ø10 shank in a Ø9 hole overlaps by exactly the annulus it has to displace.
    """
    fat = on_axis(build(shank(radius=5.0)), z=-14)
    hole_plate = stacked(build(plate()), z=0)

    overlap = geom.interference(hole_plate, fat)
    assert overlap == pytest.approx(math.pi * (5.0**2 - 4.5**2) * 12.0, rel=1e-3)

    with pytest.raises(geom.DeclarationMismatch, match="cannot both be there"):
        geom.check_no_interference(hole_plate, fat, names=("plate", "bolt"))


def test_a_bolt_too_short_for_the_stack_is_caught_before_any_geometry():
    """Cheapest check first: grip length is arithmetic, and it fails without a kernel."""
    check_grip(40.0, list(STACK), NUT_HEIGHT)
    with pytest.raises(Exception, match="is short"):
        check_grip(25.0, list(STACK), NUT_HEIGHT)


def test_a_hole_smaller_than_the_bolt_is_caught_before_any_geometry():
    tight = Interface("tight_hole", "clearance_hole", d=7.5)
    with pytest.raises(Exception, match="smaller than"):
        check_clearance(BOLT, tight)


# --- what the whole experiment does and does not establish ------------------------


def test_a_sound_joint_needs_every_layer_and_no_single_one_suffices():
    """Each defect is invisible to some layer and caught by exactly one.

    This is the point of the experiment: the layers are not redundant, and a joint
    certified by any one of them alone is not certified.
    """
    honest_bolt = build(shank())
    lying_bolt = build(shank(radius=3.95))
    fat_bolt = build(shank(radius=5.0))
    hole_plate = build(plate())

    # 1. Declarations disagree -> caught on paper, no kernel needed.
    with pytest.raises(Exception, match="pitch differs"):
        check_threaded(BOLT, Interface("nut", "female_thread", thread=Thread("M", 8, 1.0, "right", "6H")))

    # 2. Declarations agree, geometry lies -> only measurement catches it.
    check_threaded(BOLT, NUT)
    with pytest.raises(geom.DeclarationMismatch):
        geom.check_declaration(BOLT, lying_bolt)

    # 3. Declarations agree, each part matches its own declaration, parts still collide.
    #    The fat bolt is honestly declared as what it is, so nothing on paper objects.
    fat_interface = Interface("fat", "male_thread", thread=Thread("M", 10, 1.5, "right", "6g"))
    geom.check_declaration(fat_interface, fat_bolt)
    with pytest.raises(geom.DeclarationMismatch, match="cannot both be there"):
        geom.check_no_interference(
            stacked(hole_plate, z=0), on_axis(fat_bolt, z=-14), names=("plate", "bolt")
        )

    # And the sound part passes all three.
    geom.check_declaration(BOLT, honest_bolt)
    assert geom.interference(stacked(hole_plate, z=0), on_axis(honest_bolt, z=-14)) == pytest.approx(0.0)


def test_the_experiment_does_not_claim_thread_geometry():
    """Nothing here models a helix. The parts are plain cylinders at nominal diameter.

    What is verified is that the declared *nominal* diameter matches the solid and that the
    parts do not collide. Real thread engagement — flank contact, tolerance-class fit — is
    not represented, and no test in this file should be read as evidence about it.
    """
    body = build(shank())
    assert len(body.Faces) == 3, "a plain capped cylinder: no thread form is modelled"
    assert geom.measure(body, "male_thread").diameter == pytest.approx(M8_EXTERNAL.d)


# --- zero interference is not evidence of assembly --------------------------------


def test_a_fastener_lying_beside_the_joint_interferes_with_nothing():
    """The finding that motivated `check_coaxial`, kept as the reason it exists.

    The nut is a corner-anchored square, so its bore sits at (6.5, 6.5) rather than on the
    part origin. Translating it by the same vector as the bolt therefore puts it 9.19 mm
    off the joint axis — and because a part that misses everything overlaps nothing, the
    interference check reports a clean 0. It was the render that showed the nut hanging off
    the side of the plate.
    """
    bolt = geom.seat_on_axis(build(shank(length=40)), "male_thread", 30, 30, -14)
    naive = build(nut()).copy()
    naive.translate(FreeCAD.Vector(30, 30, 26))

    assert geom.interference(bolt, naive) == pytest.approx(0.0), "overlapping nothing looks fine"

    offset = geom.coaxial_offset(bolt, "male_thread", naive, "female_thread")
    assert offset == pytest.approx(math.hypot(6.5, 6.5), rel=1e-6)
    with pytest.raises(geom.DeclarationMismatch, match="out of line; the fastener is not seated"):
        geom.check_coaxial(bolt, "male_thread", naive, "female_thread", names=("bolt", "nut"))


def test_seating_by_the_feature_puts_both_parts_on_the_same_axis():
    """`seat_on_axis` places a part by the feature that mates, not by where it was drawn."""
    bolt = geom.seat_on_axis(build(shank(length=40)), "male_thread", 30, 30, -14)
    fastener = geom.seat_on_axis(build(nut()), "female_thread", 30, 30, 26)

    assert geom.check_coaxial(
        bolt, "male_thread", fastener, "female_thread", names=("bolt", "nut")
    ) == pytest.approx(0.0)
    assert geom.interference(bolt, fastener) == pytest.approx(0.0)


def test_the_whole_joint_is_coaxial_and_collision_free():
    """The full experiment: four parts, every layer of checking, and a positive result.

    Both properties are asserted because neither implies the other — the joint must be
    free of collisions *and* actually assembled.
    """
    lower = stacked(build(plate()), z=0)
    upper = stacked(build(plate()), z=12)
    # The shank runs from the underside of the stack; the nut seats on the top plate.
    bolt = geom.seat_on_axis(build(shank(length=40)), "male_thread", 30, 30, 0)
    fastener = geom.seat_on_axis(build(nut()), "female_thread", 30, 30, sum(STACK))

    check_threaded(BOLT, NUT)
    check_clearance(BOLT, CLEARANCE)
    check_grip(40.0, list(STACK), NUT_HEIGHT)
    geom.check_declaration(BOLT, bolt)
    geom.check_declaration(NUT, fastener)
    geom.check_declaration(CLEARANCE, lower)

    parts = {"lower": lower, "upper": upper, "bolt": bolt, "nut": fastener}
    names = list(parts)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            geom.check_no_interference(parts[first], parts[second], names=(first, second))

    for hole_part, label in ((lower, "lower"), (upper, "upper")):
        geom.check_coaxial(bolt, "male_thread", hole_part, "clearance_hole", names=("bolt", label))
    geom.check_coaxial(bolt, "male_thread", fastener, "female_thread", names=("bolt", "nut"))


def test_the_placement_has_to_honour_the_engagement_the_declaration_promised():
    """`check_grip` is arithmetic on lengths; it says nothing about where the parts end up.

    A 40 mm bolt clears a 24 mm stack on paper, and `check_grip` passes. Drop it 14 mm and
    only 2 mm of shank clears the plate, so a 6.5 mm nut cannot engage at all — yet nothing
    overlaps and the parts are perfectly coaxial. Only measuring the achieved engagement
    separates the two placements.
    """
    check_grip(40.0, list(STACK), NUT_HEIGHT)  # passes for both placements below

    sunk = geom.seat_on_axis(build(shank(length=40)), "male_thread", 30, 30, -14)
    on_tip = geom.seat_on_axis(build(nut()), "female_thread", 30, 30, 26)
    assert geom.interference(sunk, on_tip) == pytest.approx(0.0)
    assert geom.coaxial_offset(sunk, "male_thread", on_tip, "female_thread") == pytest.approx(0.0)
    assert geom.axial_engagement(sunk, on_tip) == pytest.approx(0.0)
    with pytest.raises(geom.DeclarationMismatch, match="short of the 6.5 mm"):
        geom.check_engagement(sunk, on_tip, NUT.engage, names=("bolt", "nut"))

    flush = geom.seat_on_axis(build(shank(length=40)), "male_thread", 30, 30, 0)
    seated_nut = geom.seat_on_axis(build(nut()), "female_thread", 30, 30, sum(STACK))
    assert geom.check_engagement(flush, seated_nut, NUT.engage, names=("bolt", "nut")) == pytest.approx(
        NUT.engage
    )


def test_what_this_experiment_does_not_establish():
    """Three limits, recorded so a passing run is not read as more than it is.

    1. No thread form is modelled. The parts are plain cylinders at nominal diameter, so
       nothing here is evidence about flank contact or tolerance-class fit.
    2. Placement is done with `translate`, because the DSL has no part or placement concept
       (#24). The joint is assembled by this test, not by a program.
    3. The renderer cannot depth-sort separate solids — `Poly3DCollection` draws each
       collection whole — so a four-part assembly reads wrongly in a picture even when the
       geometry is right. The bolt and nut alone render correctly; the plates drawn over
       them do not. Visual review of an assembly therefore needs a sectioned or exploded
       view, and the numeric checks above are what actually decide this joint.
    """
    bolt = geom.seat_on_axis(build(shank(length=40)), "male_thread", 30, 30, 0)
    fastener = geom.seat_on_axis(build(nut()), "female_thread", 30, 30, sum(STACK))

    assert len(bolt.Faces) == 3, "a plain capped cylinder; no helix"
    assert geom.axial_engagement(bolt, fastener) == pytest.approx(NUT.engage)
    # The parts touch nowhere, because a nominal shank in a nominal bore is a line contact
    # at best; a real fit would be decided by the tolerance class, which lives on paper.
    assert geom.interference(bolt, fastener) == pytest.approx(0.0)
