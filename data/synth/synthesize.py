"""
Programmatic compound edit-pair synthesis (RQ1).

Goes beyond prior work's "delete ↔ add" augmentation to synthesize
"delete + add simultaneously" transforms:
- cylinder → prism replacement
- fillet → chamfer conversion
- hole-pattern change

Each pair is kept only if it passes kernel re-run verification, guaranteeing validity.

The filter is the substance here, not the generators. A pair whose `after` does not build
is not a hard training example, it is a wrong label — the model would be taught to emit a
program the compiler rejects. So both sides are compiled on the real kernel and a pair is
kept only if both produce a valid solid **and** the two differ. An edit that compiles to
the same geometry is equally useless: the instruction would describe a change that did not
happen.

Synthetic data does not count toward any target metric (see `data/real_parts/README.md`);
it exists to give the model something to learn the DSL's shape from.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dsl.compiler import CompileError, FreeCADBackend, compile_program
from dsl.parser import ParseError, parse
from dsl.registry import ReferenceError
from eval.metrics import MetricError, iou

# Two solids this close in IoU are the same model as far as an edit is concerned.
_UNCHANGED_IOU = 0.9999


@dataclass(frozen=True)
class EditPair:
    """One synthesized compound edit, with the evidence that it is buildable."""

    kind: str
    before: str
    after: str
    before_volume: float
    after_volume: float
    iou: float


def _cylinder_to_prism(rng: random.Random) -> tuple[str, str, str]:
    """A round body becomes a rectangular one — grammar.md §6's re-binding case.

    Half the draws put a `fillet` on `body.edge_top` *between* the body and the `replace`,
    so the replacement actually has a downstream reference to re-bind. Without that variant
    grammar §6's headline behaviour is never exercised by generated data: every pair ends at
    the body, `has_downstream_refs` is False in every record, and the branch of the
    instruction template that promises the downstream statements still resolve is dead.
    """
    radius = rng.choice([8, 12, 20, 30])
    length = rng.choice([40, 90, 150, 200])
    side = radius * 2
    blend = rng.choice([0, radius // 4])
    downstream = f"e1 = fillet(on=body.edge_top, radius={blend});\n" if blend else ""
    before = (
        f"sk = sketch(plane=XY, circle=[center=origin, r={radius}]);\n"
        f"body = extrude(profile=sk, length={length});\n" + downstream
    ).rstrip("\n")
    after = (
        f"sk = sketch(plane=XY, circle=[center=origin, r={radius}]);\n"
        f"sk2 = sketch(plane=XY, rect=[w={side}, h={side}]);\n"
        f"body = extrude(profile=sk, length={length});\n" + downstream + f"replace(target=body, "
        f"with=extrude(profile=sk2, length={length}));"
    )
    return "cylinder_to_prism", before, after


def _fillet_to_chamfer(rng: random.Random) -> tuple[str, str, str]:
    """Same edges, different treatment: a blend becomes a cut.

    The radius and the distance are drawn *independently and never equal*. Reusing one draw
    for both made the pair symmetric in its own parameters, so any consumer that swapped
    "the fillet's radius" for "the chamfer's distance" — a sentence saying the size went
    from 3 mm to 3 mm — produced identical text and no test could see the swap. A chamfer
    whose leg differs from the fillet it replaces is also the ordinary real case.
    """
    side = rng.choice([40, 60, 100])
    height = rng.choice([10, 25, 50])
    radius = rng.choice([2, 3, 5])
    dist = rng.choice([size for size in (2, 3, 4, 5, 6) if size != radius])
    base = (
        f"sk = sketch(plane=XY, rect=[w={side}, h={side}]);\nbody = extrude(profile=sk, length={height});\n"
    )
    return (
        "fillet_to_chamfer",
        base + f"e1 = fillet(on=body.edge_top, radius={radius});",
        base + f"e1 = chamfer(on=body.edge_top, dist={dist});",
    )


def _hole_pattern_change(rng: random.Random) -> tuple[str, str, str]:
    """The same hole, repeated a different number of times about the body axis."""
    side = rng.choice([80, 120, 160])
    height = rng.choice([15, 30])
    hole = rng.choice([3, 5, 8])
    depth = rng.choice([5, 10])
    # A rect is corner-anchored, so this throwaway body's axis supplies an off-centre
    # point — the only way to place a hole away from the origin today (see #28).
    offset = side // 4
    base = (
        f"sk = sketch(plane=XY, rect=[w={side}, h={side}]);\n"
        f"body = extrude(profile=sk, length={height});\n"
        f"mk = sketch(plane=XY, rect=[w={offset * 2}, h={offset * 2}]);\n"
        f"mark = extrude(profile=mk, length=1);\n"
        f"h1 = pocket(on=body.face_top, circle=[center=mark.axis, r={hole}], depth={depth});\n"
    )
    before_count, after_count = rng.choice([(2, 4), (4, 2), (3, 4)])
    return (
        "hole_pattern_change",
        base + f"p1 = pattern(feature=h1, type=circular, count={before_count}, "
        f"angle={360 // before_count}, axis=body.axis);",
        base + f"p1 = pattern(feature=h1, type=circular, count={after_count}, "
        f"angle={360 // after_count}, axis=body.axis);",
    )


GENERATORS = (_cylinder_to_prism, _fillet_to_chamfer, _hole_pattern_change)


def _build(source: str) -> Any:
    """Compile on the real kernel, returning the solid or None if the program is rejected.

    Only the three rejection classes are swallowed. Anything else is a bug in a generator,
    and catching it here would quietly drop the pair and report a shortfall instead of a
    traceback — the failure would look like "the kernel did not like it".
    """
    backend = FreeCADBackend()
    try:
        return compile_program(parse(source), backend)
    except (ParseError, ReferenceError, CompileError):
        return None
    finally:
        backend.close()


def verify_pair(kind: str, before: str, after: str) -> EditPair | None:
    """Keep a pair only if both sides build and the edit actually changed something."""
    before_solid = _build(before)
    after_solid = _build(after)
    # Belt and braces: `iou` also refuses a non-solid, so removing these checks would not
    # change the verdict. They stay because rejecting an unbuildable program here says what
    # happened, rather than routing it through a metric failure that means something else.
    if before_solid is None or after_solid is None:
        return None
    try:
        overlap = iou(before_solid, after_solid)
    except MetricError:
        return None
    if overlap >= _UNCHANGED_IOU:
        return None
    return EditPair(
        kind=kind,
        before=before,
        after=after,
        before_volume=before_solid.Volume,
        after_volume=after_solid.Volume,
        iou=overlap,
    )


def generate(n: int, *, seed: int = 0) -> Iterator[EditPair]:
    """Yield up to `n` kernel-verified pairs, cycling the generators evenly."""
    if n <= 0:
        return
    rng = random.Random(seed)
    kept = 0
    # Bounded so an unbuildable generator cannot spin forever; the caller sees the
    # shortfall in the count rather than in a hang.
    for attempt in range(n * 20):
        kind, before, after = GENERATORS[attempt % len(GENERATORS)](rng)
        pair = verify_pair(kind, before, after)
        if pair is None:
            continue
        yield pair
        kept += 1
        if kept >= n:
            return


def synthesize_pairs(n: int, out_dir: str, *, seed: int = 0) -> int:
    """Synthesize n compound-edit pairs, return #kernel-valid pairs."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "pairs.jsonl"
    written = 0
    with path.open("w", encoding="utf-8") as handle:
        for pair in generate(n, seed=seed):
            handle.write(json.dumps(asdict(pair), ensure_ascii=False) + "\n")
            written += 1
    return written


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", type=int, default=20, help="pairs to keep")
    ap.add_argument("--out", default="data/synth/out", help="output directory")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    kept = synthesize_pairs(args.n, args.out, seed=args.seed)
    print(f"kept {kept}/{args.n} kernel-verified pairs -> {args.out}/pairs.jsonl")


if __name__ == "__main__":
    main()
