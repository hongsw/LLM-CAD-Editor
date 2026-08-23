# Changelog

> 中文版本：[`CHANGELOG_8_24.md`](CHANGELOG_8_24.md)

## 2026-08-24 — closing M2 W1, the M3 data path, and the M6/M7 verification loop

The previous entry (8-19) ended on a caveat: the symbolic backend was tested, real geometry was not, because FreeCAD was not installed. This release removes that caveat — FreeCAD 1.1.1 is installed and is now a **required** development environment — and then finds that what the symbolic backend accepted, the real kernel does not. Most of what follows is the result of that comparison.

Tests went from 20 to 455. CI, which has no FreeCAD, reports 181 passed / 15 skipped.

## 1. The development environment: from "not yet testable" to tested

- FreeCAD 1.1.1 (OCCT B-rep kernel) installed. The venv **must** be built from FreeCAD's bundled Python 3.11 with `freecad.pth`; a venv from the system Python cannot `import FreeCAD` at all.
- ruff (line-length 110), a format-on-edit hook, and GitHub Actions CI.
- CI has no FreeCAD, so kernel tests are skipped there. What is **not** skipped is everything that needs no kernel — the interface-contract tests, which is exactly where the defect below was hiding.

### Defect #25: `import Part` before `import FreeCAD` segfaults the interpreter

pytest was killed by SIGSEGV during collection with no output, which reads as "the tests hang". A test now pins the import order.

## 2. Gate 0: the compiled solid did not match the DSL

The first thing done with a working kernel was to compare the DSL's arithmetic against real volumes. Seven defects came out, and they share one shape: **the kernel accepts something meaningless and returns a plausible result.**

| Defect | Symptom | Fix |
|---|---|---|
| #3 #4 | a sketch's `plane` was discarded; every solid was built on XY | apply the placement so the solid matches the DSL |
| #5 #7 | `finish()` returned only the last feature instead of fusing the model | fuse every feature; reset backends per program |
| #6 #8 | anonymous feature names could collide; dimensions were unvalidated (a negative extrude length builds an "solid" whose `.Volume` raises later) | collision-proof names; validate before building |
| #9 | every backend leaked a FreeCAD document | release it explicitly, support `with` |

The conclusion went into `CLAUDE.md`: the kernel succeeding is not the kernel agreeing. Every semantic precondition has to be checked by us.

## 3. M2 W1: every operation in `grammar.md` §4 now builds

Implemented issue by issue, each against real geometry:

- **#10** derived roles resolved against geometry (`dsl/roles.py`) plus `pocket`. `body.face_top` is a **geometric query**, not a face index — that is the answer to the topological naming problem.
- **#11** `fillet` / `chamfer` on resolved edge roles.
- **#12** `pattern` / `mirror` with instance references. Patterning about the source's own axis produces coincident copies, which the kernel accepts without complaint, so that needed its own check.
- **#13** feature-history rebuild, which is what unblocks `edit` and `replace`.
- Then `revolve`, `groove` and `constraint`. Revolving about the sketch plane's own normal yields a **valid** solid of volume zero — again, ours to catch.

The §3 example from `grammar.md` now runs for real:

```text
sk1   = sketch(plane=XY, circle=[center=origin, r=20]);
body  = extrude(profile=sk1, length=200);
hole1 = pocket(on=body.face_top, circle=[center=body.axis, r=6], depth=180);
edge1 = fillet(on=body.edge_top, radius=2);

→ volume 230829.7 mm³   faces 7   valid True   closed True
```

The volume reconciles term by term: the shaft π·20²·200 = 251327.4 less the bore π·6²·180 = 20357.5 gives 230969.9; `edge_top` resolves to two top edges (the 125.7 mm rim and the 37.7 mm bore mouth), and an r=2 fillet removes (1−π/4)·r² per unit length — 0.858 × 163.4 = 140.2 mm³, which closes the gap exactly.

### Defect: `groove` cut the wrong face, and the volume was exactly right

`groove` was told to cut the top face and cut the bottom one. **The volume was correct to the digit** and every numeric test passed. This defect was visible only in a rendering. The cause was `owner, _ = self._target_face(...)` discarding the face; the first fix used the revolve axis, which is only correct for `face_top`, and the mirror-image `face_bottom` test caught that. It is now seated along the face's own outward normal.

## 4. M3: the filter is the product

`data/synth/synthesize.py` implements three edit transforms (cylinder→prism, fillet↔chamfer, hole-pattern change). The load-bearing part is `verify_pair()`: a synthesized pair is not data until the **real kernel** has verified it — not the stub the plan allowed for.

IoU is computed as an exact boolean via OCCT's `common()` / `fuse()` rather than by voxelization, because voxel error would mask the very deviations the metric exists to detect.

The prompt path for training data also landed: `editor/prompt.py`, `data/synth/instructions.py`, `data/synth/examples.py`, `docs/prompt-template.md`. The envelope is `<<<EDIT>>>` / `<<<END>>>` (`<` cannot occur in a DSL program), and extraction is deliberately intolerant — a truncated decode must be an error, never a shorter program.

## 5. M6 / M7: four verification stages, two of them honestly absent

```mermaid
flowchart LR
    DSL[edited DSL] --> K[kernel<br/>builds, B-rep valid]
    K --> R[rules<br/>wall, hole edge, dimensions]
    R --> V[visual<br/>StageUnavailable]
    V --> T[type_check<br/>StageUnavailable]
    T --> D{verdict}
    D -->|PASS| OK[resolved]
    D -->|NOT_RUN| PART[resolved, not fully_verified]
    D -->|FAIL| REP[repair ×3 → escalate to a human]
```

The governing constraint of this release: **absent is a named state, not a hole.**

- `StageUnavailable`, `ModelUnavailable` and `Verdict.NOT_RUN` are each named.
- `resolved` (nothing was found wrong) and `fully_verified` (all four stages actually ran) are separate fields and cannot stand in for one another.
- Neither a VLM nor a part classifier exists on the offline intranet, so visual and type_check report *not run* — they neither pass nor fail the edit. Recording them as passes would let an absent capability vouch for us.

### Defect: the repo was calling a method that did not exist

`verify/repair.py` called `model.repair(...)`; `EditModel` offered only `generate(...)`. Nothing ever failed, because the only implementations of `repair` were two fakes inside a test file — so the interface the verification loop depends on was being **defined by accident**, by its own test doubles.

The fix is an `EditBackend` Protocol (exactly two methods, because there are exactly two call sites) and `require_backend()`, which names the mismatch at the boundary instead of raising `AttributeError` several frames inside the loop.

## 6. The assembly experiment: declaration, geometry, placement

`assembly/mates.py` decides whether two *declarations* agree, and says plainly that it cannot tell whether the geometry implements them. This release closes the other half: compile real parts, measure them, place them into a bolted joint, and check them against what they claim.

The subject is two 60×60×12 plates with an M8 bolt and nut, built three ways — sound, declaration-lying, and geometrically colliding. Four layers, and none of them subsumes another:

| Case | The only layer that catches it |
|---|---|
| the declarations disagree | on paper, no kernel needed |
| declarations agree, the solid does not (a 7.9 mm shank declared M8) | measurement |
| both fine, the parts collide | interference |
| nothing collides, and nothing is assembled | coaxiality + engagement |

That last row is a finding, not a design. The first render had the nut hanging off the side of the plate: the nut is a corner-anchored square whose bore sits at (6.5, 6.5), so translating it by the bolt's vector put it 9.19 mm off the joint axis — and **interference reported 0.0**, because a part that misses everything overlaps nothing. **Zero interference is not evidence of assembly.**

The second finding arrived the same way. Coaxial and not colliding, the nut was still floating 2 mm above the plate, and `check_grip` passed — grip is arithmetic on lengths and says nothing about where the parts end up. `axial_engagement` measures what the placement *achieves*: 0.00 mm for that arrangement, 6.50 mm for the correct one.

`MeasurementError` ("could not look") and `DeclarationMismatch` ("looked, and it disagrees") are separate classes, for the same reason `StageUnavailable` is.

## 7. Method: three near-misses worth recording

1. **Stale bytecode.** A mutation changed `max` to `min` — same length, same second — so the mutated bytecode kept running after the restore, and it looked exactly like a real `resolve_face` defect. `PYTHONDONTWRITEBYTECODE=1` from here on.
2. **`git stash push` was rejected by an older git syntax**, so the mutation ran against unmodified code and the result meant nothing. Redone with `git checkout <file>`.
3. **A correct number beside wrong geometry**: the discarded `plane`, the groove seated at the origin, the off-axis nut reporting zero interference. None of the three is reachable by a numeric test.

Hence the operations gallery added to the project page (§05), and an explicit note in the assembly experiment: matplotlib's `Poly3DCollection` cannot depth-sort separate solids, so a four-part assembly renders wrongly even when the geometry is right. The bolt and nut alone render correctly — which is how the renderer's limit was distinguished from a real defect. Visual review of an assembly needs a sectioned or exploded view.

## 8. Two false claims in `CLAUDE.md`, corrected

- "There is no Makefile and no CI" — CI was added in the same PR.
- "Heavy ML deps target the 24GB-GPU training host, not this Mac" — measured instead: M4 Pro, 24 GB unified memory, `mps.is_available()` True, bitsandbytes ships a macOS-arm64 wheel that registers `quantize_4bit` for MPS, and QLoRA on a 0.5B model runs at ≈96 ms/step. Only bnb's 8-bit optimizers lack MPS kernels.

An unverified assumption written into the project charter is worse than one written anywhere else: every later session inherits it as settled fact.

## Current state and next steps

```text
DSL → parser → AST → registry → compiler → FreeCAD solid
                                    ↓
                        kernel → rules → (visual) → (type_check)
                                    ↓
                            repair ×3 → escalate to a human
```

Ticked: M2 W1 and the M2 milestone, M3 W1, M6 W1/W2, M7 W1 and the self-repair-rounds item of W2.
Deliberately **not** ticked: M6 W3 (visual — no VLM), the classifier item of M6 W4, the 30k throughput target of M3 W2 (never measured), and the review queue of M7 W2.

Next: the `deploy/ui` review queue, then the `defect_injection/` cases and a first G4 measurement.

---

## Files in this release

- `dsl/compiler.py`, `dsl/roles.py`, `dsl/registry.py`, `dsl/parser.py`
- `verify/kernel.py`, `verify/rules.py`, `verify/visual.py`, `verify/type_check.py`, `verify/repair.py`
- `editor/model.py`, `editor/prompt.py`, `editor/infer.py`
- `data/synth/synthesize.py`, `data/synth/instructions.py`, `data/synth/examples.py`
- `assembly/mates.py`, `assembly/geometry.py`
- `research_page/index.html`, `research_page/render_figures.py`
- `CLAUDE.md`, `docs/prompt-template.md`, `docs/weekly_plan.md`, `docs/weekly_plan_en.md`
- `tests/` (20 → 455)
