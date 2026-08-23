# Milestone report — with a real kernel attached, what the symbolic backend accepted does not hold

## 1. What changed this stage

The previous stage ended with a system that could parse DSL, check references and score edit chains — but with **no real geometry**. This stage installs FreeCAD 1.1.1, makes it a required environment, and compares the DSL's arithmetic against real volumes term by term.

That comparison exposed a whole class of defects that had been invisible. Tests went from 20 to 455.

```mermaid
flowchart LR
    A[previous stage<br/>symbolic backend tested] --> B[attach FreeCAD<br/>OCCT B-rep]
    B --> C[compare real volumes]
    C --> D[seven Gate 0 defects]
    D --> E[this stage<br/>every §4 operation builds]
```

## 2. The defects share one shape

All seven point at the same thing: **the kernel accepts something meaningless and returns a plausible result.**

| Meaningless input | What the kernel does |
|---|---|
| a negative extrude length | builds a solid whose `.Volume` raises later |
| a pattern about the source's own axis | returns coincident copies, no complaint |
| a revolve about the sketch plane's normal | returns a valid solid of volume zero |
| a pocket or groove that misses | silently does nothing |

So every semantic precondition is ours to check. The kernel succeeding is not the kernel agreeing.

## 3. Every operation in §4 now builds

Derived roles (`body.face_top`) resolve as a **geometric query** rather than a face index — that is the answer to the topological naming problem. On that foundation: pocket, fillet, chamfer, pattern, mirror, revolve, groove, constraint, plus the feature-history rebuild that `edit` and `replace` depend on.

The §3 example runs for real, and the volume reconciles term by term:

```text
230829.7 mm³ = shaft 251327.4 − bore 20357.5 − fillets on two top edges 140.2
```

## 4. A defect only a rendering could find

`groove` was told to cut the top face and cut the bottom one — and **the volume was correct to the digit**. Every numeric test passed.

```mermaid
flowchart LR
    A[numeric test<br/>volume correct] -->|passes| B[defect not found]
    C[rendering] -->|cut on the bottom| D[defect visible]
```

This is the methodological point of the stage: a correct number can sit beside wrong geometry. Hence the operations gallery now on the project page.

## 5. Four verification stages, and absent is a named state

```mermaid
flowchart LR
    K[kernel] --> R[rules] --> V[visual<br/>unavailable] --> T[type_check<br/>unavailable] --> D{verdict}
    D -->|PASS| A[resolved]
    D -->|NOT_RUN| B[resolved, not fully_verified]
    D -->|FAIL| C[repair ×3 → human]
```

Neither a VLM nor a part classifier exists on the offline intranet. Those two stages report *not run* — neither passing nor failing the edit — and `resolved` and `fully_verified` are separate fields. Recording an absence as a pass would let a capability we do not have vouch for us.

An interface defect was fixed alongside: the repo called `model.repair(...)` while the implementation offered only `generate(...)`. Nothing ever failed, because the only implementations of `repair` were fakes inside a test file — the interface the loop depends on was being defined by accident, by its own test doubles.

## 6. The assembly experiment: four layers, none redundant

Two 60×60×12 plates with an M8 bolt and nut, built three ways — sound, declaration-lying, and geometrically colliding.

| Case | The only layer that catches it |
|---|---|
| the declarations disagree | on paper |
| declarations agree, the solid does not | measurement |
| the parts collide | interference |
| nothing collides, and nothing is assembled | coaxiality + engagement |

The last row came from a failed rendering: the nut sat 9.19 mm off the joint axis while interference reported **0.0**. A part that misses everything overlaps nothing.

**Zero interference is not evidence of assembly.**

## 7. Next

Ticked: M2 W1 and the M2 milestone, M3 W1, M6 W1/W2, M7 W1. Deliberately not ticked, rather than glossed: visual (no VLM), the part classifier, the 30k throughput target (never measured), and the review queue.

Next: the `deploy/ui` review queue, then `defect_injection/` and a first G4 measurement.
