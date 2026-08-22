"""
Kernel re-run verification — stage 1 of the four-stage loop.

Re-generate the edited DSL with FreeCAD/OCCT and check:
- executable at all
- B-rep validity: self-intersection, open shell

Prior work lacks this stage, so geometry-reasoning failures pass through undetected.

A note on precision: OCCT's `Shape.check()` reports that a shape is broken and gives a
short diagnosis, but it does not cleanly separate self-intersection from the other ways a
solid can be malformed. `self_intersection` is therefore set only when the diagnosis
actually says so, and `message` carries the kernel's own words. Reporting a category the
kernel did not distinguish would be false precision in a number that feeds G4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dsl.compiler import CompileError, FreeCADBackend, compile_program
from dsl.parser import ParseError, parse
from dsl.registry import ReferenceError

_SELF_INTERSECTION_HINTS = ("self-inter", "self inter", "intersect")


@dataclass
class KernelResult:
    ok: bool
    executable: bool
    self_intersection: bool
    open_shell: bool
    message: str = ""


def _diagnose(solid: Any) -> str:
    """OCCT's own account of what is wrong, or "" if it is happy."""
    try:
        solid.check()
    except Exception as exc:  # OCCT raises with the diagnosis in the message
        return " ".join(str(exc).split())
    return ""


def inspect(solid: Any, cfg: dict | None = None) -> KernelResult:
    """B-rep validation of a solid that already exists.

    Separate from `check` so it can be exercised on a deliberately malformed solid.
    `dsl/compiler.py` asserts validity in `finish()`, so nothing reaching here through DSL
    text is ever broken — testing this only through `check` would leave the validation
    itself unexercised while looking covered.
    """
    rules = (cfg or {}).get("verify", {}).get("kernel", {})
    allow_self_intersection = bool(rules.get("allow_self_intersection", False))
    allow_open_shell = bool(rules.get("allow_open_shell", False))

    diagnosis = _diagnose(solid)
    valid = solid.isValid() and not diagnosis
    open_shell = not solid.isClosed()
    self_intersection = any(hint in diagnosis.lower() for hint in _SELF_INTERSECTION_HINTS)

    ok = valid
    if open_shell and not allow_open_shell:
        ok = False
    if self_intersection and not allow_self_intersection:
        ok = False

    message = diagnosis
    if open_shell and not message:
        message = "the solid is not closed"
    return KernelResult(
        ok=ok,
        executable=True,
        self_intersection=self_intersection,
        open_shell=open_shell,
        message=message,
    )


def check(dsl_text: str, cfg: dict | None = None) -> KernelResult:
    """Compile the program, then validate what it produced."""
    backend = FreeCADBackend()
    try:
        solid = compile_program(parse(dsl_text), backend)
    except (ParseError, ReferenceError, CompileError) as exc:
        return KernelResult(
            ok=False,
            executable=False,
            self_intersection=False,
            open_shell=False,
            message=f"{type(exc).__name__}: {exc}",
        )
    else:
        return inspect(solid, cfg)
    finally:
        backend.close()
