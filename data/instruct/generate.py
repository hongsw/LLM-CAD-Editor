"""
3-level instruction generation (VLM).

As in prior work: feed the original/edited model's render-image pair +
DSL pair to a VLM, synthesizing instructions at three levels of
abstraction — parameter / operation / functional. This work adds
compound-edit-specific types (replace / restructure / constraint-preserving).

The levels correspond to proposal Figure 2: parameter level is easiest,
functional level is hardest.

Scope, now that `data/synth/instructions.py` exists: this module covers exactly the case
that one cannot — a pair whose edit no rule recognises, reported there as
`InstructionUnavailable`. When the generator (or an AST diff of a real before/after pair)
*knows* what changed, the three levels are derived templatically from the two programs and
no VLM is involved; deriving them is what makes them checkable. See
`docs/prompt-template.md` §6 for the template set and the fabrication guard.
"""

from __future__ import annotations


def generate_instructions(before_dsl: str, after_dsl: str, before_png: bytes, after_png: bytes) -> dict:
    """Return {parameter:.., operation:.., functional:..} three-level instructions."""
    # TODO(M3): render-image pair + DSL pair → VLM → three-level instructions
    raise NotImplementedError
