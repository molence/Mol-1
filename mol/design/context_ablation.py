"""A DIAGNOSTIC: remove sequence context around the designed span.

WHY THIS EXISTS
---------------
`codebook/recovery` reached 0.530 on xid 460 while `design/rmsd_designed`
stayed flat near 14.6 A. That pattern has two very different readings:

* the model infers residue identity from the surrounding SEQUENCE, which
  is what inverse folding does and what ~50% recovery looks like for
  ProteinMPNN-class methods; or
* something still names the residue, and recovery is reading the answer.

An audit of the feature dict found nothing that names it -- `restype` is
uniformly UNK, every designed residue has exactly 14 atoms, and
`ref_element`, `ref_charge`, `ref_mask` and `ref_atom_name_chars` are
byte-identical across true types. But an audit can only clear the
surfaces it thinks to look at. This ablation tests the hypothesis
directly instead:

    blank the NEIGHBOURS' identity and re-score the SAME residues.

If recovery comes from context it should fall. If it survives intact,
the identity is arriving by some route the audit missed.

WHAT IT DOES NOT DO
-------------------
It does not touch `design_mask`. Dilating that would make the neighbours
designed too, which changes WHICH residues are scored -- the arms would
then differ in their task, not just in their context, and the comparison
would be worthless. Here both arms score exactly the same residues.

Chain-aware: the dilation stops at a chain boundary, so a span near the
end of one chain does not blank the start of the next.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

#: UNK in the restype alphabet -- the value a designed token already has.
RESTYPE_UNK: int = 20


def neighbour_columns(design: torch.Tensor, radius: int,
                      asym_id: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Tokens within `radius` of a designed one, EXCLUDING the designed set.

    Dilation runs one step at a time so a chain guard can be applied at
    each step; shifting by `radius` in one go would jump a boundary that
    a single step would have stopped at.
    """
    out = design.clone()
    # The chain guard belongs on the EDGE being crossed, not on the node.
    # Asking "does this token have any same-chain neighbour" is true for
    # the first token of the next chain, which is exactly the token the
    # guard exists to protect.
    if asym_id is not None:
        link = asym_id[:-1] == asym_id[1:]          # [N-1] edge i <-> i+1
    else:
        link = torch.ones(out.shape[0] - 1, dtype=torch.bool,
                          device=out.device)
    for _ in range(max(0, radius)):
        left = torch.zeros_like(out)
        right = torch.zeros_like(out)
        left[:-1] = out[1:] & link                  # pull from i+1 into i
        right[1:] = out[:-1] & link                 # pull from i-1 into i
        out = out | left | right
    return out & ~design


def apply(features: dict[str, Any], radius: int) -> dict[str, int]:
    """Blank the identity of tokens near a designed span. In place.

    Returns `context_ablated` so an arm that silently ablated nothing is
    distinguishable from one that ablated and saw no effect -- the whole
    experiment turns on telling those apart.
    """
    stats = {"context_ablated": 0}
    if radius <= 0:
        return stats
    design = features.get("design_mask")
    restype = features.get("restype")
    if design is None or restype is None:
        return stats
    design = torch.as_tensor(design).reshape(-1).to(torch.bool)
    if restype.ndim != 2 or restype.shape[0] != design.shape[0]:
        logger.warning("context_ablation: restype %s does not match "
                       "design_mask %s; nothing ablated.",
                       tuple(restype.shape), tuple(design.shape))
        return stats
    if not design.any():
        return stats

    asym = features.get("asym_id")
    asym = torch.as_tensor(asym).reshape(-1) if asym is not None else None
    cols = neighbour_columns(design, radius, asym)
    n = int(cols.sum())
    if n == 0:
        return stats

    # Copy before writing: the tensor may be a view onto cached data.
    restype = restype.clone()
    restype[cols] = 0
    if restype.shape[1] > RESTYPE_UNK:
        restype[cols, RESTYPE_UNK] = 1
    features["restype"] = restype
    stats["context_ablated"] = n
    return stats
