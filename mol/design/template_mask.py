"""Hiding the answer from the TEMPLATES at designed positions.

WHY THIS EXISTS
---------------
`mol.design.msa_mask` closes the sequence leak. A template closes nothing.
It is a solved 3-D structure of a relative, and across the designed span
it is a photograph of the answer -- the backbone that `design_rmsd` asks
the model to invent.

Five features carry it, all first-dimension `N_templ`:

* ``template_distogram``          [T, N, N, 39] -- binned pairwise
  distances. THE backbone leak: where a designed residue sits relative to
  every other residue.
* ``template_unit_vector``        [T, N, N, 3]  -- the direction of the
  same, in the residue's own frame. Leaks orientation, not just distance.
* ``template_pseudo_beta_mask``   [T, N, N]     -- which pairs are real.
* ``template_backbone_frame_mask``[T, N, N]     -- which pairs have frames.
* ``template_aatype``             [T, N]        -- the residue identity,
  one-hot'd into `template_restype_i/j` by `TemplateEmbedder`.

WHY ZEROING IS RIGHT HERE, AND WAS NOT FOR THE MSA
--------------------------------------------------
This is the part worth reading before changing anything.

For the MSA, zeroing `profile` would have been wrong: a zero vector is not
a distribution and no real column produces one. For templates the opposite
holds, because the featurizer ALREADY builds exactly this representation
for a position the template does not cover::

    pb_mask_2d = pb_mask[:, None] * pb_mask[None, :]
    all_dgrams[i] = dgram * pb_mask_2d[..., None]
    all_unit_vectors[i] = uv * bb_mask_2d[..., None]

-- `template_featurizer.py:627-638`. A token whose `pb_mask` is 0 gets an
all-zero distogram row and column and an all-zero unit vector. And
`Templates.empty_template_features`, whose docstring reads "Creates fully
masked out template features", fills `template_aatype` with
``STD_RESIDUES_WITH_GAP["-"]`` and zeroes the masks and positions.

So a masked column here is byte-identical to a residue the template never
covered, which the trunk saw constantly during pretraining. That is why
this module needs no dropout counterpart, where `msa_mask` did: there is
no distribution shift to put back in distribution.

GAP, NOT UNKNOWN
----------------
``template_aatype`` goes to **31** (gap), NOT to 20 (``X``) as the MSA
does. The two say different things and only one is true: `X` means "the
template covers this position but the residue is unknown", gap means "the
template has nothing here". The second is what masking asserts, and it is
what `empty_template_features` writes.

ROWS AND COLUMNS BOTH
---------------------
The pair features are masked along both token axes. A pair
(designed_i, context_j) leaks the designed residue's position exactly as
much as (context_i, designed_j) does; zeroing one axis would halve the
leak and look like closing it.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

#: ``-`` in `STD_RESIDUES_WITH_GAP`, the value `empty_template_features`
#: uses for a position no template covers. See the module docstring for
#: why this is NOT the MSA's 20.
TEMPLATE_GAP: int = 31

#: [T, N_token] -- the residue identity.
PER_TOKEN_FEATURES: tuple[str, ...] = ("template_aatype",)

#: [T, N_token, N_token] -- the pair masks.
PAIR_FEATURES: tuple[str, ...] = (
    "template_pseudo_beta_mask",
    "template_backbone_frame_mask",
)

#: [T, N_token, N_token, C] -- the geometry itself.
PAIR_CHANNEL_FEATURES: tuple[str, ...] = (
    "template_distogram",
    "template_unit_vector",
)

#: [T, N_token, N_dense(, 3)] -- not read by `TemplateEmbedder`, but
#: present in the feature dict, so masked too rather than left as the one
#: copy of the answer still lying around.
PER_ATOM_FEATURES: tuple[str, ...] = (
    "template_atom_mask",
    "template_atom_positions",
)


def mask_columns(features: dict[str, Any], columns: torch.Tensor) -> int:
    """Blank `columns` of the template features, in place.

    Returns how many columns were actually WRITTEN -- 0 if every feature
    was absent or the wrong shape, even when `columns` asked for more. A
    count that reports work the shape guards refused to do is worse than
    no count, because it reads as a leak that was closed.
    """
    n = int(columns.sum())
    if n == 0:
        return 0
    wrote = False

    for key in PER_TOKEN_FEATURES:
        value = features.get(key)
        if value is None or value.ndim != 2 or value.shape[1] != columns.shape[0]:
            continue
        value[:, columns] = torch.as_tensor(TEMPLATE_GAP, dtype=value.dtype,
                                            device=value.device)
        wrote = True

    for key in PAIR_FEATURES + PAIR_CHANNEL_FEATURES:
        value = features.get(key)
        if value is None or value.ndim < 3:
            continue
        if value.shape[1] != columns.shape[0] or value.shape[2] != columns.shape[0]:
            continue
        # Both token axes -- see the module docstring.
        value[:, columns, :] = 0
        value[:, :, columns] = 0
        wrote = True

    for key in PER_ATOM_FEATURES:
        value = features.get(key)
        if value is None or value.ndim < 2 or value.shape[1] != columns.shape[0]:
            continue
        value[:, columns] = 0
        wrote = True

    if not wrote:
        logger.warning(
            "template_mask: asked to blank %d columns but no template "
            "feature had N_token=%d (aatype=%s distogram=%s). Nothing was "
            "masked.", n, columns.shape[0],
            tuple(features["template_aatype"].shape)
            if "template_aatype" in features else None,
            tuple(features["template_distogram"].shape)
            if "template_distogram" in features else None)
        return 0

    return n


def designed_columns(features: dict[str, Any]) -> Optional[torch.Tensor]:
    """The columns a design task has blanked, or None if there is no task."""
    mask = features.get("design_mask")
    if mask is None:
        return None
    return torch.as_tensor(mask).reshape(-1).to(torch.bool)


def apply(features: dict[str, Any], mask_designed: bool) -> dict[str, int]:
    """Mask the designed columns of every template. In place.

    Returns a stats dict rather than nothing, for the same reason
    `msa_mask.apply` does: a masking pass that silently did nothing looks
    exactly like one that worked, and the leak it closes is the kind that
    makes `rmsd_designed` look BETTER.
    """
    stats = {"template_masked_designed": 0}
    if not mask_designed:
        return stats
    if "template_distogram" not in features and "template_aatype" not in features:
        return stats

    # N_token from the features being MASKED, never from `design_mask` --
    # otherwise a wrong-length mask validates itself, masks nothing, and
    # is still counted.
    n_token = 0
    for key, axis in (("template_aatype", 1), ("template_distogram", 1)):
        value = features.get(key)
        if value is not None and getattr(value, "ndim", 0) > axis:
            n_token = value.shape[axis]
            break
    if n_token == 0:
        return stats

    design = designed_columns(features)
    if design is None or design.shape[0] != n_token:
        return stats

    # Copy before writing: these can be views onto cached arrays, and
    # masking a view would blank the template for every later sample
    # drawn from the same entity.
    for key in (PER_TOKEN_FEATURES + PAIR_FEATURES + PAIR_CHANNEL_FEATURES
                + PER_ATOM_FEATURES):
        value = features.get(key)
        if value is not None and hasattr(value, "clone"):
            features[key] = value.clone()

    stats["template_masked_designed"] = mask_columns(features, design)
    return stats
