"""Hiding the answer from the MSA at designed positions.

WHY THIS EXISTS
---------------
An MSA tells the model what residue belongs at every column, which is
exactly what a design task asks it to invent. Three features carry that,
and all three are built from the NATIVE entity sequence that the runtime
blanker never touches (`msa_featurizer.py:490` reads
`bioassembly_dict["sequences"]`):

* ``msa[0]``  -- literally the native residue. `RawMsa` guarantees
  ``seqs[0] == query`` (`msa_utils.py:156`).
* ``msa[1:]`` -- the homologs' residues at that column, from which the
  profile below is recoverable even if the profile itself were hidden.
* ``profile`` -- the column histogram over the alphabet. Its mode is
  almost always the native residue.

`profile` is the one that matters most, and for a reason that is easy to
miss: it is NOT part of the MSA module. `InputFeatureEmbedder` folds it
straight into ``s_inputs`` beside ``restype``
(`mol/model/modules/embedders.py:63`), and `mol.py` deletes the MSA keys
only AFTER ``s_inputs`` has been built -- so the profile reaches the
diffusion module even though `msa` does not.

Left alone, the model is handed a contradiction and its resolution at
once: ``restype`` says UNK, ``profile`` says TRP.

WHAT A MASKED COLUMN LOOKS LIKE
-------------------------------
Self-consistent, rather than merely blank. Every row of the column
becomes ``X`` (id 20) and the profile becomes a one-hot at the same index
-- which is precisely the profile that would be COMPUTED from an
all-``X`` column, since `profile[i]` counts `msa == i`
(`msa_featurizer.py:246-249`). Deletion features go to zero.

Zeroing the profile instead would have been easier and worse: a
zero vector is not a distribution, and no real column produces one. An
all-``X`` column does occur naturally -- a chain with no homologs has an
MSA of one row, and any unresolved residue in it is ``X``.

COLUMN DROPOUT, AND WHY IT IS NOT OPTIONAL
------------------------------------------
`mol-1-base` was pretrained with MSAs and has never seen a masked column.
Masking only the designed columns therefore introduces a distribution
shift exactly where the task is hardest, and a design run would be
testing two new things at once -- "can it design" and "can it cope with a
hole in the MSA".

Dropout masks random ADDITIONAL columns, including on samples that design
nothing. That puts masked columns in-distribution, and teaches the model
to infer local structure from geometry when the sequence signal is
missing -- which is the capability the design task needs anyway. It is
the MSA-side analogue of the fact that an inverse-folding model must work
without knowing the sequence.

The two are independent: dropout is useful on a pure folding run, and
masking is mandatory on a design run whatever the dropout rate.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

#: ``X`` in the MSA alphabet (`MSA_PROTEIN_SEQ_TO_ID`), and the profile
#: channel that counts it. One constant for both because the profile is a
#: histogram OVER the msa ids -- they cannot be allowed to disagree.
MSA_UNKNOWN: int = 20

#: [N_seq, N_token] features whose columns a mask must cover.
PER_SEQ_FEATURES: tuple[str, ...] = ("msa", "has_deletion", "deletion_value")

#: [N_token] and [N_token, C] features, handled individually.
PER_TOKEN_FEATURES: tuple[str, ...] = ("deletion_mean", "profile")


def mask_columns(features: dict[str, Any], columns: torch.Tensor) -> int:
    """Blank `columns` of the MSA features, in place.

    Args:
        features: the feature dict, after `msa_features` were merged in.
            Modified in place; absent keys are skipped, because a sample
            with no MSA carries dummy features and must not raise.
        columns: ``[N_token]`` bool, true where the column is hidden.

    Returns:
        How many columns were actually WRITTEN -- 0 if every feature was
        absent or the wrong shape, even when `columns` asked for more. The
        count is the evidence the mask did something, so it must not
        report work the shape guards refused to do.
    """
    n = int(columns.sum())
    if n == 0:
        return 0
    wrote = False

    for key in PER_SEQ_FEATURES:
        value = features.get(key)
        if value is None or value.ndim != 2 or value.shape[-1] != columns.shape[0]:
            continue
        # `msa` carries residue ids; the deletion features carry counts and
        # flags. Unknown for the first, zero for the rest.
        fill = MSA_UNKNOWN if key == "msa" else 0
        value[:, columns] = torch.as_tensor(fill, dtype=value.dtype,
                                            device=value.device)
        wrote = True

    profile = features.get("profile")
    if (profile is not None and profile.ndim == 2
            and profile.shape[0] == columns.shape[0]):
        # The profile an all-X column WOULD produce, not a zero vector --
        # see the module docstring.
        profile[columns] = 0.0
        if profile.shape[1] > MSA_UNKNOWN:
            profile[columns, MSA_UNKNOWN] = 1.0
        wrote = True

    mean = features.get("deletion_mean")
    if mean is not None and mean.ndim == 1 and mean.shape[0] == columns.shape[0]:
        mean[columns] = 0.0
        wrote = True

    if not wrote:
        # Reached only if the MSA features disagree with `design_mask`
        # about N_token, which would mean the crop and the featurizer have
        # drifted apart. Loud, because every downstream number would then
        # be describing a leak that was never closed.
        logger.warning(
            "msa_mask: asked to blank %d columns but no MSA feature had "
            "N_token=%d (msa=%s profile=%s). Nothing was masked.",
            n, columns.shape[0],
            tuple(features["msa"].shape) if "msa" in features else None,
            tuple(features["profile"].shape) if "profile" in features else None)
        return 0

    return n


def designed_columns(features: dict[str, Any]) -> Optional[torch.Tensor]:
    """The columns a design task has blanked, or None if there is no task.

    None and an all-false mask are kept distinct: the first says this
    sample never had a design task, the second that it had one the crop
    removed. They are logged differently and only the first should skip
    the pass entirely.
    """
    mask = features.get("design_mask")
    if mask is None:
        return None
    return torch.as_tensor(mask).reshape(-1).to(torch.bool)


def dropout_columns(
    n_token: int,
    rate: float,
    rng: np.random.Generator,
    exclude: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """A random `rate` share of columns, for the augmentation.

    `exclude` holds columns already masked for another reason -- the
    designed ones. They are not candidates, so that the dropout rate
    means what it says about the columns it is responsible for, and the
    two effects stay separable in the logs.

    Draws from the passed generator rather than global numpy, so a run
    stays reproducible from (seed, epoch, name, idx) exactly as the
    blanking and the crop already are.
    """
    if rate <= 0.0 or n_token <= 0:
        return torch.zeros(n_token, dtype=torch.bool)
    picked = torch.as_tensor(rng.random(n_token) < float(rate))
    if exclude is not None:
        picked &= ~exclude
    return picked


def apply(
    features: dict[str, Any],
    mask_designed: bool,
    dropout_rate: float,
    rng: Optional[np.random.Generator] = None,
) -> dict[str, int]:
    """Mask designed columns and drop out random ones. In place.

    Returns a small stats dict (`msa_masked_designed`, `msa_masked_random`)
    rather than nothing, because a masking pass that silently does nothing
    -- wrong key, wrong shape, flag not reaching the dataset -- looks
    exactly like a masking pass that worked.
    """
    stats = {"msa_masked_designed": 0, "msa_masked_random": 0}
    if "msa" not in features and "profile" not in features:
        return stats

    design = designed_columns(features)

    # N_token comes from the features being MASKED, never from
    # `design_mask`. Taking it from the mask would make the mask validate
    # itself: a wrong-length one would pass the shape check below, mask
    # nothing (every per-feature guard would reject it) and still be
    # counted -- a stat that says the leak was closed when it was not.
    n_token = 0
    profile = features.get("profile")
    mean = features.get("deletion_mean")
    msa = features.get("msa")
    if profile is not None and getattr(profile, "ndim", 0) == 2:
        n_token = profile.shape[0]
    elif mean is not None and getattr(mean, "ndim", 0) == 1:
        n_token = mean.shape[0]
    elif msa is not None and getattr(msa, "ndim", 0) == 2:
        n_token = msa.shape[1]
    if n_token == 0:
        return stats
    if not mask_designed and dropout_rate <= 0.0:
        return stats

    # Copy before writing anything.
    #
    # These tensors can be VIEWS: `torch.from_numpy` shares memory, and the
    # featurizer caches parsed a3m content per entity sequence. Masking a
    # view would blank that column for every LATER sample drawn from the
    # same entity -- corruption that accumulates through the epoch, is
    # invisible in any single sample, and would read as the model getting
    # worse rather than as a data bug. A clone per sample is a few MB
    # against an a3m parse; this is not the place to save it.
    for key in PER_SEQ_FEATURES + PER_TOKEN_FEATURES:
        value = features.get(key)
        if value is not None and hasattr(value, "clone"):
            features[key] = value.clone()

    if mask_designed and design is not None and design.shape[0] == n_token:
        stats["msa_masked_designed"] = mask_columns(features, design)

    if dropout_rate > 0.0:
        exclude = design if (design is not None
                             and design.shape[0] == n_token) else None
        extra = dropout_columns(n_token, dropout_rate,
                                rng or np.random.default_rng(), exclude)
        stats["msa_masked_random"] = mask_columns(features, extra)

    return stats
