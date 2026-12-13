"""Keeping the codebook's padding out of the structural losses.

WHY THIS EXISTS
---------------
`mol.design.codebook` writes a designed residue into a fixed `N_SLOTS`
(14) by DUPLICATING that residue's own N and O atoms into every slot the
sequence does not need. The duplicates are not a representation of
anything -- they are padding, so that every designed residue occupies the
same number of rows whatever amino acid it turns out to encode.

Those rows then get scored.

They have to be scored by the diffusion MSE: that is precisely where the
identity is written, and `design_rmsd` already excludes them for the
opposite reason -- scoring them there would measure parking rather than
structure. Everywhere else they are an accident of being rows in an atom
array:

* `smooth_lddt_loss` (weight **4.0**, equal to the MSE) grades atom PAIRS,
  and takes every pair whose two atoms both have a label coordinate. A
  parked slot inherits its host's `coordinate_mask`, so all of them
  qualify. Measured over 12 designing crops: **8.2% of pairs** involve a
  parked slot (19.1% worst case), including a median of **397 pairs at
  true distance zero** -- a slot sitting on its host, inside the inclusion
  radius, rewarding the model for a distance it can satisfy by copying a
  number. And because the slot inherits the host's position, every pair
  the host belongs to is counted again, several times per residue.
* `pLDDT` is per atom, so the confidence head is asked how accurate a
  duplicate is.
* the experimentally-resolved head is asked whether an atom that was never
  in any crystal was experimentally observed. Its answer is forced: the
  slot inherits `coordinate_mask = 1` from its host.

The distogram, PAE and PDE are NOT affected and are left alone -- all
three select one representative atom per token (`loss.py:1789`, `1874`,
`1886`), and a parked slot is never a token representative. That was
checked rather than assumed: across 20 designing samples, **zero** parked
atoms appeared in `plddt_m_rep_atom_mask`.

WHY IT IS OFF BY DEFAULT
------------------------
Removing 8.2% of the pairs from a loss weighted 4.0 changes the training
signal; it is an experiment, not a cleanup. `smooth_lddt_loss` will JUMP
when this is enabled, because what remains is a harder average once the
free pairs are gone -- the number is not comparable across the switch.
Every Ray submit uploads the working tree, so a run that resumes after a
preemption would otherwise change its own loss mid-flight.

Enable with `loss.exclude_fake_atoms=true` on a fresh run, and compare
against a run with it off.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch

__all__ = ["real_atom_mask", "drop_fake_pairs"]


def real_atom_mask(
    feat_dict: Mapping[str, Any],
    enabled: bool,
    reference: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Per-atom mask that is False on the codebook's parked slots.

    Returns None whenever the question does not apply -- the flag is off,
    the run is not designing, or the crop blanked nothing. None means "no
    restriction", and every caller treats it as a no-op rather than as an
    all-False mask, which would silently empty the loss.

    Args:
        feat_dict: the input feature dict. `fake_atom_mask` is present only
            on designing samples, so its absence is normal, not an error.
        enabled: the `loss.exclude_fake_atoms` config flag.
        reference: optional tensor whose last dimension is `N_atom`, used
            to reject a mask that does not line up with the atoms actually
            being scored. A silent shape mismatch here would mask the wrong
            atoms, which is worse than not masking at all.

    Returns:
        A 1-D bool tensor, True for atoms that should be scored, or None.
    """
    if not enabled:
        return None
    fake = feat_dict.get("fake_atom_mask") if feat_dict is not None else None
    if fake is None:
        return None

    fake = torch.as_tensor(fake).reshape(-1).bool()
    if int(fake.numel()) == 0 or not bool(fake.any()):
        # A designing run whose crop happens to have blanked nothing.
        return None
    if reference is not None and int(fake.numel()) != int(reference.size(-1)):
        return None
    return ~fake


def drop_fake_pairs(
    pair_mask: torch.Tensor,
    real: Optional[torch.Tensor],
) -> torch.Tensor:
    """Zero every pair with a parked slot on either side.

    lDDT is a PAIR quantity, so excluding an atom has to exclude every pair
    it belongs to -- dropping only the rows would leave the slot acting as
    a neighbour for everything else, which is most of its effect.

    Args:
        pair_mask: [..., N_atom, N_atom] mask of pairs to score.
        real: output of `real_atom_mask`; None leaves `pair_mask` as is.

    Returns:
        The masked pair tensor, with `pair_mask`'s dtype preserved so this
        can sit in the middle of either a float or a bool pipeline.
    """
    if real is None:
        return pair_mask
    if int(real.numel()) != int(pair_mask.size(-1)):
        return pair_mask
    keep = (real[..., :, None] & real[..., None, :]).to(dtype=pair_mask.dtype)
    return pair_mask * keep
