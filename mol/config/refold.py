"""Inference config for the REFOLD sidecar -- folding only, no design.

WHY A SEPARATE CONFIG RATHER THAN FLAGS ON `inference_configs`
---------------------------------------------------------------
The sidecar measures one thing: has fine-tuning cost the model its ability
to FOLD. That question is only meaningful if the model is asked to fold and
nothing else -- so every design module is off here, and off as DATA rather
than as a `--set` a caller might forget. A refold launched without one of
these flags would quietly measure a different model.

It also fixes a real break. `design_mask_channel.enable` defaults to True in
`mol/config/base.py` (the generative fork), and `inference_configs` does not
override it -- so `Mol.__init__` builds a `DesignMaskEmbedder` and
`inference.py` then calls `load_state_dict(strict=load_strict)` with
`load_strict` defaulting True. Against the RELEASED `mol-1-base.pt`, which
has no `design_mask_channel.*` weights, that raises:

    RuntimeError: Error(s) in loading state_dict for Mol:
    Missing key(s) in state_dict: "design_mask_channel.embedding.weight"

and `mol.runner.inference` never calls `mol.design.check_config`, so there
is no readable message either. A fine-tuned checkpoint carries those keys
and loads fine -- which is exactly why this is easy to miss: it breaks only
on the BASELINE, and a folding-progress curve without its step-0 baseline is
half a curve.

Turning the channels OFF rather than loosening `load_strict` is deliberate.
`load_strict=False` would silence this *and* every other missing key,
including a genuinely wrong checkpoint; the channels being absent is the
fact we want, so it is the thing stated.

BUT THE CHANNELS MUST MATCH THE CHECKPOINT, NOT A FIXED CHOICE
--------------------------------------------------------------
Forcing them OFF fixes the baseline and breaks the thing we actually want to
measure. A checkpoint fine-tuned WITH the channels carries those weights, so
a strict load against a channel-less model raises the mirror-image error:

    RuntimeError: Error(s) in loading state_dict for Mol:
    Unexpected key(s) in state_dict: "design_mask_channel.embedding.weight",
    "design_epitope_channel.embedding.weight"

So `refold_configs_for()` reads the checkpoint and enables exactly the
channels it contains. Both ends then load strictly: the released base keeps
its channels off, a fine-tuned checkpoint keeps the ones it trained.

Enabling a channel does NOT reintroduce design conditioning. An inference
JSON carries no design features, and `mask_from_features` /
`binding_from_features` return ZEROS when the key is absent -- the "nothing
is designed" class. That is the fold-only condition, and it is the one the
fine-tuned trunk saw for every non-designed token in training. Dropping the
weights instead would hand the trunk an input distribution it never trained
on and understate its folding ability -- which is the opposite of what this
sidecar is for.

MSAs AND TEMPLATES ARE ON
-------------------------
A refold scores against a native structure, so it should see what a real
prediction would see. `use_msa` is already True upstream; `use_template` is
turned on here because the eval corpus has template data and a folding
number computed without it is not the number anyone would quote.
"""

from copy import deepcopy

from mol.config.inference import inference_configs

__all__ = ["refold_inference_configs", "refold_configs_for"]


#: Layered OVER `{**configs_base, **{"data": data_configs}, **inference_configs}`,
#: so the design keys below replace the ones `configs_base` sets. Merge it
#: last; merging it earlier lets `configs_base` win and the break returns.
refold_inference_configs = {
    **deepcopy(inference_configs),
    # --- folding only -----------------------------------------------------
    # Each of these adds parameters the released checkpoint does not have.
    # See the module docstring for what that costs.
    "design_mask_channel": {"enable": False, "n_classes": 2},
    "design_epitope_channel": {"enable": False, "n_classes": 3},
    "design_sequence_head": {
        "enable": False,
        "dropout": 0.0,
        "label_smoothing": 0.0,
        "use_coordinates": False,
        "knn": 16,
    },
    # With the channels off there is nothing legitimate missing, so a strict
    # load is a real check again rather than a formality.
    "load_strict": True,
    # --- what a real prediction would see ---------------------------------
    "use_msa": True,
    "use_template": True,
    "use_rna_msa": False,
    # --- fitting the big complexes on the GPU we can actually get ----------
    # This eval set has a median of 1,566 tokens and a maximum of 5,988, and
    # a 2,004-token complex OOMs on a 40 GB A100 with the shipped fixed
    # chunking. `dynamic_chunk_size` is the knob built for exactly this: it
    # reads the token count and picks a chunk from `chunk_size_thresholds`
    # (1536->512, 2048->256, 2560->128) instead of one fixed 1024. Chunking
    # is semantics-preserving -- it changes how much is in flight, not what
    # is computed -- so this buys headroom without moving the numbers.
    # Spot A100-80G capacity is intermittent, so fitting the work to the GPU
    # beats waiting for a bigger one.
    "infer_setting": {
        **inference_configs["infer_setting"],
        "dynamic_chunk_size": True,
    },
    # One structure per seed; the sidecar varies seeds, not samples, so that
    # `lddt/complex/*.rank1` has something to rank. See eval_readme.md.
    "sorted_by_ranking_score": True,
    "need_atom_confidence": False,
}


#: Module attribute on `Mol` -> the state-dict prefix its weights live under.
#: Every one of these is built only when its config says `enable`, so the
#: presence of a prefix in a checkpoint is exactly the statement "this run had
#: that channel on".
_CHANNEL_PREFIXES: dict[str, str] = {
    "design_mask_channel": "design_mask_channel.",
    "design_epitope_channel": "design_epitope_channel.",
    "design_sequence_head": "design_sequence_head.",
}


def _state_dict_keys(checkpoint_path: str) -> set:
    """The parameter names in a checkpoint, without materialising it.

    `mmap=True` keeps this to the tens of MB of index rather than the ~7 GB
    of tensors; it costs a few seconds against shared storage.
    """
    import torch  # noqa: PLC0415  -- a config module should not pull torch at import

    blob = torch.load(checkpoint_path, map_location="cpu", mmap=True,
                      weights_only=False)
    # `train.py` writes {"model", "optimizer", "scheduler", "step"}; a
    # released checkpoint is the bare state dict.
    state = blob.get("model", blob) if isinstance(blob, dict) else blob
    return set(state.keys())


def refold_configs_for(checkpoint_path: str) -> dict:
    """`refold_inference_configs` with the design channels the checkpoint has.

    Returns a copy -- callers merge it last, and the module-level dict must
    stay the channels-off baseline.
    """
    keys = _state_dict_keys(checkpoint_path)
    configs = deepcopy(refold_inference_configs)
    for name, prefix in _CHANNEL_PREFIXES.items():
        present = any(key.startswith(prefix) for key in keys)
        configs[name] = {**configs[name], "enable": present}
    return configs
