"""
Antibody CDR design: turning Mol-1's folding objective into a design one.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

# ONE error class for "this design config cannot do what it says it will",
# defined where the config is resolved and re-exported here. Two classes of
# the same name was a trap: `except mol.design.DesignConfigError` silently
# missed everything `DesignConfig.validate` raises.
from mol.design.config import DesignConfig, DesignConfigError

__all__ = ["check_config", "DesignConfigError"]

logger = logging.getLogger(__name__)


def _get(configs: Any, *path: str, default: Any = None) -> Any:
    """Read a dotted path out of a ConfigDict or a plain dict, or `default`."""
    node = configs
    for key in path:
        if node is None:
            return default
        node = node[key] if isinstance(node, dict) and key in node else getattr(node, key, None)
    return default if node is None else node


def check_config(configs: Any) -> dict[str, bool]:
    """
    Fail loudly on a design config that is internally inconsistent.

    Returns ``{"sequence_head": bool, "lora": bool}`` so a caller can log what
    is actually switched on.

    Every check here corresponds to a failure that is otherwise SILENT -- a
    run that starts, consumes GPU hours, logs a plausible loss curve, and
    learns nothing. They are cheap, so they run on every start, including the
    all-off case where they do nothing.
    """
    head = bool(_get(configs, "design_sequence_head", "enable", default=False))
    mask_channel = bool(_get(configs, "design_mask_channel", "enable", default=False))
    epitope = bool(_get(configs, "design_epitope_channel", "enable", default=False))
    lora = bool(_get(configs, "lora", "enable", default=False))
    atom_inputs = bool(_get(configs, "lora", "train_atom_inputs",
                            default=False))
    alpha = float(_get(configs, "loss", "weight", "design_sequence", default=0.0))
    strict = bool(_get(configs, "load_strict", default=True))
    ema_decay = float(_get(configs, "ema_decay", default=-1.0))
    ema_keywords = list(_get(configs, "ema_mutable_param_keywords", default=[]) or [])
    use_coords = bool(
        _get(configs, "design_sequence_head", "use_coordinates", default=False)
    )
    blanking = DesignConfig.from_configs(configs, validate=False).enabled
    confidence_only = bool(_get(configs, "train_confidence_only", default=False))
    design0 = DesignConfig.from_configs(configs, validate=False)
    identity = str(design0.shared("identity",
                        default="sequence") or "sequence")

    # The codebook needs checking even with every head and channel off: it IS
    # the alternative to the head, so "nothing is switched on" is exactly the
    # configuration it runs in.
    # Validated BEFORE the all-off early return. A typo'd identity leaves
    # `codebook` False, so with every head and channel off the early return
    # would swallow it and the run would quietly train the default -- which
    # is the exact silent-fallback this check exists to prevent.
    from mol.design.identity import MECHANISMS

    if identity not in MECHANISMS:
        raise ValueError(
            f"data.design.identity is {identity!r}; choose one of "
            f"{sorted(MECHANISMS)}")

    codebook = identity == "codebook"

    # Same silent-fallback argument again: `blank_sample` raises on an
    # unknown task_mode, but it does so on the first sample a WORKER draws,
    # which is after the cluster has spun up and the checkpoint has loaded.
    # Checking here fails at submit instead.
    from mol.design.task import TASK_MODES, task_for

    design = DesignConfig.from_configs(configs, validate=False)
    # Refuse an unresolvable config HERE, where every entry point passes,
    # rather than letting two enabled modes be resolved by a precedence
    # rule that is invisible in the config file.
    design.validate()
    # `validate` has already refused zero and two modes, so with design ON
    # this is exactly one name. With design off there is no mode to check.
    task_mode = design.mode
    if task_mode is not None and task_mode not in TASK_MODES:
        raise ValueError(
            f"data.design.task_mode has {task_mode!r} enabled; choose "
            f"'abselector' (antibody CDR tasks only) or 'generate' "
            f"(designs a region on any corpus)")

    # Ask the task what it pins rather than restating it here. This block
    # exists to TELL the reader about the pins; it must not become a second
    # place that decides them.
    task = task_for(design)
    if task.schedule_shares() is not None:
        # The pin is applied in `BaseSingleDataset.design_schedule`, and
        # the run's own recorded config still shows the loop_* values it
        # was given and will not be using -- so without this nothing tells
        # a reader the difference. `check_design_consistency` says the same
        # at submit; this one covers a trainer started directly.
        ignored = {m: float(design.of("abselector", m, 0.0))
                   for m in ("loop_fold", "loop_design")}
        ignored = {m: v for m, v in ignored.items() if v}
        if ignored:
            logger.warning(
                "data.design.task_mode.generate pins full_fold=1.0, so %s "
                "%s ignored. Both name a CDR window and the generate path "
                "designs a random span instead; enable "
                "data.design.task_mode.abselector to run the CDR tasks.",
                ignored, "is" if len(ignored) == 1 else "are")

        # The other generate pin, applied in
        # `BaseSingleDataset.crop_spatial_only`. Same reason as above: the
        # recorded config still reads True and nothing else would tell a
        # reader the crop mix was base Mol-1's rather than spatial-only.
        if bool(design.shared("crop_spatial_only",
                     default=True)):
            logger.warning(
                "data.design.task_mode.generate pins "
                "crop_spatial_only=False, so the crop method mix is base "
                "Mol-1's. Barring ContiguousCropping outright is too blunt: "
                "a generate task mask is ONE contiguous run on one chain, "
                "which that method honours. The cropper moves the sample to "
                "SpatialCropping only when the mask is not one run.")

        # The third generate pin, applied in
        # `BaseSingleDataset.design_crop_mode`.
        mode = str(design.shared("crop_mode",
                        default="paratope") or "paratope")
        if task.crop_mode(mode) != mode:
            logger.warning(
                "data.design.task_mode.generate pins crop_mode='span' "
                "(config says %r). The rest of the ladder is antibody "
                "vocabulary; the epitope marks are scattered across the "
                "partner chain and make the task mask discontiguous, which "
                "ContiguousCropping cannot honour.", mode)

        rate = float(design.of("generate", "design_rate",
                          default=0.3))
        lo = int(design.of("generate", "span_min", 5))
        hi = int(design.of("generate", "span_max", 30))
        if not 0.0 <= rate <= 1.0:
            raise ValueError(
                f"data.design.task_mode.generate.design_rate is {rate}; it is "
                f"a "
                f"probability and must be in [0, 1]")
        if lo < 1 or hi < lo:
            raise ValueError(
                f"data.design.task_mode.generate.span_min/max are {lo}/{hi}; "
                f"need "
                f"1 <= min <= max")
        bias = float(design.of("generate", "interface_bias",
                          default=0.0))
        if not 0.0 <= bias <= 1.0:
            raise ValueError(
                f"data.design.task_mode.generate.interface_bias is {bias}; it "
                f"is a probability "
                f"and must be in [0, 1]")
        if bias == 0.0:
            # Worth saying out loud: the default run designs wherever the
            # chain is longest, which on antibody-antigen data put only 11
            # of 30 designed regions within 5 A of a partner chain. A run
            # whose point is interface-conditioned refolding wants 1.0.
            logger.warning(
                "data.design.task_mode.generate.interface_bias=0 -- the span "
                "is drawn "
                "near-uniformly over positions and will usually NOT touch "
                "another chain. Set it to 1.0 for interface-only design.")
        if rate == 0.0:
            # Not an error -- a deliberate control arm. But it makes
            # `generate` behave exactly as `abselector`, and a reader of the
            # W&B config would have no way to know that was intended.
            logger.warning(
                "data.design.task_mode.generate with design_rate=0 is "
                "identical to 'abselector'; no full_fold sample will design")

    # Same silent-fallback argument as `identity` above: an unrecognised
    # value would fall through to the zero arm and the run would train a
    # reference geometry nobody asked for, with nothing in the log saying so.
    reference = str(design.shared("codebook_reference",
                         default="zero") or "zero")
    if reference not in ("zero", "unk"):
        raise ValueError(
            f"data.design.codebook_reference is {reference!r}; choose "
            f"'zero' (boltzgen: every designed slot at the origin) or "
            f"'unk' (UNK's N/CA/C/O on slots 0-3, origin beyond)")

    # A trim that cannot run. `crop_to_fv` is read by the blanker, but the
    # spans come from a parquet named by `fv_spans_path`, and
    # `dataset.py:373` treats an empty path as "no spans" and disables the
    # trim in silence. The run then keeps both constant domains inside the
    # crop, so the antigen's share of the budget is far smaller than the
    # config claims -- and nothing says so. Measured on xid 389:
    # `crop_to_fv: true`, `fv_spans_path: ''`, and not one residue trimmed
    # across 44 samples.
    #
    # An error, not a warning, because the two readings of this config
    # produce materially different training data and only one of them was
    # intended. Set `crop_to_fv: false` to mean it.
    if blanking and bool(design.of("abselector", "crop_to_fv", False)):
        spans = str(design.of("abselector", "fv_spans_path", "") or "")
        if not spans:
            raise DesignConfigError(
                "data.design.task_mode.abselector.crop_to_fv is True but "
                "...abselector.fv_spans_path is empty, so the Fv trim would silently never run and the "
                "constant domains would stay in the crop. Point it at the "
                "spans parquet, or set crop_to_fv=False."
            )
        if not Path(spans).exists():
            raise DesignConfigError(
                f"data.design.task_mode.abselector.fv_spans_path={spans!r} "
                f"does not exist. The "
                "table is read lazily at the first sample, so this would "
                "otherwise surface as a dataloader worker crash minutes into "
                "the run."
            )


    if codebook and not blanking:
        # `identity` is the design block's OWN setting and the blanker is
        # what reads it, so with `data.design.enable=False` it is dormant,
        # not wrong -- nothing is ever encoded and the run is plain folding.
        # This used to raise. It cannot any more: `identity` ships as
        # "codebook", so raising here would make every non-design run refuse
        # to start. Demoted to a warning, which still catches the case the
        # guard was written for ("I set codebook and forgot to enable the
        # blanker") without holding ordinary folding hostage to a default.
        logger.warning(
            "data.design.identity='codebook' but data.design.enable is "
            "False, so nothing is blanked and the codebook never runs. "
            "This is plain folding; set data.design.enable=True to design.")
        codebook = False

    if not (head or lora or alpha or mask_channel or epitope or codebook):
        return {"sequence_head": False, "lora": False, "mask_channel": False,
                "epitope": False, "codebook": False}

    if codebook:
        # Two mechanisms for one quantity. Both would train, the head would
        # take the gradient the codebook is supposed to need, and the A/B
        # this flag exists to run would be measuring their sum.
        if head:
            raise ValueError(
                "data.design.identity='codebook' and "
                "design_sequence_head.enable=True are mutually exclusive: "
                "they are two mechanisms for the same quantity. Switch the "
                "head off to run the codebook.")
        if alpha:
            raise ValueError(
                "data.design.identity='codebook' with "
                "loss.weight.design_sequence=%r, but the codebook emits no "
                "logits so that term can never fire. Set it to 0." % alpha)
        # A codeword whose atom count disagrees with the CCD produces a
        # residue that can never decode. Catch it here, not 2,000 steps in.
        from mol.design.codebook import validate_against_ccd

        problems = validate_against_ccd()
        if problems:
            raise ValueError(
                "the geometric codebook disagrees with Mol-1's CCD:\n  "
                + "\n  ".join(problems))

    # The epitope channel reads `binding_type`, which only the blanker
    # writes. Without blanking the key is absent everywhere, the channel
    # reads UNSPECIFIED at every token, and it learns one constant offset.
    if epitope and not blanking:
        logger.warning(
            "design_epitope_channel.enable is True but data.design.enable is "
            "False, so no binding_type is ever written and the channel sees "
            "UNSPECIFIED everywhere. It will learn one constant offset.")

    # A channel with no marks to read. `specify_none` at 1.0 is a legitimate
    # control arm, but combined with the channel on it is almost always a
    # half-finished switch-off: the data side was disabled and the model side
    # forgotten, which spends parameters and reads as a null result.
    if epitope and blanking:
        if not bool(design.shared("specify_binding_sites",
                         default=True)):
            logger.warning(
                "design_epitope_channel.enable is True but "
                "data.design.specify_binding_sites is False, so no mark is "
                "ever computed and the channel is inert.")
        elif float(design.shared("specify_none",
                        default=0.7)) >= 1.0:
            logger.warning(
                "design_epitope_channel.enable is True but "
                "data.design.specify_none is 1.0, so every sample is "
                "unmarked and the channel is inert.")

    # The channel reads `design_mask` out of the feature dict, and the
    # featuriser only writes that key when the blanker ran. With blanking off
    # the mask is all-zeros at every position, so the embedding contributes
    # one constant vector everywhere -- harmless, and completely useless.
    if mask_channel and not blanking:
        logger.warning(
            "design_mask_channel.enable is True but data.design.enable is "
            "False, so no design_mask is ever written and the channel sees "
            "all zeros. It will learn one constant offset and nothing else."
        )

    # The geometry-reading variant needs an SE(3)-invariant feature extractor
    # (`mol/design/geometry.py` on rilango/mol1_gen) that is not ported. The
    # head would otherwise ignore the flag silently, which is the kind of lie
    # that costs a day of A/B confusion. Still refused now that the head
    # reads the diffusion decoder: those are LEARNED activations, not the
    # hand-crafted invariant features this flag asks for.
    if head and use_coords:
        raise DesignConfigError(
            "design_sequence_head.use_coordinates is True, but the geometry "
            "feature extractor is not ported yet, so the head would read the "
            "decoder's activations alone and the flag would do nothing. Set "
            "it to False."
        )

    # A head with nothing blanked. Every batch would reach the loss with an
    # empty design mask and the term would be a connected zero at every step.
    # A warning rather than an error because an eval-only run legitimately
    # enables the head without the blanker -- but the signature is worth
    # naming, because it is distinctive: the loss reads exactly 0.0, not the
    # 2.9957 of an untrained head.
    if head and alpha and not blanking:
        logger.warning(
            "design_sequence_head.enable is True and loss.weight."
            "design_sequence=%s, but data.design.enable is False, so nothing "
            "is ever blanked. design_sequence_loss will read exactly 0.0 at "
            "every step and the head will not learn.", alpha
        )

    # A schedule that is not a distribution. numpy's `choice` would raise
    # "probabilities do not sum to 1" deep inside the first dataloader
    # worker, which surfaces as an opaque worker crash minutes into a run.
    design2 = DesignConfig.from_configs(configs, validate=False)
    if design2.enabled:
        from mol.design.epitope_channel import resolve_probs

        names = ("specify_binding", "specify_not_binding",
                 "specify_binding_not_binding", "specify_none")
        probs = {n: float(design2.shared(n))
                 for n in names
                 if design2.shared(n) is not None}
        if probs:
            try:
                resolve_probs(probs)
            except ValueError as exc:
                raise DesignConfigError(f"data.design: {exc}") from exc

    # A target set the injector will reject. Caught here so it fails in the
    # first second rather than after the 577M model has been built and moved
    # to the device.
    if lora:
        targets = str(_get(configs, "lora", "targets", default="attention"))
        if targets not in ("attention", "attention+transitions"):
            raise DesignConfigError(
                f"lora.targets must be 'attention' or "
                f"'attention+transitions', got {targets!r}."
            )
        rank = int(_get(configs, "lora", "rank", default=16))
        if rank < 1:
            raise DesignConfigError(f"lora.rank must be at least 1, got {rank}.")

    # Confidence-only finetuning asserts alpha_diffusion == 0, so there is no
    # structure objective left to keep the trunk honest while the head trains.
    if head and confidence_only:
        raise DesignConfigError(
            "design_sequence_head.enable is True with train_confidence_only, "
            "which switches the diffusion and distogram losses off. The "
            "sequence head would be the only gradient into the trunk. Pick "
            "one."
        )

    # A loss term with nothing to produce its input. The loss would look for
    # logits, find none, and either skip in silence or raise deep in a step.
    if alpha and not head:
        raise DesignConfigError(
            f"loss.weight.design_sequence={alpha} but design_sequence_head.enable "
            "is False, so nothing will ever emit sequence logits. Enable the "
            "head, or set design_sequence to 0."
        )

    # A head with no gradient. It would sit at its zero init, emit uniform
    # logits forever, and the loss would read exactly ln(20) = 2.9957 at every
    # step -- which looks like a model that is simply not learning yet.
    if head and not alpha:
        logger.warning(
            "design_sequence_head.enable is True but loss.weight.design_sequence "
            "is 0, so the head receives no gradient and its loss will sit at "
            "ln(20) = 2.9957 forever. Intentional only for an A/B control."
        )

    # New modules add state-dict keys the released checkpoint has no weights
    # for, so a strict load raises. Say so here, with the fix, rather than
    # letting torch raise a 4000-key diff at minute two.
    #
    # THIS FIRES ON THE SHIPPED DEFAULTS, and that is deliberate.
    # `design_mask_channel` ships ON -- this is the generative fork, and a
    # design run with no way to say WHICH residues it is designing has only
    # `restype == UNK` to go on, which also means unresolved, untypeable and
    # ligand atom. `load_strict` ships True. The two cannot both be honoured,
    # so the bare default config refuses to start and names the fix.
    #
    # The alternative was to ship `load_strict: False` and let the pair agree.
    # Rejected: that hands every path a loose load it never asked for,
    # including inference (`mol/runner/inference.py:147`), where a genuine
    # architecture mismatch would stop being an exception and become a model
    # that scores badly for a day. Making each run opt out in writing keeps
    # the refusal where a mismatch is still possible.
    # `config/train/generator.yaml` opts out; `train.py` then calls
    # `sequence_head.check_missing_keys()` straight after the load, which
    # permits only the ENABLED modules' own keys -- narrower than strict was.
    if (head or lora or mask_channel or epitope) and strict:
        raise DesignConfigError(
            "design_sequence_head and/or lora are enabled, which add state-dict "
            "keys the released checkpoint does not have, but load_strict is "
            "True. Pass --load_strict false, and narrow it back down with "
            "mol.design.sequence_head.check_missing_keys() after the load."
        )

    # EMA tracks only parameters matching a keyword. Evaluation reads the EMA
    # copy, so a head missing from this list trains in the live weights and is
    # evaluated at its init -- invisible in the training curve.
    # `EMA` keeps a parameter when one of its keywords is a SUBSTRING of the
    # parameter name, and it strips blanks first -- so the shipped default
    # `[""]` leaves no keywords at all, which it reads as "every parameter".
    # Testing it the other way round (`name in kw`) rejects that default and
    # refuses to start a run whose EMA already covers the new modules.
    keywords = [kw.strip() for kw in ema_keywords if str(kw).strip()]
    if ema_decay > 0 and keywords:
        missing = [name for name, on in (("lora_", lora),
                                         ("design_sequence_head", head),
                                         ("design_mask_channel", mask_channel),
                                         ("design_epitope_channel", epitope),
                                         # Not zero-init and not new: this
                                         # one is PRETRAINED, so a frozen EMA
                                         # copy is a plausible projection
                                         # rather than an obvious no-op --
                                         # harder to spot, not easier.
                                         ("linear_no_bias_f",
                                          lora and atom_inputs))
                   if on and not any(kw in name or name in kw
                                     for kw in keywords)]
        if missing:
            raise DesignConfigError(
                f"ema_decay={ema_decay} is on but {missing} are not covered by "
                f"ema_mutable_param_keywords={ema_keywords}. Their EMA copies "
                "would stay at init while the live weights trained, and "
                "evaluation reads the EMA copy. Add them."
            )

    # `identity` names WHICH mechanism carries residue identity, and it is
    # the one setting whose misconfiguration is invisible in a loss curve:
    # under the codebook there is no sequence term at all, so a run that
    # silently fell back to "sequence" with the head off would log a
    # plausible-looking diffusion loss and learn no sequence whatsoever.
    logger.info("design: identity=%s reference=%s sequence_head=%s lora=%s "
                "mask_channel=%s epitope=%s design_sequence=%s",
                identity, reference if codebook else "-",
                head, lora, mask_channel, epitope, alpha)
    return {"sequence_head": head, "lora": lora, "mask_channel": mask_channel,
            "epitope": epitope, "codebook": codebook}
