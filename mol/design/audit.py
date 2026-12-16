"""
Did the design pipeline do what ``data.design.*`` asked for?

Every knob in that config block is a claim, and until now nothing checked
any of them. The claims pass through a seeded schedule, a blanker, a
contact query and a cropper before they become a batch, and when the batch
disagrees with the config the symptom is never an error. It is a run that
trains, logs a plausible curve, and learns something other than what was
specified -- which is the failure mode this whole plan has been bitten by
most often.

The check comes in two halves because the knobs do.

**Rates.** ``full_fold`` / ``loop_fold`` / ``loop_design``,
``mask_full_prob``, ``loop_design_rate`` and the four ``specify_*`` shares
are dice rolls. A realised share never equals its configured one, so the
comparison is against a **Wilson interval** on the observed count
(:mod:`dfutils.stats.conformance`) rather than a fixed tolerance -- which
would flag noise at n=50 and wave a broken schedule through at n=20,000.
Under ``task_mode=generate`` the three mode shares are a pin rather than a
draw, and ``full_fold_design_rate`` takes their place as the rate that
decides whether a sample designs anything.

**Survival.** A knob can be honoured by the blanker and then undone by the
cropper, so the designed tokens are followed past the crop: how many
reached the loss, and how much of their OWN CHAIN came with them. The
second of those is the only check that would have caught xid 439, where
every other number was correct -- see ``STRANDED_CONTEXT``.

**Invariants.** ``crop_to_fv``, ``crop_mode``, ``crop_spatial_only``,
``context_cutoff``, ``specify_binding_sites`` and the contact cutoffs are
not distributions. Either every sample honours them or the code is wrong,
so one violation is worth reporting and no interval is involved.

TWO WAYS TO RUN IT
------------------
Before submitting, over the exact spec you are about to submit::

    python -m mol.design.audit --spec config/train/generator.yaml -n 500

and during the run, where the counters accumulate over every batch the
trainer actually drew and reach W&B under ``design/``. The pair matters:
the preflight tells you the config is wrong before the GPU-hours, and the
in-run counters tell you what the finished run was really trained on, which
is the thing a later reader of the W&B page needs and cannot reconstruct.

A mismatch WARNS and does not stop anything. A sampler is stochastic and a
run should not die over a tail draw -- but the signature gets named at the
moment it appears rather than inferred from a loss curve three days later.

ONE LIMIT, STATED
-----------------
Under DDP each rank sees its own samples and only rank 0 logs, so the
counts are one rank's. Rates are unaffected; absolute counts are
``1/world_size`` of the truth and are labelled ``n`` rather than "samples
trained on".
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from typing import Any, Mapping, Optional, Sequence

from dfutils.launch import RunSpec

from mol.design.config import DesignConfig
from dfutils.stats.conformance import (RateCheck, Tally, conformance_markdown,
                                       conformance_rows)
# What wrote each corpus's bioassembly pickles -- a biotite `BondList` does
# not survive a version change in EITHER direction. ONE table, shared with
# the submit-time guard, because two copies of a measured fact drift and the
# symptom is a job that reads no data at all (xid 423: 6,738 tracebacks, 0
# training steps in 37 minutes). `mol.launch.sft` is argparse and dfutils
# only -- no torch, no MOL_ROOT_DIR read -- so importing it here is cheap.
from mol.launch.sft import PICKLE_BIOTITE

__all__ = ["DesignAudit", "apply_spec_env", "check_caches",
           "check_pickles_readable", "dataset_params", "declared_datasets",
           "draw", "main", "observe_sample", "resolve_config"]

logger = logging.getLogger(__name__)

MODES = ("full_fold", "loop_fold", "loop_design")
BINDING_TASKS = ("specify_binding", "specify_not_binding",
                 "specify_binding_not_binding", "specify_none")

#: Crop modes that promise every blanked token survives the crop. `none`
#: makes no promise, which is the whole point of having it.
GUARANTEEING_CROP_MODES = ("paratope", "paratope+epitope", "loops")

#: Context tokens ON THE DESIGNED CHAIN below which the sample is called
#: STRANDED -- the span reached the model, but with nothing of its own
#: chain to attach to.
#:
#: This is the only failure in the plan so far that every other check
#: passed. `design_mask` was correct, the blanked count was correct, the
#: tokens survived the crop, and the conformance table was clean; the
#: model still trained at 16.5 A designed-RMSD (xid 439) against 2.1 A
#: (xid 435) because `centre_token_mask` grew the crop around an antibody
#: paratope the sample was not designing, and the designed chain was
#: evicted around the span. 27 of 46 designed samples arrived with under
#: 20 own-chain context tokens and the worst had ZERO.
#:
#: 20 because that is roughly two turns of helix either side -- below it
#: there is not enough local structure to place the span at all. The
#: blanker now banks `blank.SPAN_CONTEXT_MARGIN` (32) residues either
#: side, so a conforming generate run clears this by a wide margin and
#: the check is a regression alarm rather than a tuning knob.
#: Imported, not repeated: `_design_span` now REFUSES a span that cannot
#: arrive with this much own-chain context, so the alarm and the guarantee
#: are the same number by construction. A violation after 2026-12-12 means
#: the producer's guard was bypassed, which is what an alarm should mean.
from mol.design.shapes import MIN_OWN_CONTEXT as STRANDED_CONTEXT  # noqa: E402


def observe_sample(blanked: Any, feats: Mapping[str, Any]) -> dict[str, Any]:
    """One sample's worth of evidence, as plain scalars.

    Taken from the :class:`~mol.design.blank.BlankResult` (what the blanker
    decided) and the finished feature dict (what survived the crop). Both
    halves are needed: the config is honoured or not by the blanker, but a
    knob can be honoured and then undone by the cropper, and only comparing
    the two tells those apart.

    Plain scalars rather than tensors so the dict can ride in the batch
    through ``to_device`` untouched, be logged, and be compared across
    processes without a device in the picture.
    """
    import numpy as np

    design_mask = feats.get("design_mask")
    binding = feats.get("binding_type")
    design_post = int(np.asarray(design_mask).sum()) if design_mask is not None else 0
    marks_post = (np.asarray(binding) if binding is not None else None)

    window_total = blanked.blanked_of_window[1]
    blanked_n = blanked.blanked_of_window[0]
    # What the cropper was ASKED to bank, so the invariant below can hold
    # the crop only to the promise it actually makes. `get_crop_indices`
    # guards its own assertion with `n_task <= crop_size`
    # (mol/utils/cropping.py:976): a banked set larger than the budget
    # cannot be kept whole and the crop never claimed it would.
    def _count(*masks) -> int:
        union = None
        for m in masks:
            if m is None:
                continue
            m = np.asarray(m, dtype=bool)
            union = m if union is None else (union | m)
        return int(union.sum()) if union is not None else 0

    banked_paratope = _count(blanked.keep_mask, blanked.design_mask)
    banked_epitope = _count(blanked.keep_mask, blanked.design_mask,
                            blanked.epitope_mask)

    # Context the designed span actually arrived with, measured POST-CROP
    # on the chains that carry a designed token. Pre-crop it is always
    # ample and tells you nothing; the cropper is what strands a span, and
    # `asym_id` is the only place in the finished feature dict that still
    # says which tokens were neighbours.
    #
    # None, not 0, when nothing was designed: a plain-folding sample is not
    # evidence about stranding, and a 0 would both fire the invariant and
    # drag the mean down.
    asym = feats.get("asym_id")
    own_chain_context = None
    if design_post and asym is not None:
        chain = np.asarray(asym).reshape(-1)
        designed = np.asarray(design_mask, dtype=bool).reshape(-1)
        if len(chain) == len(designed):
            on_chain = np.isin(chain, np.unique(chain[designed]))
            own_chain_context = int((on_chain & ~designed).sum())
    # WHICH SHAPE drew this region, off the blanker's own notes. The
    # stranded invariant below cannot be decided by counting context
    # tokens alone: a `chain` design has zero own-chain context BY
    # CONSTRUCTION -- its context is the partner, which is why the shape
    # is only realisable where a partner exists -- and a span the crop
    # stranded has zero for a completely different reason. The count is
    # identical; only the shape distinguishes them.
    shape = next((note.split("=", 1)[1]
                  for note in (getattr(blanked, "notes", None) or [])
                  if isinstance(note, str) and note.startswith("shape=")), "")
    return {
        "shape": shape,
        "banked_paratope": banked_paratope,
        "banked_epitope": banked_epitope,
        "crop_tokens": int(len(np.asarray(design_mask)))
                       if design_mask is not None else 0,
        "mode": blanked.mode,
        # -1 when the structure carried no antibody instance. The
        # blanker pins such a sample to `full_fold` without drawing,
        # so the configured mode shares never applied to it.
        "has_instance": int(blanked.instance) >= 0,
        "window_size": len(blanked.window),
        "blanked_residues": int(blanked.blanked_residues),
        "window_residues": int(window_total),
        # None, not 0, when there is no window: a sample with nothing to
        # mask is not evidence about `mask_full_prob`, and folding it into
        # the denominator as a 0 would drag the realised rate down and
        # report a conforming config as broken.
        "full_window": (bool(blanked_n == window_total) if window_total else None),
        "mask_ratio": (blanked_n / window_total) if window_total else None,
        "trimmed_residues": int(blanked.trimmed_residues),
        "dropped_chains": len(blanked.dropped_chains),
        "binding_task": blanked.binding_task,
        "binding_contacts": int(blanked.binding_contacts),
        "n_binding": int(blanked.binding_marks[0]),
        "n_not_binding": int(blanked.binding_marks[1]),
        "design_tokens_post_crop": design_post,
        "own_chain_context": own_chain_context,
        "binding_tokens_post_crop": (int((marks_post == 1).sum())
                                     if marks_post is not None else 0),
        "has_binding_feature": binding is not None,
    }


class DesignAudit:
    """Accumulates observations and compares them against the config."""

    def __init__(self, design_configs: Mapping[str, Any]) -> None:
        self.cfg = dict(design_configs)
        #: Resolved view of the same config -- which mode is on and
        #: which block a knob belongs to. See mol.design.config.
        self.design = DesignConfig(self.cfg, validate=False)
        self.tally = Tally()
        self.n = 0
        #: violation name -> (count, one example message). The first example
        #: is kept rather than the last, because the first is the one whose
        #: cause is still on screen.
        self.violations: dict[str, tuple[int, str]] = {}

    @property
    def _generate(self) -> bool:
        """Whether the run is in generate mode.

        Three separate checks key off this and each one accused a healthy
        generate config before it existed, so it is read from one place.
        """
        from mol.design.task import task_for

        return task_for(self.cfg).name == "generate"

    @property
    def _crop_mode(self) -> str:
        """The crop mode the PIPELINE RAN, not the one the config asked for.

        `task_mode=generate` pins `crop_mode='span'` (`DesignTask.crop_mode`)
        and `dataset.design_crop_mode` resolves it the same way, announcing
        the pin in the log. Reading the raw config here audited a promise the
        run never made, in three separate places:

        * `crop_keeps_epitope` fired on 5 of 150 healthy generate samples --
          a `span` crop centres on the span plus its own-chain margin, so an
          epitope mark on a partner chain is dropped BY DESIGN.
        * the config's `paratope+epitope` is in `GUARANTEEING_CROP_MODES`,
          so a span crop was held to a blanked-token guarantee `span` does
          not give (`crop_keeps_blanked_tokens`, `banked_set_exceeds_the_crop`).
        * that same membership SUPPRESSED `design_evicted_by_crop`, which is
          the check that actually applies to a non-guaranteeing mode -- so
          the one real eviction signal under generate was switched off.

        Resolving through the task is what `_generate` already does for the
        mode shares; this is the same fix for the crop mode.
        """
        from mol.design.task import task_for

        return task_for(self.cfg).crop_mode(
            str(self.design.shared("crop_mode", "paratope")))

    # -- accumulation ------------------------------------------------------
    def observe(self, obs: Optional[Mapping[str, Any]]) -> None:
        if not obs:
            return
        self.n += 1
        t = self.tally
        t.hit(f"mode.{obs['mode']}")
        # Defaults to TRUE on purpose. A missing key must not quietly turn
        # the mode verdict off -- `no_instances` below suppresses the
        # check, so defaulting the other way would make an observation that
        # forgot the key disable verification rather than fail it.
        if obs.get("has_instance", True):
            t.hit("instance.present")
        # `or obs["blanked_residues"]` is what makes this mode-agnostic.
        # Under `generate` every sample is `full_fold` by the pin, so
        # keying on the mode name recorded NOTHING about the designed
        # spans -- their size, their survival and their stranding were all
        # invisible, which is why xid 439 ran for hours looking healthy.
        # Under `abselector` only `loop_design` ever blanks, so the extra
        # clause changes nothing there and the existing means stay
        # comparable across runs.
        if obs["mode"] == "loop_design" or obs["blanked_residues"]:
            # `window_size` counts CDR GROUPS and a generate span belongs to
            # none, so under `generate` it is 0 on every sample and a mean
            # of 0 over 46 reads as "the window collapsed" rather than "the
            # quantity does not apply here". Tallied only where it exists;
            # `window_residues` is the region size in both modes and is
            # what the span length should be read off.
            if obs["window_size"]:
                t.add("window_size", obs["window_size"])
            t.add("window_residues", obs["window_residues"])
            t.add("blanked_residues", obs["blanked_residues"])
            t.add("design_tokens_post_crop", obs["design_tokens_post_crop"])
        if obs["blanked_residues"]:
            t.hit("design.drawn")
            if obs["design_tokens_post_crop"]:
                t.hit("design.survived_crop")
        context = obs.get("own_chain_context")
        # A whole-chain design is not evidence about stranding either way,
        # so it stays out of the RATE as well as out of the invariant --
        # counting it as "insufficient" reported a healthy run at 0.745
        # and made the rate unreadable at exactly the shape mix that
        # motivates the mode.
        if context is not None and obs.get("shape") != "chain":
            t.hit("context.observed")
            t.add("own_chain_context", context)
            if context >= STRANDED_CONTEXT:
                t.hit("context.sufficient")
        if obs["full_window"] is not None:
            t.hit("window.observed")
            if obs["full_window"]:
                t.hit("window.full")
            t.add("mask_ratio", obs["mask_ratio"])
        if obs["binding_task"]:
            t.hit("binding.observed")
            t.hit(f"binding.{obs['binding_task']}")
            if obs["binding_contacts"]:
                t.add("binding_contacts", obs["binding_contacts"])
                t.add("binding_revealed_frac",
                      obs["n_binding"] / obs["binding_contacts"])
            if obs["n_binding"]:
                t.hit("binding.marked")
                if obs["binding_tokens_post_crop"]:
                    t.hit("binding.survived_crop")
        t.add("trimmed_residues", obs["trimmed_residues"])
        self._check_invariants(obs)

    #: Flags that are NOT bugs -- a request the budget could not hold.
    #: They are recorded and reported like any other flag, but they are
    #: kept out of `design/violations` so that counter stays a bug signal.
    #:
    #: Measured reason this exists: xid 533 logged `design/violations: 490`,
    #: of which 449 of 1000 samples were `banked_set_exceeds_the_crop` --
    #: a crop-size decision, as its own flag message says. A real invariant
    #: break would have been invisible underneath it.
    BUDGET_FLAGS: frozenset[str] = frozenset({"banked_set_exceeds_the_crop"})

    def _flag(self, name: str, message: str) -> None:
        count, first = self.violations.get(name, (0, message))
        self.violations[name] = (count + 1, first)

    def _counts(self) -> tuple[float, float]:
        """``(violations, budget_flags)`` -- broken promises, then
        promises the crop had no room to make."""
        broken = sum(count for name, (count, _) in self.violations.items()
                     if name not in self.BUDGET_FLAGS)
        budget = sum(count for name, (count, _) in self.violations.items()
                     if name in self.BUDGET_FLAGS)
        return float(broken), float(budget)

    def _check_invariants(self, obs: Mapping[str, Any]) -> None:
        """Per-sample promises. One violation is a bug, not a fluctuation."""
        cfg = self.cfg
        crop_mode = self._crop_mode

        if not self.design.of("abselector", "crop_to_fv", False) and obs["trimmed_residues"]:
            self._flag("crop_to_fv",
                       f"crop_to_fv is False yet {obs['trimmed_residues']} "
                       f"residues were trimmed as constant domain")

        # The Task 4b guarantee, re-checked on every sample rather than
        # trusted: it was 61% broken before it was a guarantee, and nothing
        # in the trainer would notice it breaking again.
        # Only when the banked set FITS. Holding the crop to more than it
        # promises produced a false alarm once already, and a check that
        # cries wolf on a documented limitation is worse than no check.
        banked = {"paratope": obs.get("banked_paratope", 0),
                  "paratope+epitope": obs.get("banked_epitope", 0),
                  "loops": obs["blanked_residues"]}.get(crop_mode, 0)
        fits = banked <= obs.get("crop_tokens", 0) or not obs.get("crop_tokens")
        if (crop_mode in GUARANTEEING_CROP_MODES
                and obs["blanked_residues"]
                and fits
                and obs["design_tokens_post_crop"] != obs["blanked_residues"]):
            self._flag(
                "crop_keeps_blanked_tokens",
                f"crop_mode={crop_mode} promises every blanked token "
                f"survives, but {obs['blanked_residues']} were blanked and "
                f"{obs['design_tokens_post_crop']} reached the loss "
                f"({banked} banked tokens into a {obs['crop_tokens']} crop)")
        if (crop_mode in GUARANTEEING_CROP_MODES and obs["blanked_residues"]
                and not fits):
            # Not a violation -- a budget that cannot hold the request. Worth
            # counting, because it is a crop-size decision rather than a bug.
            self._flag(
                "banked_set_exceeds_the_crop",
                f"{banked} banked tokens asked of a {obs['crop_tokens']} "
                f"crop, so the blanked-token guarantee does not apply")

        if crop_mode == "paratope+epitope" and obs["n_binding"] and not \
                obs["binding_tokens_post_crop"]:
            self._flag(
                "crop_keeps_epitope",
                f"crop_mode=paratope+epitope promises the marked epitope "
                f"survives, but {obs['n_binding']} marked residues reached "
                f"the loss as 0")

        if not self.design.shared("specify_binding_sites", True) and obs["binding_task"]:
            self._flag("specify_binding_sites",
                       "specify_binding_sites is False yet a binding task "
                       f"({obs['binding_task']}) was drawn")

        if obs["binding_task"] == "specify_none" and obs["n_binding"]:
            self._flag("specify_none_marks_nothing",
                       f"specify_none was drawn yet {obs['n_binding']} "
                       f"residues carry a BINDING mark")

        # `abselector` only. Under `generate` the schedule is pinned to
        # full_fold and the span path hangs off it, so every blanking
        # sample is a full_fold sample BY CONSTRUCTION -- this fired 50
        # times on a 60-sample generate audit, all of them correct
        # behaviour, which is the one thing an invariant may not do.
        if (not self._generate and obs["mode"] != "loop_design"
                and obs["blanked_residues"]):
            self._flag("only_loop_design_blanks",
                       f"mode={obs['mode']} blanked "
                       f"{obs['blanked_residues']} residues")

        # Nothing was designed after the crop even though something was
        # blanked. Only raised where `crop_keeps_blanked_tokens` above does
        # NOT apply, so the two never report the same sample twice.
        if (obs["blanked_residues"] and not obs["design_tokens_post_crop"]
                and not (crop_mode in GUARANTEEING_CROP_MODES and fits)):
            self._flag(
                "design_evicted_by_crop",
                f"{obs['blanked_residues']} residues were blanked and none "
                f"reached the loss (crop_mode={crop_mode}, {banked} banked "
                f"into a {obs['crop_tokens']} crop)")

        # The xid 439 alarm. See STRANDED_CONTEXT.
        #
        # NOT for `chain`: designing a whole chain leaves no own-chain
        # context by construction, and the shape is only drawn where a
        # partner exists to supply it. Firing here accused 12 of 51
        # samples of a bug on a healthy run -- "all of them correct
        # behaviour, which is the one thing an invariant may not do", as
        # the `only_loop_design_blanks` check above puts it.
        context = obs.get("own_chain_context")
        if (context is not None and context < STRANDED_CONTEXT
                and obs.get("shape") != "chain"):
            self._flag(
                "design_region_is_stranded",
                f"{obs['design_tokens_post_crop']} designed tokens reached "
                f"the loss with only {context} context tokens on their own "
                f"chain, out of a {obs['crop_tokens']}-token crop -- the "
                f"crop grew somewhere else")

        ratio_min = float(self.design.shared("mask_ratio_min", 0.0))
        # A short window cannot express a small ratio -- one residue of
        # three is 0.33 whatever the config says -- so this only bites once
        # the window is long enough for the floor to be representable.
        if (obs["mask_ratio"] is not None and obs["window_residues"] >= 10
                and obs["mask_ratio"] + 1e-9 < ratio_min):
            self._flag("mask_ratio_min",
                       f"mask_ratio {obs['mask_ratio']:.3f} is below "
                       f"mask_ratio_min={ratio_min} on a "
                       f"{obs['window_residues']}-residue window")

    # -- aggregate checks --------------------------------------------------
    def aggregate_violations(self) -> dict[str, str]:
        """Knobs that are switched on and did nothing, across every sample.

        Separate from the per-sample invariants because these are invisible
        one sample at a time. A single antibody trimming zero constant
        domain is a VHH; *every* antibody trimming zero means the trim is
        not running. A config that is on and inert is the most expensive
        kind of wrong, because the run looks exactly like the one you meant
        to launch -- the first thing this check found was that
        `crop_to_fv: True` has never actually trimmed anything in a
        submitted job, `fv_spans_path` being empty.

        Only fires with enough samples to mean something, so a 5-sample
        smoke test does not accuse the config of anything.
        """
        cfg, t = self.cfg, self.tally
        out: dict[str, str] = {}
        if self.n < 20:
            return out

        # Both of the knobs below are ANTIBODY knobs: the Fv trim needs a
        # variable-domain boundary and the binding task needs an
        # antibody/antigen pair. On a corpus with no CDR table neither can
        # fire, and saying so as "this knob is on and inert" accuses the
        # config of something the DATA decided -- which is exactly what
        # `protenix` under `generate` looks like, and it is the intended
        # use of the mode.
        antibody_data = t.count("instance.present") > 0

        if (antibody_data and self.design.of("abselector", "crop_to_fv", False)
                and t.total("trimmed_residues") == 0):
            path = self.design.of("abselector", "fv_spans_path", "") or ""
            out["crop_to_fv_is_inert"] = (
                f"crop_to_fv is True but not one of {self.n} samples trimmed "
                f"a residue. fv_spans_path is {path!r}" +
                ("; an empty path disables the trim entirely "
                 "(mol/data/pipeline/dataset.py:fv_spans)" if not path else
                 ", so the table has no span for these sequences"))

        # Which knob turns design on depends on the mode, and reading the
        # wrong one accuses a healthy config. `generate` pins loop_design
        # to 0, so the old check reported "loop_design is configured at 0.6
        # but not one of 60 samples drew it" on a run that was designing
        # perfectly well -- `full_fold_design_rate` is its switch.
        if self._generate:
            rate = _as_float(self.design.of("generate", "design_rate")) or 0
            if rate > 0 and t.count("design.drawn") == 0:
                out["nothing_is_ever_designed"] = (
                    f"task_mode=generate with design_rate="
                    f"{self.design.of('generate', 'design_rate')} but not one of "
                    f"{self.n} samples blanked a residue")
        elif (_as_float(self.design.of("abselector", "loop_design")) or 0) > 0 \
                and t.count("mode.loop_design") == 0:
            out["nothing_is_ever_designed"] = (
                f"loop_design is configured at "
                f"{self.design.of('abselector', 'loop_design')} but "
                f"not one of {self.n} samples drew it")

        if t.count("mode.loop_design") and t.total("blanked_residues") == 0:
            out["design_samples_blank_nothing"] = (
                f"{t.count('mode.loop_design')} samples drew loop_design and "
                f"none blanked a residue -- the cdr_group annotation is "
                f"missing or all-zero, so the blanker finds no loops")

        if (antibody_data and self.design.shared("specify_binding_sites", True)
                and t.count("binding.observed") == 0):
            out["binding_sites_never_drawn"] = (
                "specify_binding_sites is True but no sample drew a binding "
                "task")

        if t.count("binding.marked") and t.count("binding.survived_crop") == 0:
            out["epitope_never_survives_the_crop"] = (
                f"{t.count('binding.marked')} samples carried an epitope "
                f"mark and none reached the loss. crop_mode is "
                f"{self._crop_mode!r}; paratope+epitope is what "
                f"guarantees it")
        return out

    # -- reporting ---------------------------------------------------------
    def rates(self) -> list[RateCheck]:
        cfg, t = self.cfg, self.tally
        rows: list[tuple[str, int, int, Optional[float], str]] = []
        # THE CONFIGURED SHARES ARE NOT ALWAYS THE PROMISED ONES.
        # Two places override them, and judging against the raw config
        # reported a broken schedule in both -- the one failure a
        # conformance table cannot have, because it teaches the reader to
        # discount it.
        #
        # `generate` pins full_fold=1.0 (dataset.py: design_schedule), so
        # the promise is the pin and is checked exactly.
        #
        # A corpus with no CDR table forces full_fold per sample without
        # drawing (blank.py: `if not has_antibody`), so NOTHING was
        # promised. `expected=None` prints the number without a verdict.
        generate = self._generate
        no_instances = t.count("instance.present") == 0
        for mode in MODES:
            if generate:
                expected = 1.0 if mode == "full_fold" else 0.0
            elif no_instances:
                expected = None
            else:
                # The schedule shares belong to the abselector block
                # whichever mode runs -- `generate` PINS them, and a
                # pin is only visible against the value it overrides.
                expected = _as_float(self.design.of("abselector", mode))
            rows.append((f"mode.{mode}", t.count(f"mode.{mode}"), self.n,
                         expected, f"data.design.{mode}"))
        # Under `generate` the mode shares above are all pin and carry no
        # information: `full_fold_design_rate` is the knob that decides
        # whether a sample designs, so it is the one the table has to
        # judge. Absent under `abselector`, where it is never read.
        if generate:
            rows.append(("full_fold_design_rate", t.count("design.drawn"),
                         self.n, _as_float(self.design.of("generate", "design_rate")),
                         "data.design.task_mode.generate.design_rate"))
        # Diagnostics, no configured target -- `expected=None` prints the
        # number without a verdict. The loud path for both is the
        # per-sample invariant; a red row here would report it twice.
        rows.append(("design.survived_crop", t.count("design.survived_crop"),
                     t.count("design.drawn"), None,
                     "blanked samples whose tokens reached the loss"))
        rows.append(("context.sufficient", t.count("context.sufficient"),
                     t.count("context.observed"), None,
                     f"designed spans with >={STRANDED_CONTEXT} own-chain "
                     f"context tokens"))
        rows.append(("mask_full_prob", t.count("window.full"),
                     t.count("window.observed"),
                     _as_float(self.design.shared("mask_full_prob")),
                     "data.design.mask_full_prob"))
        observed_binding = t.count("binding.observed")
        for task in BINDING_TASKS:
            rows.append((f"binding.{task}", t.count(f"binding.{task}"),
                         observed_binding, _as_float(self.design.shared(task)),
                         f"data.design.{task}"))
        # No configured target: a diagnostic, not a claim. `expected=None`
        # makes the table print it without a verdict rather than inventing
        # one, which is the honest way to show a number nobody promised.
        rows.append(("binding.survived_crop", t.count("binding.survived_crop"),
                     t.count("binding.marked"), None,
                     "epitope marks surviving the crop"))
        return conformance_rows(rows)

    def metrics(self, prefix: str = "design/") -> dict[str, float]:
        """Flat scalars for W&B."""
        out: dict[str, float] = {f"{prefix}n_samples": float(self.n)}
        for row in self.rates():
            if row.n:
                out[f"{prefix}{row.name}"] = row.realised
        for key in ("window_size", "window_residues",
                    "blanked_residues", "mask_ratio",
                    "design_tokens_post_crop", "own_chain_context",
                    "trimmed_residues",
                    "binding_contacts", "binding_revealed_frac"):
            if self.tally.count(key):
                out[f"{prefix}mean_{key}"] = self.tally.mean(key)
        broken, budget = self._counts()
        out[f"{prefix}violations"] = broken
        out[f"{prefix}budget_flags"] = budget
        out[f"{prefix}inert_knobs"] = float(len(self.aggregate_violations()))
        return out

    def report(self) -> str:
        parts = [conformance_markdown(self.rates(),
                                      f"data.design.* over {self.n} samples")]
        means = [(k, self.tally.mean(k)) for k in
                 ("window_size", "window_residues",
                  "blanked_residues", "mask_ratio",
                  "design_tokens_post_crop", "own_chain_context",
                  "trimmed_residues",
                  "binding_contacts", "binding_revealed_frac")
                 if self.tally.count(k)]
        if means:
            parts += ["", "### means", "", "| quantity | mean | n |",
                      "|---|---|---|"]
            parts += [f"| {k} | {v:.4g} | {self.tally.count(k)} |"
                      for k, v in means]
        # Two tables, because the two mean different things to a reader:
        # a broken invariant is a bug to chase, a budget flag is a crop-size
        # decision to make. Mixing them is how 449 budget flags hid in a
        # "490 violations" headline in xid 533.
        broken = {n: v for n, v in self.violations.items()
                  if n not in self.BUDGET_FLAGS}
        budget = {n: v for n, v in self.violations.items()
                  if n in self.BUDGET_FLAGS}
        parts += ["", "### invariants", ""]
        if broken:
            parts += ["| invariant | violations | example |", "|---|---|---|"]
            parts += [f"| {name} | {count} | {first} |"
                      for name, (count, first) in sorted(broken.items())]
        else:
            parts.append("All per-sample invariants held on every sample.")
        if budget:
            parts += ["", "### budget (not bugs -- the crop had no room)", "",
                      "| flag | samples | example |", "|---|---|---|"]
            parts += [f"| {name} | {count} | {first} |"
                      for name, (count, first) in sorted(budget.items())]
        aggregate = self.aggregate_violations()
        parts += ["", "### knobs that are on and inert", ""]
        if aggregate:
            parts += ["| knob | what was measured |", "|---|---|"]
            parts += [f"| {name} | {why} |"
                      for name, why in sorted(aggregate.items())]
        else:
            parts.append("Every switched-on knob had an observable effect.")
        return "\n".join(parts)

    def warn(self) -> int:
        """Log every disagreement. Returns how many were found."""
        off = [r for r in self.rates() if not r.conforms]
        for row in off:
            logger.warning(
                "design conformance: %s configured %.4g but realised %.4g "
                "(95%% interval [%.3f, %.3f], n=%d). Check %s.",
                row.name, row.expected, row.realised, row.low, row.high,
                row.n, row.source)
        for name, (count, first) in sorted(self.violations.items()):
            logger.warning("design invariant %s violated on %d of %d "
                           "samples. First: %s", name, count, self.n, first)
        aggregate = self.aggregate_violations()
        for name, why in sorted(aggregate.items()):
            logger.warning("design config %s: %s", name, why)
        return len(off) + len(self.violations) + len(aggregate)


def _as_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# -- the standalone command -----------------------------------------------
def apply_spec_env(spec_path: str, overrides: Sequence[str] = ()) -> dict[str, str]:
    """Put the spec's ``env:`` into this process, and return what changed.

    The submitted job gets that block; a local audit did not, so the two
    were not auditing the same thing. ``MOL_ROOT_DIR`` is the one that
    bites: ``mol/config/data.py:28`` reads it **at import time** and falls
    back to ``$HOME``, so without it every cache path points at a home
    directory that has none of them, and the failure arrives twenty frames
    deep inside a dataloader worker rather than here.

    Must therefore run BEFORE anything imports ``mol.config.data`` -- which
    is why this module's own imports stop at argparse and dfutils.

    A variable already exported wins. Fidelity to the spec is the goal, but
    silently overriding something the user set by hand is a worse surprise
    than the mismatch it prevents, so the override is reported instead.
    """
    import os

    from mol.launch.sft import LIST_FLAGS

    spec = RunSpec.from_yaml(spec_path,
                             {"flags": RunSpec.parse_overrides(list(overrides))},
                             list_keys=LIST_FLAGS)
    applied: dict[str, str] = {}
    for key, value in dict(spec.env).items():
        if key in os.environ:
            if os.environ[key] != str(value):
                logger.warning(
                    "%s: using your %s, not the spec's %s. A submitted job "
                    "would get the spec's value%s.",
                    key, os.environ[key], value,
                    " -- and for this one that means different DATA"
                    if key == "MOL_ROOT_DIR" else "")
            continue
        os.environ[key] = str(value)
        applied[key] = str(value)
    if applied:
        logger.info("applied from the spec's env: %s", ", ".join(sorted(applied)))
    return applied


def check_caches(configs: Any) -> None:
    """Fail in a second, with one line, instead of deep in a worker.

    The paths come from the resolved config rather than being hardcoded, so
    this says what the run would actually have looked for.
    """
    import os

    missing = [(name, path) for name, path in (
        ("data.ccd_components_file", configs.data.ccd_components_file),
        ("data.ccd_components_rdkit_mol_file",
         configs.data.ccd_components_rdkit_mol_file),
    ) if path and not os.path.exists(str(path))]
    if missing:
        lines = "\n".join(f"  {name}: {path}" for name, path in missing)
        raise SystemExit(
            f"MOL_ROOT_DIR={os.environ.get('MOL_ROOT_DIR', '(unset)')} and "
            f"these are not there:\n{lines}\n"
            f"Set MOL_ROOT_DIR (the spec's env: block has it) or fetch the "
            f"caches with scripts/database/download_mol_data.sh.")


def declared_datasets(configs: Any) -> list[str]:
    """Every set `mol/config/data.py` declares, by name."""
    return sorted(k for k in configs.data.keys()
                  if hasattr(configs.data[k], "base_info"))


def check_pickles_readable(bioassembly_dir: str, dataset_name: str = "") -> None:
    """Can THIS interpreter read THIS dataset's pickles? Fail here if not.

    The real test, not a version string. Under the wrong interpreter the
    symptom lands far away -- `AttributeError: BondList has no attribute
    '_from_state'` raised inside a worker, swallowed by the dataset's retry
    loop, and reported as `[skip data 13]` -- so the same run looks like
    bad data rather than a wrong kernel.

    It matters most when SWITCHING datasets, which is the normal thing to
    do in a notebook: `design_*` needs biotite 1.7.1 and `protenix*` needs
    1.6.0, so no single kernel reads both and the one that just worked is
    the wrong one for the next set.
    """
    import glob
    import os
    import sys

    probe = next(iter(sorted(glob.glob(os.path.join(bioassembly_dir, "*.pkl.gz")))),
                 None)
    if probe is None:
        raise RuntimeError(f"no bioassembly pickles under {bioassembly_dir}")
    try:
        from mol.utils.file_io import load_gzip_pickle

        load_gzip_pickle(probe)
    except Exception as exc:
        import biotite

        wanted = PICKLE_BIOTITE.get(dataset_name)
        if wanted is None:
            # No entry for this set: name the direction instead of guessing
            # a version. `AttributeError` is biotite reading data written by
            # a NEWER one; `TypeError` is the reverse.
            wanted = ("1.7.1 (data newer than this biotite)"
                      if isinstance(exc, AttributeError) else
                      "1.6.0 (data older than this biotite)")
        raise RuntimeError(
            f"this interpreter cannot read {dataset_name or bioassembly_dir} "
            f"({type(exc).__name__}: {exc}).\n"
            f"  interpreter   : {sys.executable}\n"
            f"  biotite       : {biotite.__version__}\n"
            f"  pickles need  : {wanted}\n"
            f"  -> use an interpreter with that biotite. The two families "
            f"need different ones: {sorted(PICKLE_BIOTITE)}"
        ) from None


def dataset_params(configs: Any, dataset_name: str, dataset_dir: str = "",
                   cropping_from: str = "", seed: int = 42,
                   strict: bool = True) -> dict[str, Any]:
    """The `BaseSingleDataset` kwargs the TRAINER would build for this set.

    One resolver for both callers, because the two ways of naming a dataset
    behave differently and getting it wrong is quiet:

    * **Declared** (`protenix`, `design_train`, ...) -- paths AND the rest
      of `base_info` come from `mol/config/data.py`. That second half is
      the part a hand-rolled notebook cell drops: `exclusion`,
      `max_n_token`, `pdb_list` and `use_reference_chains_only` all filter
      rows, so building a dataset from the three paths alone audits a
      corpus the run would never have drawn from. `protenix_recentPDB` is
      384 structures BECAUSE of its `pdb_list`, and 12,015 rows without it.
    * **A prepared directory** -- the `indices.csv` + `bioassembly/`
      convention, for a set that is not declared at all (design_demo's 13
      structures, a one-off dump). The cropping config still comes from a
      declared set, so what is audited is a real run's crop behaviour.

    `strict` turns OFF `random_sample_if_failed`. The retry loop silently
    swaps in a different random row and logs `[skip data 13]`, which turns
    one clear error into ten confusing ones -- the opposite of what a
    notebook or a preflight wants. Training leaves it on for good reason.
    """
    import os

    declared = (dataset_name in configs.data
                and hasattr(configs.data[dataset_name], "base_info"))
    if not declared and not dataset_dir:
        raise SystemExit(
            f"{dataset_name!r} is not declared in mol/config/data.py. "
            f"Declared: {declared_datasets(configs)}. For a prepared set "
            f"that is not declared, pass a directory holding indices.csv "
            f"and bioassembly/.")

    if declared:
        params = dict(configs.data[dataset_name].base_info.to_dict())
        cropping_source = dataset_name
    else:
        root = os.path.abspath(dataset_dir)
        params = dict(mmcif_dir=root,
                      bioassembly_dict_dir=os.path.join(root, "bioassembly"),
                      indices_fpath=os.path.join(root, "indices.csv"),
                      pdb_list=[])
        # An undeclared set has no cropping config of its own, so it borrows
        # one. The first train set, not a literal: a crop size read off an
        # unrelated dataset is how a notebook's panels stop matching the run.
        cropping_source = list(configs.data.train_sets)[0]
    if cropping_from:
        cropping_source = cropping_from

    design = dict(configs.data.design.to_dict())
    design["enable"] = True
    # Forcing `enable` is not enough under the nested form: with no mode
    # on, `DesignConfig.mode` is None and nothing is designed. Keep the
    # mode the config already chose, and fall back to abselector so an
    # audit of a config that never selected one still runs.
    modes = design.setdefault("task_mode", {})
    if not any((modes.get(m) or {}).get("enable") for m in modes):
        modes.setdefault("abselector", {})["enable"] = True
    params.update(
        name=dataset_name,
        cropping_configs=configs.data[cropping_source].cropping_configs.to_dict(),
        design=design,
        seed=seed,
    )

    # The MSA, and the knobs `mol.design.msa_mask` reads off it.
    #
    # Built from the SAME `get_msa_featurizer` the trainer calls, and only
    # when the config asks for it -- `enable_prot_msa` false leaves the
    # featurizer None and the sample carries dummy MSA features, exactly as
    # in a run. Without this an audit cannot see the MSA at all, which is
    # how the profile leak survived as long as it did: every notebook and
    # every preflight was looking at a pipeline with no MSA in it.
    #
    # The TRAIN dropout rate: an audit steps through the corpus a training
    # run draws from, so it should see what that run's samples look like.
    try:
        msa_cfg = configs.data.msa
    except (AttributeError, KeyError):
        msa_cfg = None
    if msa_cfg is not None and getattr(msa_cfg, "enable_prot_msa", False):
        from mol.data.pipeline.dataset import get_msa_featurizer

        params["msa_featurizer"] = get_msa_featurizer(
            configs, cropping_source if not declared else dataset_name,
            "train")
        params["msa_column_dropout"] = float(
            msa_cfg.get("column_dropout", 0.0) or 0.0)

    if strict:
        params["random_sample_if_failed"] = False
    return params


def resolve_config(spec_path: str, overrides: Sequence[str] = ()) -> Any:
    """The Mol-1 config a submit of this spec would produce.

    Rendered through the SAME `flag_argv` the submit path uses, then parsed
    by the same `parse_configs`. Auditing a config that is merely similar to
    the one you submit is worse than not auditing: it reports conformance
    for a run that was never launched.
    """
    from dfutils.cli import flag_argv

    from mol.config.base import configs as configs_base
    from mol.config.data import data_configs
    from mol.config.parser import parse_configs
    from mol.launch.sft import LIST_FLAGS

    spec = RunSpec.from_yaml(spec_path,
                             {"flags": RunSpec.parse_overrides(list(overrides))},
                             list_keys=LIST_FLAGS)
    argv = flag_argv(spec.flags, list_keys=LIST_FLAGS)
    # `shlex.join`, not `" ".join`: an empty value -- `data.test_sets` is
    # `[]` in the shipped spec -- renders as a bare token that a plain join
    # swallows, and the next flag then eats the one after it. This is
    # exactly what `mol/config/parser.py:parse_sys_args` does, so the audit
    # tokenises the argv the same way the trainer will.
    resolved = parse_configs({**configs_base, "data": data_configs},
                             arg_str=shlex.join(argv),
                             fill_required_with_null=True)
    # A config that does not resolve to exactly one task mode would be
    # refused at submit, so refuse it HERE -- auditing or stepping through a
    # pipeline no run could ever launch is the failure this function exists
    # to prevent.
    DesignConfig.from_configs(resolved)
    return resolved


def draw(configs: Any, n: int, dataset_name: str, seed: int = 42,
         dataset_dir: str = "") -> DesignAudit:
    """Pull `n` samples through the REAL dataloader and audit them.

    The real one on purpose. A reimplementation of the sampling here would
    be auditing itself, and the two things that went wrong in this plan --
    the crop discarding the blanked loops, then the crop discarding the
    epitope -- were both invisible to anything short of the actual pipeline.
    """
    from mol.data.pipeline.dataloader import IterDataLoader, WeightedSampler
    from mol.data.pipeline.dataset import BaseSingleDataset
    from mol.design.blank import blank_for_sample
    from mol.utils.torch_utils import collate_fn_first

    # One resolver, shared with the notebook. It carries the whole of
    # `base_info` for a declared set and not merely the three paths, which
    # is what makes `--dataset protenix` audit the corpus the run would
    # really draw from -- `exclusion` and `max_n_token` filter rows.
    params = dataset_params(configs, dataset_name, dataset_dir=dataset_dir,
                            seed=seed)
    design = params["design"]
    check_pickles_readable(str(params["bioassembly_dict_dir"]), dataset_name)
    dataset = BaseSingleDataset(**params)
    sampler = WeightedSampler(weights=[1.0] * len(dataset.indices_list),
                              num_samples=n, replacement=True, seed=seed)
    sampler.set_epoch(0)
    order = list(iter(sampler))
    loader = IterDataLoader(dataset=dataset, batch_size=1, sampler=sampler,
                            num_workers=0, collate_fn=collate_fn_first)
    loader.counter = 0

    audit = DesignAudit(design)
    for position, batch in enumerate(loader):
        index = order[position]
        # `_get_bioassembly_data`, NOT `_get_sample_indice` + a separate
        # load. For an `interface` row the pipeline replaces the CSV's
        # chain ids with one concrete pair drawn from the entity pair
        # (dataset.py:_get_bioassembly_data), and those chains decide which
        # antibody instance the blanker picks -- so the task itself differs.
        #
        # Measured on row 9405 (7z3a): the CSV says chains (J, YA), which
        # blanks 2 residues as `loop_design`; the pipeline draws (N, S),
        # which is `loop_fold` and blanks nothing. Re-deriving from the CSV
        # therefore reported "2 blanked, 0 reached the loss" and the audit
        # logged a `crop_keeps_blanked_tokens` violation against a crop that
        # had done nothing wrong. The draw is seeded now, so going through
        # the same function reproduces it exactly.
        row, fresh, _ = dataset._get_bioassembly_data(idx=index)
        blanked = blank_for_sample(fresh, row, design, dataset.design_schedule,
                                   fv_spans=dataset.fv_spans, seed=seed,
                                   epoch=dataset.epoch, name=dataset.name,
                                   idx=index)
        audit.observe(observe_sample(blanked, batch["input_feature_dict"]))
    return audit


def main(argv_in: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mol.design.audit",
        description="Check that data.design.* is what the pipeline produces.")
    parser.add_argument("--spec", default="config/train/generator.yaml",
                        help="the run spec whose data.design.* to audit")
    parser.add_argument("--set", action="append", default=[], metavar="K=V",
                        help="override, exactly as submit_sft.py takes it")
    parser.add_argument("-n", "--num-samples", type=int, default=200)
    parser.add_argument("--dataset", default="",
                        help="defaults to the spec's first data.train_sets")
    parser.add_argument("--dataset-dir", default="",
                        help="audit an undeclared prepared set at this path "
                             "(expects indices.csv and bioassembly/)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="",
                        help="write the markdown report here as well")
    args = parser.parse_args(list(argv_in) if argv_in is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Before resolve_config: `mol.config.data` reads MOL_ROOT_DIR at import
    # time, and resolve_config is what imports it.
    apply_spec_env(args.spec, args.set)
    configs = resolve_config(args.spec, args.set)
    check_caches(configs)
    dataset_name = args.dataset or list(configs.data.train_sets)[0]
    logger.info("auditing %s over %d samples of %s",
                args.spec, args.num_samples, dataset_name)
    audit = draw(configs, args.num_samples, dataset_name, args.seed,
                 dataset_dir=args.dataset_dir)
    report = audit.report()
    print(report)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(report + "\n")
    # Warnings, never a non-zero exit. A tail draw is not a reason to block
    # a submit, and a gate that blocks on noise gets switched off and then
    # nothing is checked at all.
    audit.warn()
    return 0


if __name__ == "__main__":
    sys.exit(main())
