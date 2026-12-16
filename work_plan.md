# Antibody design post-training for Mol-1: SFT, then a verifier-first ladder

**Living document.** Branch `rilango/sft`. Last updated 2026-12-01.

## Status

| stage | state | headline |
|---|---|---|
| **0 — verifier audit** | **done, FAILED the gate** | best within-target rho **0.053**; controls +0.964 / +0.004. Reproduced on a second system (8ULU RLVR run): within-step rho **−0.030** |
| **1 — SFT** | **in progress** | native CDR redesign; epitope + structure-group channels in slice 1b |
| 2 — inference-time search | not started | |
| 3 — ReST / RAFT | not started | gated on a verifier that discriminates |
| 4a — DRaFT-K | not started | triple-gated |
| 4b — GRPO | **not recommended** | see Stage 0 result |

**Shipped so far:** `dfutils.stats` (discrimination statistics + frame-level
tables + report, 61 tests); `protein.structure_processing.interface` (epitope
sets, label mapping, agreement, 30 tests); `nbs/verifier_audit.ipynb`
(committed, `ce8effc`).

---

## Context

Mol-1 is an AF3-lineage **co-folding model**: 577M parameters, a 48-block
trunk (8 PairMixer + 40 Pairformer) feeding an EDM diffusion module over
all-atom coordinates (`mol/model/mol.py:97`, `mol/model/generator.py:128`).
You hand it a sequence; it places the atoms. It has no design mask, no
sequence head, no epitope channel, and no notion of a residue it is meant to
invent. The ask is to turn it into a generative antibody model by
post-training only, then improve it with verifiable feedback — on a research
budget.

Three prior attempts on this exact problem are on disk and are the reason this
plan can skip several expensive lessons:

| Where | What it established |
|---|---|
| `Mol-1:rilango/sft_bk` | **Geometric codebook: OUT OF BUDGET, not impossible** (Task 5d, 2026-12-09). The scheme was built properly and fails under a rank-16 LoRA at 300 steps — the model parks the right NUMBER of atoms but cannot choose N vs O. BoltzGen makes the identical scheme work by training a full model from scratch, so this is a capacity/data result, not a design flaw. An earlier precision argument in Task 5d was retracted. Measured 28% sequence recovery lost and backbone 5× worse (6.24 Å vs 1.21 Å RMSD) — but the port replaced the native side chain with UNK's six generic atoms, and in BoltzGen's scheme the real side-chain atom count IS the primary identity signal, with the N/O parking only a tiebreak. The variant that was measured had deleted the signal the scheme runs on. |
| `Mol-1:rilango/mol1_gen` | **Two-stage design works structurally.** 5-atom identity-free designed residue, a separate sequence classifier head, LoRA by forward hooks, ProteinMPNN as a swappable stage 2. 4,132 lines, tested. |
| `df-boltzgen:rilango/sft_mol-1 — dfnv/mol1gen/` | **Mol-1 generates backbones today with zero training**, by pinning part of the diffusion state (RePaint inpainting). Pinned CA RMSD 0.0000 Å, designed CAs 0.96–3.35 Å off native, 117 tests. |
| `boltzgen:experimental/rlvr/` | A complete GRPO-over-diffusion RLVR stack — and a 682-line research review whose headline finding is quoted below. |

You have asked for a fresh start on `rilango/sft`. These are reference
material and measured results, not code to cherry-pick.

---

## The central recommendation: do not start with RLVR

You asked me to be critical of RLVR if something else fits better. It does,
for three independent reasons. The first is the one that matters.

> **Written before Stage 0 ran. It has since been measured directly and the
> argument held — see the Stage 0 section for the numbers. Kept as written so
> the prediction and the result can be compared.**

### 1. Your own research says the bottleneck is the verifier, not the optimizer

`boltzgen/experimental/rlvr/docs/rlvr_improvement_research.md` (25 sources,
125 claims, 25 adversarially verified) concludes verbatim: **"your problem is
a verifier problem, not an RL-algorithm problem"** — Boltz-2 ipTM is near
chance on antibodies. The SFT post-mortem puts a number on it: within-target
Spearman ρ ≈ **+0.04** between ipTM and true pose error, with 84% of designs
on the wrong epitope. `docs/verifier_aggregation_theory.md` then shows that
aggregating many near-chance verifiers is, in the relevant regime, provably
futile.

GRPO's advantage is `(R − mean)/std` **within a group of designs for the same
target**. If the reward has ρ ≈ 0.04 against truth within a target, the
advantage vector is noise with a sign. No clip ratio, KL weight or group size
repairs that; it is the definition of the signal. Run xid192's flat reward was
already diagnosed as structural rather than a tuning failure.

**Therefore: a verifier-discrimination gate must come before any RL, and it must
have the authority to stop the project line.** That gate is Stage 0 below and
it is cheap.

### 2. Mol-1 cannot do GRPO without new sampler research first

GRPO over diffusion needs a per-step transition with a tractable density, and
the *same* function used by both the sampler and the log-prob evaluator (this
is why BoltzGen's ratio is exactly 1 at init — `sde_transition` is shared).
Mol-1's Algorithm-18 sampler is not that shape:

```python
x_l = centre_random_augmentation(x_l, N_sample=1)        # generator.py:208
x_noisy = x_l + noise_scale_lambda * delta_noise * randn(...)  # :219  (churn)
x_l = x_noisy + step_scale_eta * dt * (x_noisy - x_denoised)/t_hat  # :250 (Euler)
```

Two blockers. The stochastic churn happens **before** a deterministic Euler
step, so `p(x_{i+1} | x_i)` carries an intractable Jacobian of the denoiser
rather than being Gaussian. And line 208 applies a **fresh random rotation and
translation at every step** — the thing `dfnv/mol1gen`'s explainer names as
the single most-often-botched detail in this codebase.

So "add GRPO" is really "write and validate a new SDE sampler for Mol-1, prove
it samples as well as Alg 18, and get the frame handling right" before a
single reward is computed. That is a research project in itself.
Rejection-sampling methods need **no log-probs at all** and reuse the existing
trainer unchanged.

### 3. The cost ratio is roughly an order of magnitude, against you

From the measured BoltzGen topology (16 L4 samplers + 1 A100 learner + up to
64 reward replicas, 600–900 s/step, 128 designs/step):

| Method | Per round | Spot-eligible? | New infra |
|---|---|---|---|
| GRPO, 1000 steps | ~128k designs, **≳3,750 GPU-h**, mostly on-demand (samplers must stay warm) | No | SDE sampler, log-prob path, actor topology, weight broadcast, KL |
| ReST / RAFT round | 16k designs ≈ **~500 GPU-h** + ~12 GPU-h LoRA SFT | Yes, fully — generation and scoring are independent, resumable jobs | None beyond a scorer and a filter |
| Inference-time search | cost = N × generation, **no training at all** | Yes | A sampler-side reranker |

The deeper point is not the ratio. It is that moving off-policy lets you spend
**10× more verification per candidate** — 5-seed co-folding plus Rosetta `sc`
plus PLIP plus liability filters — for the same budget. Given that the
verifier is the bottleneck, that is exactly the right place to spend.

### Where RLVR genuinely wins, and when to revisit

Rejection sampling can only select from what the model already produces; it
cannot create a mode the base distribution never visits. RL can shift the
distribution. That is a real advantage and the reason Stage 4 exists rather
than being deleted. It is simply the wrong **first** move when the reward's
within-group discrimination is unmeasured and the policy's log-prob path does
not exist.

### The ladder

```
Stage 0   Verifier audit                 DONE, FAILED  rho 0.053 -- the gate
Stage 1   LoRA SFT, mixed CDR schedule   ~50 GPU-h     IN PROGRESS
Stage 2   Inference-time search          0 training    banks most of the gain
Stage 3   ReST / RAFT rounds             ~500 GPU-h/rd gated on a usable verifier
Stage 4a  DRaFT-K direct reward backprop ~50-150 GPU-h gated on the same
Stage 4b  GRPO                           ~4,000 GPU-h  not recommended
```

Each stage is independently useful and each produces the artifact the next
one consumes. Stage 3 subsumes Stage 2's scored candidates for free.

---

## Repository split

Your rule: recipes and infrastructure in `dfutils`, model knowledge in the
model repo. `dfutils/README.md` already states the matching principle —
*"Nothing here knows about any particular model"* — and reserves
`dfutils.ray` / `dfutils.anyscale` for exactly this. The split below honours
both.

### `dfutils` — model-agnostic recipe and infrastructure

```
dfutils/
  anyscale/
    job.py            JobSpec dataclass -> `anyscale job submit` YAML; compute
                      pools, images, env, --dry-run. Generalises
                      Mol-1:config/anyscale/mol1_gen_train.yaml and
                      boltzgen:scripts/anyscale/anyscale_training.py.
    pools.py          Named pools: a100_ondemand, l4_ondemand, l4_spot, with
                      the custom resource names (`ondemand_gpu`, `spot_gpu`).
                      Anyscale does NOT infer these from market_type.
  ray/
    fanout.py         shard a work list -> Ray tasks, one model load per GPU,
                      resumable from completed-shard markers.
    pool.py           submit/gather with ORDER-PRESERVING gather. Completion-
                      order resolution silently permutes scores against
                      candidates; this bug is documented in boltzgen's pool.
  stats/            BUILT (61 tests). Not `recipe/calibrate` as first sketched --
    discrimination.py   array primitives: within_group_spearman, icc1,
                        within_group_ap_lift, gate_stats, bootstrap_ci.
    tables.py           frame level: discrimination_table, control_table,
                        gate_table, verdict, summary_markdown. `candidates` is
                        {score: ("high"|"low", "what it means")} so direction
                        and description cannot drift apart.
  recipe/           NOT BUILT YET -- specified below, build when Stage 2/3 need it
    protocol.py       The contract every model implements. Paths and dicts only:
                        propose(spec, n, seed) -> list[Candidate]   (CIF paths)
                        Scorer(cif_path, spec) -> dict              (JSON)
                        finetune(dataset, cfg) -> checkpoint path
                      Scorer is a PROCESS BOUNDARY by default; local /
                      subprocess / ray-serve are ~40-line transports behind it.
    reward.py         Rubric: terms [(name, fn, weight)] + gates [(name, pred)].
                      Replaces an ABC hierarchy; emits its own per-term table,
                      which is exactly what Stage 0 consumes.
    advantage.py      ONE function, numpy. baseline={"rloo","center","standardize"}.
    sft.py            Generic SFT driver: dataset -> finetune -> eval -> report.
                      Shells out to the model's own trainer via dfutils.cli.kv_argv;
                      it does not reimplement one.
    search.py         Stage 2: best-of-N, and SMC/Feynman-Kac resampling over
                      a generic denoising loop given a per-step value fn.
    rest.py           Stage 3: ReST/RAFT loop — propose, score, filter, build
                      a train set, call finetune, repeat. Growth/improve split.
    filter.py         Threshold + quantile + Pareto selection over metric
                      dicts. Carries the nan guard: max(-c, min(c, nan)) == +c
                      in Python, i.e. a nan metric scores as the group's BEST.
                      Also DAPO-style zero-spread group dropping — one line here,
                      not a framework feature.
  anyscale/, ray/   NOT BUILT YET -- no job has needed them; Stage 1 runs on
                    one GPU via the existing Mol-1 entrypoint.
  resource/         BUILT — latest_checkpoint, checkpoint_step
  cli/              BUILT — kv_argv, merge_overrides, redact
```

Also built, in `protein` rather than `dfutils` because it is domain knowledge
with no model in it: **`structure_processing/interface.py`** (30 tests) —
`epitope`, `epitope_agreement`, `find_chain_by_sequence`,
`map_labels_by_sequence`, `jaccard`, `recall`. Stage 1b's epitope channel
calls `epitope()` directly.

**`dfutils` imports no torch, and nothing from `mol` or `boltzgen`.** It
orchestrates: work lists, job submission, JSON collection, filtering, dataset
writing. Every tensor lives in a model repo. That is what lets the whole
library be read without knowing Mol-1 — and it is a hard requirement anyway,
since Mol-1 (`torch>=2.11` + cuEquivariance cu13) and boltzgen cannot share an
interpreter.

### What to take from existing RLVR frameworks — and what not to

Measured on the reference implementation next door
(`boltzgen/experimental/rlvr`, which is a real, working GRPO-over-diffusion
stack):

| Subsystem | Lines | Share |
|---|---|---|
| **The RL algorithm itself** (`learner.py` 439 + `batcher.py` 161) | **600** | **2.2%** |
| Reward / verifier, excluding tests | 9,141 | 33% |
| Reward / verifier, including tests | 17,047 | 62% |
| Rollout + distributed engine + actors | 4,997 | 18% |
| SDE sampler | 2,790 | 10% |
| **Total** | **27,640** | + **58 YAML config files** |

Read that table twice. **The policy-gradient maths is 2% of the code.** Lean-ness
is therefore not a matter of picking a lighter framework — verl, OpenRLHF, TRL
and SkyRL all differ in the 2% and share the 98%. It comes from not building
the 98%, which is exactly what Stages 0–3 avoid: no learner, no log-probs, no
actor topology, no weight broadcast.

Against your two constraints — lean, and you understand every line — here is
what each framework is worth.

**Take: the Rubric pattern, from `verifiers` (Prime Intellect) and TRL.**
Both keep reward as *a list of plain callables with weights*, not a class
hierarchy; `verifiers` keeps its core deliberately lightweight and recently
replaced its `GRPOTrainer` with a smaller `RLTrainer`. BoltzGen went the other
way: `reward/strategy/` is **1,773 lines across 9 ABC subclasses** plus Hydra
`_target_` instantiation across 58 YAMLs, all to express *"weighted sum of
named metrics, with some hard gates."*

> `dfutils/recipe/reward.py` — replace the planned `RewardStrategy` ABC with
> one `Rubric`: `terms: list[(name, fn, weight)]` where `fn: dict -> float`,
> plus `gates: list[(name, predicate)]`. ~90 lines for all nine strategies.
> It also falls out that Stage 0 needs the per-term columns anyway, so a
> Rubric emits its own discrimination table for free.

**Take: environment-as-a-service, from Atropos (Nous).** Atropos runs
environments as a microservice decoupled from the trainer. Here that is not a
preference, it is forced: Mol-1 (`torch>=2.11` + cuEquivariance cu13) cannot
share an interpreter with boltzgen, and BoltzGen already had to solve it with
a Ray Serve `RefoldService`.

> Make the scorer a **process boundary by default**, not an in-process object.
> `Scorer` takes a CIF path + a JSON spec and returns a JSON dict — then
> `local`, `subprocess` and `ray-serve` are three ~40-line transports behind
> one interface. The payoff beyond images: scoring becomes independently
> restartable and spot-eligible, which is the whole Stage-3 cost argument.

**Take: RLOO, and ship exactly one advantage function.** Dr. GRPO's advantage
equals RLOO's leave-one-out baseline up to a constant; both drop the standard-
deviation normalisation that vanilla GRPO applies. BoltzGen's
`batcher.py:group_relative_advantages` already implements all three with a
docstring explaining why dividing by the std is *actively wrong* under a
`Success + λ·Quality` reward (it cancels λ exactly in an all-fail group, so the
auxiliary tiebreaker stops being auxiliary).

> `dfutils/recipe/advantage.py` — one function, `baseline={"rloo","center",
> "standardize"}`, ~50 lines, in **numpy**. Lift that docstring verbatim; it is
> the highest-value comment in the reference repo. DAPO's "dynamic sampling" is
> not a framework feature here — it is one line in the filter: drop groups whose
> valid rewards have zero spread.

**Take: the pool/placement split, from OpenRLHF and SkyRL.** Already in the
plan as `dfutils/anyscale/pools.py`. SkyRL is Anyscale-native and worth
revisiting *only* if Stage 4b ever happens.

**Reject: verl's `DataProto` and the single/multi-controller split.** It
exists to reshard 70B models between FSDP training and vLLM inference. Nothing
in this project is that shape, and it is the single largest source of
indirection in verl. Recording the rejection so it does not get re-litigated.

**Reject: Hydra `_target_` instantiation.** This is the direct cause of
BoltzGen's 58 YAMLs, and it is incompatible with your second constraint: with
`instantiate`, the call graph is not greppable, so "what actually ran" cannot
be read off the source. Mol-1 already uses nested Python dicts + generated
argparse (`mol/config/base.py`, `mol/config/parser.py`); match it, and reuse
`dfutils.cli.merge_overrides`, which exists.

**The lean-ness rule that makes this enforceable: `dfutils` imports no torch.**
It orchestrates — builds work lists, submits jobs, collects JSON, filters,
writes datasets. Every tensor lives in a model repo. That is what lets you read
all of `dfutils` without knowing Mol-1, and it is why `advantage.py` is numpy
(the policy-gradient *loss* needs torch and belongs in `mol/`).

**A line budget, so "lean" is testable rather than aspirational:**

```
anyscale/job.py      ~150     recipe/protocol.py   ~60
anyscale/pools.py     ~60     recipe/reward.py     ~90   (Rubric)
ray/fanout.py        ~120     recipe/filter.py     ~80
ray/pool.py           ~90     stats/discrimination.py ~150
                              recipe/search.py    ~120
                              recipe/rest.py      ~130
                              recipe/advantage.py  ~50
                                            total ~1,100 lines
```

~1,100 against 27,640. Add a CI check that asserts it; a budget nobody measures
is a wish.

### `Mol-1` — everything that knows about Mol-1

```
mol/design/
  __init__.py       check_config() preflight -- BUILT (Task 1).
  blank.py          the RUNTIME blanker: trim a chosen CDR window to
                    N CA C O CB, rename to UNK, return the design mask and the
                    identities just erased. Replaces the old data-prep path;
                    see "How the blanks are chosen" below.
  residue.py        the five-atom layout and assert_uniform() -- a varying atom
                    count is what leaks identity (14 atoms can only be TRP).
  sequence_head.py  LayerNorm + zero-init Linear(c_s [+ c_geom] -> 20),
                    cross-entropy over designed positions only. ~8.5k params.
  geometry.py       SE(3)-invariant per-residue features (burial, kNN
                    neighbour directions, CB direction) in the local backbone
                    frame, for the coordinate-reading head variant.
  native_sequence.py  `<name>.native.json` sidecar: the true residue at each
                    designed position, since the prepared CIF no longer holds it.
  epitope.py        NEW — see "the conditioning gap" below.
  cdr_tasks.py      the mixed-task selector (loop_design / loop_fold / full_fold).
  sequence/         swappable stage 2 (ProteinMPNN / AntiFold / the head itself),
                    torch-free interface so it crosses a process boundary.
mol/model/lora.py   LoRA by forward hooks.
mol/runner/
  generate.py       inpainting sampler: pin non-designed atoms at the current
                    noise level, joint SE(3) augmentation of sample+reference.
  rest_adapter.py   implements dfutils.recipe.protocol for Mol-1.
scripts/prepare_design_data.py   fallback only -- the runtime blanker
                                 (mol/design/blank.py) is the live path
config/anyscale/*.yaml   thin — they call dfutils.anyscale
```

**Why LoRA and not full fine-tuning.** 18k antibody instances against 577M
parameters; full FT at crop 512 does not fit a 40 GB card; and ReST wants a
cheap artifact per round. Rank 16 attention-only is 5.06M trainable (0.88%,
340 modules) and ~20 MB per round instead of 2.4 GB.

**Three measured LoRA traps to carry over, each of which has already cost a
cluster-hour:**

1. Use **forward hooks, not module wrapping.** Wrapping an `nn.Linear`
   renames every key beneath it and breaks the released checkpoint's strict
   load (`mol/config/base.py:47` sets `load_strict: True`).
2. **Three modules must never be adapted** because a fused kernel reads
   `.weight` directly and the hook never fires: `tri_mul_in`/`tri_mul_out`
   (`mol/model/triangular/triangular.py:494-502`,
   `flashpairformer.py:88-95`) and `linear_nobias_z`, folded into a 1×1 conv
   (`mol/model/modules/transformer.py:152-162`). The triangle pair are worse
   than inert — the non-fused fallback at `triangular.py:530` *does* call the
   module, so one adapter would behave differently depending on
   `--triangle_multiplicative`. `inject()` must refuse them loudly, and
   `unused_adapters()` is the empirical backstop.
3. **`mark_only_lora_trainable` must not freeze the new heads**, and
   `--ema_mutable_param_keywords` must name them. Both failures are silent:
   the head stays at zero init, emits uniform logits, and `sequence_loss`
   sits at exactly `ln(20) = 2.9957` forever. Evaluation reads the EMA copy,
   so the EMA version of this bug is invisible in training curves.
4. **Adapter LR 3e-4, not 1e-3.** Measured at 1e-3 (xid 284), the effective
   delta `(α/r)·BA` exceeded the weight it modifies on 14 of 445 matrices,
   peaking at **18×** on `atom_transformer.blocks.1` — that is replacement,
   not adaptation. Capacity was never the bottleneck: loss weight 4×,
   distogram weight 8×, rank 3.4× and a full 577M fine-tune all landed within
   1.93–2.41 on the same metric.

---

## Conditioning: decided

You chose the mixed CDR schedule, mirroring BoltzGen's `ABSelector`: ~20%
`ab_full_fold`, ~20% `ab_loop_fold`, ~60% `ab_loop_design`. That recipe's own
config comment says **epitope conditioning is the primary signal for antibody
design**, and it puts a binding mark on **30%** of samples.

> **Corrected 2026-12-07, against the installed source.** This paragraph
> previously read "65% of samples (`specify_binding 0.5`,
> `specify_binding_not_binding 0.1`, `specify_not_binding 0.05`)". Those
> numbers are not in boltzgen. The only defaults in the tree are
> `BindingTypeSampler.__init__` (`src/boltzgen/data/select/protein.py:100-103`):
> `specify_binding 0.15 / specify_not_binding 0.075 /
> specify_binding_not_binding 0.075 / **specify_none 0.70**`, and no shipped
> training YAML overrides `binding_site_probs` — all four
> (`boltzgen.yaml`, `boltzgen_small.yaml`, `boltzgen.no_distillation.yaml`,
> `inverse_folding.yaml`) set only the `specify_binding_sites` boolean. So
> the conditioned share is 30%, which matches the `pocket_conditioned_prop=0.3`
> this plan already quotes for Boltz-1 rather than contradicting it.

**Mol-1 has no channel to put that mark in.** Confirmed absent: `design_mask`,
`structure_group`, `binding_type`, `contact_conditioning`,
`token_distance_mask`, `design_ss_mask`. `find_pocket` and
`get_lig_pocket_mask` are evaluation/permutation machinery, not model inputs.
The README's "Mol-1-constraint" pocket-conditioned variant is not in this
repository.

Without it, the model is trained to design CDRs but can never be *told where
to bind* — which removes the thing an antibody campaign is actually for, and
guarantees the Stage-0 wrong-epitope rate stays where BoltzGen measured it
(84%).

**Recommendation: add it, as an additive zero-init embedding on `s_inputs`.**
Do *not* widen `c_s_inputs` from 449 — that breaks strict loading of the input
embedder. Instead follow the pattern `design_sequence_head` already
establishes: a new module, constructed only when enabled, zero-initialised,
whose output is *added*:

```
mol/design/epitope.py
  EpitopeEmbedder(c_s_inputs, c_z)
    single: Linear(3 -> 449)    one-hot {binding, not-binding, unspecified}
                                ADDED TO s_inputs, not s_init
    pair:   Linear(1 -> c_z)    design-token x marked-token indicator
  both zero-initialised -> exact no-op at construction, so the released
  checkpoint still loads and a disabled run is bit-identical.
```

**Why `s_inputs` and not `s_init` — corrected 2026-12-07.** `DiffusionConditioning`
takes **both** representations and concatenates them:
`LinearNoBias(in_features=self.c_s + self.c_s_inputs)`
(`mol/model/modules/diffusion.py:75-77`). So `s_inputs` is handed to the
diffusion module **raw**, bypassing the trunk entirely.

| | added to `s_init` | added to `s_inputs` |
|---|---|---|
| trunk sees it | yes | yes — `s_init = LinearNoBias(s_inputs)` |
| sequence head sees it | yes, via `s` | yes, via `s` |
| **diffusion sees it** | only trunk-filtered | **filtered AND raw** |
| new params | `Linear(k, 384)` | `Linear(k, 449)` |

One injection, both routes, for 65 extra parameters per category. And
`s_inputs` is a plain `torch.cat([a, restype, profile, deletion_mean])`
(`embedders.py:96-104`), so the three non-`a` members are already raw
passthroughs — a new channel is a natural fourth member of that family.

It reaches atom level too: `transformer.py:859` gates `linear_no_bias_s` on
`has_coords`, true only for the diffusion module's copy of
`AtomAttentionEncoder`, and that projection broadcasts token conditioning onto
every atom. See `docs/sft/design_mask_injection.html`.

Roughly 1,500 parameters. Trained alongside the LoRA adapters and the sequence
head. Gated by `configs.design_epitope.enable`, default False.

**Decided (2026-12-01): both channels go in**, as Stage 1b — the epitope mark
*and* the structure-group channel. Stage 0 settled it: no verifier can catch a
wrong-epitope design after the fact, so the generator has to be aimed. The
structure-group channel came out of the scaffold exploration: it is what says
"the framework's internal geometry is given, the antigen's is given, but the
docking pose between them is free", and Mol-1 has no way to express that
today.

---

## Stage 0 — Verifier audit: within-group discrimination — **DONE, FAILED**

The question: *within one target's group of candidate designs, does any
verifier rank them correctly?* A group-relative optimiser only ever sees
differences inside a group, so if the reward carries no within-group signal
the advantage vector is noise with a sign.

Run with `nbs/verifier_audit.ipynb` (no GPU — labels are computed on CPU from
structures; everything else reads CSVs a design campaign already wrote).

**Result — 33 targets, 3,300 BoltzGen designs, 31 evaluable groups.**

Best within-target Spearman against the ground-truth label: **0.053 ± 0.039**
(`min_interaction_pae`). All 19 candidates — ipTM, pTM, PAE, scRMSD, ΔSASA,
PLIP, and the campaign's own `quality_score` (0.037) — fall between 0.00 and
0.07, against a gate of 0.30.

| control | rho |
|---|---|
| `epi_recall` — second view of the label (positive) | **+0.964** |
| gaussian noise (negative) | +0.004 |
| `refold_epi_jaccard` — same design, refolded pose (diagnostic) | **+0.089** |

The controls say the harness, not the metrics, is sound.

**Confirmed independently on a second system.** The `mol1_debugging_00000298`
RLVR run (8ULU, fixed antibody scaffold, BoltzGen policy, Mol-1 as verifier,
reward = `design_to_target_iptm`) gives:

- pooled over 70 scored designs: rho **+0.271**, CI [+0.014, +0.494]
- **within-step — the only thing GRPO sees: rho −0.030**

The pooled figure is an artifact. The five step-means of reward and truth
correlate at **+0.90** and the reward's ICC across steps is 0.307, so when a
batch happens to be good both rise together; GRPO centres exactly that away.

**The mechanism, now seen twice.** Design-pose epitope vs refold-pose epitope:
**+0.070** (p = 0.56) on 8ULU, +0.089 on the de novo set. The refolder does
not put the binder where the design put it, so every refold-derived score is
describing a different complex.

**Also upstream of the verifier:** on 8ULU, scRMSD mean **6.1 Å**, zero designs
under 2 Å, and scRMSD's within-step correlation with epitope agreement is
**+0.317** — the opposite direction to its intended use as a designability
gate.

**One good-news finding.** A fixed antibody scaffold materially improves the
*generator*: mean epitope Jaccard 0.426 vs 0.320 de novo, and designs with
zero epitope overlap fall from 24% to **4.2%**.

**Consequences.** Stage 4b (GRPO) is cancelled on current evidence. Stage 4a
(DRaFT-K) inherits the same problem — direct backprop reaches a bad reward's
blind spots *faster*. Stages 1–3 are unaffected: they need the verifier only
as a global filter, where enrichment is 1.40 at the 90th percentile.

**The cheapest experiment that could reopen RL** (~50 GPU-h, data already on
disk): re-score the existing designs with a *pose-constrained* refold — the
design pose as template, or the epitope restrained — plus pose-direct physics
terms (Rosetta interface energy, ΔSASA and PLIP on the generated pose rather
than the refolded one). If that clears rho ≈ 0.3 within-group, ReST reopens.



**Task 0d — Audit of the design-pose result. ✅ DONE (2026-12-08). The 0.2396
is withdrawn.**
*Found while building Task 0c: `pose_metrics` has an input-contamination
exposure, and checking it turned up a larger problem in the label.*

### The contamination, which turned out not to matter

`pose_metrics._load` keeps every heavy amino-acid atom. In the rlvr corpus
**~4% sit at exactly (0, 0, 0)** — unresolved atoms written rather than
omitted. Measured over 40 designs: present in **40 of 40**, **100% side-chain**
(no backbone atom is ever parked, so no residue is lost and no chain breaks
arise), always on the **binder** side, and — the part that makes them harmful
— the origin lies **0.4–3.0 Å from a real target atom in every design**. The
complex is centred near the origin, so a parked binder atom sits inside the
target and reads as an interface contact.

The effect on the metric *values* is large:

| metric | median change when parked atoms are dropped |
|---|---|
| `n_contact_pairs_design` | **−95.7%** |
| `delta_sasa_design` | −82.3% |
| `n_contacts_design` | −81.1% |
| `n_interface_res_binder` | −57.5% |
| `n_interface_res_target` | −15.0% |

**The effect on the within-target *ranking* is not.** Recomputed over all
3,300 designs through an identical code path with only `_load` swapped:
`n_interface_res_target` goes 0.2396 → **0.2404** (+0.0008). Contamination
that is roughly monotone within a target cancels in a rank correlation.
Several metrics *improve* once it is removed — `n_contact_pairs_design`
0.1092 → **0.2428**, `n_contacts_design` 0.1698 → 0.2362, `delta_sasa_design`
0.2000 → **0.2508**, which is the best cleaned metric. `contact_density_design`
collapses to **0.0202**, having been an artifact of inflated contact counts.

So the input defect is real and worth fixing, and it is **not** why the number
was wrong.

### The reason the number was wrong: the label

The run measured against **`TRUTH = "epi_recall"`**. The audit declares
`LABEL = "epi_jaccard"` (`nbs/verifier_audit.ipynb`), which is the label
Stage 0's headline 0.053 was measured against. The two are not
interchangeable, and the difference is not cosmetic:

```
n_interface_res_target   vs epi_recall    0.2396      <- what was reported
n_interface_res_target   vs epi_jaccard   0.1144      <- the declared label
```

**`epi_recall` rewards interface size, and `n_interface_res_target` is an
interface-size measure.** Measured within target:

| path | ρ |
|---|---|
| `n_interface_res_target` ↔ `n_epitope_design` (the design's epitope size) | **+0.8217 ± 0.0161** |
| `n_epitope_design` ↔ `epi_recall` | **+0.2774 ± 0.0627** |
| `n_epitope_design` ↔ `epi_jaccard` | +0.1306 ± 0.0648 |

Recall is `|contacted ∩ native| / |native|`, so contacting *more* of the
target raises it with no requirement to contact the *right* part. Jaccard puts
the false positives in the denominator and penalises exactly that. A metric
that is 0.82-correlated with "how big is the interface" therefore scores well
against recall almost mechanically — the two paths above account for
essentially all of 0.2396.

**Corrected conclusion.** Design-pose geometry against the declared label is
**0.1144 raw / 0.1218 cleaned** on `n_interface_res_target`, and **0.1378**
on the best cleaned metric. That is nearer Stage 0's 0.053 than the 0.30
gate — the "4.5× Stage 0" claim does not survive. Scoring the design pose
rather than a refold is still the right move and still helps; it helps about
half as much as reported, and Stages 3/4 stay closed.

**Rule going forward:** a discrimination number is quoted with its label. The
harness here reproduces 0.2396 exactly when given `epi_recall`, so nothing was
miscomputed — the number answered a different question than the one the audit
asks, and the label was not carried alongside the figure.

**Task 0c — Physics terms on the design pose. ✅ DONE, FAILED (2026-12-08)**
*Priority 2. The other half of the "cheapest experiment" above: Task 0b
scored the design pose with geometry alone and reached ρ ≈ 0.24 against a
0.30 gate. These are the terms the plan named and that number is missing.*

**Built: `protein/structure_processing/rosetta_metrics.py`** —
`rosetta_interface_metrics(cif, binder_chains, target_chains)` via
`InterfaceAnalyzerMover`, returning nine terms: `dG_separated`,
`dG_per_buried_sasa`, `dSASA`, `sc_value`, `hbond_count`,
`delta_unsat_hbonds`, `packstat`, `nres_interface`, `total_score`. All-None
on failure, the same contract `pose_metrics` and `interface.epitope` follow,
so a design that cannot be scored keeps its row and the group indices stay
aligned.

*`set_pack_separated(True)` is the reason to use the mover rather than a bare
score difference:* it repacks the separated state, so `dG` is a binding energy
rather than a strain measurement dominated by whichever side had the worse
rotamers. Computing it by hand is the classic way to get a quantity that
correlates with chain length instead of with binding.

**Three defects found while building it, in the order they surfaced:**

1. **Atoms parked at the origin break the pose load.** ~4% of heavy atoms in
   the rlvr corpus sit at exactly (0, 0, 0) — unresolved atoms written rather
   than omitted. Rosetta builds a residue frame from three of its atoms, so
   two coincident ones raise `Cannot create normalized xyzVector from vector
   of length() zero` and the whole file fails. `_pose_from_cif` drops them,
   and drops a residue whole once a *backbone* atom is parked, since Rosetta
   cannot be handed a partial residue.
2. **`InterfaceAnalyzerMover("BC_A")` no longer exists** in Rosetta 2026.29.
   The surviving overload takes a `DockingPartners`, built by the static
   `DockingPartners.docking_partners_from_string`.
3. **`get_all_data()` does not expose `dG_separated` / `dSASA_int` /
   `nres_int`.** The real names are `dG`, `dSASA`, `interface_nres`, and they
   are `vector1<Real>` of length 3 — `[both sides, side 1, side 2]` — so the
   total is element **1**, not the vector. Reading the vector as a float
   silently yields `None`, which is how the scorer returned an all-None row
   while looking like it had merely failed to load the file.

Each of the three, alone, produces all-None. Two were masked by this module's
own `except: return _empty()` — the same swallow-the-exception anti-pattern
that hid the invalid-permutation bug in `chain_permutation.run`. **A contract
that converts every failure into a well-formed empty row needs a debug path
that does not**, and that is a lesson for `pose_metrics` too.

**Read `dG` as clash-weighted, not as binding energy.** These are raw
generated poses with no relaxation. Measured on one: `fa_rep` **+3410**
against `fa_atr` −3228, giving `dG_separated` **+1318** where a real interface
is tens of REU negative. `pack_input=True` repacks side chains and brings it
to **+567** — better, and still positive, because the backbone itself clashes.
A coordinate-constrained `FastRelax` at one repeat exceeds **two minutes** per
pose on this box, i.e. ~20 h for 3,300 designs against ~1 h unrelaxed, so it
is not affordable for a priority-2 diagnostic. The geometric terms
(`sc_value`, `dSASA`, `packstat`) are far less clash-sensitive and are the
ones to trust first. Ranking may survive regardless — a clashing design *is* a
bad design, and ranking is the only property a group-relative verifier needs.

### Result: the gate is not cleared, and not nearly

All 3,300 designs scored, 33 targets, 31 evaluable groups. Within-target
Spearman, primary label `epi_jaccard`:

| term | vs `epi_jaccard` | vs `epi_recall` |
|---|---|---|
| `delta_unsat_hbonds` | **+0.1274 ± 0.0591** | +0.1986 ± 0.0557 |
| `nres_interface` | +0.1074 ± 0.0691 | +0.2069 ± 0.0677 |
| `dSASA` | +0.1016 ± 0.0696 | +0.1977 ± 0.0700 |
| `dG_separated` | +0.0835 ± 0.0362 | +0.1073 ± 0.0369 |
| `hbond_count` | +0.0824 ± 0.0521 | +0.1075 ± 0.0519 |
| `dG_per_buried_sasa` | +0.0649 ± 0.0332 | +0.0759 ± 0.0342 |
| `total_score` | +0.0471 ± 0.0357 | +0.0552 ± 0.0325 |
| `packstat` | +0.0216 ± 0.0265 | +0.0239 ± 0.0253 |
| `sc_value` | +0.0186 ± 0.0296 | +0.0240 ± 0.0310 |

**Nothing reaches 0.30, against either label.** Best is 0.127, which is below
the 0.138 the cheap geometric scorer already gives (`delta_sasa_design`,
cleaned) — so the physics half adds nothing on top of geometry.

**And the prediction in this task's own caveat was wrong.** I expected the
geometric terms (`sc_value`, `packstat`) to be the trustworthy ones because
they are least clash-sensitive. They are the **worst two**, at +0.019 and
+0.022 — indistinguishable from zero. The terms that score best are
`nres_interface`, `dSASA` and `delta_unsat_hbonds`, all of which scale with
interface SIZE — the same confound Task 0d identified behind the withdrawn
0.2396. The pattern is consistent across the whole stack: what little signal
exists is a size effect, not a placement one.

**Consequence.** Priority 2 is answered and it is a negative. Pose-direct
physics was the cheapest remaining shot at reopening Stages 3/4, and it
misses by more than a factor of two. Stages 3/4 stay closed. PLIP is not
worth installing on this evidence — it measures the same interface contacts
`delta_unsat_hbonds` and `hbond_count` already cover, both of which are here.

*Unrelaxed caveat stands and does not rescue it: a constrained `FastRelax`
is ~20 h for the corpus against ~2 h unrelaxed, and the terms least affected
by clash are precisely the ones that scored zero.*

---

## Stage 1 — SFT

Decisions taken: **native CDR redesign** (not scaffold grafting), and the
**epitope + structure-group** conditioning channels — but added in a later
slice, because the first slice should be as small as possible.

### What "the task" is

SFT means supervised fine-tuning: you show the model thousands of worked
examples with the right answer attached, and nudge its weights until it
produces those answers. So the whole design of Stage 1 reduces to one
question — *what is one worked example?*

**One example is a fill-in-the-blank antibody.**

Take a real antibody–antigen complex from the PDB. Erase the CDR loops — the
six short stretches that do the actual binding. Erasing means two things:

* the residue's **name** is replaced by `UNK`, the standard "unknown amino
  acid", so the model is not told what it was;
* the residue keeps only **five atoms** — `N, CA, C, O, CB` — the backbone
  skeleton every amino acid shares, so the atom count gives nothing away.

The true identities go into a separate **answer key** file next to the
structure. The model never sees the key; the loss function does.

Worked example, real data already on disk
(`/mnt/shared_storage/.cache/mol1/design_data_v3/1ADQ.native.json`):

```
Heavy chain, CDR-H1 at positions 26-32 : GLY PHE THR PHE ASP ASP TYR
             CDR-H2 at positions 52-56 : TRP ASN THR GLY THR
             CDR-H3 at positions 95-102: THR ARG SER TYR VAL PHE HIS TYR
(plus the three light-chain CDRs) -> 20+ blanks in this one structure
```

**What the model is shown:** the antigen, the antibody framework with its real
sequence, and ~20 anonymous backbone stubs where the CDRs belong.

**What the model must produce, and how it is graded:**

| output | loss | status |
|---|---|---|
| 3D coordinates for every atom, blanks included | Mol-1's existing diffusion loss vs the true structure | **already works** — this is just folding |
| which of the 20 amino acids belongs at each blank | **new** cross-entropy vs the answer key | the one thing being added |

That is the entire task. Everything below is plumbing to make those two
gradients flow, and guardrails so neither can cheat the other.

**Why the sequence loss must not touch the coordinates.** The head reads
`coordinate_mini`, which Mol-1 has **already detached**. So the identity
objective can shape the trunk, but has no gradient path into the diffusion
module — it cannot move atoms to make naming easier. This is not caution, it
is a measured result: the earlier codebook approach let identity live in atom
placement and paid **28% of sequence recovery** and a **5× worse backbone**
(6.24 Å vs 1.21 Å) for it. Grade the letter and the place with separate
currencies.

### A naming rule worth knowing before you add a loss

In `loss.weight`, an **`alpha_` prefix means the coefficient comes from the
AlphaFold-3 paper** — `alpha_confidence` 1e-4, `alpha_diffusion` 4.0 and
`alpha_distogram` 3e-2 are AF3 SI §5.4 verbatim, as are `alpha_bond` and
`alpha_pae`. A weight Mol-1 adds of its own does **not** take the prefix:
`smooth_lddt` is the existing precedent, and `mol/model/loss.py:1478` says why
— *"Different from AF3 appendix eq(6), where smooth_lddt has no weight."*
Elsewhere in the loss tree Mol-1's own weights use `weight_*` (`weight_mse`,
`weight_dna`, `weight_ligand`).

The sequence-classifier weight is therefore **`loss.weight.design_sequence`**,
not `alpha_sequence`. It was `alpha_sequence` on `rilango/mol1_gen` and that
was wrong — it claims a provenance that does not exist, and a reader
cross-referencing the AF3 SI would go looking for an α_sequence that is not
there.

### How the blanks are chosen: at RUNTIME, not in data prep

**Decided 2026-12-01.** The earlier sketch pre-blanked CDRs into the files on
disk (`design_data_v3`). That is wrong for three reasons, and fixing it makes
Stage 1 *smaller*, not bigger.

Why pre-blanking looked necessary, and why it is not: Mol-1's parser builds a
residue's atoms from its *name*, so a five-atom `UNK` seemed to have to exist
in the CIF. But the featuriser does **not** re-consult the CCD —
`get_reference_features` (`featurizer.py:400-440`) reads `ref_pos`,
`ref_mask`, `ref_element`, `ref_charge` straight off annotations already baked
onto the `AtomArray` at parse time. So after the pickle is loaded we can trim
atoms and rename residues freely; nothing looks the residue up again.

What pre-blanking costs:

* **Every epoch sees identical blanks.** `design_data_v3` has all six CDRs
  blanked in every structure, always (median 60 blanked residues, min 40). So
  the `full_fold 0.2 / loop_fold 0.2 / loop_design 0.6` schedule has nothing
  to draw on — there is no intact CDR to fold and no window to vary. The old
  Task 11 was **incompatible with the old Task 2**.
* **It needs an answer key on the side**, with its own file format, its own
  attachment hook, and its own silent failure (matching `chain_id` instead of
  `auth_asym_id` annotates zero atoms and trains every structure as ordinary
  folding — observed on 1ADQ).
* **It needs the design mask inferred back** from `restype == UNK`, which
  misfires on ligands (the featuriser encodes every ligand atom as "unknown
  amino acid", one token per atom).

Doing it at runtime deletes all three. The native residue is still in the
record, so the answer key *is* the thing we just overwrote; and the blanker
returns the design mask directly, so nothing has to infer it.

**All three task modes then come from one ordinary dataset:**

| mode | what the blanker does |
|---|---|
| `ab_full_fold` (20%) | blank nothing — plain folding, the prior-erosion guard |
| `ab_loop_fold` (20%) | blank nothing, withhold structure conditioning for the window (needs Stage 1b) |
| `ab_loop_design` (60%) | blank the window |

No second dataset, no mixing weights, no `design_data_v3`. Keep that directory
only as a cross-check that the two paths agree.

### Revised ordering — 2026-12-07

Two audits changed the priority of what is left. Recorded here so the order
below is not read as the original one.

**Finding A — the model cannot be aimed.** `design_mask` is in the feature
dict but no module reads it (`featurizer.py:357` writes it; grep finds no
consumer in `mol/model/`). The network learns the design region only from
`restype = UNK`, which is overloaded with unresolved residues, untypeable
residues and every ligand atom. There is no epitope channel at all.

**Finding B — Stage 0 failed, and selection is the real bottleneck.** Best
within-target Spearman 0.053 against a gate of 0.30, over 19 metrics, 33
targets, 3,300 designs; confirmed within-step at −0.030 on a second system.
Global filtering still works (enrichment 1.40 at p90). A better generator
does not fix an absent discriminator.

**Therefore:**

| priority | task | why it moved |
|---|---|---|
| ~~**1**~~ | ~~**Task 8a + 8** — design-mask and epitope channels~~ | **✅ BOTH DONE 2026-12-07.** 898 + 1,347 = 2,245 parameters, both zero-init and additive, both bit-exact no-ops when disabled. Neither is trained yet. |
| ~~**2**~~ | ~~The 50 GPU-h verifier experiment~~ | **RUN 2026-12-07, and it cost 5 CPU-minutes rather than 50 GPU-h** — scoring the design pose needs no refold. Reported then as ρ **0.2396 ± 0.0601** on `n_interface_res_target`. **That figure is withdrawn — see Task 0d.** It was measured against `epi_recall`, not the `epi_jaccard` the audit declares, and `n_interface_res_target` correlates with epitope *size* at ρ 0.82 while `epi_recall` rewards size at ρ 0.28 — so it is mostly a size confound. Against `epi_jaccard` the same metric gives **0.1144**. Stages 3/4 stay closed either way. |
| ~~**1**~~ | ~~**Train the channels** — Stage 1c Task 12, the full run with both channels on~~ | **✅ DONE 2026-12-11.** The channels are trained and the geometric codebook learns: xid 460 (protenix, `task_mode=generate`, 4 workers) took `codebook/recovery` **0.0025 → 0.530** and `undecodable` **0.952 → 0.114** over 1,700 steps, with `misparked` collapsing 0.541 → 0.0006 — the parking convention is solved, not merely fitted. Zero-init is no longer the open question; **prior erosion is**, and it is instrumented rather than answered (see below). |
| ~~**2**~~ | ~~**Pyrosetta + PLIP on the design pose**~~ | **✅ DONE, NEGATIVE (2026-12-08)** — Task 0c. Best ρ 0.127 against a 0.30 gate, below the 0.138 the cheap geometric scorer already gives. Stages 3/4 stay closed. |
| **1 (now)** | Stage 1e sampler fixes, then Stage 1d outer loop | Zero training; gets indels. Gated on confirming `centre_only=True` does not degrade unconditional folding. |
| 4 | Stage 1c Task 12 — the full 2,000-step run | **Deferred.** Adding conditioning channels afterwards means retraining, so running it now pays twice. The 8-structure test already proved the pipeline (100% recovery). |

Supporting evidence for priority 1, from Stage 0's one good-news result: a
fixed antibody scaffold already improves the generator materially — epitope
Jaccard 0.426 vs 0.320 de novo, zero-overlap designs 24% → **4.2%**.
Constraint helps; explicit conditioning is more constraint.

### Stage 1a — the smallest useful slice: make the model name the blanks

Goal: overfit 8 structures. ~2 GPU-h. Task 1 is done.

**Task 1 — Turn on nothing. ✅ DONE**
Config switches `design_sequence_head`, `lora`, `loss.weight.design_sequence`,
all off (`mol/config/base.py`), plus `mol.design.check_config()` wired into
`MolTrainer.__init__`, which refuses four otherwise-silent misconfigurations.
17 tests; suite 186 → 203, no regressions.

**Task 2 — An antibody dataset that still has its CDRs. ✅ DONE**
*Plain:* ordinary prepared structures — nothing erased — but each CDR residue
tagged with which loop it belongs to, so the runtime blanker knows what it may
erase.
*Why a tag and not a lookup:* identifying CDRs needs ANARCII/Chothia numbering,
which is slow and must not run per sample. `all.csv` already holds
`heavy_cdr_ranges`/`light_cdr_ranges` for 2,506 entries in exactly the
convention the parser wants — 1-based inclusive, counting unresolved residues,
keyed by `label_asym_id`. Do the lookup once at prep time, write the answer in.
*Where:* `mol/design/cdr.py`, called from `scripts/prepare_training_data.py`
behind `--cdr_annotations`. NOT `data_pipeline.py:101` as first sketched —
annotating after `get_data_from_mmcif` returns leaves the core data pipeline
completely untouched, and is safe because adding a per-atom annotation changes
neither atom order nor count.
Two outputs, deliberately different shapes: a per-atom `cdr_group` (0 = not a
CDR, 1–6 = which loop), and a per-structure `antibody_instances` table of
`(antibody_chains, antigen_chains)`. The instance id canNOT be per-atom:
several Fabs routinely bind one antigen chain (7WI0 has three), so each
instance would overwrite the last and all but one would end up with no
antigen. BoltzGen's `Record.antibody_instances` has the same shape for the
same reason.
*Canary:* compare the annotated residues against `all.csv`'s own
`heavy_cdr_sequences` column. (An earlier draft named tezepelumab's +31 shift
here — that is real but it belongs to the **scaffold YAMLs**; 5J13 is not in
`all.csv`, so the check could never have been run as written.)
*Done when:* `cdr_group` spells the sequences `all.csv` names, and every
instance reports **3–6** CDR groups — three, not four, is the floor, because a
VHH has no light chain and a dropped light chain leaves a heavy-only instance
(5V8L is one). Allow two documented exceptions when comparing: modified
residues, which the numbering tool renders `X`, and CDR positions with no
deposited coordinates (9JQR is missing H3 residues 100–101).
*Measured:* 25/25 instances accounted for, zero indexing errors.

**Task 3 — A seeded task schedule, in `dfutils`. ✅ DONE**
*Plain:* the part that decides "fold this one / design these two loops" is
dice-rolling and nothing else — no biology, no torch. It belongs in the shared
library.
*Why reproducible:* with 16 dataloader workers, whichever worker happens to
draw a sample must produce the *same* task for it. Deriving the seed from
`(run_seed, epoch, sample_index)` rather than from worker RNG state makes a run
replayable regardless of `num_workers` or restart point.
*Where:* new `dfutils/sampling/`, ~90 lines, **no dependencies at all** — the
generator is passed in and only duck-typed (`.random()`, `.integers()`,
`.binomial()`), so it composes with whatever the caller already seeded:

```
seeds.py   derive(*parts) -> int   stable SHA-256 of the parts, mod 2**32.
                                   NOT Python hash() -- randomised per process,
                                   so a "reproducible" run would differ between
                                   restarts. Mirrors the precedent already in
                                   mol/runner/train.py:166-177.
tasks.py   TaskSchedule(modes={"full_fold":0.2,"loop_fold":0.2,"loop_design":0.6})
             .draw(rng) -> str
           contiguous_window(rng, n_groups, rate) -> list[int]
             size = 1 + Binomial(n-1, rate), contiguous with WRAP-AROUND.
             rate=0 -> exactly one loop; rate=1 -> all of them.
```
*Done when:* same seed gives the same mode and window across processes; mode
frequencies match the weights over 10k draws; `rate=0` always returns one
group and `rate=1` always returns all; windows wrap.

**Task 4 — The runtime blanker. ✅ DONE**
*Plain:* given a loaded structure and a drawn task, erase part of the chosen
CDR loops — drop every atom past `N CA C O`, rename the residue to `UNK` — and
hand back both the design mask and the identities just erased.
*Why four atoms and not five:* the first sketch said `N CA C O CB`, which is
wrong. The layout has to be a prefix of **every** residue's atom order, and
`RES_ATOMS_DICT["GLY"][4]` is `OXT`, not `CB` — glycine has no CB. Keeping
five would give glycine a different atom set from everything else, and
glycine is 10.9% of CDR residues, so the count would name it outright. Four
is the longest common prefix. The consequence is that the distogram
representative, which is CB for a standard residue and is keyed on the atom
*name*, has to be moved to CA — already the convention for glycine.
*Where:* new `mol/design/blank.py`, called in
`mol/data/pipeline/dataset.py:~522`, immediately **before** `self.crop(...)` so
cropping sees a consistent pair of arrays.
*Reuse:* `CropData.select_by_token_indices` (`mol/utils/cropping.py:547-587`)
already rebases `token.atom_indices` and `token.centre_atom_index` after
slicing an atom array. The blanker is its sibling — same rebasing, but
trimming atoms *within* a token instead of dropping whole tokens. Copy the
loop at `cropping.py:569-579`; do not re-tokenise.
*Safe to mutate:* `get_data_bioassembly` (`data_pipeline.py:132-153`) loads
from the pickle on every call with no cache, so in-place edits cannot leak
between samples. **If a cache is ever added there, this becomes a corruption
bug** — assert or deepcopy.
*Drop the other Fabs.* A crystal often holds several Fabs on one antigen
(5 of 40 prepared structures; 7WI0 has three). One training sample is ONE
design task, so the blanker picks a single instance from
``bioassembly[INSTANCES_KEY]`` (seeded) and **removes the other instances'
chains from the system** -- the same atom-slicing it already does for the
blanking itself. Keep everything else: glycans, ions, the antigen's other
partners are real context that will be there at inference too.
Three reasons, in order of weight:
  1. **It matches inference.** At design time there is one antigen and one
     scaffold. Training on "design CDRs given that two other antibodies are
     already bound" is a conditional you will never query.
  2. **It corrupts the epitope objective.** A second Fab occupies antigen
     surface, so the epitope being taught is partly an artefact of which
     surface was already taken -- exactly the wrong signal for "bind here".
  3. **It is expensive.** On the affected structures the other Fabs are
     34-51% of all atoms, against a 384-token crop, and the model would have
     to fold them while gaining nothing. (BoltzGen leaves them in with
     ``structure_group = 0``, which is a wart rather than a design.)

*How much of a loop goes, at constant loop length.* **Decided 2026-12-01.**
The window says *which* loops; a second, independent draw says *how much* of
them. A 15-residue CDR-H3 may be asked for 4 residues or for all 15 — but it
is 15 residues long either way. An unmasked CDR residue keeps its name, its
side chain and its coordinates, and becomes context.
`dfutils.sampling.masked_subset(rng, n, full_prob=0.5, ratio_min=0.15)`:
with probability `full_prob` the whole window goes, otherwise a ratio drawn
uniformly from `[ratio_min, 1]` of its residues does, chosen without
replacement. Config knobs `design.mask_full_prob` / `design.mask_ratio_min`.
Three reasons:
  1. **100% is the inference condition**, so it keeps the majority of the
     mass — measured 53% of draws on real 1ADQ data.
  2. **Partial masking is what makes iterative decoding possible.** This is
     MaskGIT's and discrete diffusion's mask-ratio schedule: a model trained
     only at 100% has never seen a half-filled loop, so it cannot refine one.
  3. **It is a curriculum for free.** Two of fifteen is an easy example and
     fifteen of fifteen is the hard one, from the same structure.
*Not* a fixed small fraction: that would teach the model to lean on flanking
CDR residues that are absent exactly when it matters.
*Measured on 1ADQ* (CDR lengths 7/6/14/11/7/11), 400 draws: every loop keeps
its length, 53% of windows fully blanked, the rest spread evenly over
0.2–0.9 of the window; every blanked residue carries exactly four atoms.

*Returns:* `design_mask` (bool per token) and `restype_clone` (long per token,
−100 where not blanked), both emitted into the **feature** dict, not the label
dict — `label_dict` is rewritten by symmetric permutation
(`mol/model/mol.py:868-876`) and a per-token target there would silently
desynchronise from the coordinates it belongs to.
*Done when:* blanked tokens carry exactly 4 atoms and restype `UNK`;
unblanked tokens are byte-identical to the unblanked run; the chosen loops
keep their length whatever fraction is blanked; `full_fold` is a true no-op;
a ligand is never blanked; the same seed reproduces the same mask.
*Measured:* 24 tests in `tests/test_design_blank.py`, 94 in `dfutils`; Mol-1
suite 254 passed / 14 skipped.

**Task 4b — Design-aware cropping, and pruning the context chains. ✅ DONE**
*Plain:* two separate things the dataloader was getting wrong, both of which
ended with the sequence loss training on nothing.
*What was measured first* (12 prepared structures, 24 sampled batches, crop 256):
  - **61% of blanked residues were cropped away**, and 4 of 13 `loop_design`
    batches reached the loss with nothing blanked at all.
  - **17.9% of every crop was glycan**; one 8ULU batch spent **195 of 256**
    tokens on NAG. Of 2,168 ligand tokens, **1,806 (83%) were more than 8 Å
    from the design site** — pure ballast, and ligands are tokenised per atom.
*The three causes, in order of weight:*
  1. **The cropper knew nothing about CDRs.** It discarded the loops the
     blanker had just erased. This is the real cause.
  2. **The index rows pointed it elsewhere.** `CropData` takes its reference
     chains from the sampled row (`data_pipeline.py:310`); 8ULU has 71 rows
     and most name a glycan. Filtering to rows naming the Fab moved
     zero-design only 17/24 → 16/24, so this is a contributing factor, not
     the cause — worth doing because it halves the glycan tokens and because
     the sampling weight is per row.
  3. **Every chain survived.** The blanker dropped only *annotated* other
     Fabs, so crystallographic copies of the scaffold and distant glycans
     stayed.
*Keep chains within 8 Å of the design site, not "antigen + H + L".* 2.1% of
CDR residues (14 of 652, in 4 of 12 structures) are within 4.5 Å of a glycan
or cofactor — 8ULU has H3/L1/L2 at 2.8 Å of sugar, 3KS0 a HEM at 2.7 Å of H2.
A glycan at the interface excludes volume the loop cannot use, and where it
is part of the epitope the sequence target is unexplainable without it. Rare,
but concentrated in exactly the glycan-shielded viral targets that matter.
*Known limit:* **45 of 63 deposited glycan chains are 1–2 sugars** against a
real N-glycan's 9–14. What is kept is the rigid proximal stub, not the
shield; no claim that a design "avoids the glycan" can rest on it.
*Where:*
  - `protein/structure_processing/interface.py` — `contact_chains`, array-based
    so `protein` gains no biotite dependency.
  - `mol/design/cdr.py` — `ResolvedInstance.context`, resolved once at prep
    time (`CONTEXT_CUTOFF = 8.0`). Subtracts other instances' Fabs (a
    different Fab has a different entity, so only the instance list finds it)
    and same-entity copies of this scaffold (in no instance list, so only the
    entity test finds it — 6B3M has one 3 Å from the site). The antigen gets
    no entity treatment: other protomers form real quaternary epitopes.
  - `mol/design/blank.py` — `keep = antibody | antigen | context`. This
    *subsumes* the old other-Fabs block, which was deleted. A missing
    `context` key means old prepared data and keeps everything.
  - `scripts/prepare_training_data.py` + `mol/data/pipeline/dataset.py` —
    a `design_role` column, filtered to `antibody` when design is enabled.
  - `mol/utils/cropping.py` — `task_token_mask`. Spatial: draw the reference
    inside the window, then set those tokens' distance to -1e6 so the topk
    cannot drop them (-1e6 and not -1 because `noise_break_tie` reaches ~5).
    Contiguous: visit design-holding chains first, **reserve each design
    chain's window span up front**, grow the span to the window, and
    constrain the start to cover it. `CropData` then *asserts* the guarantee.
    The reservation is the part that is easy to miss and was caught only by
    running real data at other seeds: a Fab carries CDRs on BOTH chains, so
    without it the heavy chain takes its full length and the light chain is
    left nothing — `ContiguousCropping dropped 24 of 52 task tokens`.
*Named for the task, not for blanking:* `loop_fold` will mark a window
without erasing it (Stage 1b) and needs the same guarantee.
*Measured after:*

| | before | after |
|---|---|---|
| blanked residues lost to cropping | 61% | **0.0%** |
| `loop_design` batches with nothing blanked | 4/13 | **0/12** |
| zero-design batches | 17/24 | 12/24, exactly the `full_fold`+`loop_fold` share |
| mean design tokens per crop | 5.3 | 15.4 (= the pre-crop mean) |
| mean ligand tokens per crop | 43.3 | 16.0 |

*Verified across seeds, not just the one tuned on:* 100 samples over five
`(seed, epoch)` pairs — 1,586 residues blanked, **1,586 reached the loss**,
zero `loop_design` batches empty.
*Done when:* all of the above, plus the no-op proof — with no
`task_token_mask`, both crop functions are **bit-identical to the
pre-change code over 60 seeds**, recorded as literals in
`tests/test_design_cropping.py` so the claim cannot rot.
*Tests:* 11 in `tests/test_design_cropping.py`, 9 context tests in
`tests/test_design_cdr.py`, 11 more in `tests/test_design_blank.py`
(including the six ABSelector invariants), 7 in `protein`. Suites: Mol-1
**285 passed / 14 skipped**, dfutils 94, protein 36 (one pre-existing
failure, `test_mock_entries_end_to_end` on 9BT5 "no subchain K", unrelated).
*Still open:* a protein chain near the site that is neither an entity copy of
the scaffold nor an annotated instance is kept as context — 8ULU chain B
(153 tokens) is one, and may be an un-annotated second Fab. Detecting it
needs antibody numbering at prep time. Costed at 153 tokens against the
1,057 of ballast removed, so not worth it yet.


**Task 4c — Rebuild the full prepared set. ✅ DONE (2026-12-02)**
*Where:* `/mnt/shared_storage/.cache/mol1/design_train` — 2,255 structures,
612 MB, 41,442 index rows, of which **12,500 over 2,234 structures survive
the `design_role == "antibody"` filter**.
*Scope:* `all.csv` annotates 2,388 entries; the **133 that appear in
`eval.csv` are excluded**, because Stage 0's verifier audit and Stage 1's
Task 13 both measure on them and training would leak. Every remaining entry
had a CIF present.
*Built in 23 chunks of 100 at `-n 4`* (`design_train/build.sh`, skips chunks
that already have a CSV). Two reasons, both hit: `-n 8` OOM-kills a worker on
this 31 GB box during assembly expansion, and joblib turns one SIGKILL into a
dead batch — unchunked, that loses the whole run. 37 minutes, zero chunk
failures. `split` produces extensionless names and the prep script dispatches
on `.txt`; rename the chunks or every one fails instantly.
*New rule found by verifying it:* **instances with no antibody chain are
dropped** (`mol/design/cdr.py`, counted as `AnnotationStats.no_antibody`).
all.csv names a chain the AF3 assembly filters removed, leaving an instance
with an antigen and no antibody. It cannot produce a design task, and
`blank_sample` picks an instance at random — so 3 structures with one good
instance and one empty one would have quietly folded half the time. 24 such
instances; 21 structures lost their only one and now carry none.
*Verified* with `scripts/verify_design_data.py`, which fails on the things
that are otherwise silent — a missing `design_role` column, an all-zero
`cdr_group`, an instance with no CDR groups, the `NotInClusterTxt` fraction,
and a canary comparing annotated residues against `all.csv`:

```
2255 structures, 41442 index rows
design_role     {'other': 19139, 'antibody': 12500, 'antigen': 5533, 'context': 4270}
NotInClusterTxt 0.0%                     <- the 1/cluster_size trap is not armed here
instances       2337 over 2255 structures (21 with none)
CDR groups      {3: 22, 4: 2, 5: 19, 6: 2294}      98.2% have all six
context chains  mean 1.29, max 17
canary          13,924 loops checked, 44 disagree (0.3%)
```

The 0.3% are depositions missing residues from the MIDDLE of a loop — 4KVN
H1 spans 25-31 but only 25, 29, 30, 31 exist — so the canary needs a
*subsequence* test, not a substring one. Not annotation errors.
*End to end on the real dataloader*, 40 samples: 692 residues blanked, **692
reached the loss, 0% lost**, 0/23 `loop_design` batches empty, mean 7.7
ligand tokens per crop (the demo set was 43.3 before Task 4b).
*Suites:* Mol-1 289 passed / 14 skipped, dfutils 94, protein 36 + the
pre-existing 9BT5 `no subchain K` failure.


**Task 4f — Adopt boltzgen's Fv crop. ✅ DONE (2026-12-02), SUPERSEDES TASK 4e**
*Reviewed 2026-12-02 from `DreamFold/boltzgen@pdb-antibody-manifest`, commit
`cc1daa7` "Crop antibody samples to the Fv, centred on the instance's CDRs".*

Their commit message states our problem verbatim: *"A generic spatial crop
anchored on a chain or an interface could land with none of the antibody's
loops in it ... and, in 5 of 179 crops, left one chain of a Fab outside the
512 token budget."* We measured the same thing independently — 61% of blanked
residues cropped away before Task 4b, and 5% of `loop_design` samples still
reaching the loss with zero antigen after it.

*Their four moves:*
  1. **Trim the antibody to its Fv.** `AntibodyInfo.fv_res_range`, written by
     the manifest builder **from the numbering** rather than inferred from
     CDR3, so it is exact, covers a leading tag, and spans both domains of an
     scFv with the linker between them. Measured: 424 -> 229 residues.
  2. **Bank the whole Fv unconditionally** (`initial_crop`): no loop can be
     evicted by the budget.
  3. **Centre on the CDR centroid**, all loops of the instance pooled
     (`centroid_tokens`), using only **resolved** CDR tokens — an unresolved
     token sits at the origin and would drag the centroid off the paratope.
  4. The crop then only decides how much **antigen** comes along, grown
     outward from the paratope.

*The idea worth taking:* `initial_crop` (what is KEPT) is separated from
`centroid_tokens` (where the crop CENTRES), because the Fv's own centre of
mass sits between the two domains rather than at the loops. `MultimerCropper`
defaults the second to the first, so every other caller is unchanged.

*Against our port:*

| | Mol-1 Task 4b (built) | boltzgen branch |
|---|---|---|
| blanked loops survive | yes, distance -1e6 + reference in window | yes, banked |
| **epitope survives** | **no guarantee** (5% lose it entirely) | yes, by construction |
| constant domain | kept, burning budget | dropped, ~half the antibody |
| crop centre | random token in the named chain | CDR centroid, deterministic |

*What Mol-1 needs:*
  - **`fv_res_range` per antibody chain, which we do not have.** `all.csv`
    carries CDR ranges but no Fv boundary. `protein/structure_processing/
    numbering.py` already wraps ANARCII (`number_sequences`, `load_domains`),
    so it is the same prep-time pass that produced the CDR ranges — and it
    would land in `ResolvedInstance` beside `context`.
  - **Separate keep-set from centre-set in `CropData`.** `task_token_mask`
    already gives us "bank these whatever the budget"; it needs a sibling for
    the centre, and `get_spatial_crop_index` needs to pick the reference
    token nearest the CDR centroid instead of at random. Small, on code
    Task 4b already touched.
  - Then **Task 4e is partly closed by construction** -- an antigen is
    always present, though not necessarily the contacted part of it; see
    the narrowing under Task 4f and the fix under Task 8.

*Where our port is ahead:* ABSelector blanks the entire chosen window. It has
no equivalent of `mask_full_prob` / `mask_ratio_min`, so no partial masking
within a loop and no curriculum.

*Three adjacent things on the same branch, not about cropping:*
  - `ce8009c` "Port sampling without replacement, grouped by antibody
    cluster" — bears directly on Task 4d, where our effective sample size is
    25% of rows and 50% of structures.
  - `ab95336` "Never design a modified residue" and `8efdce9` "Withhold
    conditioning from modified residues inside a designed CDR" — our blanker
    has neither guard and will happily blank a modified residue.
  - `1bb8712` "Keep binding-site hotspots on the antigen only" — relevant to
    Stage 1b's epitope channel, before we build it.


### As built

| piece | where | why there |
|---|---|---|
| `fv_spans(domains_df)` -> `{sequence: (first, last)}` | `protein/structure_processing/numbering.py` | protein-domain, beside the ANARCII wrapper that produces the table. Spans every variable domain, so an scFv stays one piece |
| `ResolvedInstance.fv_range` | `mol/design/cdr.py` | per antibody chain, resolved once at prep time, keyed by the chain's entity sequence |
| `--numbering domains.parquet` | `scripts/prepare_training_data.py` | the numbering was **already on disk** at `/mnt/shared_storage/datasets/pdb_antibody/4_numbering/domains.parquet`, 13,331 sequences — no re-run needed |
| Fv trim + `keep_mask` / `centre_mask` | `mol/design/blank.py` | the blanker already slices atoms; this is the same slice |
| `pick_token_nearest_centroid` | `mol/utils/cropping.py` | standalone and tested, mirroring boltzgen's function of the same name |
| `centre_token_mask` on `CropData` | `mol/utils/cropping.py` | keeps "what is kept" separate from "where it centres" |

*Two bugs found by building it, both worth remembering:*
  1. **A flat `-1e6` forced-distance is wrong.** It makes every forced token
     equal, so when the forced set exceeds the budget `topk` falls back to
     index order and keeps an arbitrary slice — 5 of 21 loops survived a crop
     whose forced set was 439 against 256. **Subtract** the offset instead:
     forced tokens still outrank everything else, but among themselves the
     ones nearest the paratope win, so overflow degrades gracefully.
  2. **The paratope pick must short-circuit the interface path.**
     `get_interface_token` indexes by the ROW's reference chains, which no
     longer match once the reference subset is narrowed to the CDRs — it
     raises a shape error rather than returning something wrong.

*Measured on design_demo, 40 samples per crop size:*

```
crop  lost%  empty-antigen  antigen tokens (median)
 256    0.0        0/20                26
 384    0.0        0/20               142
 512    0.0        0/20               195
 768    0.0        0/20               212
```

Blanked loops: **0% lost at every size**, and **zero** samples reach the loss
without an antigen. 102 constant-domain residues trimmed per sample.

> **Narrowed 2026-12-07.** This paragraph read "Task 4e closed by
> construction". It is not, and the gap is the difference between two
> measurements that are easy to confuse: *some antigen survives* (true,
> 0/20 samples lose all of it) and *the contacted residues survive* (false).
> Measured with the epitope marks in hand, **9 of 14 `loop_design` samples
> reach the loss with the whole epitope cropped away** — the antigen tokens
> that survive are simply not the ones the loops touch. Closed properly by
> `crop_mode=paratope+epitope`; see the Task 4e block under Task 8.

*The decision this surfaces:* **crop size, not cropping.** Banking a ~226-token
Fv inside a 256-token crop leaves ~30 tokens for the antigen, which is worse
than the 67 the old code happened to keep. The strategy only pays from 384
up, and the antigen saturates by 512 — which is the budget boltzgen uses.
Stage 1c currently specifies crop 384; that is the floor, not a free choice.


**Task 5 — Add the part that names the amino acid. ✅ DONE**
*Plain:* a small classifier reading Mol-1's per-token representation and
emitting 20 scores. ~8,500 parameters against the model's 577 million.
*The useful trick:* the final layer is zero-initialised, so at step 0 every
amino acid is equally likely and the loss is exactly `ln(20) = 2.9957`. A
first value that is not 2.9957 means miswiring; a value that never *leaves*
it means the head is frozen.
*Where:* `mol/design/sequence_head.py` (port, 241 lines), constructed in
`Mol.__init__` only when enabled — a disabled head must add **no** state-dict
keys. Baseline to preserve: **4,048 keys / 576.8M params**, recorded in
`tests/test_design_config.py`. Loss registered at `mol/model/loss.py:1742`
with `design_sequence`, **not** multiplied by `alpha_diffusion`.
*Grades designed positions only.* Framework identity is an input; scoring the
model for echoing it would reward copying and dilute the gradient by an order
of magnitude.


**Task 5b — The geometric-codebook verdict is downgraded from "dead" to "not
fairly tested". 📋 RE-OPENED (2026-12-08)**
*Rajesh challenged the `rilango/sft_bk` result. Verified against both
codebases; he is right about the conclusion, for a different reason than the
one he gave.*

### What was checked, and what the code says

| claim | verdict |
|---|---|
| BoltzGen fixes designed residues at 14 atoms and decodes type from the codebook | **TRUE** (`featurizer.py:1049-1051`, gated on `design_mask`) |
| BoltzGen is fixed-length generally | **FALSE** — `atom_num = token["atom_num"]` for every non-designed token. The 14 is design-only. |
| Mol-1 is variable-length per residue type | **TRUE** in general (CCD-driven), but the current design path already truncates blanked residues to a uniform 4 (`blank.py:91`, `N CA C O`). |
| "the diffusion modules are very different" | **NOT SUPPORTED.** Both are flat per-atom: BoltzGen `Float['b m 3']` (`diffusion.py:165`), Mol-1 `[..., N_atom, 3]`. Neither module has a per-token atom axis. The 14 is a *featurizer* convention — the decoder's `.view(-1, 14, 3)` works only because featurization guaranteed that stride. So `sft_bk` picked the same integration point BoltzGen uses. |

### The real difference, and why it is fatal

**BoltzGen's 14 slots are the TRUE residue's real atoms plus parked fakes.**
`real_atoms = structure.atoms[atom_idx : atom_idx + atom_num]` then
`fake_atoms = possible_fake_atoms[token["atom_num"] : atom_num]`
(`featurizer.py:1087-1090`).

**`sft_bk`'s 14 slots are UNK's six generic atoms (`N CA C O CB CG`) plus
eight virtual slots** carrying their own element token `UNK_ELEM_119`
(`design_residue.py:BASE_ATOMS`, `VIRTUAL_ATOM_NAMES`). Its masker docstring
states the divergence and frames it as a simplification: *"BoltzGen's
`BoltzMasker` blanks 15 feature keys and copies 50 more through an allow-list,
because there a designed residue is still represented as its native residue
right up until the mask is applied. Here the representation does that work
instead."*

That one substitution destroys the signal the scheme runs on. Because
`real + nN + nO = 14`, the decoder's count of slots **far** from the backbone
*is the real side-chain atom count*. Identity therefore decomposes as
**side-chain size first, N/O parking only as a tiebreak within a size class**:

```
side chain  0:  GLY(0,10)                                    <- unique
side chain  2:  SER(8,0)   CYS(0,8)                           min L1 = 16
side chain  4:  MET(6,0) LEU(4,2) ASP(2,4) ASN(1,5) ILE(0,6)  min L1 =  2
side chain  6:  HIS(0,4)                                      <- unique
side chain  8:  TYR(0,2)                                      <- unique
side chain 10:  TRP(0,0)                                      <- unique
```

Four of the ten size classes are unique outright — no parking decision at all.
Within a class, `nN + nO = 14 - real` is a known total, so only the balance is
free, and the minimum L1 distance is 2-18 rather than 1. **The global
minimum-distance-1 pairs (GLY↔ALA, ALA↔CYS) sit ACROSS size classes, which
requires misplacing a real side-chain atom onto the backbone — a ~1.5 A error,
not a 0.5 A one.** An earlier note here called the code "zero error
correction"; that is true of `sft_bk`'s variant and false of BoltzGen's.

So BoltzGen's scheme rides on what a folding checkpoint is already excellent
at — placing real side-chain atoms — and asks the diffusion module for only a
small residual decision. `sft_bk` removed the side chain entirely, which puts
**the whole identity burden on the N/O parking** with no chemical grounding.
That is exactly the measured collapse: 87.9% of surplus-slot label mass on O,
and on xid 284 **77.6% of should-be-N slots inside O's capture zone, 0.0% the
other way** (`design_decode_loss.py`).

### Consequence

The 28% recovery loss and 5x backbone regression are **not evidence against
BoltzGen's codebook**. They are evidence against a variant that deleted its
primary signal. The approach is untested on Mol-1.

**What a fair test needs** — and this is the work `sft_bk` avoided:

1. Keep the **native side chain** in the designed residue's target, pad to 14
   with fakes parked on that residue's own backbone N/O.
2. Build the Mol-1 equivalent of `BoltzMasker` — blank the per-atom reference
   features (`ref_pos`, `ref_element`, `ref_charge`, `ref_atom_name_chars`)
   for designed tokens, copying the rest through an allow-list. This is the
   real cost and the reason `sft_bk` substituted UNK instead.
3. Confirm the atom budget: 14 vs today's 4 is ~2.8x the atoms on designed
   tokens, against a 512-token crop.

Until step 2 exists the comparison cannot be run, so **no decision to switch
should be taken on the `sft_bk` numbers either way.**

---

**Task 5d — The fair test was run. The codebook is dead, this time on its own
terms. ❌ CLOSED (2026-12-09)**

*Task 5b re-opened the verdict because `sft_bk` had deleted the side chain,
which is the codebook's primary signal. All three conditions it set for a
fair test were then built (`mol/design/codebook.py`, `mask_reference`, the
14-slot gather), and the test was run as xid 400, 401, 403 and 404. It
fails, and the reason is specific rather than a general "it did not learn".*

### The metric was verified first, because a zero is uninformative otherwise

Before reading any run, `codebook_recovery` was checked end to end through
the real pipeline -- dataset -> blanker -> crop -> featuriser -- on the eight
`design_overfit` structures, by feeding it the LABEL coordinates:

```
recovery = 1.000   undecodable = 0.000   parked_on_ca = parked_on_c = 0.000
parked_on_{n,o} == target_on_{n,o} exactly, all 8 structures
```

The label is sound too: `coordinate_mask` is 1.0 on the parked slots (they
ARE in the diffusion target) and each sits at **0.000000 A** from its
backbone atom. `fake_atom_mask` reaches the feature dict (312 of 756 design
atoms). So the zero recovery in training is the model, not the instrument.

### Finding 1 -- RETRACTED. Precision is NOT the blocker.

*This section originally claimed the decode needs ~0.1 A while Mol-1
delivers ~1-3 A, and concluded the codebook was outside the generator's
precision envelope. That was wrong and is kept here, corrected, because the
error is instructive.*

The mistake was comparing two different quantities. The noise sweep that
produced the 0.1 A figure applied **independent per-atom** noise, which is
the worst case: it destroys the relative geometry between a parked slot and
the backbone atom it is parked on. But the decode compares atoms only
*within one residue*, so the error mode that actually dominates -- the whole
residue sitting in the wrong place -- cancels out entirely:

| sigma (A) | 0.1 | 0.2 | 0.5 | 1.0 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|
| recovery, independent per-atom noise | 0.978 | 0.184 | 0.015 | 0.014 | 0.014 | 0.014 |
| recovery, rigid motion per residue | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |

The 0.96-3.35 A figure from `dfnv/mol1gen` is global CA RMSD, which is
mostly rigid displacement. It is not the quantity the decode is sensitive
to, so the comparison was apples to oranges.

The direct evidence was in our own logs. At step 0 of xid 403, before any
training, slots within 0.5 A of a backbone atom already totalled
`0.11 + 0.57 + 1.01 + 4.85 = 6.54` of 10. The model hits the tolerance on
roughly two thirds of slots from the start.

**What actually fails is the discrete choice of WHICH backbone atom** -- a
classification problem, not a precision problem.

### Finding 2 -- `fake_atom_weight` above 1.0 is provably counterproductive

The model cannot tell a parked slot from a real one -- `n_real` is exactly
the hidden variable the codebook encodes -- so a "park slot k" policy
applies to both. For a slot with fake-probability `p` and weight `w`:

```
park iff  (1 - p) * d**2  <  p * w * d**2   <=>   p > 1 / (1 + w)
```

`w=1` parks only slots with `p > 0.5`; `w=4` parks anything above `p > 0.2`,
and the mean fake rate over slots 4..13 is `5.8/10 = 0.58`. So `w=4`
predicts all ten slots park. Measured over 300 steps on xid 403/404:

| steps | on_N | tgt_N | on_CA | on_C | on_O | TOTAL | undecodable | recovery |
|---|---|---|---|---|---|---|---|---|
| 0-15 | 0.11 | 2.60 | 0.57 | 1.01 | 4.85 | 6.54 | 0.576 | 0.011 |
| 153-168 | 2.67 | 2.77 | 1.68 | 1.22 | 3.97 | 9.54 | 0.930 | 0.000 |
| 276-297 | 2.88 | 2.47 | 2.25 | 1.90 | 2.94 | **9.97** | **1.000** | 0.000 |

Total parked goes 6.5 -> 9.97 of 10 against a true 5.8-6.4. The N/O
marginals converge to target -- the model DOES learn the split -- but the
real side chain collapses onto CA and C, so `undecodable` pins at exactly
1.000. `fake_atom_weight` is therefore locked at 1.0, with this arithmetic
recorded at `mol/config/base.py`. The two failure modes sit on opposite
sides of the knob: `w=1` gets the parked COUNT right and the N/O split
wrong; `w=4` gets the split right and the count wrong. There is no value
that gets both.

### Finding 3 -- `codebook_reference` makes no measurable difference

Added as `data.design.codebook_reference`, after confirming BoltzGen zeroes
`ref_pos` for every designed atom including the backbone
(`masker.py:222-255`). Arms `zero` (BoltzGen) and `unk` (UNK's N/CA/C/O on
slots 0-3) were run as xid 403 vs 404, same data, same seed, one variable:

```
late window      403 zero   404 unk
parked_on_n         1.072     1.081
undecodable         0.830     0.795
mse_loss           0.0929    0.0973
```

Indistinguishable on every metric. The out-of-distribution concern that
motivated keeping a second arm -- BoltzGen trains from scratch, Mol-1
post-trains a checkpoint that has never seen an all-zero conformer -- is
**not supported**. `zero` stays the default; the knob stays as the record of
a settled question.

### A metric weakness found on the way, and fixed

`undecodable` is **non-monotonic in coordinate error**. TRP's codeword is
`(0, 0)` -- "nothing parked" -- so a prediction that simply fails to park
decodes as TRP rather than as undecodable. In the noise sweep it runs
0.00 -> 0.50 (sigma 0.3) -> 0.07 (sigma 1.5). A FALLING `undecodable` is not
progress, and the residual recovery it leaves is TRP's base rate. It cannot
be decoded away without disagreeing with `codebook.decode_residue`, so it is
exposed instead: `decoded_trp` and `target_trp` are now emitted beside it,
and `decoded_trp >> target_trp` is the collapse signature.

### Finding 4 -- BoltzGen's implementation, read line by line

Checked after the above, to answer "then how does BoltzGen do it?". The
answer is that **they do essentially the same thing, and the difference is
training scale, not design.**

| | BoltzGen | Mol-1 | same? |
|---|---|---|---|
| fake atoms take N's / O's exact coords | `featurizer.py:1092-1101` | `gather_indices` | **yes** |
| decode threshold | 0.5 A (`res_from_atom14`) | 0.5 A | **yes** |
| decode compares `coords[:4]` to `coords[4:]`, argmin, drop above threshold | `featurizer.py:1748-1751` | `readout.py` | **yes** |
| codeword key | 4-tuple `(N, CA, C, O)` via `placement_count_to_token` | `(on_N, on_O)` plus an explicit CA/C veto | equivalent |
| invalid counts | fall back to `UNK` | fall back to `-1` | equivalent |
| `fake_atom_weight` default | **1.0** (`diffusion.py:708`) | **1.0** | **yes** |
| `residue_type_weight` default | **0.0** | n/a | ships off |
| `predict_res_type` | **False** in `design.yaml` | n/a | ships off |
| design config actually used | `atom14: true`, `backbone_only: false`, no inverse folding | atom14 equivalent | **yes** |
| MSE normaliser | `sum(3 * align * fake_w * res_w * resolved)` | `coordinate_mask.sum()` | **NO -- see below** |
| training | full model, from scratch, full dataset | LoRA r16 attention-only, 300 steps, 8 structures | **NO** |

So BoltzGen genuinely relies on the geometric decode -- `inverse_fold` is a
*separate* pipeline (`inverse_fold.yaml`: `backbone_only: true,
atom14: false`), not a fallback for this one. They also ship both of their
sequence-side levers off, exactly as measured earlier.

**The one implementation divergence worth fixing.** BoltzGen puts
`fake_atom_weight` in both the numerator and the denominator, so raising it
is a pure *relative* reweighting and the loss magnitude is unchanged. Mol-1
divides by `coordinate_mask.sum()` -- the atom count -- so raising
`fake_atom_weight` also inflates the MSE term against `smooth_lddt`,
`distogram` and `bond`. Our `w=4` run was therefore not the same experiment
BoltzGen's `w=4` would be. It does not rescue `w=4` (the break-even
argument in Finding 2 is about the ratio, which both share) but it does mean
Mol-1's knob is miscalibrated relative to the reference, and that should be
corrected before anyone reads across from BoltzGen's settings.

### Finding 5 -- the normaliser is fixed, and it does NOT rescue `w=4`

Finding 4 predicted this; xid 405 measured it. The multiplier in
`MSELoss.forward` is now renormalised to mean 1 over the counted atoms
(`mol/model/loss.py:1212-1242`), which reproduces BoltzGen's property --
`fake_atom_weight` reweights *between* atoms without changing the size of
the MSE term -- while leaving AF3 Formula 2-4's atom-count denominator
intact. Bit-exact at `w=1.0`; 5 new tests in
`tests/test_design_fake_atom_weight.py`, the first `MSELoss` tests in the
repo.

xid 405 re-ran xid 403 **exactly** -- same flags, same seed 42, same
`design_overfit` -- with the renormalised multiplier as the only
difference:

| step band | 403 parked | 405 parked | 403 undec | 405 undec | 403 mispk | 405 mispk |
|---|---|---|---|---|---|---|
| 0-15 | 6.54 | 6.55 | 0.576 | 0.569 | 0.158 | 0.159 |
| 16-31 | 6.45 | 6.47 | 0.532 | 0.534 | 0.145 | 0.142 |
| 32-47 | 6.36 | 6.35 | 0.535 | 0.517 | 0.149 | 0.147 |
| 48-63 | 6.90 | 6.86 | 0.766 | 0.777 | 0.254 | 0.244 |
| 64-79 | 8.24 | 8.28 | **0.975** | **0.986** | 0.392 | 0.401 |

Indistinguishable on every design metric. What *did* move is the loss
scale, and only the loss scale:

```
                     403       405
mse_loss [0-15]    0.1123    0.1001    -11%
smooth_lddt        0.3046    0.3049    unchanged
distogram          0.9330    0.9324    unchanged
```

That is the fix working as specified, and it is now measured rather than
argued. **It changes nothing about parking, for a reason worth stating so
nobody retries it:** `scale` is reduced over the atom axis with
`keepdim=True`, so it is one scalar per row, and dividing the multiplier by
a scalar leaves the fake:real ratio at exactly `w:1`. Finding 2's
break-even `p > 1/(1+w)` depends on nothing but that ratio. No normaliser
can move it; only `w=1.0` can.

Stopped at step 77 of 300 once the curves had converged -- the remaining
220 steps would only redraw xid 403.

**Beside it, xid 406 confirms the shared path is untouched** by any of this
work. Sequence head, same 8 structures, `fake_atom_weight` at its 1.0
default so the renormalisation is a no-op:

```
step      0      1     17     45     69
loss   2.9957 2.9957 2.9704 2.8894 2.6818
```

The `ln(20) = 2.9957` canary fires exactly at step 0, leaves it, and falls;
inert `full_fold`/`loop_fold` batches read exactly 0.0000, so the Task 5a
contract still holds.

### Verdict

Task 5b was right that `sft_bk` had not tested BoltzGen's scheme, and the
scheme has now been built properly -- side chain kept, reference masked,
parked slots in the loss, decode verified against ground truth at
recovery 1.000.

**The honest verdict is narrower than the one first written here.** What is
established is that the codebook does not come up under *our* budget: a
rank-16 attention-only LoRA, 300 steps, 8 structures. What is NOT
established is that it cannot work, because BoltzGen demonstrably makes the
identical scheme work by training a full model from scratch on a full
dataset. The failure we measured is a **classification** failure -- the
model parks the right NUMBER of atoms almost immediately but cannot choose
between N and O -- and choosing between two discrete options is exactly what
more capacity and more data buy.

Recommendation is unchanged, but for a different reason: spend the compute
on the sequence head, because it reaches the same objective at a budget we
have, not because the codebook is impossible. If the codebook is ever
revisited it needs full fine-tuning, not LoRA. The normaliser Finding 4
asked for is now fixed and verified (Finding 5), so that is no longer a
prerequisite -- and it is not a lever on the result either.

Cost of the whole test: 6 runs, ~11 GPU-h on spot L4.




**Task 5c — The identity mechanism becomes pluggable. ✅ DONE
(2026-12-08)** — readout still outstanding; see the end of this task.
*Asked for after Task 5b re-opened the codebook: make the sequence head and
the geometric codebook two interchangeable components behind one flag.*

### The flag

`data.design.identity`, one of `sequence` (default, today's behaviour) or
`codebook`. Absent config resolves to `sequence`, so every existing spec runs
unchanged.

### Why one object and not an `if` at each call site

The two mechanisms differ at **four** seams — the data layer, the model, the
loss and the readout. A flag tested separately at each is how three of them
end up agreeing and the fourth does not, and that failure is silent: the run
trains, the curve looks fine, and only the recovery metric is quietly
measuring nothing. `mol/design/identity.py` defines one `IdentityMechanism`
protocol covering all four, with a registry keyed by the flag value.

Named for WHAT VARIES, not for the pattern. `DesignStrategy` was the first
name and was wrong twice over: `design` is the whole package's namespace, so
it reads as the overall approach rather than this one axis; and `Strategy`
names the GoF pattern while every other type here is a domain noun
(`SequenceHead`, `GatherPlan`, `TaskSchedule`). `IdentityMechanism` matches
the flag that selects it, `data.design.identity`. `IdentityDecoder` was
considered and rejected: decoding is one of the four seams and the
`sequence` arm cannot do it at all, so it would name the exception rather
than the rule. That name is reserved for the readout.

`check_config` validates the name **before** its all-off early return. With
every head and channel off, a typo'd identity leaves `codebook` False, the
early return swallows it, and the run trains the default while its recorded
config says otherwise. A test caught exactly that ordering bug.

### Built so far

| file | contents |
|---|---|
| `mol/design/codebook.py` (new) | the table as `(on N, on O)` per residue, `placements`, positional `slot_names`, `gather_indices` (encode), `decode_counts` / `decode_residue`, `validate_against_ccd` |
| `mol/design/identity.py` (new) | `IdentityMechanism` protocol, `SequenceHeadMechanism`, `CodebookMechanism`, registry, `get` |
| `mol/config/data.py` | `"identity": "sequence"` in the `design` block |
| `mol/design/__init__.py` | four new guards — unknown name, codebook+head, codebook+`design_sequence` weight, codebook without blanking, plus the CCD consistency check |
| `mol/model/mol.py` | the head is built through the mechanism, argument-for-argument identical to the inline construction it replaced |

**Measured:** all 20 standard residues round-trip encode → decode on real CCD
geometry, and `validate_against_ccd()` is clean — every codeword's implied
heavy-atom count matches Mol-1's own CCD exactly. (Only `UNK` differs from
BoltzGen's table: Mol-1's UNK has six heavy atoms, not five, so it is
deliberately given no codeword and serves as the decode failure value.)

### Two decisions worth recording

**The surplus slots are built by index repetition.** `gather_indices` returns
an index array with the residue's own `N` or `O` position repeated, and
fancy-indexing an `AtomArray` with it duplicates whole rows. Every annotation
comes along and the parked slot's coordinate *is* the backbone atom's
coordinate, with no arithmetic to get wrong.

**Slot names are positional, never atom identity.** `DS00 .. DS13` for every
designed residue whatever it is. Identical reference features across the 14
slots would make them permutation-symmetric and the target assignment
arbitrary; names that carried the real atom identity would leak the answer.
Positional naming is the only option that is both distinguishable and
type-independent, and it is what BoltzGen does with `masked_ref_atom_name_chars`
(`convert_atom_name(mask_element + str(i))`, `featurizer.py:1337`).

### The error mode, pinned by a test rather than discovered later

Unparking one of GLY's ten slots gives `(0, 9)`, which is **ALA** — the
decoder reads one more side-chain atom. The codebook fails *quietly*, into
the neighbouring residue, never into an error. It takes a ~1.5 A displacement
rather than a 0.5 A wobble, because within a size class the minimum L1
distance is 2-18, but when it happens there is no signal that it did.

### The data path — built and verified (2026-12-08)

`blank.py` now branches on `identity`. Under `codebook` the side chain
**stays** (only `OXT` goes), `codebook.build_gather` plans the expansion to
14 slots, `codebook.apply_gather` performs it and `codebook.mask_reference`
makes every designed residue's input identical across residue types —
positional names, carbon everywhere, one reference geometry.

**Measured, on 14 real prepared bioassemblies, 727 designed residues:**

| check | result |
|---|---|
| designed residues with exactly 14 atoms | **727 / 727** |
| slots named `DS00..DS13` by position | 727 / 727 |
| input `cano_seq_resname` is `UNK` | 727 / 727 |
| target coordinates decode back to the native residue | **727 / 727 (100%)** |
| residues left intact because they could not be encoded | 0 |

And through the real dataloader and featuriser on `design_demo`, 12 batches,
seed 42: identical token counts and identical design-token counts to the
sequence path (130), with **45,167 atoms against 43,867** — exactly +10 per
designed token, which is the 4 → 14 expansion and nothing else. That settles
the budget question below: the cost is +10 atoms per designed token, not
3.5× the crop.

### Three bugs the end-to-end check found, each silent

None of them would have failed a run. All three are now regression tests.

1. **`build_gather` read the renamed residue.** The blanker writes `UNK` into
   `cano_seq_resname` *before* the gather — that rename is what hides the
   answer — so every designed residue raised `KeyError`, took the
   "cannot be encoded" branch and was **left intact**. The run still produced
   design-masked tokens; they simply had their native atom count and no
   slots. The first verification pass scored 16/16 "correct" and every one of
   those 16 was a TRP, whose 14 native atoms decode to TRP tautologically.
   Fixed by passing the native names explicitly (`res_names=`).
2. **Biotite refuses a duplicated index.** `BondList.__getitem__` raises
   `NotImplementedError` on a repeated index, which is exactly what a parked
   slot is — so the "fancy-indexing duplicates rows" mechanism does not work
   on an array that has bonds. `apply_gather` now rebuilds the bond list,
   mapping each bond to the FIRST output position of its atoms, so real atoms
   keep their bonds and parked slots bond to nothing. Dropping bonds was not
   an option: `featurizer.py:507` reads them.
3. **`keep` no longer sizes the output.** The gather both drops and
   duplicates rows, so the epitope marks — still indexed with `keep` — came
   out 4,977 long against 5,313 atoms. One `output_index` now names the
   source of each output atom for every annotation written after the gather.

### Not yet built

**The readout.** Decode designed tokens and report recovery, so the two
strategies are comparable on one number. This matters more here than on the
sequence path: the codebook run has **no sequence loss at all**, so there is
no `ln(20) = 2.9957` canary and nothing in the loss curve distinguishes
"designing well" from "designing nothing". Build it before the full run.

**Task 6 — Train a small patch, not the whole model (LoRA). ✅ DONE**
*Plain:* correction matrices on the attention layers — ~5M trainable weights
(0.88%), a ~20 MB artifact instead of 2.4 GB. Sticky notes, not a reprint.
*Where:* `mol/model/lora.py` (port, 622 lines).
*Four traps, each measured, each silent if missed:*
1. **Hooks, not wrapping** — wrapping renames every key beneath the module and
   breaks strict loading of the base checkpoint.
2. **Three modules must never be adapted** — `tri_mul_in`, `tri_mul_out`
   (`triangular.py:494-502`, `flashpairformer.py:88-95`) and `linear_nobias_z`
   (`transformer.py:152-162`): a fused kernel reads `.weight` directly so the
   hook never fires. The triangle pair are worse than inert — the non-fused
   fallback *does* call the module, so one adapter behaves differently
   depending on `--triangle_multiplicative`. `inject()` must refuse loudly.
3. **Do not freeze the new head** — pass
   `also_trainable=("design_sequence_head",)`.
4. **EMA must track the head** — evaluation reads the EMA copy, so this one is
   invisible in training curves. `check_config` already refuses it.
*Ordering is load-bearing:* inject **before** the optimizer is built
(`get_adamw` filters on `requires_grad`, `mol/utils/training.py:44`) and
**before** DDP wraps the model.
*LR 3e-4, not 1e-3* — at 1e-3 the adapter delta exceeded the weight it
modifies on 14 of 445 matrices, peaking 18×.

**Task 7 — Overfit 8 structures. ✅ DONE (xid 340, 2026-12-05)**
*Plain:* check the model can memorise eight flashcards before paying for the
real run.
*Done when:* `sequence_loss` starts at 2.9957 and falls;
`trainable_parameter_summary` shows adapters **plus** ~8,500 head params;
designed-region CA RMSD falls. Force `loop_design` at rate 1.0 so all six CDRs
are blanked every time — the schedule's variety is the enemy of a memorisation
test.

*Measured, xid 340 (`00000340_overfit8_1`, 300 steps, ~91 min on one A100):*

| step | design_sequence_loss | recovery | perplexity |
|---|---|---|---|
| 4 | 2.9948 | 5.7% | 19.89 |
| 129 | 0.7354 | 80.1% | 2.16 |
| 299 | **0.0068** | **100.0%** | **1.007** |

Step 4 lands on the canary: loss ≈ ln(20), recovery ≈ 1/20 = chance,
perplexity ≈ 20 = uniform. `n_residues` 30–48 every step, so
`loop_design_rate=1.0` blanked all six CDRs as intended. LoRA reported
340 modules / 5.06M trainable (0.88%) with the head kept trainable at 8,468.

*Control, xid 346 (`00000346_overfit8_control`) — head off,
`design_sequence=0`, everything else identical.* At matched steps the design
run has **~35% lower diffusion MSE** (0.717 vs 1.101 at step 59) and lower
smooth-lDDT. The sequence objective is **helping** the structure, not eroding
it — the opposite of the prior-erosion worry, presumably because the trunk
gets a second gradient. Stage 1c's "designed-region RMSD no worse than the
control" is comfortably met so far.

*Two bugs this run exposed, both fixed:*
1. **The LoRA learning rate never reached the scheduler.** `init_model` set
   `configs.lr` and `configs.adam.lr`, but `af3_lr_scheduler.lr` is a
   `GlobalConfigValue("lr")` **resolved at config-parse time**, and
   `AlphaFold3LRScheduler` keeps its own `self.lr` and rewrites every param
   group from it. So xid 334 logged `overriding lr 0.0018 -> 0.0003` and
   trained at **1.8e-3 for all 300 steps** — 6× the intended rate, and the
   rate the code comment warns causes replacement rather than adaptation.
   Fixed by `mol.model.lora.apply_lr`, which sets every key in
   `LR_KEYS = ("lr", "adam.lr", "af3_lr_scheduler.lr", "finetune.lr")` and
   returns what it changed. A test scans the whole config for any other
   `lr`-bearing block, so a fifth one fails the test rather than the run.
2. **`wandb.init(config=vars(self.configs))`** logged the ConfigDict's
   internals (`_fields`, `_locked`, …) with the real config buried as YAML
   strings. Now `config=self.configs.to_dict()`. Also added
   `wandb.finish()` — without it a short run killed by Ray Train's teardown
   never flushes its last points.

*Open, and not ours:* `distogram`, `pae`, `pde` (all ln 64 = 4.158883),
`plddt` (ln 50) and `resolved` (ln 2) sit at exactly their uniform-prediction
values for all 300 steps — **including in the control with no design head**.
The checkpoint's heads are trained and non-zero, the trunk is adapted
(192 of 340 adapters are in the pairformer), and the `module.` prefix is
stripped correctly, so the cause is not any of those. Baseline Mol-1
behaviour, unexplained; nothing is blocked on it.

### Stage 1b — make it aimable (design mask + epitope + structure group)

Only after 1a overfits. All three channels use the same plumbing as Tasks 3–4
(per-atom annotation → featuriser → zero-initialised embedding), so they are
one piece of work.

**Reframed 2026-12-07 — this is now a blocker, not an enhancement.** Audited
today: `design_mask` is written into the feature dict
(`mol/data/core/featurizer.py:357-359`) and travels inside the same
`input_feature_dict` the model receives, but **no module reads it**.
`InputFeatureEmbedder.input_feature` is `{restype: 32, profile: 32,
deletion_mean: 1}`. Its only consumers are the cropper
(`dataset.py:633-637`) and the loss (`loss.py:1757-1763`). So the network is
told which region to design **only by `restype = UNK`**.

Three consequences:

1. **UNK is overloaded.** It already means an unresolved residue, a residue
   the parser could not type, and every ligand atom (one token per atom). The
   model cannot distinguish "invent a residue here" from "nobody knows what
   was here".
2. **`loop_fold` cannot exist.** Marking a window *without* erasing it is
   indistinguishable from `full_fold`, because the only signal a region is
   special is that it was blanked. Task 10's three-way schedule is really
   two-way until this lands.
3. **Variable length makes it unavoidable.** An inserted residue has no
   native identity to erase, so UNK is the only cue it could ever carry —
   and that is exactly the ambiguous one.

**Task 8a — Design-mask channel. ✅ DONE (2026-12-07)**

*Built:* `mol/design/mask_channel.py` — `DesignMaskEmbedder`, an
`nn.Embedding(n_classes, c_s_inputs)` with zero-initialised weight, **added**
to `s_inputs` at `mol/model/mol.py:272` immediately after
`InputFeatureEmbedder` returns it. Config block `design_mask_channel:
{enable: False, n_classes: 2}` in `mol/config/base.py`.
`mask_from_features()` treats an absent `design_mask` key as all-zeros, so a
stock folding run is untouched.

*Measured:* disabled → **4,048 keys / 576,788,351 params**, the recorded
baseline exactly. Enabled → **4,049 keys**, the one new key being
`design_mask_channel.embedding.weight`, **+898 params**. Zero-init confirmed,
so an enabled-but-untrained channel is a bit-exact no-op.

*Guards added:* `check_config` now returns a third switch `mask_channel` and
refuses the channel with `load_strict: true` (it adds a state-dict key) and
with an `ema_mutable_param_keywords` list that does not cover it. It warns
when the channel is on but `data.design.enable` is off, because the mask is
then all-zeros and the embedding learns one constant offset. `train.py`'s
`expected_new` list includes `design_mask_channel`, so the non-strict load
stays narrowed to exactly the keys the new modules add.

*The trap that would have made it silent:* `lora.DEFAULT_ALSO_TRAINABLE` was
`("design_sequence_head",)`. A zero-init module caught by
`mark_only_lora_trainable`'s freeze stays an exact no-op for ever and the run
looks identical to one without it. `design_mask_channel` is now in that
tuple, with a test asserting it.

*Tests:* `tests/test_design_mask_channel.py`, 17 tests. Suite **430 → 449
passed / 16 skipped**. Five assertions in `tests/test_design_config.py` were
updated for the widened `check_config` contract.

*~~Still the open question:~~* **CLOSED 2026-12-07.** Whether a zero-init
**additive** channel trains as well as Boltz-1's concatenation is no longer
an assumption: BoltzGen does exactly this, upstream, for exactly these two
features (`src/boltzgen/model/modules/trunk.py:173-180`, `:240-241`)::

    if add_binding_specification:
        self.binding_specification_conditioning_init = nn.Embedding(
            len(const.binding_types), token_s)
        self.binding_specification_conditioning_init.weight.data.fill_(0)
    if add_design_mask_flag:
        self.design_mask_conditioning_init = nn.Embedding(2, token_s)
        self.design_mask_conditioning_init.weight.data.fill_(0)
    ...
    s = s + self.design_mask_conditioning_init(feats["design_mask"].int())
    s = s + self.binding_specification_conditioning_init(feats["binding_type"])

`git log -S` places all of it in `ff9964a "first first commit"`, so it is
upstream BoltzGen and not a DreamFold edit. Both Tasks 8a and 8 are now
implementations of a shipped pattern rather than adaptations, and the risk
register loses one entry.

**Recipes to copy, with measured thresholds (research, 2026-12-07):**
- **Boltz-1** §2.5 / Algorithm 5: a 4-category token feature
  `{UNSPECIFIED:0, UNSELECTED:1, POCKET:2, BINDER:3}`, **6 Å heavy-atom
  cutoff**, switched on in **30%** of training iterations
  (`pocket_conditioned_prop=0.3`).
- **RFantibody**: hotspot = target residue whose **average Cβ distance to the
  5 nearest CDR residues is < 8 Å**; **0–100% randomly revealed** per example.

The randomised dropout is the load-bearing part: it is what lets **one**
checkpoint serve zero, partial and full specification. Without it you need a
separate model per conditioning regime.

**Injection — and why it is no longer off-road.** Boltz-1 *concatenates* the
feature into the InputEmbedder (`s = torch.cat([a, res_type, profile,
deletion_mean, pocket_feature])`), which widens the input projection and
**breaks a strict state-dict load**. RFD4-Proteina concatenates too — an
atom37 binary `HotspotSeqFeat` (`src/rfproteina/nn/feature_factory.py:897`)
in a feature stack. Both can afford it because both train from scratch. We
cannot: `c_s_inputs` is 449 and widening it ripples into four Linears via
`GlobalConfigValue`.

The zero-initialised **additive** embedding was recorded here as "our
adaptation, not a published result". **That was wrong, and the correction is
in our favour** — BoltzGen ships exactly it, upstream, for exactly these two
features; see the closed open question above. Boltz-2 moved this to a
pair-level `ContactConditioning` module reading
`feats['contact_conditioning']`, which remains the fallback if additive
proves weak.

**Task 8 — Epitope channel. ✅ DONE (2026-12-07)**

A 3-way mark per token — `UNSPECIFIED 0` / `BINDING 1` / `NOT_BINDING 2`, the
order and the ids matching `boltzgen.data.const.binding_types` so a mark
means the same thing in both codebases. `nn.Embedding(3, c_s_inputs)`
zero-init, **added** to `s_inputs` where `InputFeatureEmbedder` returns it —
not to `s_init`. `s_init = LinearNoBias(s_inputs)` keeps the trunk route,
and `DiffusionConditioning` concatenates `s_trunk` *and* `s_inputs`
(`mol/model/modules/diffusion.py:75-77`), so one injection reaches both
paths and the diffusion module gets the raw copy too.

*Built:*

| file | what |
|---|---|
| `mol/design/channels.py` (new) | `TokenChannelEmbedder` — the one way a channel is attached. Task 8a's `DesignMaskEmbedder` was refactored onto it, so the two cannot drift; its state-dict key is unchanged. |
| `mol/design/epitope_channel.py` (new) | `EpitopeEmbedder`, `binding_from_features`, `sample_binding_marks`, `resolve_probs`. |
| `protein/structure_processing/interface.py` | `contact_atom_mask(coords, seed_mask, pool_mask, cutoff, noise_std, rng)` — the array-based sibling of `contact_chains`, answering "which atoms" and carrying the boundary jitter. |
| `mol/design/blank.py` | marks computed at RUNTIME, written as the per-atom `binding_type` annotation beside `design_mask`. |
| `mol/data/core/featurizer.py` | emits `binding_type` off `centre_atoms`, exactly as it does `design_mask`. |
| `mol/model/mol.py`, `config/base.py`, `config/data.py`, `design/__init__.py`, `model/lora.py`, `runner/train.py`, `launch/sft.py` | construction, config, preflight, trainability, key narrowing. |

*Runtime, not prep time.* The plan assumed a re-prep. It is not needed:
`blank_sample` already holds `instances[chosen]["antibody"]` / `["antigen"]`
and already runs KD-tree contact queries for the context chains. Marking
costs one more query of the same kind, and `design_train` is untouched.

*Schedule.* BoltzGen's shipped defaults, the corrected ones: **0.15 binding /
0.075 not-binding / 0.075 both / 0.70 none**. RFD4 conditions 95% of samples
(`p_no_hotspots = 0.05`, `src/rfproteina/transforms/design_task.py:1337`);
we follow BoltzGen's 0.70 because RFD4 trains from scratch while we are
LoRA-finetuning released weights and the live risk is prior erosion. It is a
config knob (`data.design.specify_*`), validated as a distribution at submit
time.

*Four decisions worth not re-deriving:*

1. **The pool is this instance's antigen, and that is a required argument.**
   DreamFold hit this in boltzgen and fixed it there with a `target_mask`
   whose docstring gives the reason: the Fab's framework packs against its
   own CDRs and dominates any contact cutoff, so an unrestricted pool marks
   the binder's scaffold instead of the epitope. Here it is a required
   keyword, so the broken call cannot be written. Regression test:
   `test_the_framework_is_never_marked`.
2. **Marks are applied per RESIDUE.** The featuriser reads one value per
   token off that token's centre atom, so marking only the contacting atoms
   would leave most marked residues reading `UNSPECIFIED` at the centre and
   the channel nearly mute. Test: `test_a_mark_covers_every_atom_of_its_residue`.
3. **The contact boundary is fuzzed** (`binding_noise_std` 1.0 Å, copied from
   boltzgen's `distance_noise_std`). A hard cutoff is a threshold the model
   can learn exactly, in place of the interface.
4. **The draw is LAST and unconditional.** Appending to the blanker's draw
   order cannot shift any decision above it, and drawing the task even when
   nothing can be marked keeps the draw count independent of the data — a
   count that varies with the structure is reproducible only for that
   structure. Tests: `test_marking_does_not_disturb_any_blanking_decision`,
   `test_the_task_draw_happens_even_when_nothing_can_be_marked`.

*One deliberate difference from boltzgen:* `_reveal` draws in `[1, n]`
inclusive, where boltzgen's `random.integers(1, n)` is exclusive of `n` and
so never reveals a complete epitope. One checkpoint has to serve zero,
partial **and** full specification, and the exclusive bound leaves the third
untrained.

*Measured:* channel off → state dict unchanged at **4,048 keys /
576,788,351 params**; epitope on → **4,049**, one new key
`design_epitope_channel.embedding.weight`, 3 × 449 = **1,347** parameters,
zero-initialised; both channels on → **4,050**, and `design_mask_channel`'s
key is unchanged by the `channels.py` refactor. Suite **494 passed / 16
skipped** (was 449/16), plus 8 new tests in `protein`.

#### What the end-to-end test found, which reasoning had not

Two defects, both caught only by running real structures through the real
dataloader. Worth recording because both were invisible to the unit tests
and both had the same symptom — a channel that is present, trains, and says
nothing.

**1. The epitope was being measured off a stripped backbone.** The first
version seeded the contact query from `design_mask`, i.e. the blanked
residues — which by then are down to `N CA C O`. A CDR backbone sits further
from the antigen than its side chain does, so the measured epitope was **2-9
residues against the 15-25 a Fab interface really has**, and on the demo set
*none of them* reached the loss. Fixed by measuring on the **native
geometry**, before `keep` slices the side chains away, and seeding from the
instance's **whole CDR set** rather than the subset this iteration blanked.
Two reasons, and the second is the subtler: the epitope is a property of the
native complex and is supplied from outside at inference, so it must not be
read off the degraded input; and seeding from the blanked subset would make
the same complex carry a *different* epitope each epoch as `masked_subset`
re-drew, which is noise in the one signal this channel exists to carry.
After the fix, pre-crop marks are 4-19 residues.

**2. The crop then threw the epitope away anyway** — this is Task 4e, below,
and it is the binding constraint on the channel rather than a defect in it.

#### The pinned auxiliary losses — SOLVED (2026-12-07)

This plan has carried an open item since Stage 1a: all five auxiliary
losses sat at uniform values in every run, including the no-head control,
with "zero checkpoint weights, flat bias, frozen trunk and the `module.`
prefix" ruled out and the cause unknown.

**The cause was that no checkpoint was being loaded at all.** The earlier
investigation ruled out *zero weights in the released checkpoint* and
never asked whether the checkpoint was read — `load_checkpoint_path` is
`""` in the shipped spec and the training runner has no fallback (only the
inference runner does).

The 2x2 that settles it, and `xid 353` is the cell that matters because it
shares a dataset with 358 and differs only in the checkpoint:

| xid | dataset | checkpoint | aux losses |
|---|---|---|---|
| 340 | design_overfit | no | pinned, std **0.0000** |
| 349 | design_overfit | no | pinned, std **0.0000** |
| **353** | **design_train** | **no** | **pinned** — 4.158883 / 3.912022 / 0.693147 |
| 358 | design_train | **yes** | moving — 1.05 / 2.93 / 2.58 / 3.29 / 0.083 |

So it is the weights, not the data.

*The mechanism, and the clue that should have given it away.* The values
are not "near uniform", they are **exactly** `ln(n_bins)` to seven figures
with **zero variance across every logged step**: distogram / pae / pde
`ln(64) = 4.158883`, plddt `ln(50) = 3.912022`, resolved
`ln(2) = 0.693147`. Exactly `ln(bins)` is what cross-entropy returns when
every logit is identically zero, and
`mol/model/modules/confidence.py:134-137` zero-initialises those heads:

```python
nn.init.zeros_(self.linear_no_bias_pae.weight)
nn.init.zeros_(self.linear_no_bias_pde.weight)
nn.init.zeros_(self.plddt_weight)
nn.init.zeros_(self.resolved_weight)
```

With no checkpoint they stay at that init; LoRA then freezes everything
outside its targets and `DEFAULT_ALSO_TRAINABLE`, and the confidence and
distogram heads are in neither. Zero weights that can never receive a
gradient give identically-zero logits for ever. The `weighted_*` variants
were flat for the same reason, scaled by `alpha_confidence = 1e-4`.

**Nothing to fix** — it is a symptom of the missing checkpoint, corrected
in xid 358. Recorded because the lesson generalises: a metric sitting at a
closed-form constant with *zero* variance is never "not learning yet", it
is an exact statement about the weights, and the exactness is the clue.

#### How much can this channel actually claim? (measured 2026-12-07)

Rajesh asked whether an epitope channel means anything when the crop is only
384 tokens. Measured on 50 samples of `design_train`, crop 384, Fv trim on,
`crop_mode=paratope+epitope`:

| quantity | mean |
|---|---|
| antigen tokens available after the chain prune and Fv trim | **361.5** |
| antigen tokens admitted into the crop | **100.3** |
| epitope residues (5 A to the CDR loops) | **18.5** |
| **epitope / cropped antigen** | **0.271** |

Beside the earlier crop-size sweep (median antigen tokens): 256 -> 26,
384 -> 142, 512 -> 195, 768 -> 212.

**The channel is not redundant.** The crop admits ~100 antigen residues and
only ~18 are the epitope. Had the crop admitted only the epitope, the mark
would be a constant and would teach nothing; a 1-in-4 pointer is real.

**But the crop does most of the aiming, not the channel.** Globally the
epitope is 18.5 of 361.5 -- **5%**. The crop narrows 5% -> 27% before the
mark says a word, and it does so using the NATIVE DOCKED POSE, since it is
centred on the true paratope. That hint is free at training time and absent
at inference.

**So state the claim narrowly:** this channel teaches *refinement within an
already-correct neighbourhood*, and it is the mechanism a bispecific needs.
It is **not** a site selector, because the model is never shown a decoy site
60 A away and asked to reject it. Stage 0's 84%-wrong-epitope is a *global*
site-selection failure and this channel, trained this way, should not be
expected to fix it -- at inference, whatever builds the crop is doing the
aiming. Recorded so a later reader does not infer more from "epitope
conditioning" than the training distribution supports.

**Crop 512 is the obvious follow-up, not a change to make now.** It would
roughly double the antigen context (142 -> 195 tokens, a ~1-in-10 pointer)
and the sweep shows the antigen saturating there. It is not free: 1.33x the
tokens is ~1.8x the pair memory, so `diffusion_batch_size 48` has to come
down on a 40 GB A100, which changes the effective batch and makes it a dirty
A/B against the planned run.

**Not yet measured:** `epitope_mask` banks only `marks == 1`, so
`NOT_BINDING` marks survive the crop by chance -- and they sit away from the
paratope, which is what the crop evicts. That affects the 15% of samples
drawing `specify_not_binding` or `specify_binding_not_binding`, i.e. the
bispecific arm.

#### A latent residue-index bug, fixed -- with no measured effect

`blank_sample` keyed `residue_index` on `chain_id:label_seq_id`, on the
reasoning that an antigen is a polymer so the id is always set. **It is
not.** On 6cxg, chain E's 355 atoms yield only **17 distinct keys against 40
real residues** -- 197 atoms carry a BLANK `label_seq_id` -- so distinct
residues merge into one index. Fixed with
`biotite.structure.get_residue_starts`, which segments on chain / res_id /
ins_code / res_name and cannot merge two residues.

**State the severity accurately, because the first version of this note did
not.** Old code vs new over 60 structures x both mark types x 2 seeds
(236 cases):

| | `specify_binding` | `specify_not_binding` |
|---|---|---|
| cases | 118 | 118 |
| contact counts differ | **0** | **0** |
| marked-residue counts differ | **0** | **0** |
| only the atom *set* differs | 56 | 106 |

Contact counts and marked-residue counts are identical everywhere, and on
6cxg itself the fix changes nothing across 12 seeds. What differs is *which*
residues the partial reveal picks, because re-indexing changes
`rng.choice` -- re-randomisation, not a correction. The collapse only bites
when a blank-id residue lands **in a contact set**, and on everything
sampled those are hetero groups away from the interface.

So: a **latent correctness bug with no measured effect on the data**, worth
fixing because it would bite the moment a modified residue sits at an
interface. An earlier draft of this section claimed it "affected 54.7% of
the dataset"; that figure is the rate of structures *containing* a blank-id
antigen atom, which is not the rate of structures whose marks were wrong.

*One real consequence:* marks for a given seed differ across this change, so
epitope conditioning is not reproducible between runs that straddle it.

*Two test defects found on the way, both self-inflicted:* the first
regression test counted marked residues using the sampler's own
`residue_index` -- the very thing that was collapsed -- and passed against
the bug. The second tested `sample_binding_marks` directly, which takes
`residue_index` as an argument, so it only exercised the test helper. It now
goes through `blank_sample` and counts distinct marked ATOM sets, and is
verified to fail on the old code and pass on the new. Separately,
`make_system` never set `res_id`, so the fixtures segmented on residue-name
changes alone and passed by luck of adjacent names; it now sets it.

#### Task 4e, the cheap half — ✅ DONE, OFF BY DEFAULT

Measured on `design_demo`, 24 samples, seed 42, crop 256, `specify_binding`
forced to 1.0:

| `design.crop_mode` | design samples | …reaching the loss with an epitope | design tokens | epitope tokens |
|---|---|---|---|---|
| `paratope` (default, today) | 14 | **5** | 287 | 31 |
| `paratope+epitope` (new) | 14 | **14** | 287 | 157 |

So the default leaves the channel mute on **two thirds of the samples that
could use it**, and the fix costs nothing in design tokens — Task 4b's
blanked-token guarantee is bit-identical at 287, so the two guarantees do
not compete at this crop size.

Implemented exactly as Task 4e's option 2 recommends: `BlankResult` gains an
`epitope_mask` over the surviving tokens, and `crop_mode` gains a fourth
rung that ORs it into the `task_token_mask` the cropper already honours. The
hook was named for the *task* rather than for blanking precisely so it could
carry more than blanked tokens, and this is the first thing to use that.

**Left off by default deliberately.** It changes what every design run
crops, and Task 12's A/B is worthless if two things move at once. Turn it on
with `--set data.design.crop_mode=paratope+epitope`, and it should be on for
any run that has the epitope channel enabled.

**Task 9 — Structure-group channel.** A per-token group id — 1 antigen,
2 antibody framework, 0 designed — turned into a *same-group* matrix and fed
as a pair feature. This is what says "the framework's internal geometry is
given, the antigen's is given, but the docking pose between them is free".
`LinearNoBias(1, c_z)` zero-init added to `z_init`, exactly mirroring
`linear_no_bias_token_bond` (`mol/model/mol.py:154-156`, used at `:266-275`).
*Invariant to assert:* a token is never both designed and in a non-zero
structure group.

*This channel is also how `design_mask` reaches the model at all.* Checked
2026-12-02: `design_mask` is built by the featuriser
(`featurizer.py:358`) and has **zero consumers** in `mol/model/` or
`mol/runner/` -- the input embedder takes exactly
`{"restype": 32, "profile": 32, "deletion_mean": 1}`. Today it exists only
so the sequence head can select which positions to grade, which is all
Stage 1a needs.

Do NOT bolt `design_mask` into the input embedder as a fourth feature. The
structure group already encodes "designed = 0", so it subsumes the mask and
adds the part that matters -- *where to bind* -- and it does so additively,
without widening `c_s_inputs`.

A related worry, measured and then mostly dismissed, worth not
re-deriving: a blanked residue is handed restype `UNK`, and `UNK` is the
same index the featuriser gives **every ligand and glycan atom**. Sampled
over 120 prepared structures: 16,350 non-protein tokens carry `UNK` against
**8** natively-`UNK` protein residues (0.004% of 193,411 protein tokens). So
the pretrained meaning of that embedding leans heavily towards
"small-molecule atom". It is *not* ambiguous in practice -- a blanked
residue arrives with `is_protein=1`, one token over four atoms `N CA C O`,
inside a polymer chain, which no ligand atom resembles -- but "`UNK` and
protein" is still a combination pretraining barely saw. If `sequence_loss`
leaves 2.9957 and then stalls high, this is a candidate cause distinct from
the frozen-head (trap 3) and EMA (trap 4) failures, and the structure-group
channel is the cheapest thing that would fix it.

**Do not touch** `mol/model/modules/embedders.py:63` or `c_s_inputs: 449`
(`config/base.py:118`). Widening the concat ripples into four Linears via
`GlobalConfigValue` and breaks strict loading. Additive is the only safe route.
Both channels must be **unconditionally present** (default = *unspecified*)
and also attached on the inference path (`json_to_feature.py:308`), or the key
is silently absent at inference.

**Task 8b — Conformance metrics for `data.design.*`. ✅ DONE (2026-12-07)**

*Asked for 2026-12-07:* metrics that give insight into the data splits as
defined in `data.design.*` and **verify they are followed as defined in the
input config**. Nothing checked any of them before this. The claims pass
through a seeded schedule, a blanker, a contact query and a cropper before
they become a batch, and when the batch disagrees with the config the
symptom is never an error -- it is a run that trains, logs a plausible
curve, and learns something other than what was specified.

*Three kinds of check, because the knobs are three kinds of thing:*

| kind | knobs | how it is judged |
|---|---|---|
| **rates** | `full_fold`/`loop_fold`/`loop_design`, `mask_full_prob`, the four `specify_*` | realised share against a **Wilson interval** on the observed count |
| **per-sample invariants** | `crop_to_fv`, `crop_mode`, `specify_binding_sites`, `mask_ratio_min`, "only loop_design blanks" | a promise; one violation is a bug, no interval involved |
| **inert knobs** | anything switched on whose effect is zero across *every* sample | only visible in aggregate; see the finding below |

*Why an interval and not a tolerance.* A fixed band is wrong at both ends:
at n=20 it flags noise, at n=20,000 it waves through a schedule that is
plainly not the configured one. Wilson rather than the textbook
`p ± z·sqrt(p(1-p)/n)` because the textbook one is misleading exactly where
these checks live -- at an observed **zero** it collapses to `[0, 0]`, which
would report "exactly as configured" for a schedule that never once fired,
and that is the single most important case here.

*Built:*

| file | what |
|---|---|
| `dfutils/stats/conformance.py` (new, ~160 lines) | `wilson_interval`, `RateCheck`, `conformance_rows`, `conformance_markdown`, `Tally`. Stdlib only -- no numpy, no pandas -- so it imports anywhere, including a dataloader worker. |
| `mol/design/audit.py` (new) | `observe_sample`, `DesignAudit` (rates / per-sample invariants / aggregate inert-knob checks / W&B metrics / markdown report), `resolve_config`, `draw`, and the CLI. |
| `mol/data/pipeline/dataset.py` | emits `data["design"]`, one sample's evidence as plain scalars. |
| `mol/runner/train.py` | accumulates it, merges `design/*` into the metrics it already logs, and warns at checkpoint cadence once n >= 200. |

*Two ways to run it, as decided:*

```bash
# before submitting, against the exact spec you are about to submit
python -m mol.design.audit --spec config/train/generator.yaml -n 500
#   --dataset-dir /mnt/shared_storage/.cache/mol1/design_demo   # fast loop
```

and in the run, where the counters reach W&B under `design/`. The pair
matters: the preflight says the config is wrong before the GPU-hours, the
in-run counters say what the finished run was actually trained on -- which a
later reader of the W&B page needs and cannot reconstruct.

The audited config is resolved through the **same** `flag_argv` +
`parse_configs` the submit path uses, so it cannot drift from what is
submitted. (One trap found doing it: the argv must be joined with
`shlex.join`, not `" ".join`. `data.test_sets` is `[]`, which renders as an
empty token that a plain join swallows, after which the next flag eats the
one following it.)

*A mismatch WARNS and never blocks.* A sampler is stochastic and a run
should not die over a tail draw -- and a gate that trips on noise is a gate
that gets switched off, after which nothing is checked at all.

*The command applies the spec's `env:` block itself.* Found immediately, by
running it without `MOL_ROOT_DIR`: `mol/config/data.py:28` resolves that
variable **at import time** and falls back to `$HOME`, so every cache path
pointed at a home directory with none of them and the failure arrived
twenty frames deep inside a dataloader worker. A submitted job gets
`MOL_ROOT_DIR` from the spec's `env:`; a local audit did not, so the two
were not auditing the same thing. `apply_spec_env` now sets any spec
variable that is not already exported -- yours wins, with a warning naming
the difference -- and `check_caches` fails in under a second with the exact
paths the resolved config asked for, instead of letting the worker do it.
Both run before `resolve_config`, which is what imports `mol.config.data`,
and that ordering is why this module's own imports stop at argparse and
dfutils.

Two real mismatches surfaced on the first run: this box exports
`TORCHINDUCTOR_CACHE_DIR=/mnt/shared_storage/.cache/torch` and
`HF_HOME=/mnt/shared_storage/.cache/hf/dataset`, against the spec's
`.../torchinductor` and `.../hf`. Compile and model caches, so they change
no verdict -- but a submitted job uses the spec's, and that is now said out
loud rather than discovered.

#### The first real run found a live defect: `crop_to_fv` has never run

Over 40 samples of `design_demo` with the shipped spec, **zero residues
trimmed** -- against the 102/sample Task 4f measured and built its whole
crop strategy around.

The cause: `data.design.fv_spans_path` is `""` in `mol/config/data.py` and
`config/train/generator.yaml` never sets it, and the loader's own docstring says
*"Empty when no path is configured, which disables the trim."* So
`crop_to_fv: True` has been inert in **every job launched from the shipped
spec**: the constant domain was never dropped, and the budget Task 4f
intended to hand to the antigen never moved.

The table it wants exists and this plan already records it --
`/mnt/shared_storage/datasets/pdb_antibody/4_numbering/domains.parquet`,
13,331 sequences (see the Task 4c notes). Pointing at it:

| | shipped spec | `+ fv_spans_path` |
|---|---|---|
| mean residues trimmed per sample | **0** | **154.6** |

*Not changed in `config/train/generator.yaml`.* It materially changes what every
design run crops and Task 12's A/B is next, so it is the user's call, not a
silent fix. One line when wanted:

```
data.design.task_mode.abselector.fv_spans_path: /mnt/shared_storage/datasets/pdb_antibody/4_numbering/domains.parquet
```

*Since settled:* the spec sets it (`config/train/generator.yaml:65`), and
the knob moved under `task_mode.abselector` when `data.design` was nested by
mode -- the Fv trim is antibody vocabulary and `generate` never reads it.

`tests/test_design_audit.py::TestEndToEnd::test_crop_to_fv_is_inert_in_the_shipped_spec`
pins the defect so it cannot be fixed silently and then quietly regress; its
docstring says to delete it when the path is set.

*Measured:* Mol-1 suite **538 passed / 16 skipped** (was 494), dfutils
**172 passed** (was 155). On `design_demo`, 40 samples, shipped spec: all
nine rates inside their intervals, all per-sample invariants held, one
inert knob reported.

**Task 4h — `design_eval`, the held-out arm. ✅ DONE (2026-12-07)**

Three of Stage 1c's five success criteria need held-out numbers and there
were none: `data.test_sets` was `[]`, `eval_interval` 0, and
`design_train/holdout.txt` had never been prepared.

*Built* at `/mnt/shared_storage/.cache/mol1/design_eval` from the 133 ids in
`holdout.txt`, with the **same** `prepare_training_data.py` invocation as
`design_train` (same cluster file, same `--cdr_annotations`, same
`--max_chains 40`). An eval set prepared differently measures the
preparation as much as the model.

| | |
|---|---|
| structures prepared | **133 of 133**, none lost |
| `indices.csv` rows | 3,287 |
| rows reaching the eval loop (`design_role == antibody`, ions dropped) | **722** |
| overlap with `design_train` | **0** |
| columns identical to `design_train` | yes |
| structures with a usable antibody instance | **133/133 (100%)** |

*The code gap this exposed, and the real reason it mattered.* `get_datasets`
passed `design` **only to the train datasets**
(`mol/data/pipeline/dataset.py`). A design eval set loaded through the test
path would have had no blanker at all -- no design mask, no
`design_sequence_loss` to grade, no recovery -- and would have reported
healthy folding numbers while measuring the wrong thing entirely. Fixed:
the test path now receives `design` plus a **fixed** seed.

*The eval seed is fixed and separate from the run seed*
(`data.test_design_seed`, default 0). Every evaluation must ask the SAME
questions, or the metric moves because the sample changed rather than the
model.

*Safe for the stock folding eval sets,* and asserted rather than argued:
`blank_sample` returns `full_fold` with an untouched atom array when a
structure carries no antibody annotation (`blank.py:263`), and only a set
prepared with `--cdr_annotations` has one.

*Three deliberate departures from `default_test_configs`:*

| | why |
|---|---|
| `crop_size` tracks `train_crop_size`, not `-1` | uncropped, a Fab-plus-antigen is ~900 tokens against a 384 crop -- a different task from the one trained |
| `method_weights [0.2, 0.4, 0.4]`, not a pure interface crop | same as `design_train`, so train and eval differ only in the structures |
| `sampler_type: uniform` | an eval weighted like the training set would measure the weighting |
| `random_sample_if_failed: False` | a training set may silently substitute a structure; an eval set doing so changes the question |

*Two known weaknesses of this holdout, measured and worth stating:* 3 of 143
held-out CDR-H3 sequences appear verbatim in training (2.1%), and **34 of 59
held-out antigens are also in training (58%)** -- so most of it asks "new
antibody, familiar antigen", which is easier than a campaign. Report the
seen-antigen and unseen-antigen arms separately rather than averaging them.

*Not built:* a **design-off** eval arm. The folding-lDDT prior-erosion alarm
wants `design.enable` false on the same structures; with the schedule on,
the eval mixes folding and design samples. That is a second declaration over
the same prepared data, and it should exist before Task 12.

*Use it with:* `--set data.test_sets=design_eval --set eval_interval=200`.

*Build note:* chunks of 35 and `-n 1`, against `design_train`'s 100 and
`-n 3`. This box is 31 GB and a training job shares it; the first attempt
lost workers to the head node's memory cgroup. Running a prep job on the
head while a training job is live is a mistake worth not repeating -- the
OOM lines land in the TRAINING log and make a healthy run look sick.

### Stage 1c — the real run

**Task 10 — Turn the schedule on.** Nothing new to build: Tasks 3 and 4
already draw the mode and the window. 1a pins `loop_design` at rate 1.0 for
the memorisation test; here it goes to the real
`full_fold 0.2 / loop_fold 0.2 / loop_design 0.6`, with `loop_fold` becoming
distinct from `full_fold` only once Task 9's structure-group channel exists.
Keeping 40% plain folding is what stops the prior eroding — a design-only
schedule is the obvious shortcut and the likeliest way to destroy what makes
Mol-1 worth starting from.

**Task 11 — Fix the sampling weights before the full run.** `weight ∝
1/cluster_size` (`dataset.py:956`) crushes antibody V-domains, which all fall
in one or two huge 40%-identity clusters, while each antigen is a near
singleton — so the stock sampler draws the *antigen* chains preferentially.
Also assert on the `NotInClusterTxt` fraction: renamed structures miss the
cluster lookup and collapse into one shared weight.

**Task 12 — Full run + A/B. ✅ DONE 2026-12-11, with one criterion still
open.** The deferral of 2026-12-07 is discharged: the conditioning channels
landed, and the run that trains them is the run below.

*What was actually run* — the corpus moved from `design_train` (2,255
antibody complexes) to **protenix** under `task_mode=generate`, which is the
mode that makes a general-protein corpus contribute design supervision at
all. Three runs matter:

| xid | shape | outcome |
|---|---|---|
| 450 | 1 worker, crop 256 | first clean long run — passed step 656, 0 retries, 0 shape errors. Codebook did **not** learn (recovery 0.0044). |
| 460 | 4 workers, crop 256, lr 0.0018 | **the result.** recovery 0.0025 → **0.530**, `count_exact` 0.079 → 0.614, `undecodable` 0.952 → 0.114, `misparked` 0.541 → 0.0006. Preempted at 1,670 and **resumed from checkpoint** at 1,600 on resubmit with `--xid`. |
| 462 | 460's config + `test_sets=protenix_recentPDB`, `eval_at=0`, `eval_interval=2000` | **running.** Exists solely to answer the one success criterion 460 could not. |

*The criterion that is still open.* Stage 1c lists five; four are met or
superseded, and **"held-out folding lDDT does not degrade"** is not. It
could not be: 460 ran with `eval_interval=0` and no `test_sets`, so it had
no held-out measurement and no step-0 baseline to measure against. The
counter-signal is real and visible on training data — `train/loss` 1.874
→ 1.960, `distogram_loss` 2.027 → 2.175, `mse_loss` 0.104 → 0.114, all
rising while recovery climbs, with `rmsd_designed` flat at ~14.6 Å. That is
the prior-erosion signature, but on the training mix it is equally
consistent with the task mix shifting. **xid 462 settles it**, and its
step-0 eval is the reference the whole question turns on.

*The A/B against `design_sequence = 0` was not run, and should not be.* That
control belongs to the cross-entropy head; `identity=codebook` carries
identity geometrically and has **no sequence loss term at all** — xid 452's
loss is `bond + distogram + mse + pae + pde + plddt + resolved +
smooth_lddt`, confirmed by inspection. The honest control for the codebook
path is the held-out folding eval, which is what 462 provides.

*Three things learned the hard way, recorded so they are not relearned:*

* **Ray's in-job retry reloads base weights at step 0** — it does not
  resume. xid 449 did this six times and made zero net progress in 24 h.
  Resubmitting with `--xid <same>` **does** resume from the last checkpoint.
  Hence `--max-failures 0` plus `checkpoint_interval=100`: a preemption
  costs at most 100 steps and never silently restarts.
* **DDP buys samples, not steps.** Measured: 1/2/4 workers give 12.96 /
  14.60 / 15.20 s per step and 0.0771 / 0.1370 / 0.2631 samples/s — 3.41×
  at 85% efficiency on 4 GPUs. 100k *steps* takes the same wall clock at any
  world size; 100k *samples* divides.
* **Crop 448 fits at 1 worker and OOMs at 4** (xid 457 passed, 458 and 461
  both died at crop 448 / ws 4). Memory gates must be run at the sweep's
  world size, not at ws=1. The OOM site is `primitives.py:227`, the pair
  transition — and `trunk_pairformer_transition_chunk_size` is **inert
  during training**, since the chunked path sits in the inference branch.
  That is an unclaimed optimisation.

The original per-run spec is kept below for the record.

**Task 12 — Full run + A/B.** 1× A100-40GB, crop 384,
`diffusion_batch_size 48`, bf16, `N_cycle 4`, LoRA r16 attention-only, lr 3e-4,
warmup 50, EMA 0.999. Beside it, an identical run with `design_sequence = 0`.
Hold *everything* else fixed — xid 290/292 looked like a clean A/B and was not.

### Open defects, deferred deliberately (2026-12-12)

Found while diagnosing the flat `design/rmsd_designed`. None is blocking a
run; all three are recorded so they are not rediscovered.

**D1 — IMPLEMENTED 2026-12-12, behind `loss.exclude_fake_atoms` (default
off). Scope was WIDER than first filed:** the entry below described pLDDT
and the resolved head, both weighted 1e-4. The term that actually matters
is `smooth_lddt_loss` at **weight 4.0** -- equal to the diffusion MSE --
which grades atom PAIRS and admits every parked slot, because a slot
inherits its host's `coordinate_mask`. Measured over 12 designing crops:
**8.2% of lDDT pairs** involve a parked slot (19.1% worst case), with a
median of **397 pairs at true distance zero**. With the flag on, that goes
to **0 pairs**, removing 8.2% of the pairs. The original entry follows.

**D1 — the confidence heads score the codebook's parked slots.** `pLDDT`
and the experimentally-resolved head are computed PER ATOM
(`loss.py:1849-1859`, `1876`), so they include the surplus slots: the model
is asked how accurate a duplicate atom is, and whether an atom that does
not exist was experimentally observed. Neither question means anything.
The distogram, PAE and PDE are unaffected -- all three select one
representative atom per token (`loss.py:1789`, `1874`, `1886`), and a
parked slot is never a representative. `fake_atom_mask` already exists and
is already applied in `design_rmsd` and available to the MSE, so the fix is
a mask on each of the two heads. Deferred because changing a loss term
mid-run makes before/after numbers incomparable, and 462 is the run that
has to stay comparable.

**D2 — a chain-permutation refusal discards the whole crop's permutation.**
The `raise` in `build_permuted_indice` sits inside the loop over
`best_match`, so one chain's failure costs the symmetry correction for
every other chain in the complex. Option A (`mol.design.permutation`)
removes the failure that was actually firing, so this is now latent rather
than active -- but the granularity is still wrong for any future cause.

**D3 — checkpoints are never pruned.** `train.py:909-917` writes
`<step>.pt` and nothing deletes them; each is 6.9 GB. xid 460 left **193 GB
in 29 files**, and `checkpoint_interval=100` costs **69 GB per 1,000
steps** -- 6.9 TB for a 100k-step run against 1.1 TB free. This is what
killed 462 on 2026-12-12 (`OSError: [Errno 28]` from the permutation error
dump, the first write to fail). Either keep the last N checkpoints, or
raise the interval and accept a longer replay after a preemption.

**D4 — templates leak the designed backbone. FIXED 2026-12-13,
`mol/design/template_mask.py`, on by default.** Filed and closed the same
day. `msa_mask` closed the SEQUENCE leak; a template closed nothing — it
handed the model a homolog's *backbone* over the designed span, precisely
what `rmsd_designed` asks it to invent. See *Templates, masked* under
Stage 1c for what was masked and the three places copying `msa_mask`
would have been wrong. `check_design_consistency` now REFUSES
`data.design.template_mask=false` with templates and design both on,
rather than warning.

**Task 13 — Measure it with the Stage 0 harness.** Generate designs with the
tuned model, label them with `epitope_agreement`, and re-run
`nbs/verifier_audit.ipynb` with two cells repointed. This answers both open
questions in one run: did SFT raise the epitope hit rate, and does any
verifier discriminate on *Mol-1's* designs rather than BoltzGen's.

### MSAs and templates, turned ON (2026-12-13)

Every design run to date ran `enable_prot_msa false` and
`enable_prot_template false`. There was one reason: `msa[0]` and `profile`
are built from the native entity sequence (`mol/data/msa/msa_featurizer.py:490`),
which the runtime blanker never touches, so at a blanked position the MSA
carried the answer. `mol/launch/sft.py` refused the combination outright.

**What that cost, measured.** Four eval-only arms on `protenix_recentPDB`,
design disabled, from `mol-1-base.pt`, N_sample=5 / N_cycle=20:

| xid | MSA | template | lDDT | MSE loss | total loss |
|---|---|---|---|---|---|
| 477 | ✗ | ✗ | **0.4643** | 175.7 | 705.2 |
| 478 | ✗ | ✓ | **0.7272** | 99.5 | 399.6 |
| 480 | ✓ | ✓ | **0.8426** | 59.6 | 239.7 |

Templates alone are worth **+0.263 lDDT (+57%)**; both together **+0.378
(+81%)**. The 0.4643 baseline validates against xid 469's independent
step-0 eval (0.44). `mol-1-base.pt` carries **229 MSA-module and 89
template keys** — it was pretrained with both.

So criticism 4 under *Being critical of the dataset* — *"if MSA-free,
confirm the trunk degrades gracefully rather than assuming it"* — is
answered, and the answer is **it does not**. Running MSA-free threw away
45% of the model's folding accuracy. Every design number measured before
2026-12-13 was measured on a model running at roughly half strength.

**Why `profile` is the part that matters.** It is not part of the MSA
module. `InputFeatureEmbedder` folds it into `s_inputs` beside `restype`,
and `mol/model/mol.py:725` deletes the `msa` keys only *after* `s_inputs`
exists — so the profile reaches the **diffusion** module even though the
MSA itself does not. Masking only `msa` would have left the leak wide open
on the path that actually places atoms.

**The fix — `mol/design/msa_mask.py`.** A masked column becomes `X` (id 20)
in *every* row, not just the query: masking the query alone leaves the
profile reconstructible from the homologs. `profile` becomes a one-hot at
the same index, which is exactly the profile an all-`X` column would
*produce* (`profile[i]` counts `msa == i`). Zeroing it instead would have
been easier and wrong — a zero vector is not a distribution and no real
column makes one. Deletion features go to zero.

Verified on real protenix samples: **0** designed columns whose profile
still argmaxes to a real residue, `msa` all-`X` across every row, with
unmasked columns still carrying 22 distinct residues.

**Column dropout, and why it is not optional.** `mol-1-base` has never seen
a masked column, so masking only the designed ones introduces a
distribution shift exactly where the task is hardest — a design run would
then be testing two new things at once. `data.msa.column_dropout` masks
random extra columns on *every* train sample, including folding ones, to
put masked columns in-distribution. `data.msa.eval_column_dropout` is a
deliberately separate key: one key would make every training run quietly
randomise its own prior-erosion alarm.

**A data-path bug found on the way.** `data.msa` and `data.template`
default to `$MOL_ROOT_DIR/mmcif_msa_template` and
`$MOL_ROOT_DIR/common/seq_to_pdb_index.json`, **neither of which exists on
this box** — the real files are under `PROTENIX_DIR`, and protenix ships
its own 54 MB sequence index against the generic 2.2 MB one. An
MSA-enabled run on a protenix set would have found nothing and quietly
trained single-sequence. xids 477–480 each carried **seven** `--set` path
flags by hand to work around it (two MSA, five template); `PROTENIX_MSA_TEMPLATE` in `mol/config/data.py` now
attaches the right paths to all three protenix datasets.

**What the mask costs — ANSWERED 2026-12-13.** xids 492/493/494
(`maskarm-d05/d15/d30`) against the already-measured control, the same 96
structures (`sample96_seed42`) at `eval_column_dropout` ∈ {0, 0.05, 0.15,
0.30}, `N_sample=1` / `N_cycle=4`. Rates bracket the real thing: a designed
span was 2.7–17% of tokens across the samples measured. All four arms ran
96/96 with no preemption.

| dropout | hidden cols/sample | % of tokens | lDDT | vs control |
|---|---|---|---|---|
| 0.00 | 0 | 0% | **0.8400** (and 0.8401) | — |
| 0.05 | 22.97 | 5.0% | **0.8422** | +0.0022 |
| 0.15 | 69.77 | 15.2% | **0.8341** | −0.0059 |
| 0.30 | 139.50 | 30.3% | **0.8225** | −0.0175 |

**There is no cliff.** Past 5% the decline is linear to within the
measurement: −0.00081 lDDT per point of masking from 5→15, −0.00077 from
15→30. The model gives up its notes gracefully rather than collapsing once
some threshold of context is gone. The hidden-column counts land on the
requested rates, which is the `msa_masked_random` eval counter doing its
job — a flat lDDT with a zero counter would have meant the knob never
reached the dataset.

**So masking is cheap where it matters.** At a realistic designed span the
cost is **0.002–0.014 lDDT**, against the **+0.378** that MSAs and
templates are worth. Even the 30% stress arm — about double any real span
— sits at 0.8225, still **0.095 above template-only (0.7272)** and 0.358
above neither. Closing the leak costs roughly 1–4% of what the leak was
paying for. **MSAs stay on.**

A caveat on the noise floor, because the first version of this entry got it
wrong. Two runs of the IDENTICAL control differ by 0.00012, but that
measures only nondeterminism on identical inputs. The 0.05 arm landing
*above* control shows the sample-level spread with genuinely different
inputs is nearer ±0.002, so read 0.05 as "indistinguishable from control",
not as an improvement. The 0.15 and 0.30 points are several times that
spread and are real.

**A free finding about eval cost.** This control, at `N_sample=1` /
`N_cycle=4` on 96 structures, scored 0.8400 against xid 480's **0.8426**
at `N_sample=5` / `N_cycle=20` on 384. The expensive settings bought
**0.0026** — essentially nothing on median lDDT — for ~4x the runtime.
Budget eval at the cheap settings unless the metric being read actually
needs the best-of-N ranking.

### Templates, masked (2026-12-13)

`mol/design/template_mask.py`, the structural half of the same fix. Five
features reach `TemplateEmbedder` and every one of them carried the
answer across the designed span:

| feature | shape | what it gave away |
|---|---|---|
| `template_distogram` | `[T,N,N,39]` | binned pairwise distances — **the backbone** |
| `template_unit_vector` | `[T,N,N,3]` | the direction of the same, in the residue's frame |
| `template_pseudo_beta_mask` | `[T,N,N]` | which pairs are real |
| `template_backbone_frame_mask` | `[T,N,N]` | which pairs have frames |
| `template_aatype` | `[T,N]` | residue identity, one-hot'd to `template_restype_i/j` |

`template_atom_mask` and `template_atom_positions` are masked too. Neither
is read by the embedder, but leaving the coordinates in the feature dict
would leave one undisturbed copy of the answer lying around.

**Measured on a real protenix crop, 4 templates, 256 tokens, 25 designed,
masking applied IN PLACE so before and after share one crop:**

```
designed-col distogram mass    4200.0 -> 0.0
context-pair mass (unchanged) 20592.0 -> 20592.0
aatype at designed         real residues -> all gap
```

**Three places where copying `msa_mask` would have been wrong.**

1. **Gap, not unknown.** `template_aatype` goes to **31** (`-`), not the
   MSA's 20 (`X`). `Templates.empty_template_features` — docstring
   "Creates fully masked out template features" — writes gap. `X` asserts
   "the template covers this position but the residue is unknown"; gap
   asserts "the template has nothing here", which is what masking means.
2. **Zeroing is CORRECT here, and was wrong for `profile`.** The
   featurizer already builds this exact representation for an uncovered
   position: `pb_mask_2d = pb_mask[:,None] * pb_mask[None,:]` then
   `dgram * pb_mask_2d[...,None]` (`template_featurizer.py:627-638`). A
   masked column is byte-identical to a residue no template covered,
   which the trunk saw constantly in pretraining. **So this needs no
   dropout counterpart**, where the MSA did: there is no distribution
   shift to put back in distribution.
3. **Both token axes.** `(designed_i, context_j)` leaks exactly as much
   as its transpose, so masking rows alone would halve the leak and look
   like closing it. A test pins that specific failure.

**Not measured: what the template mask costs.** The MSA mask was priced
with the dropout sweep (−0.0059 lDDT at 15% of columns). The template
equivalent has no such number, and the argument above says it should cost
near zero because the masked state is already in distribution — but that
is an argument, not a measurement. Worth an arm if a design run's geometry
numbers look off.

### The design config, nested by mode (2026-12-14)

`data.design` was 34 flat keys. Which mode read which was discoverable only
by grepping, and three bugs came out of exactly that: a knob documented
"generate only" was read on the abselector path, `crop_to_fv` was set on a
corpus with no Fv to trim, and shape weights were applied to samples that
could never realise them.

It is now nested by owner. Each mode holds the knobs it alone reads; the
knobs both modes read stay at the top level.

```
data.design
  enable
  task_mode
    abselector   enable, full_fold, loop_fold, loop_design,
                 loop_design_rate, crop_to_fv, fv_spans_path
    generate     enable, design_rate, span_min, span_max, interface_bias,
                 shape {single, multi, chain, scaffold}
  <shared>       mask_full_prob, mask_ratio_min, identity,
                 codebook_reference, crop_mode, crop_spatial_only,
                 context_cutoff, msa_mask, template_mask, specify_*,
                 binding_*, per_class_metrics, context_ablation_radius
```

**Exactly one mode may be enabled.** Two is refused by
`DesignConfig.validate`, not resolved by precedence: a precedence rule is
invisible in the config file, so the run would train a task the file does
not appear to describe. Zero enabled falls back to `abselector`, which is
what the shipped spec turns on and what the flat `task_mode` defaulted to.

**One reader, `mol/design/config.py` (139 lines).** `DesignConfig` is the
only thing that knows the nesting. Call sites ask questions --
`enabled`, `mode`, `shared(key)`, `of(mode, key)`, `active(key)`,
`block(mode)` -- instead of indexing a dict and hoping the key is where
they remember. `from_configs` takes the whole config object, so the
trainer, the audit, `check_config`, `dump_design_cif.py` and the notebook
all resolve the same way and cannot disagree.

**Shapes became classes, `mol/design/shapes.py` (471 lines).** `DesignShape`
holds everything reusable -- feasibility, residue selection, run-finding,
centroids, and the sequence-vs-spatial split; each kind is a subclass that
declares what it needs: `SingleSpan`, `MultiSpan`, `WholeChain`,
`Scaffold`, `CdrLoops`. Two consequences worth stating:

- **`realisable`.** A shape names the compositions it can actually be drawn
  on (`WholeChain` is `("prot+partner", "multi_prot")` -- designing the only
  chain in a monomer leaves nothing to condition on). Weights are
  normalised over the realisable set per structure, so a weight can no
  longer be spent on a sample that silently falls back.
- **`spatial`.** Every region shape takes it. `False` picks a run of
  sequence neighbours; `True` picks nearest residues in 3-D, which is the
  shape an epitope or a discontinuous paratope actually has.

`AbselectorTask` now reaches the CDR path through `CdrLoops` rather than a
parallel code path, so both modes draw regions through the same base class.
`task.py` lost 245 lines to this (871 → 626).

**No back-compatibility shims.** The flat form landed after the fork and
nothing outside this repo reads it, so the `normalise()`/`LEGACY` adapter
and the three `_design_*` wrappers in `task.py` were deleted rather than
kept. Every `--set data.design.<flat>` in `TODO`, `launch_full_run.sh`,
`scripts/dump_design_cif.py`, the notebook control panel and the
`check_config` error messages was rewritten to the nested path. A stale
flat `--set` is **refused** by the config parser (`unrecognized arguments:
--data.design.full_fold`), so a missed one fails at submit rather than
training something else -- except in `check_design_consistency`, which
reads the flags as a flat dict *before* the parser and would simply not
see the mode. That is why the sweep had to cover every file, not only the
ones a run parses.

*Measured:* **1305 passed / 16 skipped / 27 subtests**, unchanged across the
migration.

### `spatial` selects a BALL, not the N nearest (2026-12-14)

Under `spatial`, ``span_min`` is now a **radius in angstrom** rather than a
residue count, and ``span_max`` plays no part: the region is every
designable residue of the chain within that radius of a uniformly-drawn
seed centroid, and how many that comes to is the STRUCTURE's answer.

**Why the old reading was wrong.** "The N nearest" is a count wearing a
distance's clothes. It takes the same number of residues from a loosely
packed surface loop as from a buried core, so "a 15-residue spatial
region" was a different physical neighbourhood in every sample -- which
makes the spatial arm uninterpretable as a *physical* question. A radius
asks one question the same way everywhere.

**What a radius buys**, measured on 250 `design_train` chains, 3 draws per
chain -- median designable residues per ball:

| radius A | 6 | 8 | 10 | 12 | 14 | 16 | 20 |
|---|---|---|---|---|---|---|---|
| median residues | 5 | 10 | 16 | 25 | 36 | 48 | 71 |
| p10 - p90 | 3-7 | 6-14 | 10-23 | 14-38 | 19-54 | 25-68 | 41-104 |

The table is in `mol/config/data.py` beside the knob, because the unit
change is invisible otherwise: the same literal `15` means 15 residues
with `spatial: false` and ~42 residues with `spatial: true`.

**MIN_OWN_CONTEXT survives the change, in both directions.** For a
designed ball it is a CAP -- a radius big enough to swallow the chain is
trimmed to the nearest `n - 20`, because a region that eats its own chain
trained at 16.5 A designed-RMSD. For `Scaffold` the same constant is a
FLOOR, because there the ball is the KEPT motif and therefore IS the
context: a radius reaching only 3 residues is grown to the next-nearest
20 rather than leaving the designed remainder stranded.

`self.radius` is kept as a float BEFORE the int cast `span_min` gets as a
count, so a fractional radius survives; `MultiSpan` forwards it unrounded
to the `SingleSpan` it builds per region. Ten tests pin the semantics,
including that a ball may exceed `span_max` (the change's whole point) and
that 7.6 A is not quietly 7.

**Open, and it matters for the shipped config:** `interface_bias` is
**inert on the spatial path**. `SingleSpan._spatial` never consults it --
only the sequence path's `_design_span` does. With `spatial: true` now
shipping for `single` and `multi`, `interface_bias: 0.5` states something
the run does not do. The faithful fix is to draw the ball's SEED from
interface residues with probability `interface_bias`, which is the direct
analogue of what the sequence path does with its segment choice.

*Measured:* suite **1315 passed / 16 skipped / 27 subtests**. Smoke test on
`design_overfit` through the real dataloader at `design_rate=1.0`: 30/30
samples designed, median 76 designed tokens post-crop; with `chain`
weighted off the own-chain context floor held at min 48 against a floor of
20, and the zero-context samples were `WholeChain` draws, which have no
own-chain context by construction. **xid 510** is the training arm.

### "MSAs off" never closed the profile leak (2026-12-14)

**`data.msa.enable_prot_msa: false` does not remove `profile`.** It removes
the HOMOLOGS. With no homologs, `profile` is a one-hot of the native
residue -- and `InputFeatureEmbedder` folds it into `s_inputs`, which
reaches the diffusion module. So the "MSAs OFF for correctness" line in
`config/train/generator.yaml` bought nothing: every design run that
predates `mol/design/msa_mask.py` trained with the answer in its inputs.

Measured on `design_overfit` through the real `get_datasets` path, one
sample, 29 designed tokens:

| | profile mass at designed tokens | `profile.argmax` == native identity |
|---|---|---|
| `msa_mask: false` (every pre-2026-12-13 run) | 29.0 | **100.0%** |
| `msa_mask: true` (the default since) | 29.0 | **0.0%** |

The mass is unchanged because a masked column is one-hot at X, not zeros --
which is what an all-X column actually produces.

**This is the leading explanation for the xid 460 discrepancy**, and it is
simpler than `mol/design/permutation.py`. xid 460's recorded config
(`/mnt/shared_storage/runs/mol1-sft/00000460_protenix-gen_lr/config.yaml`,
2026-12-11) has `enable_prot_msa: false` and **no `msa_mask` key at all** --
the feature landed in 8003998 on 2026-12-13. So 460 trained with the leak,
logged `codebook/recovery` 0.831, and reloading `2899.pt` under today's code
-- where the mask defaults ON -- gives 0.025.

**The decisive test, not yet run:** reload `2899.pt` with
`--set data.design.msa_mask=false` and see whether recovery returns to
~0.83. If it does, 460's number was reading the profile, not predicting,
and `permutation.py` is exonerated. Same shape as xid 507/508 (60 steps,
`lr=1e-12`), so ~17 minutes on one node.

**It also means the MSA-mask dropout sweep understates the mask's value.**
That sweep priced masking against a baseline that was itself leaking.

### Five selector changes, read off BoltzGen (2026-12-14)

Source read: `/mnt/user_storage/Projects/boltzgen/src/boltzgen/data/select/protein.py`
and `data/crop/multimer.py`, per the "verify against installed source" rule.
Suite after: **1330 passed, 16 skipped, 0 failed.** Catalogue updated:
`docs/sft/training_tasks.md` §3.2, §3.3, §10, §12.

**1. `scaffold` weight 0.0 -> 0.4.** It shipped off and had never been
trained. BoltzGen draws scaffold as the single most likely task on a
monomer -- 0.5 against motif's 0.3 (`data/const.py:3273`, key
`1prot_0nonprot`) -- and a monomer is exactly where `chain` is
unrealisable, so at 0.0 every monomer was split between `single` and
`multi` and never scaffolded. Resolved mix now: monomer 0.30/0.30/-/0.40,
complex 0.21/0.21/0.29/0.29.

**2. Spatial radius 15 A -> 10 A (12 A for `scaffold`).** Measured on 40
`design_train` structures, 400 draws per radius:

| radius A | 8 | 10 | 12 | 15 |
|---|---|---|---|---|
| median residues | 11 | 18 | 27 | 44 |
| p90 | 15 | 24 | 38 | 61 |
| max | 18 | 30 | 52 | 86 |
| % over 25 residues | 0% | 3.5% | 58% | 93% |

At 15 A, 93% of "regions" were over 25 residues. That is a sub-domain, and
it is what xid 510 is currently training on.

**3. `span_max` under `spatial` is now a ceiling on the RESIDUE COUNT.** It
was unused. BoltzGen's equivalent is `max_tokens` on its distance-ordered
walk (`data/crop/multimer.py:413`). At the new 10 A it bites on 3.5% of
draws -- a tail guard, not a second size knob. `MIN_OWN_CONTEXT` still
outranks it in both directions. Shipped `scaffold` motif now lands at
p10/50/90 = 20/27/30 residues; uncapped at 12 A it reached 49.

**4. `interface_bias` was INERT on the spatial path.** It shipped at 0.5
and was read only by `task._design_span`, so every `spatial: true` arm --
including xid 510 -- trained with the knob doing nothing. It now biases the
SEED, the one draw that decides where a ball lands. Measured, fraction of
regions touching another chain: **68% at 0.0 -> 80% at 0.5.**

On `scaffold` the knob INVERTS, deliberately: that ball is the KEPT motif,
so the bias holds a binding site fixed and rebuilds the protein around it --
motif scaffolding as the literature means it. New arm T6b in the catalogue.

**5. Bug found by a test written for (3): `span_max = max(span_min,
span_max)` mixed units.** On the sequence path both are residue counts and
raising the max is a kindness; spatially they are a count and a DISTANCE, so
the line read `max(10 A, 15 residues)` and silently raised every cap to the
radius -- a cap of 15 under a 40 A radius came back as 40. Now
sequence-only. The shipped config was unaffected (every radius was already
below its cap), so this would have surfaced as a quietly wrong experiment
rather than an error.

**Not ported, and why.** BoltzGen's `resect_and_reindex`
(`data/select/protein.py:620`) renumbers each design/keep block as its own
`feature_asym_id` with `feature_res_idx = arange` and drops 1-4 residues at
each boundary -- that is what enables VARIABLE-LENGTH scaffolding. Porting
it is a feature-pipeline change, not a selection change: Mol-1 feeds
`residue_index` to `RelativePositionEncoding`
(`mol/model/modules/embedders.py:147-154`) as a clipped relative offset, so
hiding the gap length means renumbering `residue_index` and `asym_id`, and
`asym_id` is what the chain-permutation loss alignment keys on -- the path
already emitting fallback warnings in xid 510. Selection-level resection
alone would NOT close it: dropped residues still leave a `residue_index` gap
of the true length. Note also that BoltzGen carries this at **weight 0 in
its default table** -- it switches on only under `chain_reindexing`. This is
a different task, not a bug in ours.

Also not ported: their `neighborhood_size` contiguous window. Each token
their distance-ordered walk accepts drags in a whole sequence window
(2-18 residues, sampled per sample), so their region is spatially compact
AND composed of runs. Ours is a bare set of residues, which is why a spatial
`scaffold` leaves ~9 designed sequence pieces where a sequence one leaves 2.
This is the highest-value remaining borrow.

Correction to an earlier note in this file: `design_neighborhood_sizes:
[2..18]` is the size of that window, NOT the region. The region size is
`num_crop`, drawn UNIFORMLY over the chain length
(`data/select/protein.py:668`) -- so BoltzGen's regions vary from a few
residues to a whole chain.

### BoltzGen task composition on protenix, and what we cannot express (2026-12-15)

Command: `launch_boltzgen_mix.sh`. Dry-run clean as xid 527.

**The mapping.** BoltzGen keys its task table on composition
(`data/const.py:3273-3300`); we carry one weight per shape and let
`realisable` do the rest, so the match is approximate by construction.
Weights chosen so the renormalised mix lands near theirs:

| composition | BoltzGen (renormalised over designing samples) | ours |
|---|---|---|
| monomer | scaffold 55.6%, motif 33.3%, standard_prot 11.1% | scaffold 57.1%, single 42.9% |
| >1 prot | protein_chains 42.1%, scaffold 21.1%, motif 15.8%, standard_prot 10.5%, interfaces 10.5% | chain 58.8%, scaffold 23.5%, single 17.6% |

`design_rate=0.9` stands in for `select_none` (0.05-0.1 per composition).
`spatial=false` on single and scaffold, because BoltzGen's regions are
built from contiguous sequence WINDOWS; our spatial path returns a bare
set of residues and shatters the region (measured below). Sequence is the
closer approximation until the window dilation lands.

**MEASURED: our spatial regions are shattered.** Contiguous designed runs
over 150 samples on 8 protenix structures:

| shape | draws | pieces med | p90 | max | designed tokens med |
|---|---|---|---|---|---|
| single | 21 | 6 | 8 | 10 | 10 |
| multi | 36 | 10 | 14 | 18 | 27 |
| scaffold | 56 | 10 | 27 | 40 | 80 |
| chain | 37 | 4 | 34 | 50 | 106 |

`single` puts 10 designed residues in 6 pieces -- under two residues per
fragment. That is a scatter, not a region, and it is the leading
explanation for xid 519's high `rmsd_designed` (median 8.86, max 49.4)
against xid 496. NOTE xid 496 is NOT a valid comparison regardless: it
loaded its OWN `checkpoints/499.pt` (500 steps already trained) and
predates the shapes module entirely (flat `full_fold_span_min/max 5/30`,
one contiguous span).

### Missing tasks and features, against BoltzGen's selector

Ranked by what they would change. Source:
`/mnt/user_storage/Projects/boltzgen/src/boltzgen/data/select/protein.py`.

1. **Neighbourhood-window dilation** -- each residue their distance-ordered
   walk accepts drags in a contiguous window of `neighborhood_size`
   residues (2-18, sampled per sample, `crop/multimer.py:368-401`). Their
   region is compact in space AND made of runs; ours is a bare set. This
   is the cause of the shattering table above and the highest-value item
   on this list.
2. **`select_nonprot_interface` -- pocket design** (`protein.py:750`).
   Pick 1..N non-protein chains, rank protein tokens by NOISY distance to
   them, design a random count of the nearest. Weighted **0.2** on
   `1prot_>0nonprot`. We have no shape for this at all, and protenix is
   full of ligands. Probably the biggest missing TASK.
3. **`select_protein_intefaces` -- interface design** (`protein.py:787`).
   Pick a subset of chains, rank their tokens by noisy distance to the
   REST, design a random count. Weighted 0.1. Our `interface_bias` only
   biases where an existing shape lands; nothing designs the interface
   itself.
4. **`select_standard_prot` designs EVERY protein chain at once**
   (`protein.py:743`), ours designs exactly one. Weighted 0.1 everywhere.
5. **Whole-chain design on a MONOMER.** Their `select_standard_prot` runs
   on a monomer -- full inverse folding with no context. Our
   `WholeChain.realisable = ("prot+partner", "multi_prot")` excludes
   monomers by construction, so the pure inverse-folding task is
   unreachable. Deliberate (MIN_OWN_CONTEXT), but it IS a missing task.
6. **`select_protein_chains` picks a random SUBSET of chains**
   (`protein.py:772`, `num_selections = random.choice(arange(1, n))`).
   Ours designs exactly one. Weighted **0.4** -- their largest multimer
   task.
7. **Uniform region size.** `num_crop` / `num_selected` are drawn
   UNIFORMLY over the chain length (`protein.py:668`, `:767`), so regions
   run from a few residues to a whole chain. Ours are bounded by
   span_min/span_max. (Correcting an earlier note in this file:
   `design_neighborhood_sizes [2..18]` is the WINDOW size, not the region
   size.)
8. **Distance noise.** `distance_noise_std: 1` (boltzgen.yaml:188) jitters
   distances before the sort, via `min_token_distances`. Our `ball()`
   sorts exact centroid distances -- no jitter, so the same seed always
   yields the same nesting of regions.
9. **Partial structure conditioning.** `structure_condition_prob: 0.4`
   with `structure_crops` drawing 2-5 substructures
   (`protein.py:566`, `substructure_neighborhood_sizes [2..24]`). 40% of
   their samples are given some substructure coordinates and asked to
   build the rest. We borrowed the draw loop for `multi` (a DESIGN shape)
   but have no conditioning use of it.
10. **Secondary-structure conditioning.** `ss_condition_prob: 0.1`
    (boltzgen.yaml:190). We have no SS channel.
11. **Per-composition weights.** Theirs is one weight per
    (shape, composition); ours one per shape. The table above is the
    closest our mechanism can get.
12. **Mixing CDR design with general design.** Their antibody table
    carries `select_antibody_loops` 0.5 ALONGSIDE scaffold/motif/chains
    in one table (`const.py:3321`). We refuse two task modes, so an
    antibody corpus cannot mix CDR design with general design in one run.
13. **`resect_and_reindex` / variable length** -- see the 2026-12-14 entry;
    still a feature-pipeline change, still weight 0 in their default table.

Also still open from the PXDesign read (2026-12-14): `hotspot` as an
UNGATED channel (ours is gated on `has_antibody`, `blank.py:774`), the
kept-motif distogram as positive conditioning
(`ConditionTemplateEmbedder`), and deleting `profile` from `s_inputs`
rather than masking it (`pxdesign/model/embedders.py:111`).

### `multi` replaced by `interface`; three crash fixes (2026-12-15)

Suite: **1346 passed, 16 skipped, 0 failed.**

**`InterfaceRegion` replaces `MultiSpan`** -- BoltzGen's
`select_protein_intefaces` (`data/select/protein.py:787`) ported. Split the
protein chains into a redesign side (uniform 1..n-1) and a target side
(everything else, ligands included), rank the redesign side's residues by
NOISY distance to the target, design a uniform 1..all of the nearest.
`noise_std` is their `distance_noise_std` (1.0): a hard ranking is a rule
the model learns exactly, teaching it the cutoff rather than the interface.

`MultiSpan` is deleted, not deprecated. It drew 2-5 disjoint spans with no
reason to prefer one place over another -- a task neither reference
implementation asks for, and the worst offender for the shattered-mask
problem below.

Measured on 30 multi_prot design_train structures, 150 draws: designed
residues p10/50/90 = **19/157/426** (max 1339), median 26% of the
assembly. Draws of <=10 residues are **100% within 5 A of the partner** --
the ranking works; the median draw is simply much larger than any
interface, which is the uniform sizing being faithful.

Distinct from `interface_bias`, which only moves ANOTHER shape's region
onto a contact. Here the interface IS the region.

**Three fixes from xid 529's exceptions.** Both exception types traced to
one cause: the design window had grown to the size of the crop
(`mean_window_residues` 334-388 against `train_crop_size` 384).

1. `chain_permutation/heuristic.py:610` -- entities come from the LABEL
   (`label_full_dict`, the whole structure), asyms from the cropped
   PREDICTION. A crop that left no room for a chain dropped its entity and
   `[ent]` raised `KeyError: 0`. Caught upstream by a broad
   `except Exception`, so the symptom was NOT a crash but a silent fall
   back to the unpermuted label, on exactly the symmetric multimers that
   need the correction. Now `.get(ent, [])`.
2. `DesignCropper.prefer_method` -- ContiguousCropping keeps ONE INTERVAL
   PER CHAIN, so what it must afford is the sum of interval WIDTHS, while
   the crop guarantee asserts on the token COUNT. They disagree exactly
   when the task is sparse, which is what
   "ContiguousCropping dropped 25 of 346 resolved task tokens that fit in a
   crop of 384" was: they fit, but not contiguously. New
   `task_fits_contiguously` gates on width. The guarantee was left as
   strong as it was -- it caught this.
3. `max_design_fraction` on the generate block, default **1.0 (off)**.
   Nothing bounded how much of a chain a shape could take: `Scaffold`
   keeps a motif and designs the rest, `WholeChain` takes all of it. Every
   component downstream -- crop budget, chain permutation, the context
   floor -- assumes a chain has something left. Applied once in
   `GenerateTask.region` rather than inside each shape, per chain rather
   than per assembly, and it never empties a task.

**Test-suite fallout, for the record.** 31 failures appeared that were NOT
caused by these changes: `abselector.enable` was flipped True -> False in
`mol/config/data.py`, so every fixture that enabled design without naming
a mode hit the no-default refusal. Fixed by naming the mode in the
fixtures, which is what a real run does and is robust to whatever ships
next. One more came from turning protein MSAs on --
`test_the_shipped_spec_has_msas_and_templates_off` asserted a fact that is
no longer true and was rewritten.

### MSA was never missing -- the lookup key was wrong (2026-12-15)

**The headline: `design_train` had 100% MSA coverage on disk the whole time.**
It was never wired up, and every coverage number measured before this entry
was measuring a bug in the measurement.

`msa_featurizer.py:488` keys the lookup on
`bioassembly_dict["sequences"][entity_id]` -- the canonical ENTITY sequence
stored in each bioassembly pickle. Measured on 150 design_train structures:

| key used | unique seqs | hit in protenix index |
|---|---|---|
| resolved residues (wrong) | 546 | 196 -- **35.9%** |
| entity sequences (correct) | 528 | 528 -- **100.0%** |

A string rebuilt from resolved residues drops every disordered loop, which
antibodies have constantly, so it matches almost nothing. That one mistake
produced a chain of wrong conclusions: "~5,459 sequences missing", "34.6%
covered", "850 PDB ids have no MSA", and a whole discussion about
downloading from the ColabFold server. All void. No downloads are needed.

**Fix:** `**deepcopy(PROTENIX_MSA_TEMPLATE)` added to `design_train`,
`design_eval` and `design_overfit` in `mol/config/data.py` -- reusing the
existing constant rather than duplicating six paths. Without it those sets
fell back to the GLOBAL msa block, whose `prot_msadir_raw_paths` is
`$MOL_ROOT_DIR/mmcif_msa_template`, a directory that DOES NOT EXIST.

**Verified through the real dataloader:** median MSA depth **1 -> 16,384**.

**The leak changes character with real MSAs.** `profile.argmax == native` at
designed tokens, measured against `restype_clone` (the pre-blanking copy --
NOT `restype`, which is already UNK there):

| | single-sequence (before) | real MSAs (after) |
|---|---|---|
| `msa_mask=false` | **100%** | **33.6%** |
| `msa_mask=true` | 0% | **0%** |

So `msa_mask` has gone from load-bearing to defensive: the profile is now a
genuine conservation signal (median per-position max 0.49-0.55) that agrees
with the native a third of the time, which is what an MSA is for.

**Templates were never broken.** They return 4 templates per sample, fully
populated (`template_aatype` (4, 512), `template_distogram`
(4, 512, 512, 39)). The earlier "0 template rows" was reading
`template_restype`, a key that does not exist -- `.get()` returned None and
the probe scored it 0. `hmmsearch.a3m` is present in 100% of 400 sampled
protenix dirs, kalign is at /usr/bin/kalign, and train-stage
`max_template_date` is 3000-01-01 so nothing is date-filtered.

**BoltzGen's MSA store, for the record.** `/mnt/shared_storage/datasets/
boltzgen/msa/` has three parts: `all/` (34G, a3m, two layouts -- A is
`<PDB>/msa/<chain>/`, B is one level deeper at `<chain>/0/`), `npz/` (101G,
BoltzGen's packed format -- `sequences`/`deletions`/`residues` arrays, NOT
a3m, would need a converter), and `query/` (Protenix-style JSONs carrying
the entity sequence). It contributes 4.9% on top of protenix for this
corpus and is redundant here; its value is elsewhere.

### Dilation, the audit split, and the restarts (2026-12-15)

Suite: **1386 passed, 16 skipped, 0 failed.**

**Window dilation** (`DesignShape.window` / `dilate`, shipped 8 for
`interface` and `nonprot_interface`). Measured on 25 multi_prot protenix
structures, 120 draws per setting:

| window | pieces med | p90 | residues med | residues/piece |
|---|---|---|---|---|
| 1 | 13.0 | 20.0 | 48.5 | 3.7 |
| 4 | 5.0 | 7.1 | 51.0 | 10.2 |
| **8** | **4.0** | 6.1 | 52.0 | **13.0** |
| 16 | 2.0 | 4.0 | 54.5 | 27.2 |

Same region size, spent on runs instead of scatter. Dilation happens INSIDE
the accumulation loop, not after -- dilating afterwards would overshoot the
uniform draw by a factor of `window` and make the sizing a lie.

**Audit counters split.** `banked_set_exceeds_the_crop` says in its own
message that it is "a crop-size decision rather than a bug" but was summed
into `design/violations`; xid 533 logged 490 violations of which 449 of
1000 samples were that flag. Now `design/budget_flags` carries them and
`design/violations` stays a bug signal. `DesignAudit.BUDGET_FLAGS`.

**Restarts.** xid 532/533 stopped at steps ~1000 (checkpoints 499.pt and
999.pt kept) and resubmitted as **534** `design-abselector` and **535**
`protenix-boltzgen-mix`, with `crop_to_fv=true`,
`design_epitope_channel.enable=true`, and explicit MSA/template flags.

**A shell trap worth remembering.** A `#` comment placed INSIDE a
backslash-continuation silently truncates the command -- everything after
it becomes a separate command -- and `bash -n` passes. Caught before
submitting; both launch scripts now keep comments above the command and
were verified by expanding them and counting the flags that actually reach
the submitter (27 and 32).

### Success criteria

Status as of 2026-12-11.

| | criterion | status |
|---|---|---|
| 1a | `sequence_loss` leaves 2.9957 and falls; 8 structures memorised | ✅ Task 7, xid 340, 100% recovery on 8 structures |
| 1c | CDR sequence recovery beats a germline-frequency baseline | ✅ **superseded and exceeded.** The corpus is protenix under `generate`, not CDRs, so germline frequency is not the right floor; `codebook/recovery` 0.530 against a 1/20 = 0.05 uniform floor is the comparable number (xid 460) |
| 1c | designed-region CA RMSD no worse than the `design_sequence = 0` control | ⚠️ **not applicable to the codebook path** — there is no `design_sequence` term to zero. `rmsd_designed` is flat at ~14.6 Å throughout, so identity recovery is not being bought with geometry; recovery's `DECODE_THRESHOLD` is a **local** 0.5 Å test and is independent of global RMSD |
| 1c | held-out folding lDDT does not degrade — the prior-erosion alarm | ❌ **OPEN — the one thing left.** xid 462 is running with `protenix_recentPDB`, `eval_at=0` for the base-checkpoint reference, `eval_interval=2000` |
| 1c | epitope agreement (Stage 0 label) beats the untrained baseline | ⏸ deferred with Stages 3/4, which Task 0c closed |

### The three ways this fails silently

1. **`sequence_loss` pinned at exactly 2.9957** — the head is frozen (Task 6,
   trap 3) or its EMA copy is (trap 4).
2. **Nothing is ever designed** — the `cdr_group` annotation is missing or
   all-zero (Task 2), so the blanker finds no loops, every sample falls
   through to plain folding, and the sequence loss never fires. Log
   `n_cdr_groups` and `n_design` per sample, as ABSelector does, and alarm on
   a run whose design fraction is 0.
3. **The model learns to copy** — if framework positions leak into the loss,
   recovery looks excellent and design ability is zero. The loss must select
   designed positions only.

---

### Stage 1d — variable-length CDR design (indels)

**Added 2026-12-07.** Rajesh made insert/delete a hard requirement: CDR-H3
length is a design variable, not a given. Our set runs 2–32 residues, median
12, p95 21 (Task 4d). Everything in Stage 1a–1c is fixed-length — the blanker
trims a loop in place and preserves the residue count.

**The research result that makes this cheap (3-0 verified against three
independent systems): nobody does indels inside the model.** A concrete
integer length is drawn *before* the forward pass and the token array is
built at that length.

| system | mechanism |
|---|---|
| RFdiffusion | `ContigMap.get_sampled_mask()` draws `random.randint(lo,hi)` and rewrites the contig as a fixed `f"{L}-{L}"`; `L_mapped` frozen in `sample_init()` |
| RFantibody | `-l H3:5-13`; `adjust_loop_lengths` does `random.choice` per loop in `AbSampler.sample_init`, **not** `sample_step` |
| BoltzGen | `num_residues: 3..21`; `schema.py` draws at **parse time** then `Structure.insert(...)` |

So Mol-1's frozen tokenizer needs **no insert/delete tokens**. It cannot have
them anyway: `z` is `[N_tok, N_tok, 448]` and relative position encoding is
built from five per-residue counters (`asym_id`, `residue_index`,
`entity_id`, `sym_id`, `token_index`, `embedders.py:126-132`) — an insertion
would resize a square tensor between layers.


**Task 14a — What the relative position encoder tells the model about a
designed loop. ✅ MEASURED (2026-12-08)**
*Closes the plan's open item "for Mol-1 this flags relative positional-encoding
bookkeeping as a distinct must-implement step". Measured, not argued:
`/mnt/user_storage/scratch/relpos/study.py`, 66 design samples drawn through
the real dataloader, 351 designed loops.*

### The mechanism, read off BoltzGen rather than inferred

BoltzGen runs Algorithm 3 on **`feature_res_idx` / `feature_asym_id`**, which
are separate token fields from `res_idx` / `asym_id`
(`data/tokenize/tokenizer.py:56`, `data/feature/featurizer.py:712`). Only the
first pair reaches `RelativePositionEncoder`
(`model/modules/encoders.py:53-57`) — and note the asymmetry, since
`token_index`, `entity_id` and `sym_id` are read unprefixed.

`resect_and_reindex` (`data/select/protein.py:622`) rewrites them. It splits
the token array at chain breaks **and at design-mask breaks**, then for each
resulting segment `i`:

```python
tokens["feature_asym_id"][s:e] = i          # each segment its OWN chain
tokens["feature_res_idx"][s:e] = np.arange(e - s)   # renumbered from 0
```

Because `b_same_chain` is computed from `feature_asym_id`, every pair spanning
a designed region collapses to the different-chain sentinel. The sequence
separation across the design is **deliberately hidden**.

**It is called by exactly two selectors — `select_motif_binder` and
`select_scaffold_binder`. `select_antibody_loops` does NOT call it**
(`protein.py:810-839`; it only sets `design_mask`). So BoltzGen's own antibody
mode keeps native numbering, which is exactly what Mol-1 does today. Mol-1 is
not behind here; the two agree.

That is coherent rather than an oversight: in CDR redesign the loop length is
*given*, and in de novo binder design it is being *invented*.

### What it is worth, measured

| | native (Mol-1 = BoltzGen antibody) | reindexed (BoltzGen binder) |
|---|---|---|
| designed loop length readable from the pair map | **351 of 351 (100%)** | **0 of 351 (0%)** |
| anchor offset *equals* loop length + 1 | **350 of 351** | — |
| pair entries sent to the different-chain sentinel | 64.3% | 78.5% |

The one exception is offset 15 against a 13-token loop — still a tight bound,
consistent with a numbering gap or an undesigned residue inside the span.

So under native numbering the encoder does not merely hint at the loop length,
it **states it exactly**. For fixed-length redesign that is correct and
harmless: the length is an input, not something the model should invent. For
variable-length work it is a leak, and worse, it is *wrong* the moment a
different length is imposed at inference than the numbering implies.

### What reindexing costs, so the trade is explicit

| pairs | share of INFORMATIVE such pairs destroyed |
|---|---|
| context ↔ context (neither token designed) | **9.0%** |
| designed ↔ context | **100%** |

15.5% of all pair entries change bucket. The 9% is the real but modest price
paid by framework and antigen context. **The 100% is the trade itself:** a
designed residue loses every sequence-offset cue to the framework it must
graft onto, and must rely on the anchor *coordinates* — which are given — and
on its position within the loop. That is precisely what has to be surrendered
to make length a free variable, and it is not free.

### Consequence for the ladder

- **Stage 1 (fixed-length CDR redesign) changes nothing.** Native numbering is
  right, BoltzGen agrees, and no leak exists because the length is supplied.
- **Task 14/15 (variable length) must implement the reindex**, or the outer
  length loop will hand the model a numbering that contradicts the length it
  was asked to build — the failure `reset_res_index` exists to prevent, and
  the reason it appears in 100% of BoltzGen's 21 antibody scaffold specs.
- The verification for Task 14 should assert the measurement above directly:
  with reindexing on, loop length must be unreadable from the pair map
  (0 of N), and context-pair loss should sit near 9%.

**Task 14 — the outer loop.** Five steps, all in the data pipeline:

1. Parse the design spec into per-loop length ranges.
2. Draw one length per loop with `dfutils.sampling.seeds.derive`, so 16
   loader workers agree and the run replays.
3. **Excise** the native CDR residues and **insert** N blanks, each `UNK`
   with `N CA C O CB`. The catch: `get_reference_features` never re-consults
   the CCD — it reads `ref_pos`/`ref_mask`/`ref_element`/`ref_charge` off
   annotations baked onto the `AtomArray` at parse time, so fabricated
   residues must arrive carrying them. Safe to use one canonical stub: the
   5-atom reference geometry is effectively identical across residue types
   (CB varies **0.018 Å**, below within-type noise), so it leaks nothing.
4. **Renumber** `residue_index` and `token_index`. Insertions leave a gap and
   the model would read the loop as further from its neighbours than it is.
   BoltzGen ships `reset_res_index` in **21 of 21** antibody specs; in its
   parser, insertions are applied at `schema.py:2339` *before* the reset at
   `:2507`.
5. Rebuild `design_mask` and `restype_clone` over the inserted positions.

*Where:* `mol/design/blank.py` plus a small spec parser. `cropping.py`, the
featuriser and `mol/model/` are **untouched** — that is the point of
resolving length outside the network.

**Task 15 — length policy.** Global budgets ("all six CDRs total 40–60") by
**rejection sampling**, copied from RFdiffusion: redraw until it fits, bail
after 100,000 attempts. At inference, enumerate K lengths × N samples and
rank; BoltzGen draws one length per **batch**, not per design.

**Do we need multi-length training?** Probably not, and we cannot afford it.
None of the three systems trains a length model — length is a user input at
inference, and length diversity comes from the dataset. At `max_steps 2000`
with batch 1 per rank we draw 2,000 samples against 2,255 structures, so we
do not finish one pass; there is no budget to multiply by lengths. If we want
length variety in training it should ride on draws we are already paying for
(vary the length of an existing sample) rather than adding passes.

**Blocked on Task 8a.** An inserted residue has no native identity to erase,
so `restype = UNK` is its only possible cue — and that is indistinguishable
from an unresolved residue. Variable length needs the explicit design channel.

**Adopt BoltzGen's excision semantics while doing this.** Deleting the native
CDR rather than renaming it to UNK makes the MSA/profile leak (Task 7a)
*structurally impossible* instead of policed, and retires that guard.

**Verification.** Over 1,000 draws the per-loop lengths match the declared
ranges and the global rejection loop terminates; token count equals the drawn
total before any denoising step; residue indices are contiguous after
insertion, and a run *without* the reset differs measurably (proving it is
wired); a fabricated residue's `ref_*` annotations match the canonical stub.

**Task 16 — side chains in one pass: recompute `s_inputs` and the atom array
from the predicted sequence.** *Rajesh's proposal, 2026-12-07. Inference-time
only.*

Today a designed residue is placed as a 5-atom stub and never gets a side
chain, because the atom set is decided in the data pipeline before the model
runs. The usual fix is a full second pass: predict the sequence, rebuild the
complex, re-fold. This is a cheaper middle path.

*The scheme.* After the trunk and the sequence head have run, keep `s_trunk`
and `z_trunk` **as computed from the UNK input**, and recompute only:

| recomputed | level | why it is free of shape conflicts |
|---|---|---|
| `ref_pos` / `ref_mask` / `ref_element` / `ref_charge` | atom | CCD lookup on the predicted residues |
| `atom_to_token_idx` | atom→token | rebuilt for the new atom set |
| `x_noisy` | atom | drawn at the new `N_atom` |
| `s_inputs` | **token** | re-run `InputFeatureEmbedder`'s atom encoder — **same `[N_tok, 449]` shape** |

*Why it type-checks.* Every interface into `DiffusionModule.forward` is
either token-level (`s_inputs`, `s_trunk`, `z_trunk`) or atom-level
(`x_noisy`, `ref_*`), and the only bridge is `atom_to_token_idx`
(`diffusion.py:500, 520, 579, 590`). **Changing the atom count does not change
the token count** — tokens are residues. So `s_trunk` and `z_trunk` keep both
their shape and their value.

*Why it is cheap.* The 48-block trunk is **not** re-run. Only the CCD lookup
and `InputFeatureEmbedder`'s 3-block atom encoder repeat, both atom-level.
The O(N_tok^3) triangle operations are paid once. This is the distinction
from a full second pass.

*Why stale `z_trunk` matters less than it sounds.* `z` is per-token. Side-chain
geometry is sub-token detail a token-pair representation never carried, so the
staleness is concentrated in `s_trunk`.

*The real objection — distribution shift.* `DiffusionConditioning`
concatenates `s_trunk` and `s_inputs` and LayerNorms them
(`diffusion.py:75-77`), and in every training example those two were computed
from the **same** atom array. This feeds "context says unknown residue"
alongside "chemistry says tyrosine" — a combination the model has never seen.
Task 8a reduces the incoherence (the trunk's UNK is now labelled *designed*
rather than ambiguous) but does not remove it. Empirical, not fatal.

*What it does NOT do, recorded so it is not over-claimed:*
- **Not variable length.** That changes `N_tok`, hence `s_trunk`/`z_trunk`
  shapes, so Tasks 14-15's outer loop is still required. This gives variable
  *atoms per residue*, a different axis.
- **Does not resolve the codebook constraint.** That is a *training-time* leak
  — identity legible from atom count or ideal geometry corrupts the sequence
  loss. This runs at inference, where there is no loss to corrupt. The 5-atom
  stub and the `ref_pos` overwrite must stay in training regardless.
- **Cannot be used in training** without solving atom correspondence:
  `MSELoss` pairs atoms by index against a label whose side chain the blanker
  deleted (`blank.py:406`), so generating 14 atoms leaves 9 unscored.

*Verification — a three-way comparison on held-out antibodies:*

| arm | expected role |
|---|---|
| (a) this scheme, fused single pass | the candidate |
| (b) full two-pass refold (trunk recomputed) | upper bound |
| (c) current 5-atom stub | floor |

Measure side-chain RMSD over designed residues, plus wall-clock. If (a) is
close to (b), it is the right default. If (a) tracks (c), the distribution
shift is confirmed and the two-pass route stands.

### Stage 1e — the sampler hazard that blocks zero-shot inpainting

**Found 2026-12-07, verified in this repo.** The cheapest route to designed
backbones is RePaint-style pinning — keep non-designed atoms fixed at each
noise level. `dfnv/mol1gen` already does this with pinned CA RMSD 0.0000 Å.
It will be **wrong in Mol-1** for two independent reasons.

**(a) The frame bug.** `generator.py:208` calls
`centre_random_augmentation(x_l, N_sample=1)` as the **first statement inside
every denoising step**, and `mol/model/utils.py:34-41` defaults
`s_trans=1.0, centre_only=False` — a fresh random rotation and 1 Å
translation per step (AF3 Alg. 19). The function **returns coordinates only;
the transform is discarded**, so pinned reference coordinates sit in a stale
frame at every noise level and nothing can re-apply it without changing the
signature.

Three fixes, least to most invasive:
1. `centre_only=True` at sampling — the parameter already exists. But the
   checkpoint was *trained* with augmentation, so unconditional fold quality
   must be re-measured. **This is the gate.**
2. Return the transform and re-apply it to the pinned coordinates.
3. Per-step Kabsch alignment over the fixed atoms — what **Boltz-1 actually
   does** (`weighted_rigid_align` after every reverse step,
   `alignment_reverse_diff=True` in both Boltz-1 and Boltz-2 params).

**(b) Replacement is biased regardless of the frame.** The heuristic has no
accuracy guarantee and produces boundary inconsistency between pinned and
generated regions (Wu et al., NeurIPS 2023); RePaint's own resample/jump-back
exists to harmonise that seam. Our measured 0.96–3.35 Å on designed CAs
against 0.0000 Å on pinned ones is consistent with a working but biased
conditional.

**Sampler knobs already reachable, no retraining.** `sample_diffusion:
{gamma0: 0.8, gamma_min: 1.0, noise_scale_lambda: 1.003, step_scale_eta: 1.5,
N_step: 200, N_sample: 5}`. Setting `gamma0=0` removes the churn term
identically. Correction worth recording: `gamma0=0` with the shipped
`eta=1.5` is a deterministic but deliberately **over-scaled** Euler step, not
the probability-flow ODE — that needs `eta=1.0` as well. And `gamma0=0` does
**not** remove the per-step SE(3) augmentation; they are independent
stochasticity sources.

**A route that avoids both hazards entirely.** BoltzDesign1 inverts Boltz-1
by optimising the **input sequence representation** against the trunk's
distogram and confidence heads — *"utilizing only the Pairformer and
Confidence modules"*. The diffusion module is on none of the gradient paths,
so neither the augmentation nor the sampler stochasticity can bite. Repo
exposes `--distogram_only`. Cost: backprop-to-input through 48 blocks is
memory-heavy. This is also the cheap way to **screen candidate lengths** —
rank with the trunk alone, then spend `N_step 200 × N_sample 5` only on
survivors.

## Stage 2 — Inference-time search (no training)

With Stage 0's best-discriminating scorer in hand, the cheapest remaining gain needs no
weights touched at all. Two mechanisms, both in `dfutils.recipe.search`:

- **Best-of-N with staged filters.** Generate N, cut hard on cheap metrics
  (Cys content, max-AA fraction, liability motifs, scRMSD), refold only the
  survivors, rank by the Stage-0 combination, cluster by Foldseek/TM-align and
  take the best per cluster. This is PXDesign's entire recipe: 10,000+ designs
  → 10–100 passing both filters. The earlier analysis of `dfnv/mol1gen`
  concluded the same thing — *what is missing versus PXDesign is a filter/rank
  stage, not more generator.*
- **SMC / Feynman-Kac resampling over the denoising loop.** Carry a particle
  set through the sampler and resample on a cheap intermediate value estimate.
  Converts verifier quality into output quality with a single cost knob and no
  gradient. Mol-1's sampler already fits: the reweighting point is between
  line 250 and the next iteration's augmentation.

Everything this stage scores is Stage 3's training set. Nothing is wasted.

---

## Stage 3 — ReST / RAFT (the recommended way to move the weights)

Repeat 2–3 rounds:

1. **Grow.** Sample `n` designs for each of ~2,000 conditions with the current
   adapter. Embarrassingly parallel, spot-eligible, resumable
   (`dfutils.ray.fanout`).
2. **Score.** The Stage-0 verifier stack, run once per candidate, as expensive
   as you like — this is where the off-policy move buys you something.
3. **Filter.** Top-k per condition plus an absolute threshold, so easy targets
   cannot flood the set. Pareto-filter across ipTM / scRMSD / liability rather
   than collapsing to one scalar early.
4. **Improve.** Plain LoRA SFT on the survivors, re-using the Stage-1 trainer
   **unchanged**. Optionally reset to the Stage-1 adapter each round rather
   than compounding, which bounds drift.

Why this and not GRPO: no log-probs, no SDE rewrite, no actor topology, no
weight broadcast, no KL term — and the scored-candidate corpus is a permanent,
reusable asset, whereas on-policy rollouts are discarded the moment they are
consumed. If you later want a stronger objective on the same corpus,
**Diffusion-DPO on verifier-ranked pairs** is the natural upgrade and still
needs none of the RL infrastructure.

**Known limit, stated plainly:** ReST selects from the current distribution's
support. If Mol-1 never samples a good CDR-H3 for a target, no amount of
filtering invents one. Watch for round-over-round gain flattening while
candidate diversity collapses; that is the signature that says the ceiling is
the support, and it is the real trigger for Stage 4.

---

## Stage 4a — DRaFT-K: direct reward backprop (the recommended RL rung)

Researching the frameworks turned up a method that fits these constraints far
better than GRPO, and it changes this stage.

**Direct reward backpropagation** — DRaFT (Clark et al.) and AlignProp
(Prabhudesai et al.) — skips policy gradients entirely: differentiate the
reward with respect to the generated sample and backprop through the last `K`
denoising steps. Reported efficiency against policy-gradient RL is not
marginal: AlignProp claims **25× the sample and compute efficiency of PPO**,
and DRaFT reports **>200× faster** than DDPO-style RL on an aesthetic reward.
Treat those as the authors' own numbers on text-to-image, so directional
rather than transferable — but the mechanism behind them is real and it is
simply that a reward *gradient* carries vastly more information per sample
than a scalar reward times a log-prob.

**Why it fits Mol-1 specifically, where GRPO does not:**

1. **It needs no tractable log-probability.** The entire SDE-sampler blocker
   from §2 of the critique disappears. You backprop through the *existing*
   Algorithm-18 sampler as written.
2. **The frame problem becomes benign.** `centre_random_augmentation` samples
   its rotation independently of `x`, so per step it is a fixed linear map —
   differentiable, and nothing special has to be done about it. Compare
   accounting for it inside a transition density.
3. **AlignProp's own memory recipe is already Mol-1's setup**: LoRA adapters
   plus gradient checkpointing, and "if bottlenecked by GPU memory, use K=1."
   Mol-1's diffusion module already runs with
   `use_fine_grained_checkpoint: True`.
4. `K` is a single honest cost knob. Start at **K=1**, raise only if it helps.

**The real constraint, stated plainly: the reward must be differentiable and
in-process.** Gradients cannot cross the Ray Serve boundary, and Mol-1 cannot
import boltzgen. That rules out the obvious "use an independent co-folder as
the reward." Three ways out, in order of preference:

- **(recommended) Train a small differentiable critic head on the Stage-0 and
  Stage-3 scored corpus**, then DRaFT through the critic. It is in-process by
  construction, cheap, and it is trained against the *honest* multi-verifier
  stack including the non-differentiable terms (Rosetta `sc`, PLIP, liability
  filters) that can never be gradient terms themselves. BoltzGen already has
  this shape in `critic_owner.py` and `reward/refold/critic.py`.
  **Risk to watch:** the surrogate inherits its teacher's errors, so held-out
  oracle checks against the full stack are mandatory, not optional.
- Put a second differentiable co-folder in the Mol-1 image. The
  `boltzgen-mol1:1` image proves two lineages can coexist; this is work, not
  research.
- Use Mol-1's own confidence head. Cheapest, and self-scoring — acceptable
  only as a smoke test.

Non-differentiable metrics keep their job: they stay **gates and filters**,
exactly as in Stages 2–3.

**The honest caveat, and it is the important one.** Direct backprop
over-optimises a reward *faster* than policy gradient does — this is the
documented failure mode of the method, not a hypothetical. With a near-chance
verifier that is a liability rather than a feature: you would reach the
verifier's blind spots sooner. **So the Stage-0 gate binds harder here, not
less.** Mitigations, all cheap: K=1, LoRA only, a KL or L2 anchor to the
Stage-1 model, and early stopping on a held-out oracle rather than on the
training reward.

Estimated cost: comparable to a ReST round's *training* step, with no rollout
fleet — order **50–150 GPU-h**, against ≳3,750 for a GRPO campaign.

## Stage 4b — GRPO, probably never

Keep it on the map, but the bar is now three conditions, not two: Stage 0
passed with within-group Spearman ≳ 0.3; ReST **and** DRaFT-K have both
plateaued; and the budget exists. If that day comes:

1. `mol/model/sde_sampler.py` — an SDE-form sampler with **one** shared
   transition function used by both `sample()` and `evaluate_log_probs()`, so
   the importance ratio is exactly 1 at initialisation. Validate it reproduces
   Alg-18 sample quality before anything else.
2. Settle the frame question: `centre_random_augmentation` per step either
   stays (and the log-prob accounts for it) or is replaced by a fixed frame
   (and sample quality is re-measured). Do not guess.
3. Then the loop itself is the small part — 600 lines, per the table above.
   Port the shape, not the code: RLOO advantage from
   `dfutils/recipe/advantage.py`; invalid members **kept in place and
   zero-weighted** (slicing changes K and perturbs the recomputed log-probs);
   advantages **never pooled across conditionings** (pooling teaches the model
   to prefer easy targets); order-preserving gather; `freeze_trunk` so only the
   denoiser trains and the weight broadcast stays cheap.

---

## Being critical of the dataset

You asked me to use what exists and be critical. Using
`/mnt/shared_storage/datasets/pdb_antibody/8_training_data` (18,275 instances,
`build_full_manifest.py`, resolution + QC filters already applied) and
`/mnt/shared_storage/.cache/mol1/design_data_v3` (~2,389 prepared CIFs with
`.native.json` sidecars, 44,168-row `indices.csv`). Six problems, roughly in
order of how much damage they do:

1. **The sampling weight is actively wrong for antibodies.**
   `get_weighted_pdb_weight` (`mol/data/pipeline/dataset.py:956`) is
   `weight ∝ Σ α·chain_count / cluster_size`. Antibody V-domains all collapse
   into one or two enormous 40%-identity clusters, while each antigen is a
   near-singleton. Reusing the `weightedPDB` slot as-is therefore samples the
   **antigen** chains preferentially and starves the CDR crops — the exact
   opposite of the intent. Antibody-specific weights are mandatory, not a
   refinement. (Note `get_antibody_clusters()` at `mol/data/utils.py:49` is
   defined but never called — it is dead code, not a live down-weighting.)
2. **Cluster IDs silently collapse.** Lookup is by `pdb_id_entity_id` against
   `clusters-by-entity-40.txt`. Prepared/renamed structures (`7amr_v1`) miss,
   get `NotInClusterTxt`, and **share one cluster's weight** — which, with the
   `1/cluster_size` formula, means a large fraction of the set competes for a
   single slot. A `repair_cluster_ids.py` existed on the abandoned branch,
   which says this was hit before. Assert on the `NotInClusterTxt` fraction at
   prep time and fail loudly above a few percent.
3. **18,275 instances is not 18,275 examples.** PDB antibodies are
   catastrophically redundant — therapeutic mAbs are deposited dozens of
   times, often with the same CDR-H3. Deduplicate and split on **CDR-H3
   sequence identity**, not entity-40 and certainly not randomly. A random
   split here leaks the test set into training almost by construction.
4. **No MSAs — ANSWERED 2026-12-13, and the answer is bad.** The `mol1_gen`
   recipe ran `enable_prot_msa false`, but Mol-1's trunk has a 4-block MSA
   module it expects to be fed. The instruction here was *"if MSA-free,
   confirm the trunk degrades gracefully rather than assuming it"*. It was
   measured instead of assumed: MSA-free folding lDDT is **0.4643** against
   **0.8426** with MSA + templates — a 45% loss, not graceful degradation.
   Every design number taken before that date came off a half-strength
   model. The regime is now decided and held: **MSA + templates ON**, with
   `mol/design/msa_mask.py` closing the answer-key leak that was the reason
   for turning them off. See *MSAs and templates, turned ON* under Stage 1c.
   Compounding this: antibody MSAs are near-useless anyway — a ColabFold search
   on a VH returns mostly other antibodies — which is part of why AF3-lineage
   models underperform on Ab–Ag in the first place.
5. **2,389 prepared structures out of a much larger manifest.** That drop is
   unexplained and needs an audit before it is trusted. The known candidates
   are unresolved CDR coordinates (there is already an
   `audit_cdr_unresolved.py` and a commit *"Drop antibody instances whose CDR
   loop has no deposited coordinates"*) and the five-atom completeness rule.
   Count the reasons; do not infer them.
6. **Germline and format skew.** The PDB is heavily biased toward a handful of
   germlines, toward Fabs over scFv/VHH, and toward crystallisable complexes.
   Paired OAS (~1.6M paired sequences) would balance the sequence prior but is
   structure-free, so it can only train the sequence head, never the
   backbone — worth a later stage, out of scope here.

---

## Compute budget

| Stage | Hardware | Estimate | Notes |
|---|---|---|---|
| 0 Calibration | 4–8 L4 spot | ~50 GPU-h | no training; gates Stage 4 |
| 1 SFT overfit-8 | 1× A100-40G | ~2 GPU-h | correctness, not quality |
| 1 SFT full | 1× A100-40G | ~20–50 GPU-h | 2k–10k steps; measure step time first |
| 2 Search | L4 spot | cost = N × gen | no training |
| 3 ReST round | L4 spot + 1 A100 | ~500 + ~12 GPU-h | fully resumable |
| 4a DRaFT-K | 1× A100-40G | ~50–150 GPU-h | no rollout fleet; needs a differentiable in-process reward |
| 4b GRPO | 1 A100 + 16 L4 on-demand + reward pool | ≳3,750 GPU-h/1000 steps | triple-gated |

Stages 0–3 together land near **1,100 GPU-h**, most of it on spot. Adding
Stage 4a keeps the whole programme under **~1,250 GPU-h** — still a third of a
*single* GRPO campaign run on on-demand hardware against an unvalidated
reward.

### What the cluster actually does (measured 2026-12-13)

The table above budgets GPU-hours. It does not budget for the fact that the
hours are not reliably purchasable, which is a separate failure mode and the
one that has actually cost time.

**Eval is expensive, and the cost is in the config, not the model.** A
`protenix_recentPDB` eval runs **~90 s per structure** at the spec's stock
inference settings — `model.N_cycle: 20`, `sample_diffusion.N_sample: 5`,
`N_step: 200`. The full 384-structure set is therefore **~9.6 h per arm**.
Dropping to `N_sample=1` / `N_cycle=4` (the `docs/finetune.md` value) takes
it to **~21 s**, a 4× saving that costs only the best-of-5 ranking
selection. The first structure always takes ~5 min (warmup), so a tqdm ETA
read off one sample overestimates by ~3×.

**Capacity is preemptible and scarce.** The only GPU node group is
`1xa100-80gb-12cpu-170gb` (`a2-ultragpu-1g`), **spot**, in
us-central1-a/c. Launches fail routinely — `a2-ultragpu-1g … currently
unavailable in the us-central1-c zone` — and a *running* node was preempted
(`received SIGTERM`) after ~30 minutes. There is no CPU worker group: the
head is the only node tagged `anyscale/cpu_only:true` and it advertises
**CPU = 0**, so nothing schedules there.

**The consequence, which is not obvious.** Eval has **no checkpoint or
resume** — a preemption restarts it from structure 0. Any eval whose
runtime exceeds the node lifetime will *never* finish, no matter how many
retries Ray spends. This is what killed xid 490. Budget eval work to fit
inside ~30 minutes, or move to on-demand.

Three practical consequences for how runs are submitted:

1. **One job per arm when the sweep is long; one job for many
   `data.test_sets` only when it is short.** The eval loop namespaces per
   set (`eval_namespace`), so one job CAN cover a whole sweep on one model
   load — and xid 491 did exactly that and never finished. With no eval
   resume, arm *k* of a combined job needs *k* x 35 min of uninterrupted
   node, so arm 4 needed ~2.3 h; the node died at ~35 min, twice, and each
   death restarted the sweep at arm 1. It spent its whole life re-measuring
   the control. Split into one job per arm (xids 492/493/494) the same
   work finished 3/3 with no preemption at all, because a death then costs
   one arm rather than everything completed so far. Consolidate against
   node ACQUISITION risk; split against node LIFETIME risk, and on this
   cluster lifetime is the binding one.
2. **`RAY_TRAIN_WORKER_GROUP_START_TIMEOUT_S` is 900 and is NOT reachable
   from `--set`** — that writes `flags`, not the `job:` block in
   `config/train/generator.yaml`. A job that waits longer than 15 minutes
   for a node fails and reschedules.
3. **Check the eval ETA before walking away.** Two samples of the progress
   bar, several minutes apart, is enough to tell a 30-minute run from a
   10-hour one.

---

## Verification

Current baselines, all passing as of 2026-12-01:

```bash
cd /mnt/user_storage/Projects/dfutils && python -m pytest tests/ -q   # 61 passed
cd /mnt/user_storage/Projects/protein && PYTHONPATH=. python -m pytest tests/ -q   # 30 passed
cd /mnt/user_storage/Projects/Mol-1   && python -m pytest tests/ -q   # 186 passed, 18 skipped
```

**Mol-1's 186 / 18 is the number every Stage 1 task must leave unchanged**
until it deliberately adds tests.

Already covered by those suites:

* `dfutils.stats` — pooled correlation can be 0.95 while within-group is 0.0
  (the artifact Stage 0 hinges on); high ICC + low rho; a nan score fails a
  gate rather than topping it; `bootstrap_ci` resamples groups not rows; an
  unknown candidate direction raises; a positive control that cannot be
  computed reads "inconclusive", not "no signal".
* `protein.interface` — label-vs-author chain ids; insertion codes are
  distinct residues; an internal indel breaks ungapped identity but not
  aligned (the 8ULU 440→470 case); two empty epitopes score 0.0 not 1.0;
  recall rewards smearing, which is why Jaccard is reported beside it.

To be added by Stage 1, in task order:

```
Task 2  test_cdr_annotation      cdr_group non-zero on exactly the residues
                                 all.csv names; tezepelumab shifted +31
Task 3  dfutils/tests/test_sampling
                                 same seed -> same mode and window across
                                 processes; mode frequencies match the weights;
                                 rate=0 -> one group, rate=1 -> all; wrap-around
Task 4  test_design_blank        blanked tokens have exactly 4 atoms and
                                 restype UNK; unblanked tokens byte-identical
                                 to a no-blank run; full_fold is a true no-op;
                                 a ligand is never blanked; token.atom_indices
                                 and centre_atom_index correctly rebased; the
                                 CDR keeps its length whatever is masked, and
                                 unmasked CDR residues keep their side chains
                                 and are not graded
Task 5  test_design_sequence_head zero-init -> uniform logits -> loss == ln(20);
                                 disabled adds NO state-dict keys (4048 baseline)
Task 6  test_lora                injection adds only lora_A/lora_B keys; output
                                 bit-identical at init; UNSAFE_TARGETS refused
                                 loudly; unused_adapters() catches a dead hook;
                                 mark_only_lora_trainable leaves heads trainable
Task 8  test_design_epitope      disabled is a bit-exact no-op, no new keys
Task 9  test_structure_group     design_mask and structure_group never overlap
```

Preflight that runs inside every GPU job, before an hour is spent:

```bash
python -c "
from mol.design.residue import DESIGN_ATOMS, N_DESIGN_ATOMS
assert N_DESIGN_ATOMS == 6, DESIGN_ATOMS
from mol.model import lora
from mol.design.sequence_head import SequenceHead
print('design fork active:', DESIGN_ATOMS)"
```

End to end, in order, each gating the next:

1. **Task 7** — overfit 8 structures, 1 GPU, ~2 h. `sequence_loss` leaves
   2.9957 and falls; `trainable_parameter_summary` shows adapters **plus** the
   head's ~8,500 params.
2. **Task 12** — full run beside an `design_sequence = 0` control.
3. **Task 13** — regenerate designs and re-run `nbs/verifier_audit.ipynb` with
   two cells repointed. Reports both the epitope hit rate (did SFT help) and
   within-group discrimination on Mol-1's own designs (is the Stage 0 result
   transferable, which is currently an assumption).

---

## Risks

| Risk | Why it is plausible | Mitigation |
|---|---|---|
| Verifier is near-chance within target | Measured at ρ ≈ +0.04 on BoltzGen with an 84% wrong-epitope rate | Stage 0 is the gate and may cancel Stage 4. Independent refolder; Rosetta/PLIP gates as filters rather than rankers |
| Design objective erodes the folding prior | Only 40% of samples are folding tasks | LoRA not full FT; held-out folding lDDT as a tracked alarm; `set_enabled(False)` A/B with no reload |
| Silent-zero failures | Four distinct ones already observed: frozen head, EMA keywords, cluster collapse, `nan` scoring as best | Each has a named regression test above; `sequence_loss == 2.9957` is the canary |
| Epitope conditioning never lands | Mol-1 has no channel and the plan adds one from scratch | Zero-init additive embedder, ~1.5k params, default off, bit-exact no-op when disabled |
| ReST plateaus below target | It can only select from existing support | Diversity tracked per round; plateau + collapse is the documented trigger for Stage 4a |
| DRaFT-K over-optimises the reward | Direct backprop reaches a reward's blind spots *faster* than policy gradient — the method's documented failure mode | K=1, LoRA only, KL/L2 anchor to the Stage-1 model, early stop on a held-out oracle rather than on training reward |
| Differentiable critic distils its teacher's errors | It is trained on the verifier stack, so it inherits that stack's biases | Held-out oracle checks against the full non-differentiable stack each round; never score the critic against its own training corpus |
| `dfutils` grows into a framework | Every one of these projects did; boltzgen's reached 27,640 lines and 58 YAMLs | CI asserts the ~1,200-line budget and the no-torch rule. A budget nobody measures is a wish |
| `rilango/sft` diverges from `df/rilango/mol1_gen` | Fresh start by choice; prior branch is reference only | Keep the measured numbers in the doc, not the code. Do not re-derive what xid 284/294/295 already cost |
