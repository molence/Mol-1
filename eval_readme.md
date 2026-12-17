# Refold sidecar — measuring folding ability across checkpoints

Folds a fixed antibody eval set with one checkpoint, through the **inference**
path, and scores the structures against the natives. Run it per checkpoint and
the directory becomes a time series: *has fine-tuning cost the model its
ability to fold?*

> **Status.** All four steps are built and the fold path has now run end to
> end on real GPUs: **10 complexes folded, 50 structures, 0 failures** off
> `00000534_design-abselector/checkpoints/1999.pt`. Commands below are marked
> with what has actually been run:
> `[verified]` executed end to end · `[partial]` run on a subset ·
> `[dry-run]` config/paths checked, GPU work not executed.

---

## 0. Environment

```bash
source /mnt/user_storage/scratch/venv_bt/bin/activate
export MOL_ROOT_DIR=/mnt/shared_storage/.cache/mol1
export PYTHONPATH=/mnt/user_storage/Projects/Mol-1:/mnt/user_storage/Projects/dfutils:/mnt/user_storage/Projects/protein:/mnt/user_storage/Projects/boltzgen/src
export PATH=/mnt/user_storage/scratch/bin:$PATH    # DockQ
```

`PYTHONPATH` needs `boltzgen/src` because `structure_processing.antibody`
imports `boltzgen.data.const`.

`PATH` needs `scratch/bin` because the scorer finds DockQ with
`shutil.which("DockQ")`. DockQ lives in its own venv
(`/mnt/user_storage/scratch/venv_dockq`) because it pins `numpy<2` and would
otherwise downgrade numpy under the whole training stack; it is only ever
invoked as a subprocess, so isolation costs nothing.

| dependency | where | why |
|---|---|---|
| `pxmeter` 1.1.1 | `venv_bt` | DockQ/interface-lDDT/antibody annotation — imported |
| `DockQ` 2.1.3 | `venv_dockq`, symlinked onto `PATH` | sequence-aligns model↔native, so it survives refold renumbering |
| `gemmi` | `venv_bt`, **0.7.0** | pxmeter hard-pins it; 0.7.5 is `ResolutionImpossible` |

---

## 1. Fetch the missing MSAs `[verified on 1, batch running]`

**Read this before running it.** `api.colabfold.com` is a free community
service. Its wiki rate-limits per user, asks that requests not be spread
across IPs, and says large-scale work should not use the public server. This
script is written for the modest gap below and is deliberately slow: one
sequence at a time, a delay between submissions, resumable. **Do not
parallelise it.**

```bash
# ALWAYS test with one first
python3 scripts/fetch_msa_colabfold.py \
  --eval-csv /mnt/shared_storage/datasets/representative_ab/eval.csv \
  --cif-dir  /mnt/shared_storage/datasets/representative_ab/cifs \
  --store    /mnt/shared_storage/datasets/mol1/msa/by_seq \
  --limit 1

# then the rest, in the background
nohup python3 scripts/fetch_msa_colabfold.py \
  --eval-csv /mnt/shared_storage/datasets/representative_ab/eval.csv \
  --cif-dir  /mnt/shared_storage/datasets/representative_ab/cifs \
  --store    /mnt/shared_storage/datasets/mol1/msa/by_seq \
  --delay 6 > /mnt/shared_storage/mol1/fetch_msa.log 2>&1 &
```

**This runs FIRST**, straight off the eval set and the CIFs, so step 2 builds
its JSONs with the fetched alignments already in hand. It checks the
deposition store before fetching, so it only ever searches a genuine gap.
(`--json-dir` is still accepted, for topping up after the JSONs exist.)

**Log to shared storage, not `/tmp`.** This cluster recycles: a previous run
of this fetch was lost along with its `/tmp` log when the head node came back,
and the only way to tell how far it had got was to count files in the store.

Resumable — it skips any sequence that already has `non_pairing.a3m`, and
rewrites `index.json` after every fetch, so an interrupted run keeps what it
got. Re-running it is the retry.

**Unpaired only.** A paired MSA is a property of a *complex*, not a chain: it
needs every chain submitted together so the server can pair by species. This
fetches per unique sequence, which is exactly what collapses 1,014 chains to
364. If paired alignments turn out to matter for the interface numbers, that
is a different job with a different unit of work.

### How much is missing, and why

| | |
|---|---|
| chains in the eval set | 1,014 |
| **unique** sequences | 454 |
| have an MSA (BoltzGen store) | 90 |
| **need one** | **364** |
| residues to search | 231,172 (median chain 220 aa) |

Chain-level coverage is **16.3%**, against **94.7%** at PDB-ID level. Both are
true and they measure different things: nearly every *structure* has some MSA,
but most *antigen* chains have none.

The gap is mostly **construct tags**, not absent data. The CIF carries the
full construct; the MSA was built from the mature chain:

```
CIF chain B : MKKNIAFLLASMFVFSIATNAYAEIS EVQLVESGGGLVQPGGSLRLSCAASGF…  (260)
MSA query   :                            EVQLVESGGGLVQPGGSLRLSCAASGF…  (225)
```

**Matching on a substring would not help.** `mol/data/msa/msa_utils.py:159`
validates the a3m's first record against the chain and raises
*"MSA query/size mismatch … falling back to query only"* — so a fuzzy match
yields the same single-sequence result, with a JSON that falsely claims an
MSA. The matching is exact on purpose, and the miss is reported rather than
hidden.

---

## 2. Build the inference inputs `[verified]`

```bash
python3 scripts/prepare_refold_inputs.py \
  --eval-csv /mnt/shared_storage/datasets/representative_ab/eval.csv \
  --cif-dir  /mnt/shared_storage/datasets/representative_ab/cifs \
  --msa-root /mnt/shared_storage/datasets/boltzgen/msa/all \
  --out-dir  /mnt/shared_storage/mol1/inference/eval_cfg
```

Consults **two** MSA stores: the per-PDB deposition store (`--msa-root`)
first, then the by-sequence store step 1 fills (`--msa-store`). Deposition
wins, so a fetched alignment fills a gap but never displaces one that shipped
with the entry.

Writes one JSON per complex (restartable: a rerun can skip what already has
structures), plus `all.json` for a single-shot run, plus `msa_coverage.json`.

Measured on the full set: **133 entries, 0 parse failures**.

Add `--seeds 101,102,103,104,105` to make the lDDT confidence variants
meaningful — see §5.

### One assembly, not the asymmetric unit `[measured]`

`--assembly` picks which biological assembly to fold, by the name the mmCIF
declares (`1` by default; the empty string keeps the whole asymmetric unit,
which is what every entry used to get).

A crystal's AU is a box, not a complex. 9I1Q's holds **five independent
assemblies** — 12 protein chains, 4,300 residues — and folding them as one
structure asks the model for an arrangement that does not exist, at
quadratic cost in the pair representation. Its assembly 1 is 4 chains and
1,707 residues.

Chains are **filtered, never generated**: a selected assembly is the AU
chains that participate in it, with no symmetry operators applied. 9I1Q's
assembly 1 has two operators, so expanding it would make the target *larger*
than the AU. Verified across all 133 entries — **0 grew**.

What this is and is not worth, over the whole set:

| | AU | assembly 1 |
|---|---|---|
| median tokens | 1,566 | 1,380 |
| mean tokens | 1,919 | 1,780 |
| max tokens | 5,988 | 5,988 |
| entries > 3,000 | 26 | 23 |
| entries > 4,000 | 10 | 8 |

**13 of 133 entries shrink**, and those shrink a lot: 9QT3 4,076 → 1,019,
9I1Q 4,300 → 1,707, 9WBD 3,336 → 834. The other 120 already had a
single-assembly AU, and the biggest entries are genuinely that big — 9P3Y
declares **one** assembly of 16 chains and 5,988 residues, so no choice of
assembly helps it. This removes the OOMs caused by folding duplicate copies;
it does not remove the ones caused by large complexes.

Safe as a default, checked on all 133: 0 parse failures, 0 entries reduced
below 2 chains, 0 grew.

The report now records `assembly`, per-entry `sizes`, and
`entries_over_3000_tokens`, because size is what decides whether an entry
folds at all.

---

## 3. Fold one checkpoint `[verified]`

**One Ray job.** Inside it, a driver turns each inference JSON into one Ray
task holding one GPU, and Ray spreads those across the cluster.

```bash
python3 scripts/eval_fold.py --seeds 101 \
  --checkpoint /mnt/shared_storage/runs/mol1-sft/00000534_design-abselector/checkpoints/1999.pt \
  --input /mnt/shared_storage/mol1/inference/eval_cfg \
  --output-dir /mnt/shared_storage/runs/mol1-sft/00000534_design-abselector
```

`--input` takes a directory, a **CSV**, or a list of files, and they compose
— pass several. A directory is passed through to the driver as a directory,
so the entrypoint stays one argument rather than 133; `msa_coverage.json`
and `all.json` are excluded from a directory sweep by name (naming either
one explicitly still folds it).

A CSV is how a **selection** travels. Paths come from a column called
`path`; everything else in the file is ignored, and the order is kept. One
fixed column name rather than a flag, because guessing which column holds
paths is a silent way to fold the wrong set. The obvious use is skipping the
entries that will OOM:

```bash
python3 - <<'EOF'
import json, csv
r = json.load(open('/mnt/shared_storage/mol1/inference/eval_cfg/msa_coverage.json'))
big = set(r['entries_over_3000_tokens'])
with open('/tmp/foldable.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, ['pdb_id', 'path', 'n_tokens']); w.writeheader()
    w.writerows({'pdb_id': p, 'n_tokens': v['n_tokens'],
                 'path': f'/mnt/shared_storage/mol1/inference/eval_cfg/{p}.json'}
                for p, v in sorted(r['sizes'].items()) if p not in big)
EOF
python3 scripts/eval_fold.py --input /tmp/foldable.csv ...   # 110 of 133
```

A path in the CSV that does not exist is an error **before** anything is
submitted. Every member of a named subset was chosen deliberately, so a typo
there is a mistake to report now, not a task that dies on a GPU twenty
minutes in.

The run has **one submission id**, so stopping it is one command -- which is
the point of this shape. Cancelling the job cancels its tasks with it:

```bash
ray job stop   --address http://127.0.0.1:8265 <submission_id>
ray job logs -f --address http://127.0.0.1:8265 <submission_id>
```

The id is printed at submit and saved to
`<step-dir>/submit_manifest.json`.

**Already-folded complexes are always skipped**, read from the structures on
disk rather than from bookkeeping. So rerunning the same command is how you
finish a partial run, and it costs nothing for what is already done. To
refold something, delete its structures.

| flag | for |
|---|---|
| `--accelerator` | the shape every task runs on (default `1xA100-80G`) |
| `--workers` | how many complexes fold at once (default 1; `0` removes the cap) |
| `--seeds` | comma-separated; more than one is what makes `*.rank1` meaningful |
| `--driver-node-group` | which node group the driver runs on (default `head`) |
| `--dry-run` | print the composed `ray job submit` and stop |

Output:

```
<output_dir>/folding/<step>/
  9HVW/
    structures/9HVW_sample_<rank>.cif
    confidence/9HVW_summary_confidence_sample_<rank>.json
  9I1Q/
    structures/ ...
    confidence/ ...
  fold_report.json          counts + every failure
  submit_manifest.json      the submission id
  results.csv               step 4
```

**One directory per complex.** A complex is the unit of everything here: it
is folded by one task, it succeeds or fails on its own, and it is refolded
on its own — so it is the unit its outputs are grouped by. `9HVW/` holds
everything 9HVW produced. Two flat directories shared by 133 complexes made
"what did 9HVW produce?" a filename-prefix search across 665 files, and made
"delete this one and refold it" a `rm` with a glob.

The step comes from the checkpoint filename, so `1999.pt` lands in
`folding/1999/` and a non-numeric stem is kept as-is -- the released baseline
lands in `folding/mol-1-base/` beside it.

**Measured:** ~4.5 min and 5 structures per complex at one seed. The 10-complex
baseline finished in **8 minutes wall-clock** once the cluster had nodes.

### The driver runs on the head node

Tasks are preemptible work: losing one costs one complex, and the next run
picks it up. The **driver** is not -- it holds the whole fan-out, so if its
node dies the run dies with it. An earlier run ended exactly that way, with
the dashboard unable to reach the driver's host at all:

```
aiohttp.client_exceptions.ConnectionTimeoutError: Connection timeout to host
http://172.24.96.44:6822/api/job_agent/jobs/<id>/logs
```

So `--driver-node-group` defaults to `head`, pinning the driver to the
non-preemptible head node via `anyscale/node-group:head`. The driver does no
GPU work, so a CPU-only head is exactly right for it. Pass an empty string to
let it land anywhere (on a cluster with no such node group, you must).

This is the one place where the single-job shape is weaker than one-job-per-
complex, and it is worth stating plainly rather than discovering twice.

### How the fan-out is put together

The mechanics of a fan-out run are not folding-specific, so they are not in
this repo. `dfutils.launch.rayjob.RayTaskWorkflow` owns the ORDER of
operations -- compose a job, submit it, re-enter inside the cluster, build
the tasks, run them, consolidate, report -- and `eval_fold.py` supplies
only the parts that are about folding:

| callback | what refold answers |
|---|---|
| `name()` | `refold_<step>` |
| `runtime_env()` | what Mol-1 needs on a worker |
| `spec()` / `from_spec()` | how the driver rebuilds the run inside the job |
| `task_specs()` | one command per complex, on a GPU big enough for it |
| `skipped()` | complexes that already have structures |
| `driver_resources()` | keep the driver off spot |
| `consolidate()` | the generic report, plus structure counts |
| `on_submitted()` | save the submission id |
| `after_tasks()` | what to run next |

### The workspace's pip list is kept out of the run `[measured]`

Anyscale rewrites the runtime env of **every `ray.init()`** made from a
workspace, appending whatever was `pip install`ed there interactively. The
driver calls `ray.init()` and tasks inherit the driver's runtime env, so
every task would build a pip venv before it ran -- from a list that need not
even resolve.

It did not resolve. This workspace tracks 17 packages including
`gemmi==0.6.5` and `pxmeter`, and `pxmeter` pins `gemmi==0.7.0`, so every
task died in runtime-env setup with `ResolutionImpossible` having folded
nothing. `rayjob.py` therefore sets
`ANYSCALE_SKIP_PYTHON_DEPENDENCY_TRACKING=1` in the job's `env_vars`, which
takes the injected list from 17 packages to none. A task's dependencies come
from `working_dir`, `py_modules` and the image; there is nothing for pip to
add.

This is new with the fan-out. The earlier design submitted one *job* per
complex through the SDK, which does not run that hook -- only in-process
`ray.init()` does.

### There is no mode flag

Running the script means ONE thing: submit the job. A fan-out run does have
to re-enter itself twice -- once to fan out, once per unit of work -- but
neither role belongs in the interface:

| role | what runs it |
|---|---|
| submit | `scripts/eval_fold.py` -- the only thing you type |
| driver | `python -m dfutils.launch.rayjob --workflow <file>:<Class> --spec <json>` |
| task | `scripts/eval_fold.py --fold-one <json>` (suppressed from `--help`) |

The driver is **generic**: `rayjob` loads the class from a file path,
rebuilds it through `from_spec()`, and calls `run()`. No feature writes
driver plumbing, and none needs a `--target`-style flag for a role no human
types.

`--fold-one` stays pasteable, which is the point -- a task is a command you
can run by hand to debug one complex:

```bash
python scripts/eval_fold.py --fold-one .../eval/9UVI.json \
  --checkpoint .../1999.pt --output-dir ... --seeds 101
```

### What one task runs

Each complex becomes a `TaskSpec` -- a command plus the resources to run it
on, with the fields deliberately in two groups:

| group | fields | written by |
|---|---|---|
| **what to run** | `name`, `script`, `args` | whoever knows the job |
| **where/how** | `num_gpus`, `resources` | whoever knows the cluster |

Tasks never retry. The common failure here is a complex too large for its
GPU, which fails identically every time; a retry only burns the card again.

The job's entrypoint is **shlex-quoted**, not plain-joined: the driver
command carries a JSON spec full of braces, quotes and spaces, and a plain
join would hand the shell a mangled argv.

### What it prints when it finishes

The driver consolidates the per-complex manifests and the task results --
two sources, because they fail differently: a manifest is written by the
command and says what it produced, a task result is written by the driver
and survives the command dying before it could write anything.

```
============================================================
submitted : 100 complexes
skipped   : 33 (already done)
succeeded : 86
failed    : 14
mean time : 4.4 min (378.2 min of compute)

FAILED (14):
  9I1Q         exit 1
  9PNI         exit 1
  ...
============================================================
```

Failures are listed **by PDB id**, because a count tells you something broke
and a list tells you what to rerun. The same thing lands machine-readable in
`<step-dir>/fold_report.json`, including each failure's `output_tail` -- the
end of the command's own output, which is where the CUDA OOM actually says
so.

### Progress, without the cluster

Structures are published as each complex finishes, so progress is a file
count:

```bash
D=/mnt/shared_storage/runs/mol1-sft/00000534_design-abselector/folding/1999
ls -d $D/9*/ | wc -l            # complexes done
ls $D/9*/structures/*.cif | wc -l   # structures written
```

The outcome of every task -- including each failure's own output tail --
lands in `$D/fold_report.json` when the run ends.

### Reading a failure `[measured]`

A failed complex prints its headline and then its own output, every line
prefixed with the complex it came from:

```
  9I1Q: FAILED exit 1 -- torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 15.43 GiB...
  9I1Q |   File ".../mol/model/mol.py", line 407, in get_pairformer_output
  9I1Q |     z = z_init + self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z))
  9I1Q | torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 15.43 GiB...
```

The headline is the last line of the command's output, which for a Python
traceback is the exception. When the script wraps the real error -- Mol-1's
runner catches a per-sample failure and re-raises `RuntimeError: N of M
prediction(s) failed ... reports are in <dir>/ERR` -- the headline is that
wrapper and **the cause is in the quoted lines above it**. Read both.

> Both of those exist because the log once said `9I1Q: FAILED exit 1` and
> nothing else, and the captured tail was capped at 2,000 characters --
> which sliced the allocator message in half, keeping its *advice*
> ("...try setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`") and
> discarding the words "CUDA out of memory". Diagnosing that run meant
> opening `fold_report.json` and then `_work/<id>/ERR/<id>.txt`. The cap is
> now 8,000 and is the only bound -- the whole tail goes to the log.

`ray status` wants the **GCS** address, so call it bare -- passing the
dashboard address raises `ValueError: Invalid address format`.

### GPU size, and how much cluster a run claims `[measured]`

`--accelerator` names the shape every task runs on. Getting it wrong is a
crash, not a slowdown:

| GPU | capacity | OOMs at |
|---|---|---|
| L4 | 22.1 GiB | ~1,300 tokens |
| A100-40G | 39.5 GiB | ~2,000 tokens (about this set's median) |
| A100-80G | 79.2 GiB | the largest complexes still OOM -- see Known gaps |

This eval set runs **322 to 5,988 tokens**, median 1,566, so `1xA100-80G` is
the default: it is the only shape that fits most of the set.

> **`--accelerator ""` means any GPU node**, which on this cluster includes
> the **L4** group. An earlier run left placement unpinned, was scheduled
> onto 10 L4 nodes, and OOMed at 1,336 and 1,501 tokens -- well below the
> median. Ask for it deliberately or not at all.

`--workers` caps how many fold at once, and is the lever on **cost**. The cap
is held by not submitting: a queued task still counts as demand, so
submitting all 133 at once has an autoscaling cluster raise a node apiece --
which is exactly what happened on an earlier run (10 A100-40G, 8 A100-80G
and 10 L4 nodes at once). At `--workers N` the autoscaler sees demand for
N and no more; the default of 1 is the cheapest thing that finishes, and
raising it is a deliberate trade of money for wall-clock.

Two mitigations are already in the config and are **not sufficient alone**:

- `infer_setting.dynamic_chunk_size=True` (`mol/config/refold.py`) picks a
  chunk from the token count -- 1536->512, 2048->256, 2560->128, and 32 above
  that. Chunking is semantics-preserving: it changes how much is in flight,
  not what is computed.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the runtime env. It
  works -- fragmentation fell from 2.28 GiB reserved-but-unallocated to
  42 MiB -- but the remaining 37.2 GiB was genuinely in use.

### Always fold the baseline too

A refold number on its own says nothing -- it needs the step-0 control,
folded through the identical path. Same command, different checkpoint:

```bash
python3 scripts/eval_fold.py --seeds 101 \
  --checkpoint /mnt/shared_storage/.cache/mol1/checkpoint/mol-1-base.pt \
  --input /mnt/shared_storage/mol1/inference/eval_cfg \
  --output-dir /mnt/shared_storage/runs/mol1-sft/00000534_design-abselector
```

It lands in `folding/mol-1-base/` beside `folding/1999/` and is scored the
same way. It is also the only path that exercises `refold_configs_for()`'s
channels-OFF branch. §5 shows what it was worth.

### Why the driver takes no GPU

`entrypoint_num_gpus` stays **None**, the same as `submit_sft.py`. The GPUs
belong to the tasks; a driver that also reserved one would sit on a card it
never uses, and on a one-GPU cluster that deadlocks the run against its own
tasks. The driver only needs a CPU to submit and gather, so it asks for
`entrypoint_num_cpus=1`.

(An earlier revision submitted one Ray JOB per complex, where the entrypoint
*was* the work and so did need `entrypoint_num_gpus=1`. That shape spread one
logical run across 133 submission ids and made cancelling it 133 commands,
which is why it is gone.)

### Why a separate inference config

`mol/config/refold.py` states the design modules as **data** rather than as
flags a caller might forget, and reads the right values **off the
checkpoint**:

```
design_mask_channel     from checkpoint
design_epitope_channel  from checkpoint
design_sequence_head    from checkpoint
load_strict             True
use_msa / use_template  True / True
```

A fixed choice breaks one end or the other, and both failures are real:

- **Channels ON** (the `base.py` default, which `inference_configs` does not
  override) against the released `mol-1-base.pt`, which has no such weights:
  `Missing key(s) … design_mask_channel.embedding.weight`.
- **Channels OFF** against a fine-tuned checkpoint that trained with them —
  xid 534 — the mirror image:
  `Unexpected key(s) … design_mask_channel.embedding.weight`.

`inference.py:145` loads with `strict=load_strict` and never calls
`check_config`, so neither comes with a readable message. `refold_configs_for()`
reads the checkpoint's parameter names (`mmap=True`, so it costs ~7 s rather
than 7 GB) and enables exactly the channels it contains. Both ends then load
strictly, which keeps the check meaningful instead of silencing it with
`load_strict=False`.

**Enabling a channel does not reintroduce design conditioning.** An inference
JSON carries no design features, and `mask_from_features` /
`binding_from_features` return **zeros** when the key is absent — the
"nothing is designed" class. That is the fold-only condition, and it is what
the fine-tuned trunk saw for every non-designed token in training. Dropping
the weights instead would hand the trunk an input distribution it never
trained on and understate its folding ability — the opposite of what this
sidecar measures.

---

## 4. Score the structures `[verified]`

```bash
export PATH=/mnt/user_storage/scratch/bin:$PATH          # DockQ
python3 scripts/refold_score.py \
  --step-dir /mnt/shared_storage/runs/mol1-sft/00000534_design-abselector/folding/1999
```

Writes `<step-dir>/results.csv`, one row per **antibody<->antigen interface**.
Natives come from `--gt-dir`, default
`/mnt/shared_storage/datasets/representative_ab/cifs`.

| flag | for |
|---|---|
| `--best-rank-only` | score only `_sample_0`, ~5x faster |
| `--limit N` | first N complexes |
| `--no-dockq-cli` | skip the DockQ subprocess (keeps the in-process `dockq`) |
| `--no-cdr-h3` | skip CDR-H3 RMSD |
| `--timeout` | seconds per complex, default 1200 |

Columns: `dockq fnat irmsd lrmsd` and their `*_cli` twins, `interface_lddt`,
`cdr_h3_bb_rmsd`, `complex_rmsd`, `complex_mean_dockq`, the `protenix_*`
confidence heads, plus `status` / `error` so a failed complex is a row rather
than a gap.

### The confidence columns need the `confidence/` directory

Inference writes `<name>_summary_confidence_sample_<rank>.json` beside each
structure in the dump. `eval_fold.py` lifts those into
`<step-dir>/<name>/confidence/` alongside that complex's `structures/`, and the scorer reads them
back to fill `protenix_ranking_score`, `protenix_iptm`, `protenix_ptm` and
`protenix_plddt`. Without that directory those columns come out **empty** and
`lddt/complex/plddt.rank1` in §5 cannot be computed at all -- `ranking_score`
is what `sorted_by_ranking_score` ranks on.

The scorer says which it got:

```
  confidence read for 50/50 structures
```

To backfill a run folded before this existed, the dump still has them:

```bash
D=/mnt/shared_storage/runs/mol1-sft/00000534_design-abselector/folding/1999
for f in $D/_work/*/**/*_summary_confidence_sample_*.json(N); do
  n=${${f#$D/_work/}%%/*}
  mkdir -p $D/$n/confidence && cp -n $f $D/$n/confidence/
done
```

CPU-only, runs on the head node -- no cluster, no GPU. Budget roughly a
minute per complex at 5 samples each.

**Verified against ground truth:** scoring a native against itself returns
DockQ 1.0, fnat 1.0, iRMSD ~1e-14, interface_lDDT 1.0, complex_rmsd 0.0, and
classifies heavy/kappa/antigen chains correctly (`cdr_h3_bb_rmsd` is NaN for
a kappa interface, which is right).

---

## 5. Reading the numbers

**Use more than one seed.** At `N_sample=1` all eight lDDT variants collapse
to the same number and the confidence KPIs say nothing — both existing
refolds show exactly this (xid 532: all eight `0.6509`; xid 533: all eight
`0.7743`).

### First measurements `[9 complexes, rank-1, baseline vs step 1999]`

Same complexes, same MSAs, same scorer, same code path -- only the checkpoint
differs. 90 interface rows each.

| | `mol-1-base` | step 1999 | delta |
|---|---|---|---|
| dockq | 0.516 | 0.080 | **-0.436** |
| interface_lddt | 0.579 | 0.093 | **-0.486** |
| complex_rmsd (A) | 16.2 | 54.7 | **+38.6** |
| protenix_plddt | 88.9 | 80.0 | -8.9 |
| protenix_iptm | 0.851 | 0.340 | -0.511 |
| protenix_ranking_score | 0.857 | 0.341 | -0.516 |

Per complex, `dockq` base -> 1999: 9SG2 0.837->0.010, 9P8X 0.824->0.035,
9UVI 0.792->0.326, 9NPH 0.596->0.019, 9PD2 0.542->0.027, 9IA3 0.456->0.244,
9NPI 0.347->0.023, 9PWN 0.220->0.021, 9SG0 0.034->0.018.

**The baseline control exonerates the pipeline and the MSAs.** `mol-1-base`
reads the same 16.3%-coverage alignments through the same inference path and
still reaches DockQ 0.52 with a 16 A complex RMSD. Step 1999 of xid 534 does
not. The sidecar is measuring the model, not itself -- which is the whole
reason to fold the baseline every time (§3).

**What the degradation looks like.** pLDDT only falls 89 -> 80 while iPTM
falls 0.85 -> 0.34 and complex RMSD triples. The chains still fold; they stop
being *placed* correctly. That is an interface/docking collapse, not a loss
of local structure.

**First suspect: the learning rate.** Both runs warm to **1.8e-3** -- the
`base.py` default, which no launch script overrides -- and the `af3` schedule
then pins it flat from step 2000 to 50000. On xid 534 `corr(lr, loss)` was
+0.646. 1,999 steps at 1.8e-3 is the obvious candidate for erasing folding
ability this completely, and 1e-4 to 2e-4 is the range to restart in.

> Any new 100k-step run inherits this unless it passes `--set lr=...`.

| metric | what it tells you |
|---|---|
| `lddt/complex/random` | the no-confidence baseline |
| `lddt/complex/plddt.rank1` | what the pLDDT head picked — **`rank1 − random` is what ranking is worth** |
| `lddt/complex/best` | the ceiling — **`best − rank1` is what picking wrong costs** |
| `rmsd_context` | the non-designed part: **folding ability alone** |
| `interface_lddt`, `dockq` | whether the *binding site* is right, not just the fold |

Mol-1 computes **no** DockQ, TM-score, GDT-TS or per-interface lDDT of its
own — `compute_lddt` returns `complex` only. Everything interface-level comes
from the step-4 scorer, which is why that step matters for antibody work.

---

## Known gaps

- **The largest complexes OOM even on A100-80G, and the obvious levers are
  gone.** 9I1Q (4,300 tokens, 11 chains) asked for a further 15.4 GiB and
  9PNI (3,222) for 17.3 GiB on a 79.2 GiB card. Measured on the 2026-12-16
  run, with dynamic chunking and `expandable_segments` both on:

  - It is **not fragmentation**: 64.19 GiB was allocated and only 65 MiB was
    reserved-but-unallocated when the 15.43 GiB request failed.
  - It is **not MSA depth**: 9I1Q has an MSA on **0 of its 12 chains**, so
    `msa_max_size` has nothing to trim.
  - It is **not diffusion**: the traceback dies in the trunk --
    `mol.py:407 get_pairformer_output` -> a LayerNorm -- which is before
    sampling, so `sample_diffusion_chunk_size` never comes into it.

  What remains is the N^2 pair representation itself, which is persistent
  rather than chunkable.

  **Partly fixed since**, for the right reason: 9I1Q was never a 4,300-token
  complex, it was five separate assemblies folded as one. `--assembly 1`
  (§2) takes it to 1,707 tokens and does the same for 12 other entries. But
  23 entries are still over 3,000 tokens in a *single* declared assembly,
  and those are genuinely that large -- treat them as excluded rather than
  pending.
- **One seed so far**, so the eight lDDT variants collapse (§5). Pass
  `--seeds 101,102,103,104,105` for a run that can report `*.rank1` vs `best`.
- **`dockq_cli` / `fnat_cli` / `irmsd_cli` / `lrmsd_cli` come back empty.**
  Pre-existing, not introduced here: the same columns are empty in all 679
  rows of the df-boltzgen reference CSV
  (`/mnt/shared_storage/protenix/representativeAB/with_msa/run_data_1_results.csv`).
  The in-process `dockq` column is populated and is what to read.
- **`protenix_binder_iptm` / `protenix_binder_ptm` are still empty.** They
  need a binder chain to be nominated and this eval set has no such
  designation, so they are left null rather than guessed. The other four
  confidence columns are populated.
- **Paired MSAs not fetched** -- unpaired only (§1).
- **Chain MSA coverage is 16.3%** and rises as the fetch completes. Re-run
  step 2 afterwards to pick up new alignments -- the JSONs are built once and
  do not notice later fetches. Note the baseline reads the *same* alignments,
  so §5's comparison is not confounded by this.
