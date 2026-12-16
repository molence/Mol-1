# Copyright 2024 ByteDance and/or its affiliates.
# Modifications Copyright 2026 Molence Bio
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified by Molence Bio
# Based on Protenix: https://github.com/bytedance/Protenix
# Upstream revision: bd54a05d047b8925a241056f36d619700604068a
# Upstream file: runner/train.py
# Changes: EMA initialised from the loaded weights; replica agreement check after training; ESM removed.

import datetime
import hashlib
import logging
import os
from contextlib import nullcontext
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.distributed as dist

from mol import design
from mol.config.base import configs as configs_base
from mol.config.data import data_configs
from mol.config.model_type import model_configs
from mol.config.parser import parse_configs, parse_sys_args, save_config
from mol.data.pipeline.dataloader import get_dataloaders
from mol.metrics.lddt_metrics import LDDTMetrics
from mol.model.loss import MolLoss
from mol.model import lora
from mol.model.mol import Mol
from mol.utils.distributed import DIST_WRAPPER, assert_replicas_agree
from mol.utils.lr_scheduler import FinetuneLRScheduler, get_lr_scheduler
from mol.utils.metrics import SimpleMetricAggregator, to_host
from mol.utils.profiling import StepProfiler
from mol.utils.permutation.permutation import SymmetricPermutation
from mol.utils.seed import seed_everything
from mol.utils.torch_utils import autocasting_disable_decorator, to_device
from mol.utils.training import get_optimizer, is_loss_nan_check
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from mol.runner.ema import EMAWrapper

# Disable WANDB's console output capture to reduce unnecessary logging
os.environ["WANDB_CONSOLE"] = "off"


#: W&B builds a section from the text before the first "/", so every key the
#: metric aggregator emits as `train/...` lands in one undifferentiated
#: "train" panel. The design objective then sits scattered among eleven
#: folding losses, and its diagnostics -- recovery, perplexity, how many
#: residues were even graded -- are the numbers a reader actually scans.
#:
#: Route them to `design/` instead, where the conformance counters already
#: live, so the whole design picture reads as one section.
#: W&B builds a section from the text before the first "/", so naming the
#: eval namespace after the dataset put held-out metrics in a section called
#: `design_eval` -- a name that describes the data rather than the thing a
#: reader is looking for. Everything evaluated goes under `eval/`.
EVAL_METRIC_NAMESPACE = "eval"


def eval_namespace(test_name: str, n_test_sets: int) -> str:
    """W&B namespace for one test set's metrics.

    One test set -- the usual case -- gives a flat `eval/...`. With several,
    the dataset name becomes a sub-path (`eval/<name>/...`) so the section
    is still `eval` while the keys stay distinct.

    That distinction is load-bearing, not cosmetic: `SimpleMetricAggregator`
    is created ONCE outside the per-dataset loop and `calc()` is called
    inside it, so two datasets sharing a namespace would have the second
    `calc()` silently average over both.
    """
    if n_test_sets <= 1:
        return EVAL_METRIC_NAMESPACE
    return f"{EVAL_METRIC_NAMESPACE}/{test_name}"


DESIGN_METRIC_NAMESPACE = "design"

#: The codebook decode metrics get a W&B section of their own. They are
#: ~76 keys that only exist for a mechanism which hides identity in atom
#: placement, and they were drowning the handful that describe any design
#: run at all. See `mol.design.readout.CODEBOOK_PREFIX`.
CODEBOOK_METRIC_NAMESPACE = "codebook"

#: Keys the model's forward emits for the mechanism-agnostic readout
#: (the RMSDs and their counts).
READOUT_PREFIX = "design_readout/"

#: Keys the model's forward emits for the codebook decode.
CODEBOOK_READOUT_PREFIX = "codebook_readout/"


def is_readout_key(key: str) -> bool:
    """True for a key the model's forward emits as a design readout.

    The forward's `log_dict` is filtered on this rather than on "loss",
    because a codebook run adds no loss term and its readout would
    otherwise be computed and silently dropped.
    """
    return key.startswith((READOUT_PREFIX, CODEBOOK_READOUT_PREFIX))


def design_metric_name(key: str) -> Optional[tuple[str, str]]:
    """`(namespace, short key)` for a design metric, or None if not one.

    `aggregate_losses` names sub-metrics `f"{loss_name}/{key}"`, so the
    prefix is redundant once the namespace carries it: `design/recovery`
    rather than `design/design_sequence_loss/recovery`.

    Returns the namespace too, because the two readouts do not share one.
    The codebook's decode metrics go to `codebook/`; everything else --
    the sequence head's loss and recovery, and the RMSDs, which are
    computed whatever the mechanism -- goes to `design/`, so those stay
    comparable across mechanisms on one chart.
    """
    # Both readouts come from the forward's log_dict rather than from a
    # loss, because a codebook run HAS no sequence loss.
    if key.startswith(CODEBOOK_READOUT_PREFIX):
        return (CODEBOOK_METRIC_NAMESPACE, key[len(CODEBOOK_READOUT_PREFIX):])
    if key.startswith(READOUT_PREFIX):
        return (DESIGN_METRIC_NAMESPACE, key[len(READOUT_PREFIX):])
    if key == "design_sequence_loss":
        return (DESIGN_METRIC_NAMESPACE, "sequence_loss")
    if key == "weighted_design_sequence_loss":
        return (DESIGN_METRIC_NAMESPACE, "weighted_sequence_loss")
    prefix = "design_sequence_loss/"
    if key.startswith(prefix):
        return (DESIGN_METRIC_NAMESPACE, key[len(prefix):])
    return None


class MolTrainer(object):
    """
    Trains and evaluates a Mol-1 model.

    Args:
        configs (Any): Configuration object for training.
    """

    def __init__(self, configs: Any) -> None:
        self.configs = configs
        # For SFT: Preflight the design switches before anything is built.
        # The returned flags say what is actually on, which the checkpoint
        # load below reads to decide whether a non-strict load is expected.
        self.design_switches = design.check_config(configs)

        # For SFT: does the pipeline produce the data.design.* that was
        # asked for? Accumulated over every batch this rank draws and
        # logged beside the losses, because a schedule that quietly never
        # fires is indistinguishable from one that does by any other signal
        # the run emits.
        self.design_audit = None
        if bool(configs.data.design.enable):
            from mol.design.audit import DesignAudit

            self.design_audit = DesignAudit(configs.data.design.to_dict())
        self.init_env()
        self.init_basics()
        self.init_log()
        self.init_model()
        self.init_loss()
        self.init_data()
        self.try_load_checkpoint()

    def init_basics(self) -> None:
        """
        Initialize basic training parameters and directory structure.
        """
        # Step means effective step considering accumulation
        self.step = 0
        # Global_step equals to self.step * self.iters_to_accumulate
        self.global_step = 0
        self.start_step = 0
        # The step a design dump is next DUE. Not a modulo test: a dump is
        # only useful on a sample that designs, and at a design rate of 0.3
        # two due steps in three hold a folding sample. Due-then-wait dumps
        # the first designing sample at or after the due step, so the
        # interval is a floor on the gap rather than a lottery.
        self.design_dump_interval = int(
            self.configs.get("design_dump_interval", 0) or 0)
        self._design_dump_due = 0
        # Add for grad accumulation, it can increase real batch size
        self.iters_to_accumulate = self.configs.iters_to_accumulate

        # No timestamp: the run name is the run's identity, so restarting a
        # run must land in the same directory and find its own checkpoints.
        # Uniqueness is the caller's job -- the launcher supplies `<xid>_<name>`.
        self.run_name = self.configs.run_name
        self.run_dir = f"{self.configs.base_dir}/{self.run_name}"
        self.checkpoint_dir = f"{self.run_dir}/checkpoints"
        self.prediction_dir = f"{self.run_dir}/predictions"
        self.structure_dir = f"{self.run_dir}/structures"
        self.dump_dir = f"{self.run_dir}/dumps"
        self.error_dir = f"{self.run_dir}/errors"

        if DIST_WRAPPER.rank == 0:
            os.makedirs(self.run_dir, exist_ok=True)
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            os.makedirs(self.prediction_dir, exist_ok=True)
            os.makedirs(self.structure_dir, exist_ok=True)
            os.makedirs(self.dump_dir, exist_ok=True)
            os.makedirs(self.error_dir, exist_ok=True)
            save_config(
                self.configs,
                os.path.join(self.configs.base_dir, self.run_name, "config.yaml"),
            )

        self.print(
            f"Using run name: {self.run_name}, run dir: {self.run_dir}, "
            f"checkpoint_dir: {self.checkpoint_dir}, "
            f"prediction_dir: {self.prediction_dir}, "
            f"structure_dir: {self.structure_dir}, "
            f"error_dir: {self.error_dir}"
        )

    def init_log(self) -> None:
        """
        Initialize logging and metrics aggregation.
        """
        if self.configs.use_wandb and DIST_WRAPPER.rank == 0:
            # Imported here rather than at module scope: wandb is in the
            # `wandb` extra, not the base set, so a default install has it
            # absent and --use_wandb defaults to false.
            import wandb

            self.wandb = wandb
            # The submit command, set by `scripts/submit_sft.py` into the
            # spec's env. W&B's own "Command" field shows the WORKER's argv
            # (`python -m mol.launch.sft ...`), which is a rendering of the
            # run rather than a way to reproduce it -- it carries no xid, no
            # worker count and no cluster target, and is not the thing
            # anyone pastes into a shell. This is. Absent when the trainer
            # was started by hand, in which case the key is simply not
            # added rather than recorded as an empty string, so "launched
            # by hand" and "launcher forgot to set it" stay distinguishable.
            config = self.configs.to_dict()
            command = os.environ.get("MOL_SUBMIT_COMMAND")
            if command:
                config["submit_command"] = command

            # A SIDECAR MUST NOT RENAME THE RUN IT JOINS. `wandb.init` with
            # an existing `id` and `resume="allow"` APPLIES `name`, so a
            # refold launched as `--name refold --xid 532` renamed
            # `00000532_protenix-boltzgen-mix` to `00000532_refold` -- the
            # training run lost its name to a job that only scored one of
            # its checkpoints. Observed on xid 532.
            #
            # `None` leaves an existing run's name alone. On the rare first
            # write it lets wandb generate one, which is the right signal:
            # a sidecar that created its own run is a sidecar pointed at a
            # run that does not exist.
            joining = bool(str(getattr(self.configs, "refold_section", "") or ""))
            self.wandb.init(
                project=self.configs.project,
                name=None if joining else self.run_name,
                # to_dict, not vars: vars() dumps the ConfigDict's own
                # attributes (_fields, _locked, _sort_keys...) with the
                # real config buried inside _fields as YAML strings,
                # which makes the run config unreadable in the UI.
                config=config,
                id=self.configs.wandb_id or None,
                # With a stable id from the launcher, a restarted run appends
                # to one chart instead of starting a second one beside it.
                resume="allow",
            )
        self.train_metric_wrapper = SimpleMetricAggregator(["avg"])

    def init_env(self) -> None:
        """
        Initialize the PyTorch and CUDA environment for training.
        Sets up distributed training if world_size > 1 and sets random seeds.
        """
        logging.info(
            f"Distributed environment: world size: {DIST_WRAPPER.world_size}, "
            f"global rank: {DIST_WRAPPER.rank}, local rank: {DIST_WRAPPER.local_rank}"
        )
        self.use_cuda = torch.cuda.device_count() > 0
        if self.use_cuda:
            self.device = torch.device(f"cuda:{DIST_WRAPPER.local_rank}")
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            all_gpu_ids = ",".join(str(x) for x in range(torch.cuda.device_count()))
            devices = os.getenv("CUDA_VISIBLE_DEVICES", all_gpu_ids)
            logging.info(
                f"LOCAL_RANK: {DIST_WRAPPER.local_rank} - CUDA_VISIBLE_DEVICES: [{devices}]"
            )
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device("cpu")

        # Avoid re-initialising when using Ray process group as Train calls
        # init_process_group itself before handing control
        if DIST_WRAPPER.world_size > 1 and not dist.is_initialized():
            timeout_seconds = int(os.environ.get("NCCL_TIMEOUT_SECOND", 600))
            dist.init_process_group(
                backend="nccl", timeout=datetime.timedelta(seconds=timeout_seconds)
            )

        if not self.configs.deterministic_seed:
            # use rank-specific seed
            hash_string = f"({self.configs.seed},{DIST_WRAPPER.rank},init_seed)"
            rank_seed = int(hashlib.sha256(hash_string.encode("utf8")).hexdigest(), 16)
            rank_seed = rank_seed % (2**32)
        else:
            rank_seed = self.configs.seed

        seed_everything(
            seed=rank_seed,
            deterministic=self.configs.deterministic,
        )  # Different DDP processes get different seeds

        logging.info("Finished environment initialization.")

    def init_loss(self) -> None:
        """
        Initialize loss functions, metrics, and permutation utilities.
        """
        self.loss = MolLoss(self.configs)
        self.symmetric_permutation = SymmetricPermutation(
            self.configs, error_dir=self.error_dir
        )
        self.lddt_metrics = LDDTMetrics(self.configs)

    def init_model(self) -> None:
        """
        Initialize the Mol-1 model, optimizer, and exponential moving average (EMA).
        Sets up DistributedDataParallel (DDP) if multiple GPUs are used.
        """
        self.raw_model = Mol(self.configs).to(self.device)

        # For SFT: LoRA. Ordering here is load-bearing and both halves are
        # silent when wrong -- inject BEFORE DDP wraps the model, and before
        # get_optimizer, which filters on `requires_grad`
        # (`mol/utils/training.py:44`). Injecting after either one leaves the
        # adapters untrained with nothing raising.
        self.lora_report = None
        if self.design_switches.get("lora"):
            lora_cfg = self.configs.lora
            targets = lora.resolve_targets(lora_cfg.targets)
            self.lora_report = lora.inject(
                self.raw_model,
                lora.LoRAConfig(r=lora_cfg.rank, alpha=lora_cfg.alpha,
                                dropout=lora_cfg.dropout, targets=targets),
            )
            # Keeps `design_sequence_head` trainable -- see
            # lora.DEFAULT_ALSO_TRAINABLE. A frozen head sits at its zero init
            # and `sequence_loss` reads ln(20) = 2.9957 forever.
            # The design modules are trained from scratch, so they must
            # survive mark_only_lora_trainable's freeze. A frozen zero-init
            # channel is silent: it stays an exact no-op for ever.
            # Opt-in, codebook only. Under targets=attention the atom
            # encoder's input projection is frozen, and it is the only thing
            # that distinguishes one designed slot from another -- every
            # other reference field is masked to a constant.
            also = lora.DEFAULT_ALSO_TRAINABLE
            if getattr(lora_cfg, "train_atom_inputs", False):
                also = also + lora.ATOM_INPUT_TRAINABLE
            lora.mark_only_lora_trainable(self.raw_model, also_trainable=also)
            self.print(str(self.lora_report))
            self.print(lora.trainable_parameter_summary(self.raw_model))

            # Every trainable parameter is now an adapter or a head trained
            # from scratch, so one learning rate covers them and no param
            # group is needed. The override is not a convenience: measured at
            # 1e-3 (xid 284) the adapter delta exceeded the weight it
            # modifies on 14 of 445 matrices, peaking 18x -- that is
            # replacement, not adaptation -- and this config ships `lr`
            # at 1.8e-3.
            was = self.configs.adam.lr
            changed = lora.apply_lr(self.configs, lora_cfg.lr)
            if changed:
                self.print(
                    f"LoRA: overriding lr {was} -> {lora_cfg.lr} (lora.lr) "
                    f"for the adapters and heads; set {changed}")

        self.use_ddp = False
        if DIST_WRAPPER.world_size > 1:
            self.print("Using DistributedDataParallel (DDP)")
            self.use_ddp = True
            # Use DDP's default static_graph=False for variable MSA chunks.
            self.model = DDP(
                self.raw_model,
                find_unused_parameters=self.configs.find_unused_parameters,
                device_ids=[DIST_WRAPPER.local_rank],
                output_device=DIST_WRAPPER.local_rank,
            )
        else:
            self.model = self.raw_model

        def count_parameters(model: torch.nn.Module) -> float:
            """Count total parameters in millions."""
            total_params = sum(p.numel() for p in model.parameters())
            return total_params / 1e6

        self.print(f"Model Parameters: {count_parameters(self.model):.2f}M")
        if self.configs.get("ema_decay", -1) > 0:
            assert self.configs.ema_decay < 1
            self.ema_wrapper = EMAWrapper(
                self.model,
                self.configs.ema_decay,
                self.configs.ema_mutable_param_keywords,
            )
            self.ema_wrapper.register()

        torch.cuda.empty_cache()
        self.optimizer = get_optimizer(
            self.configs,
            self.model,
            param_names=self.configs.get("finetune_params_with_substring", [""]),
        )
        self.init_scheduler()

    def init_scheduler(self, **kwargs: Any) -> None:
        """
        Initialize the learning rate scheduler.
        Supports both standard and fine-tuning schedulers.

        Args:
            **kwargs: Additional arguments passed to the scheduler.
        """
        # init finetune lr scheduler if available
        finetune_params = self.configs.get("finetune_params_with_substring", [""])
        is_finetune = len(finetune_params[0]) > 0

        if is_finetune:
            self.lr_scheduler = FinetuneLRScheduler(
                self.optimizer,
                self.configs,
                self.configs.finetune,
                **kwargs,
            )
        else:
            self.lr_scheduler = get_lr_scheduler(self.configs, self.optimizer, **kwargs)

    def init_data(self) -> None:
        """
        Initialize training and test dataloaders.
        """
        self.train_dl, self.test_dls = get_dataloaders(
            self.configs,
            DIST_WRAPPER.world_size,
            seed=self.configs.seed,
            error_dir=self.error_dir,
        )

    def save_checkpoint(self, ema_suffix: str = "") -> None:
        """
        Save the current model state, optimizer, and scheduler to a checkpoint file.

        Args:
            ema_suffix (str): Optional suffix for EMA checkpoints.
        """
        if DIST_WRAPPER.rank == 0:
            path = f"{self.checkpoint_dir}/{self.step}{ema_suffix}.pt"
            checkpoint = {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": (
                    self.lr_scheduler.state_dict()
                    if self.lr_scheduler is not None
                    else None
                ),
                "step": self.step,
            }
            torch.save(checkpoint, path)
            self.print(f"Saved checkpoint to {path}")
            self.prune_checkpoints()

    def shutdown(self) -> None:
        """Flush and release what the process must not exit holding.

        Called on EVERY exit path out of `run()`, which is the whole point:
        the two steps below are not cleanup niceties, they are the only
        reason a run's last data reaches anyone.

        `wandb.finish()` is the flush. wandb buffers and syncs in a side
        process, and holds the current step's row open until a log at a
        higher step closes it. Under a launcher that tears the worker down
        the moment training returns -- Ray Train does -- an unfinished run
        loses its last points and stays "running" in the UI for ever.

        Idempotent, so a caller that is not sure whether teardown already
        happened can simply call it: `wandb.finish()` on a finished run is
        a no-op, and the process group is only destroyed if initialised.
        """
        if self.configs.use_wandb and DIST_WRAPPER.rank == 0:
            self.wandb.finish()

        if DIST_WRAPPER.world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()

    def log_msa_mask_stats(self, batch: dict) -> None:
        """How many MSA and template columns the masks actually hid.

        Read off the BATCH and not off the config. `mol.design.msa_mask`
        can end up doing nothing for several reasons that look identical
        from outside -- the flag not reaching the dataset, a sample with no
        MSA, a crop that took the designed span away -- and the leak it
        closes is the kind that makes the loss curve look BETTER. A counter
        sitting at zero is the only cheap way to notice.

        Absent keys log nothing rather than zero: a run with MSAs off has
        no columns to mask, and a flat zero there would read as a mask that
        is failing instead of one that was never asked for.
        """
        feats = batch.get("input_feature_dict") or {}
        for key in ("msa_masked_designed", "msa_masked_random",
                    "template_masked_designed", "context_ablated"):
            value = feats.get(key)
            if value is not None:
                self.train_metric_wrapper.add(
                    key, float(value.reshape(-1)[0]), namespace="design")

    def maybe_dump_design(self, batch: Dict[str, Any]) -> None:
        """Write this sample's task and rollout to disk, if one is due.

        Called from `train_step` while `pred_dict` is still on the batch --
        `coordinate_mini` exists only between the forward and the next
        iteration, so a dump from the run loop would have to re-run the
        rollout to see anything.

        Rank 0 only, because N ranks would write N different samples under
        one step directory and the files would not be comparable. Off by
        default: `design_dump_interval` of 0 writes nothing, and xid 462's
        `ENOSPC` is the reason anything that writes per-step is opt-in.
        """
        if not self.design_dump_interval or DIST_WRAPPER.rank != 0:
            return
        if self.step < self._design_dump_due:
            return
        from mol.design.dump import dump_batch

        written = dump_batch(
            batch, step=self.step,
            structure_dir=self.structure_dir,
            prediction_dir=self.prediction_dir)
        if not written:
            # A folding sample, or a dump that failed and logged itself.
            # Either way the due step stands, so the next designing sample
            # is taken instead of waiting a whole interval for another.
            return
        self._design_dump_due = self.step + self.design_dump_interval
        self.print(f"Dumped design sample at step {self.step}: "
                   f"{', '.join(str(p) for p in written)}")

    def prune_checkpoints(self) -> None:
        """Keep only the newest `keep_last_checkpoints` of each series.

        AFTER the save, not before, so a run never drops below the retention
        count: if the new file fails to write, the old ones are still there
        to resume from.

        Nothing used to delete a checkpoint. At 6.9 GB each and an interval
        of 100 steps that is 69 GB per thousand steps -- xid 460 left 188 GB
        in 29 files, and a 100k-step run would need ~6.9 TB. The failure is
        not a clean "disk full": on 2026-12-12 xid 462 hit `ENOSPC` while
        writing, left a 5.24 GB file where 6.93 GB was expected, and died on
        the NEXT resume with `PytorchStreamReader failed reading zip
        archive` -- a corrupt checkpoint that announced itself only once it
        was needed.

        Rank 0 only, because only rank 0 writes. Reached from
        `save_checkpoint`, which is already inside that guard.
        """
        from dfutils.resource import prune_checkpoints as _prune

        keep = int(self.configs.get("keep_last_checkpoints", 0) or 0)
        for path in _prune(self.checkpoint_dir, keep=keep):
            self.print(f"Pruned checkpoint {path}")

    def try_load_checkpoint(self) -> None:
        """
        Attempt to load model and training state from specified checkpoint paths.
        Loads both standard and EMA checkpoints if configured.
        """

        def _load_checkpoint(
            checkpoint_path: str,
            load_params_only: bool,
            skip_load_optimizer: bool = False,
            skip_load_step: bool = False,
            skip_load_scheduler: bool = False,
            load_step_for_scheduler: bool = True,
        ) -> None:
            """
            Internal helper to load a single checkpoint.

            Args:
                checkpoint_path (str): Path to the checkpoint file.
                load_params_only (bool): If True, only load model parameters.
                skip_load_optimizer (bool): If True, do not load optimizer state.
                skip_load_step (bool): If True, do not load training step.
                skip_load_scheduler (bool): If True, do not load scheduler state.
                load_step_for_scheduler (bool): If True, re-initialize scheduler with loaded step.
            """
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(
                    f"Given checkpoint path does not exist: [{checkpoint_path}]"
                )
            self.print(
                f"Loading from {checkpoint_path}, strict: {self.configs.load_strict}"
            )
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=False
            )
            sample_key = list(checkpoint["model"].keys())[0]
            self.print(f"Sampled key: {sample_key}")
            if sample_key.startswith("module.") and not self.use_ddp:
                # DDP checkpoint has module. prefix, remove it if not using DDP
                checkpoint["model"] = {
                    k[len("module.") :]: v for k, v in checkpoint["model"].items()
                }

            load_result = self.model.load_state_dict(
                state_dict=checkpoint["model"],
                strict=self.configs.load_strict,
            )
            # For SFT: enabling a design module forces `load_strict: false`,
            # because the released checkpoint has no weights for it. That
            # flag is blunt -- it would equally swallow a real architecture
            # mismatch, which surfaces as a model training badly for a day
            # rather than as an exception. Narrow it back down to exactly the
            # keys the new modules were expected to add.
            expected_new = [
                name for name, on in (
                    ("design_sequence_head", self.design_switches.get("sequence_head")),
                    ("design_mask_channel", self.design_switches.get("mask_channel")),
                    ("design_epitope_channel", self.design_switches.get("epitope")),
                    ("lora_", self.design_switches.get("lora")),
                ) if on
            ]
            if expected_new:
                from mol.design.sequence_head import check_missing_keys

                check_missing_keys(
                    load_result.missing_keys,
                    load_result.unexpected_keys,
                    prefix=expected_new,
                )
            if not load_params_only:
                if not skip_load_optimizer:
                    self.print("Loading optimizer state")
                    self.optimizer.load_state_dict(checkpoint["optimizer"])
                if not skip_load_step:
                    self.print("Loading checkpoint step")
                    self.step = checkpoint["step"] + 1
                    self.start_step = self.step
                    self.global_step = self.step * self.iters_to_accumulate
                if not skip_load_scheduler:
                    self.print("Loading scheduler state")
                    self.lr_scheduler.load_state_dict(checkpoint["scheduler"])
                elif load_step_for_scheduler:
                    assert (
                        not skip_load_step
                    ), "If load_step_for_scheduler is True, you must load step first"
                    # Reinitialize LR scheduler using the updated optimizer and step
                    self.init_scheduler(last_epoch=self.step - 1)

            self.print(f"Finish loading checkpoint, current step: {self.step}")

        # Load EMA model parameters if configured
        if self.configs.load_ema_checkpoint_path:
            _load_checkpoint(
                self.configs.load_ema_checkpoint_path,
                load_params_only=True,
            )
            self.ema_wrapper.register()

        # Load standard model checkpoint if configured
        if self.configs.load_checkpoint_path:
            _load_checkpoint(
                self.configs.load_checkpoint_path,
                self.configs.load_params_only,
                skip_load_optimizer=self.configs.skip_load_optimizer,
                skip_load_scheduler=self.configs.skip_load_scheduler,
                skip_load_step=self.configs.skip_load_step,
                load_step_for_scheduler=self.configs.load_step_for_scheduler,
            )

            # A fresh EMA must start from loaded parameters, not constructor weights.
            # Keep a separately supplied EMA checkpoint when one was loaded above.
            if hasattr(self, "ema_wrapper") and not self.configs.load_ema_checkpoint_path:
                self.ema_wrapper.register()

    def print(self, msg: str) -> None:
        """
        Print message to log only on the master rank (rank 0).

        Args:
            msg (str): The message to log.
        """
        if DIST_WRAPPER.rank == 0:
            logging.info(msg)

    def model_forward(
        self, batch: Dict[str, Any], mode: str = "train"
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Perform a forward pass of the model.

        Args:
            batch (Dict[str, Any]): Input batch containing features and labels.
            mode (str): Execution mode, either 'train' or 'eval'.

        Returns:
            Tuple[Dict[str, Any], Dict[str, Any]]: Updated batch with
                predictions and logging dictionary.
        """
        assert mode in ["train", "eval"]
        batch["pred_dict"], batch["label_dict"], log_dict = self.model(
            input_feature_dict=batch["input_feature_dict"],
            label_dict=batch["label_dict"],
            label_full_dict=batch["label_full_dict"],
            mode=mode,
            current_step=self.step if mode == "train" else None,
            symmetric_permutation=self.symmetric_permutation,
            mc_dropout_apply_rate=(
                0 if mode == "train" else self.configs.mc_dropout_apply_rate
            ),
        )
        return batch, log_dict

    def get_loss(
        self, batch: Dict[str, Any], mode: str = "train"
    ) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
        """
        Compute the loss for a given batch.

        Args:
            batch (Dict[str, Any]): Batch containing features, labels, and predictions.
            mode (str): Execution mode, either 'train' or 'eval'.

        Returns:
            Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
                - Total loss tensor.
                - Dictionary containing individual loss components.
                - Updated batch dictionary.
        """
        assert mode in ["train", "eval"]

        loss, loss_dict = autocasting_disable_decorator(self.configs.skip_amp.loss)(
            self.loss
        )(
            feat_dict=batch["input_feature_dict"],
            pred_dict=batch["pred_dict"],
            label_dict=batch["label_dict"],
            mode=mode,
        )
        return loss, loss_dict, batch

    @torch.no_grad()
    def get_metrics(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute evaluation metrics (e.g., lDDT) for a batch.

        Args:
            batch (Dict[str, Any]): Batch containing predictions and labels.

        Returns:
            Dict[str, Any]: Dictionary containing computed metrics.
        """
        lddt_dict = self.lddt_metrics.compute_lddt(
            batch["pred_dict"], batch["label_dict"]
        )
        return lddt_dict

    @torch.no_grad()
    def aggregate_metrics(
        self, lddt_dict: Dict[str, Any], batch: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Aggregate metrics across the batch.

        Args:
            lddt_dict (Dict[str, Any]): Dictionary of per-structure metrics.
            batch (Dict[str, Any]): Batch containing confidence summaries.

        Returns:
            Dict[str, Any]: Aggregated metrics.
        """
        simple_metrics, _ = self.lddt_metrics.aggregate_lddt(
            lddt_dict, batch["pred_dict"]["summary_confidence"]
        )
        return simple_metrics

    @torch.no_grad()
    def evaluate(self, mode: str = "eval") -> None:
        """
        Evaluate the model on all test datasets.
        Handles both standard and EMA model evaluation if applicable.

        Args:
            mode (str): Execution mode, typically 'eval'.
        """
        if not self.configs.eval_ema_only:
            self._evaluate(mode=mode)
        if hasattr(self, "ema_wrapper"):
            self.ema_wrapper.apply_shadow()
            self._evaluate(ema_suffix=f"ema{self.ema_wrapper.decay}_", mode=mode)
            self.ema_wrapper.restore()

    @torch.no_grad()
    def _evaluate(self, ema_suffix: str = "", mode: str = "eval") -> None:
        """
        Internal evaluation loop for a specific model state.

        Args:
            ema_suffix (str): Suffix for metric names if using EMA.
            mode (str): Execution mode.
        """
        # Init Metric Aggregator
        simple_metric_wrapper = SimpleMetricAggregator(["avg"])
        eval_precision = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[self.configs.dtype]
        enable_amp = (
            torch.autocast(device_type="cuda", dtype=eval_precision)
            if torch.cuda.is_available()
            else nullcontext()
        )
        self.model.eval()

        for test_name, test_dl in self.test_dls.items():
            self.print(f"Testing on {test_name}")
            evaluated_pids = []
            #: One row per STRUCTURE, written beside the run as a CSV.
            #: The aggregate hides the distribution: a mean lDDT that moves
            #: 0.65 -> 0.63 between two checkpoints is the same number
            #: whether every structure slipped a little or four collapsed
            #: and the rest improved. Those are different regressions and
            #: only one of them is a folding problem.
            per_structure: list[dict] = []
            total_batch_num = len(test_dl)
            for index, batch in enumerate(tqdm(test_dl)):
                batch = to_device(batch, self.device)
                pid = batch["basic"]["pdb_id"]

                if index + 1 == total_batch_num and DIST_WRAPPER.world_size > 1:
                    # Gather all pids across ranks to avoid duplicate evaluation
                    # when drop_last=False
                    all_data_ids = DIST_WRAPPER.all_gather_object(evaluated_pids)
                    dedup_ids = set(sum(all_data_ids, []))
                    if pid in dedup_ids:
                        print(
                            f"Rank {DIST_WRAPPER.rank}: Dropping data_id {pid} "
                            "as it is already evaluated."
                        )
                        break
                evaluated_pids.append(pid)

                simple_metrics = {}
                with enable_amp:
                    # Model forward
                    batch, forward_log = self.model_forward(batch, mode=mode)
                    # Surface whether this sample was scored against a
                    # CROPPED label with chain permutation skipped. The
                    # forward's log_dict is otherwise discarded here, and
                    # that flag is a caveat on every other eval number --
                    # it belongs beside them, not in a comment.
                    if "eval_cropped_label" in forward_log:
                        simple_metrics["eval_cropped_label"] = forward_log[
                            "eval_cropped_label"
                        ]
                    simple_metrics.update(
                        {k: v for k, v in forward_log.items()
                         if is_readout_key(k)})
                    # Loss forward
                    _, loss_dict, batch = self.get_loss(batch, mode="eval")
                    # lDDT metrics
                    lddt_dict = self.get_metrics(batch)
                    lddt_metrics = self.aggregate_metrics(lddt_dict, batch)
                    simple_metrics.update(
                        {k: v for k, v in lddt_metrics.items() if "diff" not in k}
                    )
                    simple_metrics.update(loss_dict)

                # How many MSA columns were hidden from THIS eval sample.
                #
                # On the eval path the rate is `data.msa.eval_column_dropout`,
                # which is 0 unless a run deliberately set it to measure what
                # hiding columns costs. Without this the arms of such a
                # comparison are indistinguishable from a run where the knob
                # never reached the dataset: both show an unchanged lDDT.
                #
                # `mol.py` strips the msa features during forward but not
                # these counters -- they are not in its delete list.
                for stat in ("msa_masked_designed", "msa_masked_random",
                             "template_masked_designed"):
                    hidden = batch.get("input_feature_dict", {}).get(stat)
                    if hidden is not None:
                        simple_metrics[stat] = float(hidden.reshape(-1)[0])

                # Update metric aggregator. `to_host` for the same reason as
                # the training path: one transfer rather than one `.item()`
                # per key, and an eval set carries the same ~90 keys.
                host_metrics = to_host(simple_metrics)
                # EVERY metric, not the wandb subset. `EVAL_METRIC_KEEP`
                # exists to keep 51 per-residue counters out of a panel
                # list; a CSV has no such problem and the whole point of
                # this file is that nothing is lost.
                per_structure.append({
                    "pdb_id": pid[0] if isinstance(pid, (list, tuple)) else pid,
                    **{k: float(v) for k, v in host_metrics.items()
                       if isinstance(v, (int, float))},
                })
                for key, value in host_metrics.items():
                    # Same shortening on the eval side, so a reader can put
                    # `design/recovery` next to `eval/recovery` and see one
                    # quantity rather than two spellings of it.
                    #
                    # The NAMESPACE is discarded here on purpose: everything
                    # evaluated belongs under `eval/` whichever section its
                    # training twin lives in, so the codebook's keys become
                    # `eval/count_exact`, not `eval/codebook/count_exact`.
                    renamed = design_metric_name(key)
                    simple_metric_wrapper.add(
                        f"{ema_suffix}{renamed[1] if renamed is not None else key}",
                        value,
                        namespace=eval_namespace(test_name, len(self.test_dls)),
                    )

                del batch, simple_metrics
                if index % 5 == 0:
                    # Release memory periodically
                    torch.cuda.empty_cache()

            metrics = simple_metric_wrapper.calc()
            self.print(f"Step {self.step}, eval {test_name}: {metrics}")
            self._write_per_structure_csv(test_name, ema_suffix, per_structure)
            if self.configs.use_wandb and DIST_WRAPPER.rank == 0:
                self._log_eval_metrics(metrics)

    #: What an eval LOGS, as prefixes matched after the namespace segment.
    #: An eval computes 103 metrics; logging all of them buries the handful
    #: anyone reads under 51 per-residue counters and a codebook breakdown.
    #: These are the FOLDING KPIs:
    #:
    #:   lddt/      -- the eight `lddt/complex/*` variants. The three
    #:                 `.rank1` ones are the confidence KPIs: `rank1` minus
    #:                 `random` is what the ranking head is worth, and
    #:                 `best` minus `rank1` is what picking wrong costs.
    #:                 They are only meaningful with N_sample > 1; at
    #:                 N_sample=1 all eight collapse to one number.
    #:   rmsd_      -- `rmsd_context` (can it fold) against `rmsd_designed`
    #:                 and `rmsd_designed_ca` (can it design). The split is
    #:                 the point.
    #:   smooth_lddt_loss, bond_loss -- geometry sanity.
    #:
    #: Computation is untouched: everything is still calculated and still
    #: printed to the job log by the `self.print` above, so a dropped metric
    #: is recoverable from the log without a re-run. This only decides what
    #: reaches wandb.
    EVAL_METRIC_KEEP: tuple[str, ...] = (
        "lddt", "rmsd_", "smooth_lddt_loss", "bond_loss",
    )

    @classmethod
    def _keep_eval_metric(cls, key: str) -> bool:
        """Is `key` a folding KPI? Matched after the namespace segment,
        so `eval/rmsd_context.avg` and `eval_ema/rmsd_context.avg` both
        answer the same way."""
        body = key.split("/", 1)[1] if "/" in key else key
        return body.startswith(cls.EVAL_METRIC_KEEP)

    #: Where per-structure eval CSVs go, under the run directory.
    EVAL_CSV_DIRNAME = "refold"

    def _write_per_structure_csv(
        self, test_name: str, ema_suffix: str, rows: list
    ) -> None:
        """One CSV per checkpoint: `<run_dir>/refold/<step>[_suffix].csv`.

        WHY A FILE AND NOT MORE WANDB SERIES. The aggregate answers "is the
        model worse"; it cannot answer "worse everywhere, or broken on four
        structures". A mean lDDT of 0.65 -> 0.63 is the same number whether
        every structure slipped a little or a handful collapsed, and only
        one of those is a folding regression. Keeping the rows makes that
        separable after the fact, without re-running a 90 s/structure eval.

        Named by STEP because that is the checkpoint's identity -- the same
        reason `refold_checkpoint.sh` reads the step off the filename. A
        sidecar scoring checkpoint 2,000 writes `2000.csv` whatever order
        the refolds ran in, so the directory is a time series by name
        alone.

        Rank 0 only: every rank evaluates a shard, and the aggregate is
        already gathered by the metric wrapper. Writing from each rank
        would interleave partial files under one name.

        Never raises. This is telemetry attached to work that is already
        done, and the same argument the wandb path makes.
        """
        if DIST_WRAPPER.rank != 0 or not rows:
            return
        import csv as _csv

        try:
            out_dir = os.path.join(self.run_dir, self.EVAL_CSV_DIRNAME)
            os.makedirs(out_dir, exist_ok=True)
            # One file per (step, test set, ema copy). The step alone would
            # collide when a run evaluates two test sets, and the ema copy
            # is a different model.
            parts = [str(self.step)]
            if len(self.test_dls) > 1:
                parts.append(test_name)
            if ema_suffix:
                parts.append(ema_suffix.strip("_"))
            path = os.path.join(out_dir, "_".join(parts) + ".csv")

            # Union of keys, because a structure that failed a readout is
            # missing that column rather than carrying a zero -- and a zero
            # lDDT and an absent one mean very different things.
            fields = ["pdb_id", "step", "test_set"]
            seen = set(fields)
            for row in rows:
                for k in row:
                    if k not in seen:
                        seen.add(k)
                        fields.append(k)
            with open(path, "w", newline="") as handle:
                writer = _csv.DictWriter(handle, fieldnames=fields,
                                         extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    writer.writerow({"step": self.step,
                                     "test_set": test_name, **row})
            self.print(f"per-structure eval -> {path} ({len(rows)} rows)")
        except Exception as e:  # noqa: BLE001
            logging.warning("[eval-csv] write failed at step %s: %s",
                            self.step, e)

    def _log_eval_metrics(self, metrics: dict) -> None:
        """Log one eval's FOLDING metrics, to the global step or a refold axis.

        Filtered by `EVAL_METRIC_KEEP` -- see there for what survives and
        why. The filter is applied before either path below, so an eval and
        a sidecar refold log the same set.

        WHY THERE ARE TWO PATHS. An in-training eval happens AT the step it
        describes, so wandb's implicit step is exactly right. A SIDECAR
        refold does not: it scores checkpoint 2,000 while training may be at
        20,000, and wandb requires the step to increase monotonically within
        a run -- an out-of-order `step=` is warned about and DROPPED, so a
        backfill or an out-of-order sweep would silently log nothing.

        The fix is the one df-boltzgen uses (`df_boltzgen/eval/wandb_sync.py`):
        give the series their own x-axis with `define_metric`, put the
        checkpoint's step in it as a VALUE, and call `log()` with no `step=`.
        Then order stops mattering and a point lands where the checkpoint
        says, not where training happens to be.

        The prefix doubles as the wandb SECTION -- panels are grouped by the
        part of the key before the first `/` -- so `refold_section=refolding`
        puts every one of these under a `refolding` section rather than
        interleaving them with the training run's own `eval/*` charts.

        `define_metric` is idempotent and guarded: telemetry must never be
        the thing that fails a run that has already done the expensive work.
        """
        metrics = {k: v for k, v in metrics.items()
                   if self._keep_eval_metric(k)}
        if not metrics:
            return
        section = str(getattr(self.configs, "refold_section", "") or "")
        if not section:
            self.wandb.log(metrics, step=self.step)
            return
        axis = f"{section}/step"
        if not getattr(self, "_refold_axis_defined", False):
            try:
                self.wandb.define_metric(axis)
                self.wandb.define_metric(f"{section}/*", step_metric=axis)
            except Exception as e:  # noqa: BLE001
                logging.warning("[refold] define_metric failed: %s", e)
            self._refold_axis_defined = True
        # Re-prefix into the section. The leading `eval/` is replaced rather
        # than nested, so a key reads `refolding/lddt`, not
        # `refolding/eval/lddt` -- one name for one quantity, the same
        # argument the eval namespace makes above.
        payload = {
            f"{section}/{k.split('/', 1)[1] if '/' in k else k}": v
            for k, v in metrics.items()
        }
        payload[axis] = float(self.step)
        # The axis again, as an ordinary metric. `refolding/step` is bound
        # as the x-axis by `define_metric`, and wandb keeps x-axis series
        # out of the panel list -- so the step a point describes was
        # visible nowhere in the UI, which is how a refold of checkpoint
        # 500 and one of checkpoint 20,000 became indistinguishable.
        # Two keys for one quantity, deliberately: one positions the point,
        # the other is readable.
        payload[f"{section}/checkpoint_step"] = float(self.step)
        try:
            self.wandb.log(payload)
        except Exception as e:  # noqa: BLE001
            logging.warning("[refold] log failed at step %s: %s", self.step, e)

    def update(self) -> None:
        """
        Apply gradient clipping to model parameters.
        """
        if self.configs.grad_clip_norm != 0.0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.configs.grad_clip_norm
            )

    def train_step(self, batch: Dict[str, Any]) -> None:
        """
        Perform a single training step including forward, backward, and optimization.

        Args:
            batch (Dict[str, Any]): Input batch for training.
        """
        self.model.train()
        train_precision = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[self.configs.dtype]
        enable_amp = (
            torch.autocast(
                device_type="cuda", dtype=train_precision, cache_enabled=False
            )
            if torch.cuda.is_available()
            else nullcontext()
        )

        scaler = torch.GradScaler(
            device="cuda" if torch.cuda.is_available() else "cpu",
            enabled=(self.configs.dtype == "float16"),
        )

        with enable_amp:
            # The forward log carries the codebook's recovery readout. It
            # cannot ride `loss_dict` -- the codebook adds no loss term --
            # and it must not be dropped, because for a codebook run it is
            # the ONLY signal that the model is learning sequence at all.
            batch, forward_log = self.model_forward(batch, mode="train")
            loss, loss_dict, _ = self.get_loss(batch, mode="train")
        loss_dict.update({k: v for k, v in forward_log.items()
                          if is_readout_key(k)})

        if self.configs.dtype in ["bf16", "fp32"]:
            if is_loss_nan_check(loss):
                self.print(f"Skip iteration with NaN loss at step {self.step}")
                loss = torch.tensor(0.0, device=loss.device, requires_grad=True)
        scaler.scale(loss / self.iters_to_accumulate).backward()

        # Global training step used for accumulation logic
        if (self.global_step + 1) % self.iters_to_accumulate == 0:
            # Unscale gradients before clipping
            scaler.unscale_(self.optimizer)
            # Apply gradient clipping
            self.update()
            # Optimizer and scaler step
            scaler.step(self.optimizer)
            scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.lr_scheduler.step()

        self.maybe_dump_design(batch)

        self.log_msa_mask_stats(batch)

        # One host transfer for the whole dict instead of one `.item()` per
        # key inside `add`. A codebook run logs ~90 scalars a step and each
        # sync stalls the CPU's run-ahead; see `mol.utils.metrics.to_host`.
        # Filtered first so the transfer carries only what is logged.
        with torch.profiler.record_function("metric_logging"):
            logged = to_host({
                key: value for key, value in loss_dict.items()
                # The filter runs on the ORIGINAL key: every design
                # sub-metric happens to contain "loss" via its prefix, and
                # renaming first would drop `recovery` and `n_residues`.
                if "loss" in key or is_readout_key(key)
            })
        for key, value in logged.items():
            renamed = design_metric_name(key)
            if renamed is None:
                self.train_metric_wrapper.add(key, value, namespace="train")
            else:
                # The namespace comes from the key, not from a constant:
                # the codebook decode goes to `codebook/`, the sequence
                # head and the RMSDs to `design/`.
                namespace, short = renamed
                self.train_metric_wrapper.add(short, value, namespace=namespace)
        torch.cuda.empty_cache()

    def run(self) -> None:
        """
        Main entry point for the MolTrainer.
        Handles the complete training cycle including evaluation, logging, and checkpointing.
        """
        if self.configs.eval_only:
            self.evaluate()
            # The SAME teardown the training path gets. Without it an
            # eval-only run returned straight out of `run()` and never
            # flushed: wandb holds the newest row open until a log at a
            # higher step closes it, and an eval-only run logs exactly one
            # row, at step 0, with no later step to ever close it. xids
            # 477/478/480 therefore each produced a full eval and left
            # wandb with zero rows and a `crashed` state -- the numbers
            # survived only in the job logs.
            #
            # `assert_replicas_agree` is deliberately NOT here: it asks
            # whether GRADIENTS stayed in sync, and an eval-only run takes
            # no optimiser step, so the question is vacuous. Running it
            # anyway could only ever turn a good eval into a failure.
            self.shutdown()
            return
        # `eval_at` is honoured inside the loop, so step 0 is evaluated there
        # rather than here. One call site means one answer to "which model
        # was scored": the one that has taken exactly `self.step` steps.
        eval_at = set(self.configs.eval_at or ())
        use_ema = hasattr(self, "ema_wrapper")
        self.print(f"Using EMA: {use_ema}")
        # One bar over the whole run, on the master rank: it advances once per
        # optimizer step, whatever the evaluation interval.
        progress = (
            tqdm(total=self.configs.max_steps, initial=self.step, desc="Training", unit="step")
            if DIST_WRAPPER.rank == 0
            else None
        )

        # Off unless `profile_steps` is set; see `mol.utils.profiling`. It
        # starts itself on the first `step()` and closes itself when its
        # window ends, so nothing here is built or called when disabled.
        profiler = StepProfiler(
            steps=self.configs.get("profile_steps", 0),
            start=self.configs.get("profile_start", 0),
            out_dir=os.path.join(self.run_dir, "profile"),
            enabled=DIST_WRAPPER.rank == 0,
            export_trace=self.configs.get("profile_trace", False),
            printer=self.print,
        )
        while True:
            for batch in self.train_dl:
                # BEFORE the step, so "eval at step k" scores the model that
                # has taken k steps -- which is what makes `eval_at: [0]` the
                # untrained baseline rather than a model that has already
                # moved once. Gated on the first micro-batch of the step, or
                # gradient accumulation would re-run the whole eval set once
                # per micro-batch.
                if (self.step in eval_at
                        and self.global_step % self.iters_to_accumulate == 0):
                    self.evaluate()
                is_update_step = (self.global_step + 1) % self.iters_to_accumulate == 0
                is_last_step = (self.step + 1) == self.configs.max_steps
                step_need_log = (self.step + 1) % self.configs.log_interval == 0

                step_need_eval = (
                    self.configs.eval_interval > 0
                    and (self.step + 1) % self.configs.eval_interval == 0
                )
                step_need_save = (
                    self.configs.checkpoint_interval > 0
                    and (self.step + 1) % self.configs.checkpoint_interval == 0
                )

                is_last_step &= is_update_step
                step_need_log &= is_update_step
                step_need_eval &= is_update_step
                step_need_save &= is_update_step

                if self.design_audit is not None:
                    self.design_audit.observe(batch.get("design"))
                batch = to_device(batch, self.device)
                self.train_step(batch)
                if use_ema and is_update_step:
                    self.ema_wrapper.update()

                if step_need_log or is_last_step:
                    metrics = self.train_metric_wrapper.calc()
                    if self.design_audit is not None:
                        # Cumulative over the run, not windowed like the
                        # losses: a share of 0.075 needs hundreds of draws
                        # before a deviation means anything, so a per-window
                        # rate would be noise for the first thousand steps.
                        metrics.update(self.design_audit.metrics())
                    self.print(f"Step {self.step} train metrics: {metrics}")
                    last_lr = self.lr_scheduler.get_last_lr()
                    if DIST_WRAPPER.rank == 0:
                        if self.configs.use_wandb:
                            lr_dict = {"train/lr": last_lr[0]}
                            for group_i, group_lr in enumerate(last_lr):
                                lr_dict[f"train/group{group_i}_lr"] = group_lr
                            self.wandb.log(lr_dict, step=self.step)
                        self.print(f"Step {self.step}, learning rate: {last_lr}")
                        if self.configs.use_wandb:
                            self.wandb.log(metrics, step=self.step)

                if step_need_save or is_last_step:
                    # Low cadence on purpose: the audit is cumulative, so
                    # warning every log step would repeat one complaint
                    # hundreds of times and train the reader to ignore it.
                    if (self.design_audit is not None
                            and DIST_WRAPPER.rank == 0
                            and self.design_audit.n >= 200):
                        self.design_audit.warn()
                    self.save_checkpoint()
                    if use_ema:
                        self.ema_wrapper.apply_shadow()
                        self.save_checkpoint(
                            ema_suffix=f"_ema_{self.ema_wrapper.decay}"
                        )
                        self.ema_wrapper.restore()

                if step_need_eval or is_last_step:
                    self.evaluate()

                self.global_step += 1
                if self.global_step % self.iters_to_accumulate == 0:
                    self.step += 1
                    # On the OPTIMIZER step, not the micro-batch, so a
                    # profile window means the same thing whatever
                    # `iters_to_accumulate` is.
                    profiler.step()
                    if progress is not None:
                        progress.update(1)

                if self.step >= self.configs.max_steps:
                    self.print(f"Finished training after {self.step} steps")
                    break
            if self.step >= self.configs.max_steps:
                break
        # A run that ends before the window closes -- max_steps below
        # `profile_start`, or an early break -- still gets whatever was
        # recorded rather than a missing file.
        profiler.close()
        if progress is not None:
            progress.close()

        # Unsynchronised gradients produce a run that looks healthy all the way
        # through -- every rank steps, every loss is finite -- and is simply not
        # the run that was asked for. Checking once at the end costs a fraction
        # of a second and is the only point where the answer is still useful.
        if self.use_ddp:
            assert_replicas_agree(self.model)

        self.shutdown()


def main() -> None:
    """
    Parse configurations and start the training process.
    """
    log_format = (
        "%(asctime)s,%(msecs)-3d %(levelname)-8s "
        "[%(filename)s:%(lineno)s %(funcName)s] %(message)s"
    )
    logging.basicConfig(
        format=log_format,
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
        filemode="w",
    )
    configs_base["triangle_attention"] = os.environ.get(
        "TRIANGLE_ATTENTION", "cuequivariance"
    )
    configs_base["triangle_multiplicative"] = os.environ.get(
        "TRIANGLE_MULTIPLICATIVE", "cuequivariance"
    )
    arg_str = parse_sys_args()
    configs = {**configs_base, **{"data": data_configs}}
    # 1. First pass to get model_name
    configs = parse_configs(
        configs,
        arg_str=arg_str,
        fill_required_with_null=True,
    )
    model_name = configs.model_name
    if model_name not in model_configs:
        raise ValueError(f"Unsupported model {model_name!r}; available models: {', '.join(model_configs)}")

    # 2. Get model specifics and merge into base defaults
    base_configs = {**configs_base, **{"data": data_configs}}
    model_specfics_configs = model_configs[model_name]

    def deep_update(d, u):
        for k, v in u.items():
            if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
                deep_update(d[k], v)
            else:
                d[k] = v
        return d

    deep_update(base_configs, model_specfics_configs)

    # 3. Second pass to apply sys_args with higher priority
    configs = parse_configs(
        configs=base_configs,
        arg_str=arg_str,
        fill_required_with_null=True,
    )
    logging.info(
        f"Using params for model {model_name}: "
        f"cycle={configs.model.N_cycle}, step={configs.sample_diffusion.N_step}"
    )
    print(f"Run Name: {configs.run_name}")
    trainer = MolTrainer(configs)
    trainer.run()


if __name__ == "__main__":
    main()
