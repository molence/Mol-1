#!/usr/bin/env bash
# Score ONE checkpoint on a held-out set and log it into the SAME wandb run,
# at the step the checkpoint was saved at.
#
#   scripts/refold_checkpoint.sh <checkpoint.pt> <xid> [name]
#
# e.g. scripts/refold_checkpoint.sh \
#        /mnt/shared_storage/.cache/mol1/runs/0042_design-abselector/checkpoints/2000.pt \
#        0042
#
# Knobs, all env-overridable:
#   TEST_SET  (design_eval)  LIMITS (96)  N_CYCLE (4)  N_SAMPLE (1)
#
# WHY THIS EXISTS: `eval_interval` evaluates INSIDE the training process, so a
# spot preemption during an eval takes the training step with it, and an eval
# longer than a node's ~30 min lifetime never finishes. This runs the same
# `_evaluate` out-of-process against a saved checkpoint, so a failed eval
# costs an eval and nothing else. That is why the launch script ships
# `eval_interval=0`.
#
# THE FOUR FLAGS THAT MAKE THE STEP CORRECT, and why each is needed:
#   eval_only=true          -> `run()` calls evaluate() then shutdown(), no
#                              optimiser step. `shutdown()` is the wandb
#                              flush; without it the row never closes (the
#                              xid 477/478/480 failure recorded in train.py).
#   load_params_only=false  -> DEFAULT IS TRUE, which loads weights but NOT
#                              `step`. Left alone, every checkpoint would log
#                              at step 0 and overwrite the previous point.
#   skip_load_optimizer=true \ the optimiser and scheduler states are dead
#   skip_load_scheduler=true / weight for an eval; skipping them also avoids
#                              failing on a checkpoint whose optimiser shape
#                              no longer matches.
# `skip_load_step` is left at its default (false) ON PURPOSE -- that is the
# line that sets `self.step = checkpoint["step"] + 1`, which the eval path
# then uses as the x value.
#
# OUT-OF-ORDER IS THE NORMAL CASE, which is why `refold_section=refolding`
# matters. Refolds finish long after the step they describe -- checkpoint
# 2,000 can be scored while training is at 20,000 -- and wandb DROPS a
# `log(step=)` that moves backwards. With a section set, the eval logs
# against its own `refolding/step` axis instead (the same approach as
# df-boltzgen `df_boltzgen/eval/wandb_sync.py`), so checkpoints may be
# scored in any order, re-scored, or backfilled after the run has finished.
# The prefix is also what puts these panels in their own wandb SECTION.
set -euo pipefail

CKPT="${1:?usage: refold_checkpoint.sh <checkpoint.pt> <xid> [name]}"
XID="${2:?need the xid of the training run to log into}"
NAME="${3:-refold}"

TEST_SET="${TEST_SET:-design_eval}"
LIMITS="${LIMITS:-96}"
N_CYCLE="${N_CYCLE:-4}"
N_SAMPLE="${N_SAMPLE:-1}"

[ -f "$CKPT" ] || { echo "no such checkpoint: $CKPT" >&2; exit 1; }
# The filename IS the step (`train.py: f"{self.checkpoint_dir}/{self.step}.pt"`),
# so the step is readable without loading a multi-GB file. The trainer still
# reads the real value out of the checkpoint -- this is only for the log line,
# and a mismatch here would mean the file was renamed.
STEP="$(basename "$CKPT" .pt)"
echo "checkpoint=$CKPT  step~$STEP  -> wandb run $XID  [$TEST_SET x$LIMITS, N_cycle=$N_CYCLE, N_sample=$N_SAMPLE]"

cd /mnt/user_storage/Projects/Mol-1
python3 scripts/submit_sft.py --target ray --name "$NAME" --xid "$XID" \
  --num-workers 1 --max-failures 10 \
  --set eval_only=true \
  --set load_checkpoint_path="$CKPT" \
  --set load_params_only=false \
  --set skip_load_optimizer=true \
  --set skip_load_scheduler=true \
  --set data.train_sets="$TEST_SET" \
  --set data.test_sets="$TEST_SET" \
  --set "data.${TEST_SET}.limits=$LIMITS" \
  --set model.N_cycle="$N_CYCLE" \
  --set sample_diffusion.N_sample="$N_SAMPLE" \
  --set data.design.enable=true \
  --set data.design.task_mode.abselector.enable=true \
  --set data.design.task_mode.generate.enable=false \
  --set data.design.task_mode.abselector.full_fold=0.2 \
  --set data.design.task_mode.abselector.loop_fold=0.2 \
  --set data.design.task_mode.abselector.loop_design=0.6 \
  --set data.design.task_mode.abselector.loop_design_rate=0.5 \
  --set data.design.crop_mode=paratope+epitope \
  --set data.design.identity=codebook \
  --set data.design.msa_mask=true \
  --set data.design.template_mask=true \
  --set train_crop_size=384 \
  --set refold_section=refolding
