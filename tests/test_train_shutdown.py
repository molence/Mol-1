"""The teardown that must happen on every exit path out of `run()`.

This exists because of a silent failure, not a hypothetical one. xids
477, 478 and 480 each ran a complete eval over `protenix_recentPDB`,
printed full metrics, exited SUCCEEDED -- and left wandb with **zero
rows** and a `crashed` state. The numbers survived only in the Ray job
logs. wandb holds the newest row open until a log at a higher step closes
it; an eval-only run logs exactly one row, at step 0, and there is never a
later step. `finish()` is the only thing that closes it.
"""

from __future__ import annotations

import types

import pytest

from mol.runner.train import MolTrainer


class _Wandb:
    def __init__(self):
        self.finished = 0

    def finish(self):
        self.finished += 1


def _trainer(use_wandb=True, rank=0, eval_only=True):
    """A stub with only what `run()` touches before it returns."""
    stub = types.SimpleNamespace(
        configs=types.SimpleNamespace(use_wandb=use_wandb, eval_only=eval_only),
        wandb=_Wandb(),
        evaluated=0,
        use_ddp=False,
    )
    stub.evaluate = lambda *a, **k: setattr(
        stub, "evaluated", stub.evaluated + 1)
    # The REAL `shutdown`, bound to the stub: these tests are about what
    # `run()` tears down, so stubbing it would test the test.
    stub.shutdown = lambda: MolTrainer.shutdown(stub)
    return stub


@pytest.fixture
def single_rank(monkeypatch):
    """Rank 0 of a one-process world -- what a 1-GPU eval job is."""
    import mol.runner.train as train_module

    monkeypatch.setattr(train_module.DIST_WRAPPER, "rank", 0, raising=False)
    monkeypatch.setattr(train_module.DIST_WRAPPER, "world_size", 1,
                        raising=False)
    return train_module


def test_an_eval_only_run_flushes_wandb(single_rank):
    """The regression. Without this the eval's one row is never written."""
    stub = _trainer()
    MolTrainer.run(stub)
    assert stub.evaluated == 1
    assert stub.wandb.finished == 1


def test_eval_only_does_not_assert_replicas_agree(single_rank, monkeypatch):
    """That check asks whether GRADIENTS stayed in sync. An eval-only run
    takes no optimiser step, so running it could only turn a good eval
    into a failure."""
    called = []
    monkeypatch.setattr(single_rank, "assert_replicas_agree",
                        lambda m: called.append(m))
    stub = _trainer()
    stub.use_ddp = True
    stub.model = object()
    MolTrainer.run(stub)
    assert called == []
    assert stub.wandb.finished == 1


def test_shutdown_is_idempotent(single_rank):
    """A caller unsure whether teardown already ran must be able to call
    it again; `wandb.finish()` on a finished run is a no-op."""
    stub = _trainer()
    MolTrainer.shutdown(stub)
    MolTrainer.shutdown(stub)
    assert stub.wandb.finished == 2  # delegated, never guarded away


def test_wandb_off_is_not_touched(single_rank):
    """`self.wandb` only exists when use_wandb was true at construction."""
    stub = _trainer(use_wandb=False)
    del stub.wandb
    MolTrainer.run(stub)
    assert stub.evaluated == 1


def test_only_rank_zero_finishes(monkeypatch):
    """Rank 0 owns the wandb run; another rank calling finish would close
    a run it does not own."""
    import mol.runner.train as train_module

    monkeypatch.setattr(train_module.DIST_WRAPPER, "rank", 1, raising=False)
    monkeypatch.setattr(train_module.DIST_WRAPPER, "world_size", 2,
                        raising=False)
    monkeypatch.setattr(train_module.dist, "is_initialized", lambda: False)
    stub = _trainer()
    MolTrainer.run(stub)
    assert stub.wandb.finished == 0


def test_the_process_group_is_released_on_the_eval_path(monkeypatch):
    """A worker that exits holding a process group can hang the launcher."""
    import mol.runner.train as train_module

    monkeypatch.setattr(train_module.DIST_WRAPPER, "rank", 0, raising=False)
    monkeypatch.setattr(train_module.DIST_WRAPPER, "world_size", 2,
                        raising=False)
    monkeypatch.setattr(train_module.dist, "is_initialized", lambda: True)
    destroyed = []
    monkeypatch.setattr(train_module.dist, "destroy_process_group",
                        lambda: destroyed.append(True))
    stub = _trainer()
    MolTrainer.run(stub)
    assert destroyed == [True]
