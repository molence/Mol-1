"""Design-aware cropping -- the guarantee that a blanked loop survives.

Task 4b. Before this the cropper knew nothing about CDRs: it discarded 61%
of the residues the blanker had just erased, and the sequence loss then
trained on nothing at all. That is a silent failure -- the run looks healthy
and the model never learns -- so the guarantee is asserted here and again
inside `CropData` itself.

The other half of the file is the no-op half: with no task mask, every crop
method must behave exactly as it did before.
"""

import os
import unittest
from pathlib import Path

import numpy as np
import torch

from mol.design.cropper import (MIN_FRAGMENT_TOKENS, AbselectorCropper,
                                DesignCropper, GenerateCropper, cropper_for,
                                enforce_crop_coherence)
from mol.utils.cropping import (CropData, get_continues_crop_index,
                                get_spatial_crop_index,
                                pick_token_nearest_centroid)

DEMO = Path("/mnt/shared_storage/.cache/mol1/design_demo")


def can_read_prepared_data() -> bool:
    """Can THIS interpreter actually load a prepared bioassembly?

    Not just "does the directory exist". Biotite pickles are not portable
    across biotite versions in either direction, and the stock `python3` on
    this box has 1.6.0 against the 1.7.1 that wrote them -- so the import
    succeeds, the path exists, and the load dies with
    `BondList has no attribute '_from_state'` three frames deep. Probing it
    turns a confusing red test into an honest skip.
    """
    if not (DEMO.is_dir() and os.environ.get("MOL_ROOT_DIR")):
        return False
    try:
        from mol.data.pipeline.data_pipeline import DataPipeline
        probe = next(iter(sorted((DEMO / "bioassembly").glob("*.pkl.gz"))), None)
        if probe is None:
            return False
        DataPipeline.get_data_bioassembly(str(probe))
        return True
    except Exception:            # noqa: BLE001 - any failure means "cannot run here"
        return False


def line_of_tokens(n=20, n_chains=1):
    """Tokens on a line 1 A apart, so distances are easy to reason about."""
    tokens = torch.arange(n)
    chain_id = torch.div(torch.arange(n), n // n_chains, rounding_mode="floor")
    coords = torch.arange(n).float()[:, None]
    distance = (coords - coords.T).abs()
    mask = torch.ones(n, n)
    return tokens, chain_id, distance, mask, torch.arange(n)


def _enable_abselector(design: dict) -> dict:
    """Turn design on and NAME THE MODE.

    These fixtures used to rely on `abselector.enable` shipping True. It
    does not any more (`mol/config/data.py`), and `DesignConfig.validate`
    refuses design-on-with-no-mode rather than guessing one -- by design,
    so a run's recorded config always shows what it trained. Saying the
    mode here makes the fixture independent of whatever the shipped
    default happens to be.
    """
    design = dict(design)
    design["enable"] = True
    modes = {k: dict(v) for k, v in (design.get("task_mode") or {}).items()}
    for name, spec in modes.items():
        spec["enable"] = (name == "abselector")
    design["task_mode"] = modes
    return design


class TestSpatialInclusion(unittest.TestCase):
    def _crop(self, task=None, crop_size=5, seed=0, n=20):
        tokens, chain_id, distance, mask, in_ref = line_of_tokens(n)
        torch.manual_seed(seed)
        return get_spatial_crop_index(
            tokens=tokens, chain_id=chain_id, token_distance=distance,
            token_distance_mask=mask, reference_chain_id=torch.tensor([0]),
            ref_space_uid_token=torch.arange(n).float(), crop_size=crop_size,
            task_token_mask=task,
            token_indices_in_ref=np.arange(n) if task is not None else None)

    def test_a_far_task_token_is_still_kept(self):
        # THE GUARANTEE. Token 19 is 19 A from one end; a crop of 5 would
        # never reach it on distance alone.
        task = np.zeros(20, bool); task[19] = True
        selected, _ = self._crop(task=task, crop_size=5)
        self.assertIn(19, selected.tolist())

    def test_every_task_token_is_kept_whatever_the_seed(self):
        task = np.zeros(20, bool); task[[2, 9, 17]] = True
        for seed in range(25):
            selected, _ = self._crop(task=task, crop_size=6, seed=seed)
            self.assertTrue(set(np.nonzero(task)[0]) <= set(selected.tolist()),
                            f"seed {seed} lost a task token")

    def test_the_crop_size_is_still_respected(self):
        task = np.zeros(20, bool); task[[1, 5, 11]] = True
        selected, _ = self._crop(task=task, crop_size=7)
        self.assertLessEqual(len(selected), 7)

    def test_the_reference_is_drawn_from_the_task_window(self):
        task = np.zeros(20, bool); task[[15, 16]] = True
        picked = {int(self._crop(task=task, crop_size=5, seed=s)[1])
                  for s in range(30)}
        self.assertTrue(picked <= {15, 16}, f"reference landed outside: {picked}")

    def test_an_unresolved_task_token_is_not_forced_in(self):
        # Its distance is inf by design; forcing it in would put atoms with
        # no coordinates into the crop.
        n = 20
        tokens, chain_id, distance, mask, _ = line_of_tokens(n)
        mask[:, 19] = 0                      # token 19 unresolved
        task = np.zeros(n, bool); task[19] = True
        torch.manual_seed(0)
        selected, _ = get_spatial_crop_index(
            tokens=tokens, chain_id=chain_id, token_distance=distance,
            token_distance_mask=mask, reference_chain_id=torch.tensor([0]),
            ref_space_uid_token=torch.arange(n).float(), crop_size=5,
            task_token_mask=task, token_indices_in_ref=np.arange(n))
        self.assertNotIn(19, selected.tolist())

    def test_no_mask_reproduces_the_stock_crop_exactly(self):
        # Recorded from the pre-change implementation (git show HEAD before
        # Task 4b) and checked bit-identical over 60 seeds. Comparing the new
        # code against itself would prove nothing; these literals are the
        # only thing that pins "no mask changes nothing".
        expected = {0: ([1, 2, 3, 4, 5, 6, 7], 4), 1: ([2, 3, 4, 5, 6, 7, 8], 5),
                    2: ([5, 6, 7, 8, 9, 10, 11], 8), 3: ([3, 4, 5, 6, 7, 8, 9], 6),
                    4: ([7, 8, 9, 10, 11, 12, 13], 10)}
        for seed, (indices, reference) in expected.items():
            got, got_ref = self._crop(task=None, crop_size=7, seed=seed)
            self.assertEqual(got.tolist(), indices, f"seed {seed}")
            self.assertEqual(int(got_ref), reference, f"seed {seed}")


class TestContiguousInclusion(unittest.TestCase):
    def _crop(self, task=None, crop_size=8, seed=0, n=20):
        tokens, chain_id, _, _, _ = line_of_tokens(n)
        torch.manual_seed(seed)
        return get_continues_crop_index(
            tokens=tokens, chain_id=chain_id,
            ref_space_uid_token=torch.arange(n).float(),
            atom_sums=torch.ones(n), crop_size=crop_size,
            task_token_mask=task)

    def test_the_window_is_covered(self):
        task = np.zeros(20, bool); task[[12, 13, 14]] = True
        for seed in range(25):
            selected = self._crop(task=task, crop_size=8, seed=seed)
            self.assertTrue({12, 13, 14} <= set(selected.tolist()),
                            f"seed {seed} cut the window")

    def test_a_window_longer_than_the_span_is_centred_not_missed(self):
        task = np.zeros(20, bool); task[2:18] = True
        for seed in range(15):
            selected = self._crop(task=task, crop_size=5, seed=seed)
            overlap = len(set(selected.tolist()) & set(range(2, 18)))
            self.assertGreaterEqual(overlap, 4, f"seed {seed} kept {overlap}")

    def test_two_chains_both_carrying_windows_are_both_covered(self):
        # THE REGRESSION. A Fab carries CDRs on the heavy AND the light
        # chain. Without reserving budget per chain the first one takes its
        # full length and the second gets nothing -- observed on real data
        # as "ContiguousCropping dropped 24 of 52 task tokens".
        n = 40
        tokens = torch.arange(n)
        chain_id = torch.div(torch.arange(n), 20, rounding_mode="floor")
        task = np.zeros(n, bool)
        task[[2, 3, 17]] = True          # chain 0, span 16
        task[[22, 23, 37]] = True        # chain 1, span 16
        wanted = set(np.nonzero(task)[0])
        for seed in range(30):
            torch.manual_seed(seed)
            selected = get_continues_crop_index(
                tokens=tokens, chain_id=chain_id,
                ref_space_uid_token=torch.arange(n).float(),
                atom_sums=torch.ones(n), crop_size=36, task_token_mask=task)
            self.assertTrue(wanted <= set(selected.tolist()),
                            f"seed {seed} lost {sorted(wanted - set(selected.tolist()))}")

    def test_no_mask_reproduces_the_stock_crop_exactly(self):
        # As above: recorded from the pre-change implementation.
        expected = {0: [2, 3, 4, 5, 6, 7, 8, 9], 1: [9, 10, 11, 12, 13, 14, 15, 16],
                    2: [9, 10, 11, 12, 13, 14, 15, 16],
                    3: [6, 7, 8, 9, 10, 11, 12, 13], 4: [3, 4, 5, 6, 7, 8, 9, 10]}
        for seed, indices in expected.items():
            self.assertEqual(self._crop(task=None, crop_size=8, seed=seed).tolist(),
                             indices, f"seed {seed}")


@unittest.skipUnless(can_read_prepared_data(),
                     "needs design_demo, MOL_ROOT_DIR, and an interpreter whose "
                     "biotite can read the pickles (use the mol1 venv)")

def _resolved(design):
    """The design config as the pipeline reads it."""
    from mol.design.config import DesignConfig

    return DesignConfig(design, validate=False)


class TestEndToEnd(unittest.TestCase):
    """The guarantee on real structures, through the real dataloader."""

    def test_no_blanked_residue_is_ever_cropped_away(self):
        import copy as _copy
        import logging

        from dfutils.sampling import derive
        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs
        from mol.data.pipeline.data_pipeline import DataPipeline
        from mol.data.pipeline.dataloader import IterDataLoader, WeightedSampler
        from mol.data.pipeline.dataset import BaseSingleDataset
        from mol.design.blank import blank_sample
        from mol.utils.torch_utils import collate_fn_first

        logging.disable(logging.INFO)
        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)
        design = _enable_abselector(cfg.data.design.to_dict())
        seed = 42
        dataset = BaseSingleDataset(
            mmcif_dir=str(DEMO), bioassembly_dict_dir=str(DEMO / "bioassembly"),
            indices_fpath=str(DEMO / "indices.csv"),
            cropping_configs=cfg.data.weightedPDB_before210930_v20260101
                                .cropping_configs.to_dict(),
            name="design_demo", design=design, seed=seed, pdb_list=[],
            random_sample_if_failed=False)
        sampler = WeightedSampler(weights=[1.0] * len(dataset.indices_list),
                                  num_samples=12, replacement=True, seed=seed)
        sampler.set_epoch(0)
        order = list(iter(sampler))
        loader = IterDataLoader(dataset=dataset, batch_size=1, sampler=sampler,
                                num_workers=0, collate_fn=collate_fn_first)
        loader.counter = 0
        for position, batch in enumerate(loader):
            index = order[position]
            row = dataset._get_sample_indice(idx=index)
            fresh = DataPipeline.get_data_bioassembly(
                str(DEMO / "bioassembly" / f"{row.pdb_id}.pkl.gz"))
            report = blank_sample(
                fresh, np.random.default_rng(derive(seed, 0, dataset.name, index)),
                dataset.design_schedule,
                loop_design_rate=float(
                    _resolved(design).of("abselector", "loop_design_rate", 0.5)),
                mask_full_prob=float(_resolved(design).shared("mask_full_prob")),
                mask_ratio_min=float(_resolved(design).shared("mask_ratio_min")),
                prefer_chains=(row.get("chain_1_id"), row.get("chain_2_id")))
            after = int(batch["input_feature_dict"]["design_mask"].numpy().sum())
            self.assertEqual(
                after, report.blanked_residues,
                f"{row.pdb_id} row {index}: blanked {report.blanked_residues} "
                f"pre-crop but {after} reached the loss")

    def test_the_epitope_mark_reaches_the_feature_dict(self):
        """Task 8, end to end on real structures.

        The mark is written as a per-ATOM annotation before cropping and read
        back off the token CENTRE atoms afterwards. Three things in between
        could drop it silently -- the crop's fancy-index, the featuriser's
        annotation-presence test, and the collate -- and the symptom of any
        of them is a channel that trains on all-zeros and looks merely
        useless rather than broken.
        """
        import copy as _copy
        import logging

        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs
        from mol.data.pipeline.dataloader import IterDataLoader, WeightedSampler
        from mol.data.pipeline.dataset import BaseSingleDataset
        from mol.design.epitope_channel import N_BINDING_CLASSES
        from mol.utils.torch_utils import collate_fn_first

        logging.disable(logging.INFO)
        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)
        design = dict(cfg.data.design.to_dict())
        design = _enable_abselector(design)
        # Force a mark on every sample, so "no mark anywhere" is a failure
        # rather than the 70% the shipped schedule would legitimately give.
        design.update(specify_binding=1.0, specify_not_binding=0.0,
                      specify_binding_not_binding=0.0, specify_none=0.0)
        seed = 42
        dataset = BaseSingleDataset(
            mmcif_dir=str(DEMO), bioassembly_dict_dir=str(DEMO / "bioassembly"),
            indices_fpath=str(DEMO / "indices.csv"),
            cropping_configs=cfg.data.weightedPDB_before210930_v20260101
                                .cropping_configs.to_dict(),
            name="design_demo", design=design, seed=seed, pdb_list=[],
            random_sample_if_failed=False)
        sampler = WeightedSampler(weights=[1.0] * len(dataset.indices_list),
                                  num_samples=12, replacement=True, seed=seed)
        sampler.set_epoch(0)
        loader = IterDataLoader(dataset=dataset, batch_size=1, sampler=sampler,
                                num_workers=0, collate_fn=collate_fn_first)
        loader.counter = 0
        marked_somewhere = 0
        for batch in loader:
            feats = batch["input_feature_dict"]
            self.assertIn("binding_type", feats)
            marks = feats["binding_type"].numpy()
            self.assertEqual(marks.shape, feats["design_mask"].numpy().shape)
            self.assertTrue((marks >= 0).all() and (marks < N_BINDING_CLASSES).all())
            # A designed token told to bind would be told to bind itself.
            self.assertEqual(int(marks[feats["design_mask"].numpy().astype(bool)].sum()), 0)
            marked_somewhere += int((marks > 0).any())
        self.assertGreater(
            marked_somewhere, 0,
            "specify_binding=1.0 yet no sample reached the loss with a mark")

    def test_the_epitope_crop_mode_keeps_the_mark_without_costing_the_loops(self):
        """Task 4e's cheap half, and the two guarantees must not compete.

        With `paratope` the crop discards the WHOLE epitope on two thirds of
        the design samples, so the channel is mute exactly where it matters.
        `paratope+epitope` has to fix that AND leave the blanked-token
        guarantee (Task 4b) at 100%, or it has simply traded one loss for
        another.
        """
        import copy as _copy
        import logging

        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs
        from mol.data.pipeline.dataloader import IterDataLoader, WeightedSampler
        from mol.data.pipeline.dataset import BaseSingleDataset
        from mol.utils.torch_utils import collate_fn_first

        logging.disable(logging.INFO)
        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)

        def measure(crop_mode, n=24, crop_size=384):
            # The crop size is PINNED, not inherited. This test is a
            # statement about a budget -- `paratope` loses the epitope
            # because 384 tokens cannot hold the Fv and the epitope both --
            # so tracking `train_crop_size` would quietly stop testing that
            # the moment the default moved. It did, to 512, where the
            # premise is false because both fit.
            design = dict(cfg.data.design.to_dict())
            design = _enable_abselector(design)
            design["crop_mode"] = crop_mode
            design.update(specify_binding=1.0, specify_not_binding=0.0,
                          specify_binding_not_binding=0.0, specify_none=0.0)
            cropping = dict(cfg.data.weightedPDB_before210930_v20260101
                            .cropping_configs.to_dict())
            cropping["crop_size"] = crop_size
            dataset = BaseSingleDataset(
                mmcif_dir=str(DEMO),
                bioassembly_dict_dir=str(DEMO / "bioassembly"),
                indices_fpath=str(DEMO / "indices.csv"),
                cropping_configs=cropping,
                name="design_demo", design=design, seed=42, pdb_list=[],
                random_sample_if_failed=False)
            sampler = WeightedSampler(
                weights=[1.0] * len(dataset.indices_list), num_samples=n,
                replacement=True, seed=42)
            sampler.set_epoch(0)
            loader = IterDataLoader(dataset=dataset, batch_size=1,
                                    sampler=sampler, num_workers=0,
                                    collate_fn=collate_fn_first)
            loader.counter = 0
            designing = with_epitope = design_tokens = 0
            for batch in loader:
                feats = batch["input_feature_dict"]
                marks = feats["binding_type"].numpy()
                mask = feats["design_mask"].numpy().astype(bool)
                design_tokens += int(mask.sum())
                if mask.any():
                    designing += 1
                    with_epitope += int((marks == 1).any())
            return designing, with_epitope, design_tokens

        base_designing, base_kept, base_tokens = measure("paratope")
        new_designing, new_kept, new_tokens = measure("paratope+epitope")

        self.assertEqual(base_designing, new_designing)
        # The default really does lose it -- otherwise this test proves
        # nothing about the switch being wired to anything.
        self.assertLess(base_kept, base_designing)
        self.assertEqual(new_kept, new_designing)
        # Task 4b's guarantee is untouched: no loop was evicted to make room.
        self.assertEqual(base_tokens, new_tokens)

    def test_an_unknown_crop_mode_is_refused(self):
        from mol.data.pipeline.dataset import BaseSingleDataset

        import copy as _copy
        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs

        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)
        design = dict(cfg.data.design.to_dict())
        design = _enable_abselector(design)
        design["crop_mode"] = "epitope"      # plausible, and not a mode
        dataset = BaseSingleDataset(
            mmcif_dir=str(DEMO), bioassembly_dict_dir=str(DEMO / "bioassembly"),
            indices_fpath=str(DEMO / "indices.csv"),
            cropping_configs=cfg.data.weightedPDB_before210930_v20260101
                                .cropping_configs.to_dict(),
            name="design_demo", design=design, seed=42, pdb_list=[],
            random_sample_if_failed=False)
        # The dataset's own error handler re-raises as a bare `Exception`,
        # so the type carries no information and the MESSAGE is the contract.
        with self.assertRaisesRegex(Exception, r"crop_mode must be"):
            dataset[0]

    def test_every_sampled_row_names_the_designed_antibody(self):
        import copy as _copy
        import logging

        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs
        from mol.data.pipeline.dataset import BaseSingleDataset
        from mol.design.cdr import DESIGN_ROLE_COLUMN

        logging.disable(logging.INFO)
        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)
        design = _enable_abselector(cfg.data.design.to_dict())
        dataset = BaseSingleDataset(
            mmcif_dir=str(DEMO), bioassembly_dict_dir=str(DEMO / "bioassembly"),
            indices_fpath=str(DEMO / "indices.csv"),
            cropping_configs=cfg.data.weightedPDB_before210930_v20260101
                                .cropping_configs.to_dict(),
            name="design_demo", design=design, seed=42, pdb_list=[],
            random_sample_if_failed=False)
        self.assertEqual(
            set(dataset.indices_list[DESIGN_ROLE_COLUMN].unique()), {"antibody"})
        self.assertGreater(len(dataset.indices_list), 0)


@unittest.skipUnless(can_read_prepared_data(), "prepared data not readable here")
class TestTheRowFilterIsAntibodyOnly(unittest.TestCase):
    """`design_role` is a CDR-derived column, so requiring it is a CDR-only
    requirement -- and `generate` exists precisely to design structures that
    have no CDR table.

    Under `abselector` the loud raise stays: there, a missing column really
    does mean "most rows will centre the crop away from the CDRs", which is
    the silent failure the guard was written for. Under `generate` there are
    no CDRs to miss, so every row is an equally good candidate -- the same
    assumption plain pretraining already makes.
    """

    def _dataset(self, indices_fpath, task_mode, enable=True):
        import copy as _copy
        import logging

        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs
        from mol.data.pipeline.dataset import BaseSingleDataset

        logging.disable(logging.INFO)
        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)
        design = dict(cfg.data.design.to_dict())
        design["enable"] = enable
        # One mode on, the rest off -- the config refuses ambiguity.
        design["task_mode"] = {
            name: {**dict(block), "enable": name == task_mode}
            for name, block in design["task_mode"].items()}
        return BaseSingleDataset(
            mmcif_dir=str(DEMO), bioassembly_dict_dir=str(DEMO / "bioassembly"),
            indices_fpath=str(indices_fpath),
            cropping_configs=cfg.data.weightedPDB_before210930_v20260101
                                .cropping_configs.to_dict(),
            name="design_demo", design=design, seed=42, pdb_list=[],
            random_sample_if_failed=False)

    def _without_the_column(self):
        """The demo index with `design_role` dropped -- a stand-in for any
        corpus not prepared with `--cdr_annotations`, e.g. protenix."""
        import tempfile

        import pandas as pd

        from mol.design.cdr import DESIGN_ROLE_COLUMN

        frame = pd.read_csv(DEMO / "indices.csv")
        self.assertIn(DESIGN_ROLE_COLUMN, frame.columns)
        stripped = frame.drop(columns=[DESIGN_ROLE_COLUMN])
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, encoding="utf-8")
        stripped.to_csv(handle.name, index=False)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name, len(frame)

    def test_generate_keeps_every_row_when_the_column_is_absent(self):
        path, total = self._without_the_column()
        dataset = self._dataset(path, "generate")
        self.assertEqual(len(dataset.indices_list), total)

    def test_generate_matches_a_plain_folding_run_row_for_row(self):
        """The point of the gate: switching design ON must not silently
        change which rows a non-antibody corpus trains on."""
        path, _ = self._without_the_column()
        designing = self._dataset(path, "generate")
        folding = self._dataset(path, "abselector", enable=False)
        self.assertEqual(len(designing.indices_list), len(folding.indices_list))

    def test_abselector_still_raises_when_the_column_is_absent(self):
        path, _ = self._without_the_column()
        with self.assertRaises(ValueError) as caught:
            self._dataset(path, "abselector")
        self.assertIn("design_role", str(caught.exception))

    def test_generate_still_filters_when_the_column_is_present(self):
        """A mixed design_train + protenix run keeps the antibody behaviour
        on the antibody half -- the gate is on the COLUMN, not on the mode
        alone."""
        from mol.design.cdr import DESIGN_ROLE_COLUMN

        dataset = self._dataset(DEMO / "indices.csv", "generate")
        self.assertEqual(
            set(dataset.indices_list[DESIGN_ROLE_COLUMN].unique()), {"antibody"})
        self.assertGreater(len(dataset.indices_list), 0)


class TestCentroidPicker(unittest.TestCase):
    """Where the crop CENTRES, which is not where it KEEPS.

    An antibody crop banks the whole Fv but centres on the CDRs: the Fv's
    own centre of mass sits between the two domains rather than at the
    paratope, so centring on the kept set would aim the crop at the middle
    of the antibody and spend the budget on framework.
    """

    def setUp(self):
        self.coords = np.array([[0., 0, 0], [10, 0, 0], [20, 0, 0], [30, 0, 0]])
        self.resolved = np.ones(4, bool)

    def test_it_picks_the_token_nearest_the_centroid(self):
        centre = np.array([True, True, False, False])     # centroid at x=5
        # token 0 and 1 are equidistant; either is the centre, neither is 2 or 3
        self.assertIn(pick_token_nearest_centroid(centre, self.coords, self.resolved),
                      (0, 1))

    def test_the_centre_is_always_one_of_the_selected_tokens(self):
        # token 1 sits nearest the centroid of {0, 2} but is not in the set;
        # returning it would centre the crop off the paratope.
        centre = np.array([True, False, True, False])
        self.assertIn(pick_token_nearest_centroid(centre, self.coords, self.resolved),
                      (0, 2))

    def test_unresolved_tokens_do_not_drag_the_centroid(self):
        # An unresolved token carries coordinates of exactly the origin.
        coords = np.array([[100., 0, 0], [101, 0, 0], [0, 0, 0]])
        centre = np.array([True, True, True])
        resolved = np.array([True, True, False])
        self.assertIn(pick_token_nearest_centroid(centre, coords, resolved), (0, 1))

    def test_nothing_selected_returns_none(self):
        # The caller then falls back to the stock random pick.
        self.assertIsNone(
            pick_token_nearest_centroid(np.zeros(4, bool), self.coords, self.resolved))

    def test_it_is_deterministic(self):
        centre = np.array([True, True, True, False])
        picks = {pick_token_nearest_centroid(centre, self.coords, self.resolved)
                 for _ in range(10)}
        self.assertEqual(len(picks), 1)


if __name__ == "__main__":
    unittest.main()


class TestGeneratePinsTheSchedule:
    """`task_mode='generate'` fixes full_fold at 1.0 and ignores the other
    two shares.

    The combination this replaces was silently inert: `loop_fold` and
    `loop_design` both name a CDR window, the generate path designs a
    random span instead, and the shipped antibody recipe sets
    `full_fold=0.0` -- so `--set data.design.task_mode.generate.enable=true`
    on top of
    it turned nothing on while reading as though it had.
    """

    MODES = ("full_fold", "loop_fold", "loop_design")

    @staticmethod
    def _schedule(tmp_path, **design):
        from mol.data.pipeline.dataset import BaseSingleDataset

        mode = design.pop("task_mode", "abselector")
        # The schedule shares live in the abselector block whichever mode
        # runs: `generate` PINS them, and the pin is only observable if the
        # values it overrides are actually present.
        shares = {"enable": mode == "abselector",
                  "full_fold": 0.2, "loop_fold": 0.2, "loop_design": 0.6}
        shares.update(design)
        cfg = {"enable": True,
               "task_mode": {"abselector": shares,
                             "generate": {"enable": mode == "generate"}}}
        ds = BaseSingleDataset.__new__(BaseSingleDataset)
        ds.design_configs = cfg
        ds._design_schedule = None
        ds.name = "probe"
        return ds.design_schedule

    def _weights(self, schedule) -> dict:
        # Drawn rather than introspected: the contract is what comes out of
        # `draw`, not how TaskSchedule stores it.
        import numpy as np

        rng = np.random.default_rng(0)
        counts = {m: 0 for m in self.MODES}
        for _ in range(2000):
            counts[schedule.draw(rng)] += 1
        return {m: c / 2000 for m, c in counts.items()}

    def test_generate_draws_full_fold_every_time(self, tmp_path):
        got = self._weights(self._schedule(tmp_path, task_mode="generate"))
        assert got["full_fold"] == 1.0
        assert got["loop_fold"] == 0.0 and got["loop_design"] == 0.0

    def test_it_overrides_even_an_explicit_zero_full_fold(self, tmp_path):
        # THE bug: the antibody recipe sets exactly this, and before the pin
        # `generate` produced no spans at all on top of it.
        got = self._weights(self._schedule(
            tmp_path, task_mode="generate", full_fold=0.0, loop_fold=0.0,
            loop_design=1.0, loop_design_rate=1.0))
        assert got["full_fold"] == 1.0

    def test_abselector_still_honours_the_configured_shares(self, tmp_path):
        got = self._weights(self._schedule(tmp_path, task_mode="abselector"))
        for mode, want in (("full_fold", 0.2), ("loop_fold", 0.2),
                           ("loop_design", 0.6)):
            assert abs(got[mode] - want) < 0.05, (mode, got)

    def test_an_absent_task_mode_is_refused_rather_than_defaulted(self):
        """Design on with no mode named does not quietly become abselector.

        It used to: `DesignConfig.mode` fell back to the first mode, which
        is what the flat `task_mode` string defaulted to before the block
        was nested. A default mode is invisible in the config file, so the
        run would train a task the file does not describe -- the same
        argument that refuses TWO enabled, applied to none.
        """
        import pytest

        from mol.design.config import DesignConfig, DesignConfigError

        cfg = {"enable": True,
               "task_mode": {"abselector": {"full_fold": 0.2,
                                            "loop_fold": 0.2,
                                            "loop_design": 0.6}}}
        assert DesignConfig(cfg, validate=False).mode is None
        with pytest.raises(DesignConfigError, match="no task mode"):
            DesignConfig(cfg)

    def test_the_draw_is_still_consumed(self, tmp_path):
        # The mode draw must keep taking one value from the stream, or every
        # seeded decision after it shifts and `generate` stops being
        # replayable against an `abselector` run of the same seed.
        import numpy as np

        schedule = self._schedule(tmp_path, task_mode="generate")
        drawn = np.random.default_rng(7)
        assert schedule.draw(drawn) == "full_fold"
        untouched = np.random.default_rng(7)
        # If the pin had short-circuited the draw, these two streams would
        # still be in step and the next value would match.
        assert drawn.random() != untouched.random()

    def test_the_ignored_shares_are_warned_about(self, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            self._schedule(tmp_path, task_mode="generate", loop_design=1.0)
        assert any("pins full_fold=1.0" in r.message for r in caplog.records)

    def test_nothing_is_warned_when_the_shares_are_already_zero(
            self, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            self._schedule(tmp_path, task_mode="generate", full_fold=1.0,
                           loop_fold=0.0, loop_design=0.0)
        assert not [r for r in caplog.records if "pins full_fold" in r.message]


class TestGenerateDecidesTheCropMix:
    """`task_mode` plugs in a cropper, and the cropper owns the pin.

    `spatial_only` bars ContiguousCropping, which an antibody-antigen
    sample wants -- a sequence-contiguous crop cannot respect an interface.
    `GenerateCropper` pins it OFF because that is too blunt for a span: a
    generate task mask is one contiguous run on one chain, which the
    contiguous method honours, and `prefer_method` moves the rare sample
    whose mask is not.

    Measured on protenix before the pin: the crop method changed on 14 of
    40 rows against base Mol-1, and 4 of 9 samples that designed NOTHING
    stopped matching it on that alone.
    """

    @staticmethod
    def _dataset(**design):
        from mol.data.pipeline.dataset import BaseSingleDataset

        mode = design.pop("task_mode", "abselector")
        cfg = {"enable": True, "crop_spatial_only": True,
               "task_mode": {m: {"enable": m == mode}
                             for m in ("abselector", "generate")}}
        cfg.update(design)
        ds = BaseSingleDataset.__new__(BaseSingleDataset)
        ds.design_configs = cfg
        ds._design_schedule = None
        ds._crop_mode_announced = False
        ds.name = "probe"
        ds.cropping_configs = {"method_weights": [0.2, 0.4, 0.4],
                               "crop_size": 256}
        return ds

    # --- which class gets plugged in ---------------------------------------

    def test_abselector_plugs_in_its_own_cropper(self):
        assert self._dataset().cropper_cls is AbselectorCropper

    def test_generate_plugs_in_its_own_cropper(self):
        assert self._dataset(task_mode="generate").cropper_cls is GenerateCropper

    def test_design_off_gets_the_vendor_cropper(self):
        """A plain folding run must not pay for, or be changed by, any of
        the design-side crop behaviour."""
        assert self._dataset(enable=False).cropper_cls is CropData

    def test_an_unknown_mode_is_refused_by_name(self):
        import pytest
        with pytest.raises(ValueError, match="no cropper"):
            cropper_for("paratopic")

    # --- what each class decides -------------------------------------------

    def test_generate_pins_spatial_only_off(self):
        assert GenerateCropper.force_spatial_only is False

    def test_abselector_honours_the_config(self):
        assert AbselectorCropper.force_spatial_only is None

    # The class attribute is not the behaviour. The dataset passes its
    # CONFIGURED value in -- which under generate is still True, because
    # the dataset no longer has an opinion -- so what matters is what the
    # constructed instance ends up with, and that ContiguousCropping is
    # actually reachable again.

    @staticmethod
    def _built(cls, spatial_only):
        from mol.data.tokenizer import TokenArray
        return cls(crop_size=256, ref_chain_indices=[0],
                   token_array=TokenArray([]), atom_array=None,
                   method_weights=[0.2, 0.4, 0.4],
                   spatial_only=spatial_only, seed=0)

    def test_a_built_generate_cropper_overrides_what_it_was_handed(self):
        assert self._built(GenerateCropper, True).spatial_only is False
        assert self._built(GenerateCropper, False).spatial_only is False

    def test_a_built_abselector_cropper_keeps_what_it_was_handed(self):
        assert self._built(AbselectorCropper, True).spatial_only is True
        assert self._built(AbselectorCropper, False).spatial_only is False

    def test_contiguous_is_reachable_again_under_generate(self):
        """The pin's whole purpose: with no task mask, the full base
        Mol-1 method mix is back, so the plain-folding share of a generate
        run draws what base Mol-1 drew."""
        crop = self._built(GenerateCropper, True)
        crop.task_token_mask = None
        drawn = {crop.random_crop_method() for _ in range(200)}
        assert "ContiguousCropping" in drawn

    def test_contiguous_stays_barred_under_abselector(self):
        crop = self._built(AbselectorCropper, True)
        crop.task_token_mask = None
        drawn = {crop.random_crop_method() for _ in range(200)}
        assert "ContiguousCropping" not in drawn

    def test_the_dataset_no_longer_has_an_opinion(self):
        """The pin moved to the cropper. The dataset now just reads the
        config, so `generate` reads back exactly what was configured."""
        assert self._dataset(task_mode="generate").crop_spatial_only is True
        assert self._dataset(task_mode="generate",
                             crop_spatial_only=False).crop_spatial_only is False

    def test_design_off_never_asks_for_it(self):
        assert self._dataset(enable=False).crop_spatial_only is False


# ---------------------------------------------------------------------------
# Crop coherence
# ---------------------------------------------------------------------------

def two_chains(n_a=100, n_b=40, gap=1000.0):
    """Chain 0 along x at 1 A spacing; chain 1 the same, `gap` away.

    Far enough apart that chain 1 is an island by any cutoff, which is the
    case the pass has to recognise.
    """
    chain_id = torch.cat([torch.zeros(n_a), torch.ones(n_b)]).long()
    coords = np.zeros((n_a + n_b, 3), dtype=float)
    coords[:n_a, 0] = np.arange(n_a)
    coords[n_a:, 0] = np.arange(n_b) + gap
    resolved = np.ones(n_a + n_b, dtype=bool)
    return chain_id, coords, resolved


class TestCropCoherence(unittest.TestCase):
    """`enforce_crop_coherence` makes a crop one connected thing.

    Both crop methods rank and take the best N without asking whether the
    result hangs together. That produced islands (a chain kept with nothing
    near it -- 6b3m, 35 A from anything else) and, more often, fragments:
    sequence-distant loops of ONE chain that touch in space, measured at
    42% of generate samples with gaps up to 126 residues. The second is
    what broke `design/rmsd_context`, which fits one rigid superposition on
    exactly those atoms.
    """

    # The island piece is deliberately LONGER than MIN_FRAGMENT_TOKENS, so
    # that what drops it is the contact test and not the length test.
    ISLAND = list(range(100, 120))

    def test_an_island_is_dropped(self):
        chain_id, coords, resolved = two_chains()
        selected = torch.tensor(list(range(50)) + self.ISLAND)
        self.assertGreaterEqual(len(self.ISLAND), MIN_FRAGMENT_TOKENS)
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=70)
        kept = set(out.tolist())
        self.assertFalse(kept & set(range(100, 140)), "island survived")

    def test_the_freed_budget_is_spent_not_lost(self):
        chain_id, coords, resolved = two_chains()
        selected = torch.tensor(list(range(50)) + self.ISLAND)
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=70)
        self.assertEqual(len(out), 70)
        # ... and spent by GROWING chain 0, so the result is still one run
        self.assertEqual(out.tolist(), list(range(70)))

    def test_a_short_fragment_of_a_task_chain_is_dropped(self):
        chain_id, coords, resolved = two_chains()
        forced = np.zeros(140, dtype=bool)
        forced[10:30] = True                  # the task lives on chain 0
        stray = [55, 56]                      # 2 tokens, below MIN_FRAGMENT
        selected = torch.tensor(list(range(50)) + stray)
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=52, forced=forced)
        self.assertLess(len(stray), MIN_FRAGMENT_TOKENS)
        self.assertEqual(out.tolist(), list(range(52)))

    def test_a_short_fragment_of_a_PARTNER_chain_is_kept(self):
        """The whole point of an interface crop. `SpatialInterfaceCropping`
        admits the partner's CONTACT residues, which are short runs by
        construction -- the most valuable tokens in the crop, not debris.

        Measured when the length test applied to every chain: 25 of 40
        abselector crops lost their antigen outright, partner present in
        15 of 40 rather than 40 of 40.
        """
        chain_id, coords, resolved = two_chains(gap=5.0)   # in contact
        forced = np.zeros(140, dtype=bool)
        forced[10:30] = True                  # the task is on chain 0 only
        contact = [100, 101]                  # 2 tokens of the PARTNER
        selected = torch.tensor(list(range(50)) + contact)
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=52, forced=forced)
        self.assertTrue(set(contact) <= set(out.tolist()),
                        "the partner's contact residues were called debris")

    def test_a_task_token_is_never_evicted(self):
        """The one thing the pass must not do. A run holding a task token is
        protected at step 1 and anchors the component at step 2."""
        chain_id, coords, resolved = two_chains()
        forced = np.zeros(140, dtype=bool)
        forced[[55, 56]] = True               # a SHORT run, and the task
        selected = torch.tensor(list(range(50)) + [55, 56])
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=52, forced=forced)
        self.assertTrue({55, 56} <= set(out.tolist()))

    def test_the_task_anchors_the_component_it_is_in(self):
        """Task tokens on the far chain: the pass must keep THEIR component
        and drop the other, not the other way round."""
        chain_id, coords, resolved = two_chains()
        forced = np.zeros(140, dtype=bool)
        forced[100:120] = True
        selected = torch.tensor(list(range(50)) + self.ISLAND)
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=70, forced=forced)
        kept = set(out.tolist())
        self.assertTrue(set(self.ISLAND) <= kept)
        self.assertFalse(kept & set(range(50)), "the unanchored lobe survived")

    def test_it_is_skipped_when_nothing_was_cropped(self):
        """An assembly that was never cut is the structure as deposited. A
        distant chain in it is data, not debris."""
        chain_id, coords, resolved = two_chains()
        selected = torch.arange(140)
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=140)
        np.testing.assert_array_equal(np.asarray(out), np.arange(140))

    def test_a_non_positive_crop_size_is_skipped(self):
        """Test sets ship `crop_size: -1`, meaning no crop at all."""
        chain_id, coords, resolved = two_chains()
        selected = torch.arange(140)
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=-1)
        np.testing.assert_array_equal(np.asarray(out), np.arange(140))

    def test_it_never_exceeds_the_budget(self):
        chain_id, coords, resolved = two_chains()
        for crop_size in (10, 25, 55, 80):
            selected = torch.tensor(list(range(50)) + self.ISLAND)
            out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                         crop_size=crop_size)
            self.assertLessEqual(len(out), max(crop_size, len(selected)))

    def test_it_steps_over_unresolved_tokens_and_keeps_growing(self):
        """An unplaceable token is not context -- the distance ranking set
        it to inf for the same reason -- but it is not a reason to stop
        growing a chain that continues past it.

        Stopping wasted the budget outright: an untrimmed antibody at crop
        512 came back with 333 tokens because growth hit the constant
        domain's disorder and gave up there.
        """
        chain_id, coords, resolved = two_chains()
        resolved[50:60] = False
        selected = torch.tensor(list(range(50)) + self.ISLAND)
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=70)
        kept = set(out.tolist())
        self.assertFalse(kept & set(range(50, 60)), "took an unplaceable token")
        self.assertIn(60, kept, "growth stopped at the gap instead of over it")
        self.assertEqual(len(out), 70, "budget was left unspent")

    def test_everything_dropped_returns_the_original(self):
        """A safety rail: a crop of debris is still better than no crop.

        The task is on chain 0 but none of it got selected, so every
        selected run is a short fragment of a task chain and the length
        test takes them all.
        """
        chain_id, coords, resolved = two_chains()
        forced = np.zeros(140, dtype=bool)
        forced[90] = True                     # chain 0, and NOT selected
        selected = torch.tensor([0, 1, 10, 11, 20, 21])
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=6, forced=forced)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(selected))

    def test_with_no_task_at_all_nothing_is_called_debris(self):
        """A plain folding sample has no chain the length test applies to,
        so only the island test can drop anything."""
        chain_id, coords, resolved = two_chains(gap=5.0)
        selected = torch.tensor(list(range(50)) + [100, 101])
        out = enforce_crop_coherence(selected, coords, chain_id, resolved,
                                     crop_size=52)
        self.assertTrue({100, 101} <= set(out.tolist()))


class _FakeAtoms:
    def __init__(self, asym):
        self.asym_id_int = np.asarray(asym)


class _FakeTokens:
    def __init__(self, n):
        self._centres = np.arange(n)

    def get_annotation(self, name):
        return self._centres


class _FixedRng:
    def __init__(self, pick):
        self._pick = pick

    def choices(self, population, k=1, weights=None):
        return [self._pick]


class TestContiguousIsSkippedForAScatteredTask(unittest.TestCase):
    """ContiguousCropping models the task as ONE solid interval per chain.

    It takes (min, max) of the task tokens on a chain and treats everything
    between as owed. A scattered task breaks that silently: measured on an
    interface sample, 18 tokens across local 15..177 of one chain and 60
    across 0..164 of another claimed 328 tokens of a 256-token crop, and
    the method kept 41 of 78 task tokens.

    Keyed on the MASK and per sample, not per dataset: `spatial_only` is
    the per-dataset form and it changed the crop method for 14 of 40 rows
    that had no design task at all.
    """

    @staticmethod
    def _crop(task_mask, n=100, drawn="ContiguousCropping"):
        crop = DesignCropper.__new__(DesignCropper)
        crop.cand_crop_methods = ["ContiguousCropping", "SpatialCropping",
                                  "SpatialInterfaceCropping"]
        crop.method_weights = [0.2, 0.4, 0.4]
        crop.spatial_only = False
        crop.rng = _FixedRng(drawn)
        crop.task_token_mask = task_mask
        crop.token_array = _FakeTokens(n)
        crop.atom_array = _FakeAtoms([0] * 60 + [1] * 40)
        return crop

    def test_one_run_on_one_chain_keeps_contiguous(self):
        mask = np.zeros(100, dtype=bool)
        mask[10:40] = True
        self.assertTrue(self._crop(mask).task_is_one_run())
        self.assertEqual(self._crop(mask).random_crop_method(),
                         "ContiguousCropping")

    def test_two_chains_force_spatial(self):
        mask = np.zeros(100, dtype=bool)
        mask[10:40] = True
        mask[70:75] = True
        self.assertFalse(self._crop(mask).task_is_one_run())
        self.assertEqual(self._crop(mask).random_crop_method(),
                         "SpatialCropping")

    def test_a_hole_in_one_chain_forces_spatial(self):
        mask = np.zeros(100, dtype=bool)
        mask[10:20] = True
        mask[30:40] = True
        self.assertFalse(self._crop(mask).task_is_one_run())

    def test_no_task_is_left_alone(self):
        """The plain-folding share must draw exactly what it drew before."""
        self.assertTrue(self._crop(None).task_is_one_run())
        self.assertEqual(self._crop(None).random_crop_method(),
                         "ContiguousCropping")

    def test_an_empty_mask_is_left_alone(self):
        self.assertTrue(
            self._crop(np.zeros(100, dtype=bool)).task_is_one_run())

    def test_a_spatial_draw_is_never_touched(self):
        mask = np.zeros(100, dtype=bool)
        mask[10:40] = True
        mask[70:75] = True
        self.assertEqual(
            self._crop(mask, drawn="SpatialInterfaceCropping")
            .random_crop_method(), "SpatialInterfaceCropping")


class TestGeneratePinsTheCropMode:
    """`task_mode='generate'` pins `design.crop_mode` to `span`.

    The rest of the ladder is antibody vocabulary -- `paratope` and
    `paratope+epitope` both name parts of a Fab, and the shipped default is
    `paratope+epitope`. The epitope half is not merely misnamed on a
    general corpus: those marks are scattered contact residues on the
    partner chain, so unioning them makes the task mask discontiguous and
    ContiguousCropping cannot honour it.
    """

    @staticmethod
    def _dataset(**design):
        from mol.data.pipeline.dataset import BaseSingleDataset

        mode = design.pop("task_mode", "abselector")
        cfg = {"enable": True, "crop_mode": "paratope+epitope",
               "task_mode": {mode: {"enable": True}}}
        cfg.update(design)
        ds = BaseSingleDataset.__new__(BaseSingleDataset)
        ds.design_configs = cfg
        ds._design_schedule = None
        ds._spatial_only_announced = False
        ds._crop_mode_announced = False
        ds.name = "probe"
        ds.cropping_configs = {"method_weights": [0.2, 0.4, 0.4],
                               "crop_size": 256}
        return ds

    def test_abselector_is_untouched(self):
        assert self._dataset().design_crop_mode == "paratope+epitope"

    def test_abselector_keeps_any_mode_it_names(self):
        for mode in ("paratope", "loops", "none"):
            assert self._dataset(crop_mode=mode).design_crop_mode == mode

    def test_generate_is_pinned_to_span(self):
        assert self._dataset(task_mode="generate").design_crop_mode == "span"

    def test_generate_is_pinned_even_when_it_asked_for_loops(self):
        assert self._dataset(task_mode="generate",
                             crop_mode="loops").design_crop_mode == "span"

    def test_design_off_has_no_task_at_all(self):
        assert self._dataset(enable=False).design_crop_mode == "none"


if __name__ == "__main__":
    unittest.main()

class TestContiguousCroppingGate(unittest.TestCase):
    """ContiguousCropping keeps ONE INTERVAL PER CHAIN.

    What it must afford is the sum of those interval WIDTHS, not the task's
    token COUNT -- and the crop guarantee in `cropping.py` asserts on the
    count. The two disagree exactly when the task is sparse. xid 529 raised
    "ContiguousCropping dropped 25 of 346 resolved task tokens that fit in a
    crop of 384" on a scaffold sample whose 346 tokens were spread over an
    interval wider than 384: they fit, but not contiguously.
    """

    @staticmethod
    def _cropper(mask, n_token=500, crop_size=384, chains=None):
        """A DesignCropper with only the fields the gate reads."""
        from mol.design.cropper import GenerateCropper
        import types
        c = GenerateCropper.__new__(GenerateCropper)
        c.task_token_mask = np.asarray(mask, dtype=bool)
        c.crop_size = crop_size
        chains = (np.zeros(n_token, dtype=int) if chains is None
                  else np.asarray(chains))
        c.atom_array = types.SimpleNamespace(asym_id_int=chains)
        c.token_array = types.SimpleNamespace(
            get_annotation=lambda _k: np.arange(n_token))
        return c

    def test_a_dense_run_inside_the_budget_keeps_contiguous(self):
        mask = np.zeros(500, dtype=bool)
        mask[100:300] = True                      # 200 tokens, width 200
        c = self._cropper(mask)
        self.assertTrue(c.contiguous_can_serve())
        self.assertEqual(c.prefer_method("ContiguousCropping"),
                         "ContiguousCropping")

    def test_a_sparse_task_whose_WIDTH_exceeds_the_crop_is_moved(self):
        """The xid 529 case: few tokens, spread too wide to be covered."""
        mask = np.zeros(500, dtype=bool)
        mask[0:450:2] = True                      # 225 tokens, width 449
        c = self._cropper(mask, crop_size=384)
        self.assertLess(int(mask.sum()), 384, "token COUNT fits the crop")
        self.assertFalse(c.task_fits_contiguously(), "but its WIDTH does not")
        self.assertEqual(c.prefer_method("ContiguousCropping"),
                         "SpatialCropping")

    def test_a_dense_run_WIDER_than_the_crop_is_also_moved(self):
        mask = np.zeros(500, dtype=bool)
        mask[0:400] = True                        # 400 tokens, width 400
        c = self._cropper(mask, crop_size=384)
        self.assertTrue(c.task_is_one_run())
        self.assertFalse(c.contiguous_can_serve())

    def test_widths_are_summed_across_chains(self):
        """Two chains each needing an interval need both intervals."""
        chains = np.zeros(500, dtype=int); chains[250:] = 1
        mask = np.zeros(500, dtype=bool)
        mask[0:200] = True                        # chain 0, width 200
        mask[250:450] = True                      # chain 1, width 200
        c = self._cropper(mask, crop_size=384, chains=chains)
        self.assertFalse(c.task_fits_contiguously(), "400 > 384")
        c2 = self._cropper(mask, crop_size=512, chains=chains)
        self.assertTrue(c2.task_fits_contiguously())

    def test_no_task_mask_is_still_allowed(self):
        c = self._cropper(np.zeros(10, dtype=bool), n_token=10)
        c.task_token_mask = None
        self.assertTrue(c.contiguous_can_serve())


class TestChainPermutationMissingEntity(unittest.TestCase):
    """An entity in the LABEL need not exist in the cropped PREDICTION.

    `find_anchor_asym_chain_in_predictions` iterates entities from
    `label_full_dict` (the whole deposited structure) and indexes them into
    the prediction's map. A crop that left no room for a chain drops its
    entity, and `[ent]` raised `KeyError: 0` -- caught upstream by a broad
    `except Exception`, so the symptom was not a crash but a SILENT fall
    back to the unpermuted label, on exactly the symmetric multimers that
    need the correction.
    """

    def test_the_lookup_tolerates_an_entity_absent_from_the_prediction(self):
        import inspect
        from mol.utils.permutation.chain_permutation import heuristic
        src = inspect.getsource(heuristic.MultiChainPermutation
                                .find_anchor_asym_chain_in_predictions)
        self.assertIn('pred_token_dict["entity_to_asym"].get(ent, [])', src)
        self.assertNotIn('pred_token_dict["entity_to_asym"][ent]', src)
