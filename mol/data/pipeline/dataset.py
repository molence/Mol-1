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
# Upstream file: protenix/data/pipeline/dataset.py

import json
import os
import random
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd
import torch
from biotite.structure.atoms import AtomArray
from ml_collections.config_dict import ConfigDict
from torch.utils.data import Dataset

from mol.data.constants import EvaluationChainInterface
from mol.data.core.featurizer import Featurizer
from mol.data.msa.msa_featurizer import MSAFeaturizer
from dfutils.sampling import derive

from mol.design.config import DesignConfig
from mol.data.pipeline.data_pipeline import DataPipeline
from mol.data.template.template_featurizer import TemplateFeaturizer
from mol.data.tokenizer import TokenArray
from mol.data.utils import (
    data_type_transform,
    make_dummy_feature,
)
from mol.utils.cropping import CropData
from mol.utils.file_io import read_indices_csv
from mol.utils.logger import get_logger
from mol.utils.torch_utils import dict_to_tensor

logger = get_logger(__name__)


class BaseSingleDataset(Dataset):
    """
    dataset for a single data source
    data = self.__item__(idx)
    return a dict of features and labels, the keys and the shape are defined in mol.data.utils
    """

    def __init__(
        self,
        mmcif_dir: Union[str, Path],
        bioassembly_dict_dir: Optional[Union[str, Path]],
        indices_fpath: Union[str, Path],
        cropping_configs: dict[str, Any],
        msa_featurizer: Optional[MSAFeaturizer] = None,
        template_featurizer: Optional[TemplateFeaturizer] = None,
        name: str = None,
        **kwargs,
    ) -> None:
        super(BaseSingleDataset, self).__init__()

        # Configs
        self.mmcif_dir = mmcif_dir
        self.bioassembly_dict_dir = bioassembly_dict_dir
        self.indices_fpath = indices_fpath
        self.cropping_configs = cropping_configs
        self.name = name
        # General dataset configs
        self.ref_pos_augment = kwargs.get("ref_pos_augment", True)
        self.lig_atom_rename = kwargs.get("lig_atom_rename", False)
        self.reassign_continuous_chain_ids = kwargs.get(
            "reassign_continuous_chain_ids", False
        )
        self.shuffle_mols = kwargs.get("shuffle_mols", False)
        self.shuffle_sym_ids = kwargs.get("shuffle_sym_ids", False)

        # Typically used for test sets
        self.find_pocket = kwargs.get("find_pocket", False)
        self.find_all_pockets = kwargs.get("find_all_pockets", False)  # for dev
        self.find_eval_chain_interface = kwargs.get("find_eval_chain_interface", False)
        self.group_by_pdb_id = kwargs.get("group_by_pdb_id", False)  # for test set
        self.sort_by_n_token = kwargs.get("sort_by_n_token", False)

        # Typically used for training set
        self.random_sample_if_failed = kwargs.get("random_sample_if_failed", False)
        self.use_reference_chains_only = kwargs.get("use_reference_chains_only", False)
        self.is_distillation = kwargs.get("is_distillation", False)

        # Configs for data filters
        self.max_n_token = kwargs.get("max_n_token", -1)
        self.min_n_token = kwargs.get("min_n_token", -1)
        self.pdb_list = kwargs.get("pdb_list", None)
        if len(self.pdb_list) == 0:
            self.pdb_list = None
        # Used for removing rows in the indices list. Column names and excluded values are specified in this dict.
        self.exclusion_dict = kwargs.get("exclusion", {})
        self.limits = kwargs.get(
            "limits", -1
        )  # Limit number of indices rows, mainly for test
        self.error_dir = kwargs.get("error_dir", None)
        if self.error_dir is not None:
            os.makedirs(self.error_dir, exist_ok=True)

        # For SFT: `epoch` is set by the dataloader before each pass; the task
        # for a sample is derived from (seed, epoch, name, idx) so it is a
        # property of the SAMPLE, not of whichever worker drew it.
        self.design_configs = kwargs.get("design", None)
        #: Share of MSA columns blanked at random, resolved by the CALLER.
        #: A scalar and not the `data.msa` block, because exactly one key
        #: is read and the one that applies differs by stage:
        #: `column_dropout` on train, `eval_column_dropout` on test. A
        #: dataset cannot tell which it is, so it is not asked to decide.
        self._msa_column_dropout = float(kwargs.get("msa_column_dropout", 0.0)
                                         or 0.0)
        self.seed = kwargs.get("seed", 42)
        self.epoch = 0
        self._design_schedule = None
        #: The generate pin below announces itself ONCE per dataset,
        #: not once per sample -- it is read on every __getitem__.
        self._crop_mode_announced = False
        self._fv_spans = None

        self.msa_featurizer = msa_featurizer
        self.template_featurizer = template_featurizer

        # Read data
        self.indices_list = self.read_indices_list(indices_fpath)

    @staticmethod
    def read_pdb_list(pdb_list: Union[list, str]) -> Optional[list]:
        """
        Reads a list of PDB IDs from a file or directly from a list.

        Args:
            pdb_list: A list of PDB IDs or a file path containing PDB IDs.

        Returns:
            A list of PDB IDs if the input is valid, otherwise None.
        """
        if pdb_list is None:
            return None

        if isinstance(pdb_list, list):
            return pdb_list

        with open(pdb_list, "r") as f:
            pdb_filter_list = []
            for l in f.readlines():
                l = l.strip()
                if l:
                    pdb_filter_list.append(l)
        return pdb_filter_list

    def read_indices_list(self, indices_fpath: Union[str, Path]) -> pd.DataFrame:
        """
        Reads and processes a list of indices from a CSV file.

        Args:
            indices_fpath: Path to the CSV file containing the indices.

        Returns:
            A DataFrame containing the processed indices.
        """
        indices_list = read_indices_csv(indices_fpath)
        num_data = len(indices_list)
        self.check_indices_list(indices_list, "initial loading")
        logger.info(f"#Rows in indices list: {num_data}")
        # Filter by pdb_list
        if self.pdb_list is not None:
            pdb_filter_list = set(self.read_pdb_list(pdb_list=self.pdb_list))
            indices_list = indices_list[indices_list["pdb_id"].isin(pdb_filter_list)]
            logger.info(f"[filtered by pdb_list] #Rows: {len(indices_list)}")
            self.check_indices_list(indices_list, "pdb_list filtering")

        # Filter by max_n_token
        if self.max_n_token > 0:
            valid_mask = indices_list["num_tokens"].astype(int) <= self.max_n_token
            removed_list = indices_list[~valid_mask]
            indices_list = indices_list[valid_mask]
            logger.info(f"[removed] #Rows: {len(removed_list)}")
            logger.info(f"[removed] #PDB: {removed_list['pdb_id'].nunique()}")
            logger.info(
                f"[filtered by n_token ({self.max_n_token})] #Rows: {len(indices_list)}"
            )
            self.check_indices_list(
                indices_list, f"max_n_token ({self.max_n_token}) filtering"
            )

        if self.min_n_token > 0:
            valid_mask = indices_list["num_tokens"].astype(int) >= self.min_n_token
            removed_list = indices_list[~valid_mask]
            indices_list = indices_list[valid_mask]
            logger.info(f"[removed] #Rows: {len(removed_list)}")
            logger.info(f"[removed] #PDB: {removed_list['pdb_id'].nunique()}")
            logger.info(
                f"[filtered by min_n_token ({self.min_n_token})] #Rows: {len(indices_list)}"
            )
            self.check_indices_list(
                indices_list, f"min_n_token ({self.min_n_token}) filtering"
            )

        # For SFT: Keep only rows that name the designed antibody. The row
        # chooses the cropper's reference chains, and most rows name neither the
        # antibody nor its antigen. Note the sampling weight is per row, so
        # leaving the others in also spends most draws on structures' glycans
        # rather than on their design tasks.
        #
        # All of that reasoning is ANTIBODY reasoning, which is why the filter
        # is gated on the task mode. Under `generate` a corpus with no CDR
        # table is a legitimate design set -- that is the whole point of the
        # mode -- and there are no CDRs for the crop to miss, so every row is
        # an equally good candidate. Requiring a CDR-derived column there
        # would make `generate` unusable on exactly the data it exists for.
        # A set that DOES carry the column is still filtered, so a mixed
        # design_train + protenix run keeps the antibody behaviour on the
        # antibody half.
        if self.design_schedule is not None:
            from mol.design.cdr import DESIGN_ROLE_COLUMN

            task = self.design_task
            if DESIGN_ROLE_COLUMN not in indices_list.columns:
                if task.needs_design_roles:
                    raise ValueError(
                        f"design is enabled but {self.indices_fpath} has no "
                        f"{DESIGN_ROLE_COLUMN!r} column. Re-run "
                        "scripts/prepare_training_data.py with "
                        "--cdr_annotations; without it every row is kept and "
                        "most of them centre the crop away from the CDRs. "
                        "(data.design.task_mode='generate' does not need the "
                        "column -- it designs a random span instead.)")
                logger.info(
                    "[%s] no %r column and task_mode=%r: keeping all %d "
                    "rows. Every row is a design candidate because there "
                    "are no CDRs to centre the crop on.",
                    self.name, DESIGN_ROLE_COLUMN, task.name,
                    len(indices_list))
            else:
                valid_mask = indices_list[DESIGN_ROLE_COLUMN] == "antibody"
                indices_list = indices_list[valid_mask]
                logger.info(
                    f"[filtered by {DESIGN_ROLE_COLUMN}] #Rows: {len(indices_list)}")
                self.check_indices_list(
                    indices_list, f"{DESIGN_ROLE_COLUMN} filtering")

        # Filter by exclusion_dict
        for col_name, exclusion_list in self.exclusion_dict.items():
            cols = col_name.split("|")
            exclusion_set = {tuple(excl.split("|")) for excl in exclusion_list}

            def is_valid(row):
                return tuple(row[col] for col in cols) not in exclusion_set

            valid_mask = indices_list.apply(is_valid, axis=1)
            indices_list = indices_list[valid_mask].reset_index(drop=True)
            logger.info(
                f"[Excluded by {col_name} -- {exclusion_list}] #Rows: {len(indices_list)}"
            )
            self.check_indices_list(
                indices_list, f"exclusion_dict ({col_name}) filtering"
            )
        self.print_data_stats(indices_list)

        # Group by pdb_id
        # A list of dataframe. Each contains one pdb with multiple rows.
        if self.group_by_pdb_id:
            indices_list = [
                df.reset_index() for _, df in indices_list.groupby("pdb_id", sort=True)
            ]

        if self.sort_by_n_token:
            # Sort the dataset in a descending order, so that if OOM it will raise Error at an early stage.
            if self.group_by_pdb_id:
                indices_list = sorted(
                    indices_list,
                    key=lambda df: int(df["num_tokens"].iloc[0]),
                    reverse=True,
                )
            else:
                indices_list = indices_list.sort_values(
                    by="num_tokens", key=lambda x: x.astype(int), ascending=False
                ).reset_index(drop=True)

        if self.find_eval_chain_interface:
            # Remove data that does not contain eval_type in the EvaluationChainInterface list
            if self.group_by_pdb_id:
                indices_list = [
                    df
                    for df in indices_list
                    if len(
                        set(df["eval_type"].to_list()).intersection(
                            set(EvaluationChainInterface)
                        )
                    )
                    > 0
                ]
            else:
                # Vectorized equivalent of:
                #   indices_list[indices_list["eval_type"].apply(lambda x: x in EvaluationChainInterface)]
                # .isin() checks each element of the Series against the set, same semantics as the lambda.
                indices_list = indices_list[
                    indices_list["eval_type"].isin(EvaluationChainInterface)
                ]
            self.check_indices_list(indices_list, "find_eval_chain_interface filtering")
        if self.limits > 0 and len(indices_list) > self.limits:
            logger.info(
                f"Limit indices list size from {len(indices_list)} to {self.limits}"
            )
            indices_list = indices_list[: self.limits]
            self.check_indices_list(indices_list, "limits filtering")
        return indices_list

    def check_indices_list(self, indices_list, step_name: str = ""):
        if len(indices_list) == 0:
            msg = "After filtering, the dataset is empty."
            if step_name:
                msg = f"After {step_name}, the dataset is empty."
            raise ValueError(msg)

    def print_data_stats(self, df: pd.DataFrame) -> None:
        """
        Prints statistics about the dataset, including the distribution of molecular group types.

        Args:
            df: A DataFrame containing the indices list.
        """
        if self.name:
            logger.info("-" * 10 + f" Dataset {self.name}" + "-" * 10)
        # fillna before astype: pandas 3 keeps NaN through astype(str) instead
        # of turning it into "nan".
        col1 = df["mol_1_type"].astype(str).to_numpy(dtype=str)
        col2 = df["mol_2_type"].fillna("intra").astype(str).to_numpy(dtype=str)
        lo = np.where(col1 <= col2, col1, col2)
        hi = np.where(col1 <= col2, col2, col1)
        df["mol_group_type"] = np.char.add(np.char.add(lo, "_"), hi)

        group_size_dict = dict(df["mol_group_type"].value_counts())
        for i, n_i in group_size_dict.items():
            logger.info(f"{i}: {n_i}/{len(df)}({round(n_i*100/len(df), 2)}%)")

        logger.info("-" * 30)
        if "cluster_id" in df.columns:
            n_cluster = df["cluster_id"].nunique()
            for i in group_size_dict:
                n_i = df[df["mol_group_type"] == i]["cluster_id"].nunique()
                logger.info(f"{i}: {n_i}/{n_cluster}({round(n_i*100/n_cluster, 2)}%)")
            logger.info("-" * 30)

        logger.info(f"Final pdb ids: {len(set(df.pdb_id.tolist()))}")
        logger.info("-" * 30)

    def __len__(self) -> int:
        return len(self.indices_list)

    def save_error_data(self, idx: int, error_message: str) -> None:
        """
        Saves the error data for a specific index to a JSON file in the error directory.

        Args:
            idx: The index of the data sample that caused the error.
            error_message: The error message to be saved.
        """
        if self.error_dir is not None:
            sample_indice = self._get_sample_indice(idx=idx)
            data = sample_indice.to_dict()
            data["error"] = error_message

            filename = f"{sample_indice.pdb_id}-{sample_indice.chain_1_id}-{sample_indice.chain_2_id}.json"
            fpath = os.path.join(self.error_dir, filename)
            if not os.path.exists(fpath):
                with open(fpath, "w") as f:
                    json.dump(data, f)

    def set_epoch(self, epoch: int) -> None:
        """Called by the dataloader before each pass, so the task varies.

        Set BEFORE the worker processes are created, so every worker's copy of
        the dataset carries the same epoch.
        """
        self.epoch = int(epoch)

    @property
    def fv_spans(self):
        """{sequence: (first, last)} for the Fv trim, loaded once.

        The value comes from ANARCII, far too slow to run per sample, but
        the result is one pair per sequence -- so it is a table read at
        construction rather than a field baked into every pickle. Baking it
        meant changing the Fv rule forced a full dataset rebuild.

        Empty when no path is configured, which disables the trim.
        """
        if self._fv_spans is None:
            path = self._design.of("abselector", "fv_spans_path", "") or ""
            if not path:
                self._fv_spans = {}
            else:
                import pandas as pd

                from structure_processing.numbering import fv_spans

                self._fv_spans = fv_spans(pd.read_parquet(path))
                logger.info("Fv spans: %d sequences from %s",
                            len(self._fv_spans), path)
        return self._fv_spans

    @property
    def design_task(self):
        """The task this dataset's `task_mode` asks for, or None.

        Every per-mode decision below goes through it -- see
        `mol.design.task`. Built fresh each read because it is a handful of
        attributes; the SCHEDULE it feeds is the thing that is cached.
        """
        from mol.design.task import task_for

        cfg = self.design_configs
        if cfg is None or not cfg.get("enable", False):
            return None
        # `self._design`, not the raw dict: one resolver per dataset, and
        # no re-validation on a path a worker reads per sample. Whether the
        # config resolves at all was settled at submit by `check_config`.
        return task_for(self._design)

    @property
    def design_schedule(self):
        """The task schedule, built once. None when design is off.

        UNDER ``generate`` THE SCHEDULE IS NOT CONFIGURABLE.
        ----------------------------------------------------
        ``loop_fold`` and ``loop_design`` both name a CDR window, and the
        generate path exists precisely for corpora that have none. Drawing
        either one there produces a plain-folding sample, so a schedule with
        ``full_fold`` below 1.0 silently throws away that share of the
        design signal -- and ``full_fold=0.0``, which is what the shipped
        antibody recipe sets, makes ``task_mode=generate`` do nothing at all
        while reading as if it had turned generation on.

        So the mode is pinned rather than validated: the three knobs are
        ignored with a warning instead of being a combination you can get
        wrong. The draw still happens in `blank_sample`, so the RNG stream
        is unchanged and a run stays replayable against `abselector`.
        """
        cfg = self.design_configs
        if cfg is None or not cfg.get("enable", False):
            return None
        if self._design_schedule is None:
            from dfutils.sampling import TaskSchedule

            modes = ("full_fold", "loop_fold", "loop_design")
            weights = self.design_task.schedule_shares()
            if weights is None:
                weights = {m: float(self._design.of("abselector", m, 0.0))
                           for m in modes}
            else:
                ignored = {m: float(self._design.of("abselector", m, 0.0))
                           for m in modes
                           if float(self._design.of("abselector", m, 0.0))
                           and not weights.get(m)}
                if ignored:
                    logger.warning(
                        "[%s] task_mode=%r pins %s; ignoring %s. Those name "
                        "a CDR window, which this task does not use.",
                        self.name, self.design_task.name,
                        " ".join(f"{m}={v}" for m, v in weights.items()),
                        ignored)
            self._design_schedule = TaskSchedule(weights)
        return self._design_schedule

    @property
    def msa_mask_designed(self) -> bool:
        """Should the MSA be blanked where the task blanks the sequence?

        Defaults to ON whenever design is on. `msa[0]` and `profile` are
        built from the native entity sequence (`msa_featurizer.py:490`),
        which the blanker never touches -- so leaving this off hands the
        model the answer it is being asked to invent. It is a flag only so
        that the leak can be measured rather than argued about.
        """
        cfg = self.design_configs
        if cfg is None or not cfg.get("enable", False):
            return False
        return bool(self._design.shared("msa_mask", True))

    @property
    def _design(self) -> DesignConfig:
        """Resolved view of `data.design`: which mode is on, and its knobs.

        A cached property rather than an `__init__` attribute so every
        construction path has it -- including `__new__`, which probes use
        to read one property without building a whole dataset.
        """
        cached = getattr(self, "_design_cache", None)
        if cached is None:
            cached = DesignConfig(getattr(self, "design_configs", None),
                                  validate=False)
            self._design_cache = cached
        return cached

    @property
    def template_mask_designed(self) -> bool:
        """Should the templates be blanked where the sequence is blanked?

        Defaults to ON whenever design is on, like `msa_mask_designed`. A
        template is a solved structure of a relative, so across the
        designed span it is a photograph of the backbone the model is
        being asked to invent. See `mol.design.template_mask`.
        """
        cfg = self.design_configs
        if cfg is None or not cfg.get("enable", False):
            return False
        return bool(self._design.shared("template_mask", True))

    @property
    def msa_column_dropout(self) -> float:
        """Share of extra MSA columns to blank, on EVERY sample.

        Lives under `data.msa` and not under `data.design` on purpose: it
        applies to folding samples too, and that is the whole point. See
        `mol.design.msa_mask` for why masking without it trains the model
        on a distribution it has never seen.
        """
        return self._msa_column_dropout

    @property
    def crop_spatial_only(self) -> bool:
        """Should this dataset's crop refuse ``ContiguousCropping``?

        Read straight from the config. The per-task opinion about it is NOT
        here any more -- `mol.design.cropper.GenerateCropper` pins it off,
        because that is the class that has to live with the consequence.
        """
        cfg = self.design_configs
        if cfg is None or not cfg.get("enable", False):
            return False
        return bool(self._design.shared("crop_spatial_only", True))

    @property
    def cropper_cls(self) -> type:
        """Which cropper this dataset plugs in.

        One place decides, and it decides by `task_mode`. With design off
        it is the vendor `CropData`, so a plain folding run is not touched
        by any design-side crop behaviour.
        """
        from mol.design.cropper import cropper_for

        cfg = self.design_configs
        if cfg is None or not cfg.get("enable", False):
            return CropData
        # `enable` is tested above, so `mode` is the one enabled mode --
        # never None, and never a guessed default.
        return cropper_for(str(self._design.mode))

    @property
    def design_crop_mode(self) -> str:
        """Which tokens the crop is told the task is about.

        The per-mode opinion lives on the task -- `GenerateTask` returns
        `span` whatever the config says, because the rest of the ladder is
        antibody vocabulary. See `mol.design.task.GenerateTask.crop_mode`.
        """
        task = self.design_task
        if task is None:
            return "none"
        wanted = str(self._design.shared("crop_mode", "paratope")
                     or "paratope")
        mode = task.crop_mode(wanted)
        if mode != wanted and not self._crop_mode_announced:
            self._crop_mode_announced = True
            logger.warning("[%s] task_mode=%r pins design.crop_mode=%r "
                           "(config says %r).", self.name, task.name, mode,
                           wanted)
        return mode

    def __getitem__(self, idx: int):
        """
        Retrieves a data sample by processing the given index.
        If an error occurs, it attempts to handle it by either saving the error data or randomly sampling another index.

        Args:
            idx: The index of the data sample to retrieve.

        Returns:
            A dictionary containing the processed data sample.
        """
        # Try at most 10 times
        for _ in range(10):
            try:
                data = self.process_one(idx)
                return data
            except Exception as e:
                error_message = f"{e} at idx {idx}:\n{traceback.format_exc()}"
                self.save_error_data(idx, error_message)

                if self.random_sample_if_failed:
                    logger.exception(f"[skip data {idx}] {error_message}")
                    # Random sample an index
                    idx = random.choice(range(len(self.indices_list)))
                    continue
                else:
                    raise Exception(e)
        return data

    def _get_bioassembly_data(
        self, idx: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        sample_indice = self._get_sample_indice(idx=idx)
        # Seeded from the sample's identity, exactly as the blanker is. The
        # interface branch below picks one CONCRETE chain pair out of the
        # entity pair, and it used the global `random` -- so the same index
        # became a different sample depending on how many samples the worker
        # had already processed. Measured on design_train row 3185 (5kel):
        # ten identical `process_one` calls alternated between chains
        # ('M','Q') and ('G','K'), which changed which antibody instance the
        # blanker chose and therefore whether the sample was `loop_design`
        # with 39 blanked residues or `full_fold` with none.
        #
        # That is upstream of everything: the task, the crop, and any replay
        # of either. `derive` is the same helper the blanker uses, with its
        # own salt so the two decisions do not move together.
        pair_rng = random.Random(derive(self.seed, self.epoch, self.name,
                                        idx, "chain_pair"))
        if self.bioassembly_dict_dir is not None:
            bioassembly_dict_fpath = os.path.join(
                self.bioassembly_dict_dir, sample_indice.pdb_id + ".pkl.gz"
            )
        else:
            bioassembly_dict_fpath = None

        bioassembly_dict = DataPipeline.get_data_bioassembly(
            bioassembly_dict_fpath=bioassembly_dict_fpath
        )
        bioassembly_dict["pdb_id"] = sample_indice.pdb_id

        entity_pair_to_chain_pairs = bioassembly_dict.get("entity_pair_to_chain_pairs")
        if sample_indice["type"] == "interface" and entity_pair_to_chain_pairs:
            entity1 = sample_indice.entity_1_id
            entity2 = sample_indice.entity_2_id
            chain_pairs = entity_pair_to_chain_pairs.get((entity1, entity2))
            chain1, chain2 = pair_rng.choice(chain_pairs)
            new_sample_indice = deepcopy(sample_indice)
            new_sample_indice["chain_1_id"] = chain1
            new_sample_indice["chain_2_id"] = chain2
            return new_sample_indice, bioassembly_dict, bioassembly_dict_fpath
        else:
            return sample_indice, bioassembly_dict, bioassembly_dict_fpath

    @staticmethod
    def _reassign_atom_array_chain_id(atom_array: AtomArray):
        """
        In experiments conducted to observe overfitting effects using training sets,
        the pre-stored AtomArray in the training set may experience issues with discontinuous chain IDs due to filtering.
        Consequently, a temporary patch has been implemented to resolve this issue.

        e.g. 3x6u asym_id_int = [0, 1, 2, ... 18, 20] -> reassigned_asym_id_int [0, 1, 2, ..., 18, 19]
        """

        def _get_contiguous_array(array):
            array_uniq = np.sort(np.unique(array))
            return np.searchsorted(array_uniq, array)

        atom_array.asym_id_int = _get_contiguous_array(atom_array.asym_id_int)
        atom_array.entity_id_int = _get_contiguous_array(atom_array.entity_id_int)
        atom_array.sym_id_int = _get_contiguous_array(atom_array.sym_id_int)
        return atom_array

    @staticmethod
    def _shuffle_array_based_on_mol_id(token_array: TokenArray, atom_array: AtomArray):
        """
        Shuffle both token_array and atom_array.
        Atoms/tokens with the same mol_id will be shuffled as a integrated component.
        """

        # Get token mol_id
        centre_atom_indices = token_array.get_annotation("centre_atom_index")
        token_mol_id = atom_array[centre_atom_indices].mol_id

        # Get unique molecule IDs and shuffle them in place
        shuffled_mol_ids = np.unique(token_mol_id).copy()
        np.random.shuffle(shuffled_mol_ids)

        # Get shuffled token indices
        original_token_indices = np.arange(len(token_mol_id))
        shuffled_token_indices = []
        for mol_id in shuffled_mol_ids:
            mol_token_indices = original_token_indices[token_mol_id == mol_id]
            shuffled_token_indices.append(mol_token_indices)
        shuffled_token_indices = np.concatenate(shuffled_token_indices)

        # Get shuffled token and atom array
        # Use `CropData.select_by_token_indices` to shuffle safely
        (
            token_array,
            atom_array,
        ) = CropData.select_by_token_indices(
            token_array=token_array,
            atom_array=atom_array,
            selected_token_indices=shuffled_token_indices,
        )

        return token_array, atom_array

    @staticmethod
    def _assign_random_sym_id(atom_array: AtomArray):
        """
        Assign random sym_id for chains of the same entity_id
        e.g.
        when entity_id = 0
            sym_id_int = [0, 1, 2] -> random_sym_id_int = [2, 0, 1]
        when entity_id = 1
            sym_id_int = [0, 1, 2, 3] -> random_sym_id_int = [3, 0, 1, 2]
        """

        def _shuffle(x):
            x_unique = np.sort(np.unique(x))
            x_shuffled = x_unique.copy()
            np.random.shuffle(x_shuffled)  # shuffle in-place
            indices = np.searchsorted(x_unique, x)
            return x_shuffled[indices].copy()

        for entity_id in np.unique(atom_array.label_entity_id):
            mask = atom_array.label_entity_id == entity_id
            atom_array.sym_id_int[mask] = _shuffle(atom_array.sym_id_int[mask])
        return atom_array

    def process_one(
        self, idx: int, return_atom_token_array: bool = False
    ) -> dict[str, dict]:
        """
        Processes a single data sample by retrieving bioassembly data, applying various transformations, and cropping the data.
        It then extracts features and labels, and optionally returns the processed atom and token arrays.

        Args:
            idx: The index of the data sample to process.
            return_atom_token_array: Whether to return the processed atom and token arrays.

        Returns:
            A dict containing the input features, labels, basic_info and optionally the processed atom and token arrays.
        """

        (
            sample_indice,
            bioassembly_dict,
            bioassembly_dict_fpath,
        ) = self._get_bioassembly_data(idx=idx)

        if self.use_reference_chains_only:
            # Get the reference chains
            ref_chain_ids = [sample_indice.chain_1_id, sample_indice.chain_2_id]
            if sample_indice.type == "chain":
                ref_chain_ids.pop(-1)
            # Remove other chains from the bioassembly_dict
            # Remove them safely using the crop method
            token_centre_atom_indices = bioassembly_dict["token_array"].get_annotation(
                "centre_atom_index"
            )
            token_chain_id = bioassembly_dict["atom_array"][
                token_centre_atom_indices
            ].chain_id
            is_ref_chain = np.isin(token_chain_id, ref_chain_ids)
            (
                bioassembly_dict["token_array"],
                bioassembly_dict["atom_array"],
            ) = CropData.select_by_token_indices(
                token_array=bioassembly_dict["token_array"],
                atom_array=bioassembly_dict["atom_array"],
                selected_token_indices=np.arange(len(is_ref_chain))[is_ref_chain],
            )

        if self.shuffle_mols:
            (
                bioassembly_dict["token_array"],
                bioassembly_dict["atom_array"],
            ) = self._shuffle_array_based_on_mol_id(
                token_array=bioassembly_dict["token_array"],
                atom_array=bioassembly_dict["atom_array"],
            )

        if self.shuffle_sym_ids:
            bioassembly_dict["atom_array"] = self._assign_random_sym_id(
                bioassembly_dict["atom_array"]
            )

        if self.reassign_continuous_chain_ids:
            bioassembly_dict["atom_array"] = self._reassign_atom_array_chain_id(
                bioassembly_dict["atom_array"]
            )

        max_entity_mol_id = bioassembly_dict["atom_array"].entity_mol_id.max()

        # For SFT: Blank design positions, BEFORE cropping so the crop sees a
        # consistent pair of arrays.
        task_token_mask = centre_token_mask = None
        schedule = self.design_schedule
        if schedule is not None:
            from mol.design.blank import blank_for_sample

            # One shared call site, so an audit or a notebook re-deriving
            # this decision cannot drift from it when a knob is added.
            blanked = blank_for_sample(
                bioassembly_dict, sample_indice, self.design_configs, schedule,
                fv_spans=self.fv_spans,
                seed=self.seed, epoch=self.epoch, name=self.name, idx=idx,
            )
            max_entity_mol_id = bioassembly_dict["atom_array"].entity_mol_id.max()
            # Keep the whole Fv, centre on the CDRs. Banking only the
            # blanked loops kept them but let the epitope be cropped away in
            # 5% of samples; banking the Fv and centring on the paratope
            # fixes both at once, and the trimmed constant domain pays for
            # the antigen that comes in. Falls back to the blanked loops
            # when the record predates the Fv ranges.
            # `crop_mode` is a ladder, so the three states are named rather
            # than spelled as two booleans a reader has to combine:
            #   paratope -- bank the whole Fv, centre on the CDRs (today)
            #   loops    -- guarantee only the blanked loops (Task 4b)
            #   none     -- no task mask at all (pre-Task-4b)
            #   paratope+epitope -- and the marked antigen residues too
            #                       (Task 4e). Measured on design_demo: with
            #                       `paratope`, 9 of 14 loop_design samples
            #                       reach the loss with the WHOLE epitope
            #                       cropped away, so the epitope channel is
            #                       mute on two thirds of the samples that
            #                       could use it. Not the default, because it
            #                       changes what every design run crops and
            #                       that has to be an explicit A/B rather
            #                       than a silent one.
            #   span     -- the design region plus the context the blanker
            #               banked for it, centred on the design region.
            #               Generate's name for the same SHAPE as
            #               `paratope`, and pinned there -- see
            #               `design_crop_mode`.
            mode = self.design_crop_mode
            if mode not in ("paratope", "paratope+epitope", "loops", "none",
                            "span"):
                raise ValueError(
                    f"design.crop_mode must be paratope|paratope+epitope|"
                    f"loops|none|span, got {mode!r}")
            if mode == "none":
                task_token_mask = centre_token_mask = None
            elif mode == "loops":
                task_token_mask, centre_token_mask = blanked.design_mask, None
            else:
                task_token_mask = blanked.design_mask
                if blanked.keep_mask is not None:
                    task_token_mask = blanked.keep_mask | blanked.design_mask
                if mode == "paratope+epitope" and blanked.epitope_mask is not None:
                    task_token_mask = task_token_mask | blanked.epitope_mask
                centre_token_mask = blanked.centre_mask

        # Crop
        (
            crop_method,
            cropped_token_array,
            cropped_atom_array,
            cropped_msa_features,
            cropped_template_features,
            reference_token_index,
        ) = self.crop(
            sample_indice=sample_indice,
            bioassembly_dict=bioassembly_dict,
            task_token_mask=task_token_mask,
            centre_token_mask=centre_token_mask,
            spatial_only=self.crop_spatial_only,
            cropper_cls=self.cropper_cls,
            # The SAME derivation the blanker uses, with a different salt.
            # Same salt would couple the two: the crop would move whenever
            # the task did, and a seed that drew `loop_design` would always
            # draw the same crop with it. Different salt, same inputs --
            # so the crop is reproducible from (seed, epoch, name, idx)
            # exactly as the blanking already was.
            seed=derive(self.seed, self.epoch, self.name, idx, "crop"),
            **self.cropping_configs,
        )

        feat, label, label_full = self.get_feature_and_label(
            idx=idx,
            token_array=cropped_token_array,
            atom_array=cropped_atom_array,
            msa_features=cropped_msa_features,
            template_features=cropped_template_features,
            full_atom_array=bioassembly_dict["atom_array"],
            is_spatial_crop="spatial" in crop_method.lower(),
            max_entity_mol_id=max_entity_mol_id,
        )

        # Basic info, e.g. dimension related items
        basic_info = {
            "pdb_id": (
                bioassembly_dict["pdb_id"]
                if self.is_distillation is False
                else sample_indice["pdb_id"]
            ),
            "N_asym": torch.tensor([len(torch.unique(feat["asym_id"]))]),
            "N_token": torch.tensor([feat["token_index"].shape[0]]),
            "N_atom": torch.tensor([feat["atom_to_token_idx"].shape[0]]),
            "N_msa": torch.tensor([feat["msa"].shape[0]]),
            "bioassembly_dict_fpath": bioassembly_dict_fpath,
            "N_msa_prot_pair": torch.tensor([feat["prot_pair_num_alignments"]]),
            "N_msa_prot_unpair": torch.tensor([feat["prot_unpair_num_alignments"]]),
            "N_msa_rna_pair": torch.tensor([feat["rna_pair_num_alignments"]]),
            "N_msa_rna_unpair": torch.tensor([feat["rna_unpair_num_alignments"]]),
        }

        for mol_type in ("protein", "ligand", "rna", "dna"):
            abbr = {"protein": "prot", "ligand": "lig"}
            abbr_type = abbr.get(mol_type, mol_type)
            mol_type_mask = feat[f"is_{mol_type}"].bool()
            n_atom = int(mol_type_mask.sum(dim=-1).item())
            n_token = len(torch.unique(feat["atom_to_token_idx"][mol_type_mask]))
            basic_info[f"N_{abbr_type}_atom"] = torch.tensor([n_atom])
            basic_info[f"N_{abbr_type}_token"] = torch.tensor([n_token])

        # Add chain level chain_id
        asymn_id_to_chain_id = {
            atom.asym_id_int: atom.chain_id for atom in cropped_atom_array
        }
        chain_id_list = [
            asymn_id_to_chain_id[asymn_id_int]
            for asymn_id_int in sorted(asymn_id_to_chain_id.keys())
        ]
        basic_info["chain_id"] = chain_id_list

        data = {
            "input_feature_dict": feat,
            "label_dict": label,
            "label_full_dict": label_full,
            "basic": basic_info,
        }

        # For SFT: one sample's evidence that data.design.* was honoured.
        # Plain scalars, so `to_device` passes over it and the trainer can
        # accumulate it without a device in the picture. Emitted from here
        # rather than recomputed later because this is the only scope that
        # holds BOTH the blanker's decision and the cropped features -- a
        # knob can be honoured by the blanker and then undone by the crop,
        # and only comparing the two tells those apart.
        if schedule is not None:
            from mol.design.audit import observe_sample

            data["design"] = observe_sample(blanked, feat)

        if return_atom_token_array:
            data["cropped_atom_array"] = cropped_atom_array
            data["cropped_token_array"] = cropped_token_array
        return data

    def crop(
        self,
        sample_indice: pd.Series,
        bioassembly_dict: dict[str, Any],
        crop_size: int,
        method_weights: list[float],
        contiguous_crop_complete_lig: bool = True,
        spatial_crop_complete_lig: bool = True,
        drop_last: bool = True,
        remove_metal: bool = True,
        task_token_mask: Optional[np.ndarray] = None,
        centre_token_mask: Optional[np.ndarray] = None,
        spatial_only: bool = False,
        cropper_cls: Optional[type] = None,
        seed: Optional[int] = None,
    ) -> tuple[str, TokenArray, AtomArray, dict[str, Any], dict[str, Any]]:
        """
        Crops the bioassembly data based on the specified configurations.

        Returns:
            A tuple containing the cropping method, cropped token array, cropped atom array,
                cropped MSA features, and cropped template features.
        """
        return DataPipeline.crop(
            one_sample=sample_indice,
            bioassembly_dict=bioassembly_dict,
            crop_size=crop_size,
            msa_featurizer=self.msa_featurizer,
            template_featurizer=self.template_featurizer,
            method_weights=method_weights,
            contiguous_crop_complete_lig=contiguous_crop_complete_lig,
            spatial_crop_complete_lig=spatial_crop_complete_lig,
            drop_last=drop_last,
            remove_metal=remove_metal,
            task_token_mask=task_token_mask,
            centre_token_mask=centre_token_mask,
            spatial_only=spatial_only,
            cropper_cls=cropper_cls or CropData,
            seed=seed,
        )

    def _get_sample_indice(self, idx: int) -> pd.Series:
        """
        Retrieves the sample indice for a given index. If the dataset is grouped by PDB ID, it returns the first row of the PDB-idx.
        Otherwise, it returns the row at the specified index.

        Args:
            idx: The index of the data sample to retrieve.

        Returns:
            A pandas Series containing the sample indice.
        """
        if self.group_by_pdb_id:
            # Row-0 of PDB-idx
            sample_indice = self.indices_list[idx].iloc[0]
        else:
            sample_indice = self.indices_list.iloc[idx]
        return sample_indice

    def _get_pdb_indice(self, idx: int) -> pd.core.series.Series:
        if self.group_by_pdb_id:
            pdb_indice = self.indices_list[idx].copy()
        else:
            pdb_indice = self.indices_list.iloc[idx : idx + 1].copy()
        return pdb_indice

    def _get_eval_chain_interface_mask(
        self, idx: int, atom_array_chain_id: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
        """
        Retrieves the evaluation chain/interface mask for a given index.

        Args:
            idx: The index of the data sample.
            atom_array_chain_id: An array containing the chain IDs of the atom array.

        Returns:
            A tuple containing the evaluation type, cluster ID, chain 1 mask, and chain 2 mask.
        """
        if self.group_by_pdb_id:
            df = self.indices_list[idx]
        else:
            df = self.indices_list.iloc[idx : idx + 1]

        # Only consider chain/interfaces defined in EvaluationChainInterface
        df = df[df["eval_type"].isin(EvaluationChainInterface)].copy()
        if len(df) < 1:
            raise ValueError("Cannot find a chain/interface for evaluation in the PDB.")

        def get_atom_mask(row):
            chain_1_mask = atom_array_chain_id == row["chain_1_id"]
            if row["type"] == "chain":
                chain_2_mask = chain_1_mask
            else:
                chain_2_mask = atom_array_chain_id == row["chain_2_id"]
            chain_1_mask = torch.tensor(chain_1_mask).bool()
            chain_2_mask = torch.tensor(chain_2_mask).bool()
            if chain_1_mask.sum() == 0 or chain_2_mask.sum() == 0:
                return None, None
            return chain_1_mask, chain_2_mask

        df["chain_1_mask"], df["chain_2_mask"] = zip(*df.apply(get_atom_mask, axis=1))
        df = df[df["chain_1_mask"].notna()]  # drop NaN

        if len(df) < 1:
            raise ValueError(
                "Cannot find a chain/interface for evaluation in the atom_array."
            )

        eval_type = np.array(df["eval_type"].tolist())
        cluster_id = np.array(df["cluster_id"].tolist())
        # [N_eval, N_atom]
        chain_1_mask = torch.stack(df["chain_1_mask"].tolist())
        # [N_eval, N_atom]
        chain_2_mask = torch.stack(df["chain_2_mask"].tolist())

        return eval_type, cluster_id, chain_1_mask, chain_2_mask

    def get_feature_and_label(
        self,
        idx: int,
        token_array: TokenArray,
        atom_array: AtomArray,
        msa_features: dict[str, Any],
        template_features: dict[str, Any],
        full_atom_array: AtomArray,
        is_spatial_crop: bool = True,
        max_entity_mol_id: int = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """
        Get feature and label information for a given data point.
        It uses a Featurizer object to obtain input features and labels, and applies several
        steps to add other features and labels. Finally, it returns the feature dictionary, label
        dictionary, and a full label dictionary.

        Args:
            idx: Index of the data point.
            token_array: Token array representing the amino acid sequence.
            atom_array: Atom array containing atomic information.
            msa_features: Dictionary of MSA features.
            template_features: Dictionary of template features.
            full_atom_array: Full atom array containing all atoms.
            is_spatial_crop: Flag indicating whether spatial cropping is applied, by default True.
            max_entity_mol_id: Maximum entity mol ID in the full atom array.
        Returns:
            A tuple containing the feature dictionary and the label dictionary.

        Raises:
            ValueError: If the ligand cannot be found in the data point.
        """
        features_dict = {}

        # Get feature and labels from Featurizer
        feat = Featurizer(
            cropped_token_array=token_array,
            cropped_atom_array=atom_array,
            ref_pos_augment=self.ref_pos_augment,
            lig_atom_rename=self.lig_atom_rename,
        )
        features_dict.update(feat.get_all_input_features())
        labels_dict = feat.get_labels()

        # Permutation list for atom permutation
        features_dict["atom_perm_list"] = feat.get_atom_permutation_list()

        # Labels for multi-chain permutation
        # Note: the returned full_atom_array may contain fewer atoms than the input
        label_full_dict, full_atom_array = Featurizer.get_gt_full_complex_features(
            atom_array=full_atom_array,
            cropped_atom_array=atom_array,
            get_cropped_asym_only=is_spatial_crop,
        )

        # Masks for Pocket Metrics
        if self.find_pocket:
            # Get entity_id of the interested ligand
            sample_indice = self._get_sample_indice(idx=idx)
            if sample_indice.mol_1_type == "ligand":
                lig_entity_id = str(sample_indice.entity_1_id)
                lig_chain_id = str(sample_indice.chain_1_id)
            elif sample_indice.mol_2_type == "ligand":
                lig_entity_id = str(sample_indice.entity_2_id)
                lig_chain_id = str(sample_indice.chain_2_id)
            else:
                raise ValueError("Cannot find ligand from this data point.")
            # Make sure the cropped array contains interested ligand
            assert lig_entity_id in set(atom_array.label_entity_id)
            assert lig_chain_id in set(atom_array.chain_id)

            # Get asym ID of the specific ligand in the `main` pocket
            lig_asym_id = atom_array.label_asym_id[atom_array.chain_id == lig_chain_id]
            assert len(np.unique(lig_asym_id)) == 1
            lig_asym_id = lig_asym_id[0]
            ligands = [lig_asym_id]

            if self.find_all_pockets:
                # Get asym ID of other ligands with the same entity_id
                all_lig_asym_ids = set(
                    full_atom_array[
                        full_atom_array.label_entity_id == lig_entity_id
                    ].label_asym_id
                )
                ligands.extend(list(all_lig_asym_ids - set([lig_asym_id])))

            # Note: the `main` pocket is the 0-indexed one.
            # [N_pocket, N_atom], [N_pocket, N_atom].
            # If not find_all_pockets, then N_pocket = 1.
            interested_ligand_mask, pocket_mask = feat.get_lig_pocket_mask(
                atom_array=full_atom_array, lig_label_asym_id=ligands
            )

            label_full_dict["pocket_mask"] = pocket_mask
            label_full_dict["interested_ligand_mask"] = interested_ligand_mask

        # Masks for Chain/Interface Metrics
        if self.find_eval_chain_interface:
            (
                eval_type,
                cluster_id,
                chain_1_mask,
                chain_2_mask,
            ) = self._get_eval_chain_interface_mask(
                idx=idx, atom_array_chain_id=full_atom_array.chain_id
            )
            labels_dict["eval_type"] = eval_type  # [N_eval]
            labels_dict["cluster_id"] = cluster_id  # [N_eval]
            labels_dict["chain_1_mask"] = chain_1_mask  # [N_eval, N_atom]
            labels_dict["chain_2_mask"] = chain_2_mask  # [N_eval, N_atom]

        # Make dummy features for not implemented features
        dummy_feats = []
        has_msa = len(msa_features) > 0
        has_template = len(template_features) > 0
        if len(msa_features) == 0:
            dummy_feats.append("msa")
        else:
            msa_features = dict_to_tensor(msa_features)
            features_dict.update(msa_features)
        if len(template_features) == 0:
            dummy_feats.append("template")
        else:
            template_features = dict_to_tensor(template_features)
            features_dict.update(template_features)

        features_dict = make_dummy_feature(
            features_dict=features_dict, dummy_feats=dummy_feats
        )
        # Transform to right data type
        features_dict = data_type_transform(feat_or_label_dict=features_dict)

        # Hide the answer from the MSA. AFTER the dtype transform so the
        # masked values are written in the dtypes the model will read, and
        # only when there is a real MSA -- `make_dummy_feature` fabricates
        # the same keys for a sample that has none, and masking a
        # fabricated column would log work that did not happen.
        if has_msa and (self.msa_mask_designed or self.msa_column_dropout):
            from mol.design import msa_mask

            stats = msa_mask.apply(
                features_dict,
                mask_designed=self.msa_mask_designed,
                dropout_rate=self.msa_column_dropout,
                rng=np.random.default_rng(
                    derive(self.seed, self.epoch, self.name, idx, "msa_mask")
                ),
            )
            for key, value in stats.items():
                features_dict[key] = torch.tensor([value])

        # And from the templates. Same placement and the same reason: the
        # dtypes are settled and `design_mask` is beside them. Gated on a
        # REAL template -- `make_dummy_feature` fabricates the same keys
        # for a sample that has none, and masking a fabrication would
        # report work that did not happen.
        # DIAGNOSTIC, off by default. Blanks the identity of tokens around
        # the designed span without touching `design_mask`, so the same
        # residues are still scored -- see mol/design/context_ablation.py.
        radius = int(self._design.shared("context_ablation_radius", 0) or 0)
        if radius > 0 and (self.design_configs or {}).get("enable", False):
            from mol.design import context_ablation

            for key, value in context_ablation.apply(features_dict, radius).items():
                features_dict[key] = torch.tensor([value])

        if has_template and self.template_mask_designed:
            from mol.design import template_mask

            stats = template_mask.apply(features_dict, mask_designed=True)
            for key, value in stats.items():
                features_dict[key] = torch.tensor([value])
        labels_dict = data_type_transform(feat_or_label_dict=labels_dict)

        # Is_distillation
        features_dict["is_distillation"] = torch.tensor([self.is_distillation])
        if self.is_distillation is True:
            features_dict["resolution"] = torch.tensor([-1.0])
        return features_dict, labels_dict, label_full_dict


def get_msa_featurizer(configs, dataset_name: str, stage: str) -> Optional[Callable]:
    """
    Creates and returns an MSAFeaturizer object based on the provided configurations.

    Args:
        configs: A dictionary containing the configurations for the MSAFeaturizer.
        dataset_name: The name of the dataset.
        stage: The stage of the dataset (e.g., 'train', 'test').

    Returns:
        An MSAFeaturizer object if MSA is enabled in the configurations, otherwise None.
    """
    msa_info = configs["data"]["msa"]
    msa_args = deepcopy(msa_info)
    msa_args["dataset_name"] = dataset_name
    # If the dataset has special MSA settings, then overwrite the default MSA settings
    if "msa" in (dataset_config := configs["data"][dataset_name]):
        for k, v in dataset_config["msa"].items():
            msa_args[k] = v
    return MSAFeaturizer(
        dataset_name=msa_args.dataset_name,
        prot_seq_or_filename_to_msadir_jsons=msa_args.prot_seq_or_filename_to_msadir_jsons,
        prot_msadir_raw_paths=msa_args.prot_msadir_raw_paths,
        rna_seq_or_filename_to_msadir_jsons=msa_args.rna_seq_or_filename_to_msadir_jsons,
        rna_msadir_raw_paths=msa_args.rna_msadir_raw_paths,
        prot_pairing_dbs=msa_args.prot_pairing_dbs,
        prot_non_pairing_dbs=msa_args.prot_non_pairing_dbs,
        prot_indexing_methods=msa_args.prot_indexing_methods,
        rna_indexing_methods=msa_args.rna_indexing_methods,
        enable_prot_msa=msa_args.enable_prot_msa,
        enable_rna_msa=msa_args.enable_rna_msa,
    )


def get_template_featurizer(
    configs: ConfigDict, dataset_name: str, stage: str
) -> Union[Callable, None]:
    template_info = configs["data"]["template"]
    template_args = deepcopy(template_info)
    template_args["dataset_name"] = dataset_name
    # If the dataset has special template settings, then overwrite the default template settings
    if "template" in (dataset_config := configs["data"][dataset_name]):
        for k, v in dataset_config["template"].items():
            template_args[k] = v
    template_args.update(
        {
            "stage": stage,
        }
    )
    return TemplateFeaturizer(**template_args)


class WeightedMultiDataset(Dataset):
    """
    A weighted dataset composed of multiple datasets with weights.

    Args:
        datasets: A list of Dataset objects.
        dataset_names: A list of dataset names corresponding to the datasets.
        datapoint_weights: A list of lists containing sampling weights for each datapoint in the datasets.
        dataset_sample_weights: A list of torch tensors containing sampling weights for each dataset.
    """

    def __init__(
        self,
        datasets: list[Dataset],
        dataset_names: list[str],
        datapoint_weights: list[list[float]],
        dataset_sample_weights: list[torch.tensor],
    ):
        self.datasets = datasets
        self.dataset_names = dataset_names
        self.datapoint_weights = datapoint_weights
        self.dataset_sample_weights = torch.Tensor(dataset_sample_weights)
        self.iteration = 0
        self.offset = 0
        self.init_datasets()

    def set_epoch(self, epoch: int) -> None:
        """Propagate to every sub-dataset; only they know about design."""
        for dataset in self.datasets:
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch)

    def init_datasets(self):
        """Calculate global weights of each datapoint in datasets for future sampling."""
        self.merged_datapoint_weights = []
        self.weight = 0.0
        self.dataset_indices = []
        self.within_dataset_indices = []
        for dataset_index, (
            dataset,
            datapoint_weight_list,
            dataset_weight,
        ) in enumerate(
            zip(self.datasets, self.datapoint_weights, self.dataset_sample_weights)
        ):
            # normalize each dataset weights
            weight_sum = sum(datapoint_weight_list)
            datapoint_weight_list = [
                dataset_weight * w / weight_sum for w in datapoint_weight_list
            ]
            self.merged_datapoint_weights.extend(datapoint_weight_list)
            self.weight += dataset_weight
            self.dataset_indices.extend([dataset_index] * len(datapoint_weight_list))
            self.within_dataset_indices.extend(list(range(len(datapoint_weight_list))))
        self.merged_datapoint_weights = torch.tensor(
            self.merged_datapoint_weights, dtype=torch.float64
        )

    def __len__(self) -> int:
        return len(self.merged_datapoint_weights)

    def __getitem__(self, index: int) -> dict[str, dict]:
        return self.datasets[self.dataset_indices[index]][
            self.within_dataset_indices[index]
        ]


def get_weighted_pdb_weight(
    data_type: str,
    cluster_size: int,
    chain_count: dict,
    eps: float = 1e-9,
    beta_dict: Optional[dict] = None,
    alpha_dict: Optional[dict] = None,
) -> float:
    """
    Get sample weight for each example in a weighted PDB dataset.

        data_type (str): Type of data, either 'chain' or 'interface'.
        cluster_size (int): Cluster size of this chain/interface.
        chain_count (dict): Count of each kind of chains, e.g., {"prot": int, "nuc": int, "ligand": int}.
        eps (float, optional): A small epsilon value to avoid division by zero. Default is 1e-9.
        beta_dict (Optional[dict], optional): Dictionary containing beta values for 'chain' and 'interface'.
        alpha_dict (Optional[dict], optional): Dictionary containing alpha values for different chain types.

    Returns:
         float: Calculated weight for the given chain/interface.
    """
    if not beta_dict:
        beta_dict = {
            "chain": 0.5,
            "interface": 1,
        }
    if not alpha_dict:
        alpha_dict = {
            "prot": 3,
            "nuc": 3,
            "ligand": 1,
        }

    assert cluster_size > 0
    assert data_type in ["chain", "interface"]
    beta = beta_dict[data_type]
    assert set(chain_count.keys()).issubset(set(alpha_dict.keys()))
    weight = (
        beta
        * sum(
            [alpha * chain_count[data_mode] for data_mode, alpha in alpha_dict.items()]
        )
        / (cluster_size + eps)
    )
    return weight


def calc_weights_for_df(
    indices_df: pd.DataFrame,
    beta_dict: dict[str, Any],
    alpha_dict: dict[str, Any],
    eps: float = 1e-9,
) -> pd.DataFrame:
    """
    Calculate weights for each example in the dataframe.

    Args:
        indices_df: A pandas DataFrame containing the indices.
        beta_dict: A dictionary containing beta values for different data types.
        alpha_dict: A dictionary containing alpha values for different data types.

    Returns:
        A pandas DataFrame with an column 'weights' containing the calculated weights.
    """
    # Specific to assembly, and entities (chain or interface)
    df = indices_df.copy()

    df[["entity_1_id", "entity_2_id"]] = (
        df[["entity_1_id", "entity_2_id"]].astype(object).fillna("None")
    )

    s = df["pdb_id"].astype(str)
    if "assembly_id" in df.columns:
        s = s.str.cat(df["assembly_id"].astype(str), sep="_")

    e1s = df["entity_1_id"].astype(str)
    e2s = df["entity_2_id"].astype(str)
    emin = e1s.where(e1s <= e2s, e2s)
    emax = e2s.where(e1s <= e2s, e1s)
    df["pdb_sorted_entity_id"] = s.str.cat(emin, sep="_").str.cat(emax, sep="_")

    df["pdb_sorted_entity_id_member_num"] = df.groupby("pdb_sorted_entity_id")[
        "pdb_id"
    ].transform("size")

    df["cluster_size"] = df.groupby("cluster_id")["pdb_sorted_entity_id"].transform(
        "nunique"
    )
    beta_dict_bytes = {k.encode(): v for k, v in beta_dict.items()}
    df["beta"] = df["type"].map({**beta_dict, **beta_dict_bytes}).astype(float)

    weighted_count = np.zeros(len(df), dtype=np.float64)
    mol = df["mol_1_type"]
    mol2 = df["mol_2_type"]
    for t, alpha in alpha_dict.items():
        c_t = mol.eq(t).to_numpy(dtype=np.int8) + mol2.eq(t).to_numpy(dtype=np.int8)
        weighted_count += float(alpha) * c_t

    tmp_weights = (
        df["beta"].to_numpy() * weighted_count / (df["cluster_size"].to_numpy() + eps)
    )

    df["tmp_weights"] = tmp_weights  # do not use this
    df["weights"] = df["tmp_weights"] / df["pdb_sorted_entity_id_member_num"]
    return df


def get_sample_weights(
    sampler_type: str,
    indices_df: pd.DataFrame = None,
    beta_dict: dict = {
        "chain": 0.5,
        "interface": 1,
    },
    alpha_dict: dict = {
        "prot": 3,
        "nuc": 3,
        "ligand": 1,
    },
    force_recompute_weight: bool = False,
) -> Union[pd.Series, list[float]]:
    """
    Computes sample weights based on the specified sampler type.

    Args:
        sampler_type: The type of sampler to use ('weighted' or 'uniform').
        indices_df: A pandas DataFrame containing the indices.
        beta_dict: A dictionary containing beta values for different data types.
        alpha_dict: A dictionary containing alpha values for different data types.
        force_recompute_weight: Whether to force recomputation of weights even if they already exist.

    Returns:
        A list of sample weights.

    Raises:
        ValueError: If an unknown sampler type is provided.
    """
    if sampler_type == "weighted":
        assert indices_df is not None
        if "weights" not in indices_df.columns or force_recompute_weight:
            indices_df = calc_weights_for_df(
                indices_df=indices_df,
                beta_dict=beta_dict,
                alpha_dict=alpha_dict,
            )
        return indices_df["weights"].astype("float32")
    elif sampler_type == "uniform":
        assert indices_df is not None
        return [1 / len(indices_df) for _ in range(len(indices_df))]
    else:
        raise ValueError(f"Unknown sampler type: {sampler_type}")


def _msa_dropout(data_config: Any, stage: str,
                 dataset_name: str = "") -> float:
    """The MSA column-dropout rate for `stage`, for one dataset.

    Two keys and not one, because the right value differs in kind: on
    train it is an augmentation that puts masked columns in-distribution,
    and on test it is a deliberate probe. A single key would make every
    training run quietly randomise its own held-out eval, which is the one
    number a design run leans on to notice the prior eroding.

    PER-DATASET OVERRIDE, falling back to the global `data.msa`. Same
    precedence `get_msa_featurizer` already uses for the MSA paths, and it
    is what lets one eval-only job carry several rates at once: declare
    the same test set under several names, each with its own rate, and the
    existing loop over `data.test_sets` measures the whole curve in a
    single model load. Four separate jobs would pay four node
    acquisitions on preemptible capacity to learn the same thing.
    """
    key = "column_dropout" if stage == "train" else "eval_column_dropout"
    if dataset_name and dataset_name in data_config:
        local = data_config[dataset_name]
        if "msa" in local and key in local["msa"]:
            return float(local["msa"][key] or 0.0)
    msa = data_config.get("msa", None)
    if msa is None:
        return 0.0
    return float(msa.get(key, 0.0) or 0.0)


def _has_design_roles(indices_fpath: Union[str, Path]) -> bool:
    """Does this prepared index carry the `design_role` column?

    Reads the header only. Used to decide whether a TEST set was prepared
    with `--cdr_annotations`: enabling the blanker on one that was not also
    enables a row filter that raises on the missing column.
    """
    from mol.design.cdr import DESIGN_ROLE_COLUMN

    try:
        header = pd.read_csv(indices_fpath, nrows=0)
    except Exception:  # noqa: BLE001 - a missing/odd index fails louder later
        return False
    return DESIGN_ROLE_COLUMN in header.columns


def get_datasets(
    configs: ConfigDict, error_dir: Optional[str]
) -> tuple[WeightedMultiDataset, dict[str, BaseSingleDataset]]:
    """
    Get training and testing datasets given configs

    Args:
        configs: A ConfigDict containing the dataset configurations.
        error_dir: The directory where error logs will be saved.

    Returns:
        A tuple containing the training dataset and a dictionary of testing datasets.
    """

    def _get_dataset_param(config_dict, dataset_name: str, stage: str):
        # Template_featurizer is under development
        # Lig_atom_rename/shuffle_mols/shuffle_sym_ids do not affect the performance very much
        return {
            "name": dataset_name,
            **config_dict["base_info"],
            "cropping_configs": config_dict["cropping_configs"],
            "error_dir": error_dir,
            "msa_featurizer": get_msa_featurizer(configs, dataset_name, stage),
            "template_featurizer": get_template_featurizer(
                configs, dataset_name, stage
            ),
            "lig_atom_rename": config_dict.get("lig_atom_rename", False),
            "shuffle_mols": config_dict.get("shuffle_mols", False),
            "shuffle_sym_ids": config_dict.get("shuffle_sym_ids", False),
        }

    data_config = configs.data
    logger.info(f"Using train sets {data_config.train_sets}")
    assert len(data_config.train_sets) == len(
        data_config.train_sampler.train_sample_weights
    ), (
        f"train_sets has {len(data_config.train_sets)} entries "
        f"({list(data_config.train_sets)}) but train_sample_weights has "
        f"{len(data_config.train_sampler.train_sample_weights)} "
        f"({list(data_config.train_sampler.train_sample_weights)}). "
        "One weight per train set."
    )
    train_datasets = []
    datapoint_weights = []
    for train_name in data_config.train_sets:
        config_dict = data_config[train_name].to_dict()
        dataset_param = _get_dataset_param(
            config_dict, dataset_name=train_name, stage="train"
        )
        dataset_param["ref_pos_augment"] = data_config.get(
            "train_ref_pos_augment", True
        )
        dataset_param["limits"] = data_config.get("limits", -1)
        dataset_param["design"] = data_config.get("design", None)
        dataset_param["msa_column_dropout"] = _msa_dropout(
            data_config, "train", train_name)
        dataset_param["seed"] = configs.get("seed", 42)
        train_dataset = BaseSingleDataset(**dataset_param)
        train_datasets.append(train_dataset)
        datapoint_weights.append(
            get_sample_weights(
                **data_config[train_name]["sampler_configs"],
                indices_df=train_dataset.indices_list,
            )
        )
    train_dataset = WeightedMultiDataset(
        datasets=train_datasets,
        dataset_names=data_config.train_sets,
        datapoint_weights=datapoint_weights,
        dataset_sample_weights=data_config.train_sampler.train_sample_weights,
    )

    test_datasets = {}
    test_sets = data_config.test_sets
    for test_name in test_sets:
        config_dict = data_config[test_name].to_dict()
        dataset_param = _get_dataset_param(
            config_dict, dataset_name=test_name, stage="test"
        )
        dataset_param["ref_pos_augment"] = data_config.get("test_ref_pos_augment", True)
        # Subsampling, which the train branch already had and the test
        # branch did not. An eval runs the FULL sampler -- N_sample 5 x
        # N_step 200 = 1,000 sequential denoiser calls per structure -- so
        # 133 structures is a long job to repeat every `eval_interval`
        # steps. `limits` makes the eval a fixed, declared subset instead
        # of an all-or-nothing choice. -1 keeps every structure.
        dataset_param["limits"] = config_dict.get("limits", -1)
        # For SFT: the eval set needs the blanker too, or it measures plain
        # folding and `design_sequence_loss` has nothing to grade -- which
        # is three of Stage 1c's five success criteria.
        #
        # Safe for the stock test sets: `blank_sample` returns `full_fold`
        # untouched when a structure carries no antibody annotation
        # (blank.py:263), and only a set prepared with `--cdr_annotations`
        # has one. So a folding eval set is bit-identical to before.
        #
        # The seed is fixed and separate from the training seed, so the
        # eval draws the SAME tasks at every evaluation -- otherwise the
        # metric moves because the questions changed, not the model.
        #
        # Attached only to a set that was PREPARED for design. Blanking is
        # harmless on a folding set, but switching it on also switches on
        # the `design_role` row filter in `read_indices_list`, which RAISES
        # when the column is absent -- so a design run that leaves
        # `data.test_sets` at its stock value would die at dataset
        # construction rather than evaluate as before.
        # Zero unless a run deliberately asks to measure what hiding MSA
        # columns costs -- see `data.msa.eval_column_dropout`.
        dataset_param["msa_column_dropout"] = _msa_dropout(
            data_config, "test", test_name)
        if _has_design_roles(dataset_param["indices_fpath"]):
            dataset_param["design"] = data_config.get("design", None)
            dataset_param["seed"] = int(data_config.get("test_design_seed", 0))
        test_dataset = BaseSingleDataset(**dataset_param)
        test_datasets[test_name] = test_dataset
    return train_dataset, test_datasets
