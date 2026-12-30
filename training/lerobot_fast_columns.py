"""Read a training sample's action chunk without decoding its rows' camera images.

A performance fix for LeRobot 0.6.1, which ``measure_train.py --fast-columns``
installs. It changes no sample, only how quickly one is read.

The problem. A policy that predicts a chunk of actions (ACT: 100, SmolVLA: 50,
X-VLA: 30) asks the dataset for the action of every frame in the chunk.
``DatasetReader._query_hf_dataset`` first tries ``hf_dataset[key][rows]``. With
the torch transform LeRobot sets on the dataset, that raises, and it falls back
to ``hf_dataset[rows][key]``. That decodes every column of those rows,
including the images embedded in datasets that store images rather than
video. On the Meta-World dataset (480x480 PNG per frame), one ACT sample takes
0.6 s instead of 6 ms, and training is bound by the data loader at about 2 s
per step. LeRobot 0.7.0 reads only the requested column, which is why NTUST's
runs on 0.7.0 are not slowed this way.

The fix. The dataset's reader is given a subclass that queries a per-key
single-column view of the same Arrow table, with the same torch transform, so
only that column is decoded. Values, dtypes and order are unchanged:
``verify`` compares both paths. The subclass lives in this importable module,
so DataLoader workers started by spawn (Windows) unpickle the reader as this
class and use the fix too.
"""

from __future__ import annotations

from typing import Any

import torch
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.io_utils import hf_transform_to_torch


class FastColumnReader(DatasetReader):
    """``DatasetReader`` whose delta-window queries read one column at a time."""

    def _column(self, key: str) -> Any:
        cache: dict[str, Any] = self.__dict__.setdefault("_carma_columns", {})
        if key not in cache:
            view = self.hf_dataset.select_columns([key])
            view.set_transform(hf_transform_to_torch)
            cache[key] = view
        return cache[key]

    def _query_hf_dataset(self, query_indices: dict[str, list[int]]) -> dict:
        result: dict = {}
        for key, q_idx in query_indices.items():
            if key in self._meta.video_keys:
                continue
            relative = (
                q_idx
                if self._absolute_to_relative_idx is None
                else [self._absolute_to_relative_idx[i] for i in q_idx]
            )
            result[key] = torch.stack(self._column(key)[relative][key])
        return result

    def __getstate__(self) -> dict[str, Any]:
        # Column views are rebuilt in each worker rather than pickled.
        state = dict(self.__dict__)
        state.pop("_carma_columns", None)
        return state


def install(dataset: Any) -> bool:
    """Switch a ``LeRobotDataset``'s reader to :class:`FastColumnReader`.

    Returns:
        Whether the reader was switched (``False`` if it is some other class).
    """
    reader = getattr(dataset, "reader", None)
    if type(reader) is DatasetReader:
        reader.__class__ = FastColumnReader
        return True
    return isinstance(reader, FastColumnReader)


def verify(dataset: Any, indices: list[int]) -> bool:
    """Whether both readers return identical items at ``indices``."""
    reader = dataset.reader
    fast_class = type(reader)
    try:
        reader.__class__ = DatasetReader
        slow = [dataset[i] for i in indices]
    finally:
        reader.__class__ = fast_class
    fast = [dataset[i] for i in indices]
    for a, b in zip(slow, fast, strict=True):
        if a.keys() != b.keys():
            return False
        for key in a:
            va, vb = a[key], b[key]
            if isinstance(va, torch.Tensor):
                if va.dtype != vb.dtype or not torch.equal(va, vb):
                    return False
            elif va != vb:
                return False
    return True
