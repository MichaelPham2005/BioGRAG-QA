from __future__ import annotations

import torch

try:
    from torch_geometric.data import Batch, Data
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    Data = None
    Batch = None


class SimpleGraphData:
    """Lightweight PyG-compatible graph container used only when torch_geometric is absent."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    @property
    def num_nodes(self) -> int:
        x = getattr(self, "x", None)
        if x is not None:
            return int(x.size(0))
        return 0

    def to(self, device):
        out = {}
        for k, v in self.__dict__.items():
            if torch.is_tensor(v):
                out[k] = v.to(device)
            else:
                out[k] = v
        return SimpleGraphData(**out)

    def keys(self):
        return self.__dict__.keys()


class SimpleGraphBatch(SimpleGraphData):
    """Lightweight PyG Batch.from_data_list fallback for local CPU testing without PyG."""

    @classmethod
    def from_data_list(cls, data_list: list) -> SimpleGraphBatch:
        if not data_list:
            raise ValueError("Cannot batch an empty graph list.")
        all_keys = set()
        for d in data_list:
            if hasattr(d, "keys"):
                all_keys.update(d.keys())
            else:
                all_keys.update(d.__dict__.keys())

        batched: dict = {"num_graphs": len(data_list)}
        node_offsets: list[int] = []
        batch_indices: list[torch.Tensor] = []
        running_nodes = 0
        for gi, d in enumerate(data_list):
            n = int(d.x.size(0)) if getattr(d, "x", None) is not None else 0
            node_offsets.append(running_nodes)
            if n > 0:
                batch_indices.append(torch.full((n,), gi, dtype=torch.long))
            running_nodes += n
        batched["batch"] = (
            torch.cat(batch_indices, dim=0)
            if batch_indices
            else torch.empty((0,), dtype=torch.long)
        )

        for k in sorted(all_keys):
            if k in ("batch", "num_graphs", "ptr"):
                continue
            vals = [getattr(d, k, None) for d in data_list]
            if any(v is None for v in vals):
                continue
            if not torch.is_tensor(vals[0]):
                batched[k] = vals
                continue
            if k == "edge_index":
                shifted = []
                for v, off in zip(vals, node_offsets):
                    v_long = v.long()
                    if v_long.numel() > 0:
                        shifted.append(v_long + off)
                    else:
                        shifted.append(v_long.reshape(2, 0))
                batched[k] = torch.cat(shifted, dim=1)
            else:
                batched[k] = torch.cat(vals, dim=0)
        return cls(**batched)


def make_graph_data(**kwargs):
    """Create a PyG Data object when available, otherwise a SimpleGraphData fallback."""
    if HAS_PYG:
        return Data(**kwargs)
    return SimpleGraphData(**kwargs)


def collate_fn(original_batch):
    batch = {}
    for k in original_batch[0].keys():
        batch[k] = [d[k] for d in original_batch]
    if 'graph' in batch:
        if HAS_PYG and all(isinstance(g, Data) for g in batch['graph']):
            batch['graph'] = Batch.from_data_list(batch['graph'])
        else:
            batch['graph'] = SimpleGraphBatch.from_data_list(batch['graph'])
    return batch
