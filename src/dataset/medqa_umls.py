from __future__ import annotations

import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.utils.collate import make_graph_data

CHOICE_LABELS = ("A", "B", "C", "D")


def _normalize_choices(raw_choices) -> list[dict]:
    """Normalize choices list/dict into ordered [{'label': 'A', 'text': ...}, ...]."""
    if isinstance(raw_choices, dict):
        return [{"label": lbl, "text": str(raw_choices[lbl])} for lbl in CHOICE_LABELS]
    by_label = {str(c["label"]).strip().upper(): str(c["text"]) for c in raw_choices}
    return [{"label": lbl, "text": by_label[lbl]} for lbl in CHOICE_LABELS]


def format_medqa_umls_question(stem: str, choices: list[dict]) -> str:
    opts = "\n".join(f"{c['label']}. {c['text']}" for c in choices)
    return f"Clinical Question:\n{stem}\n\nOptions:\n{opts}"


def permute_umls_sample(
    choices: list[dict],
    label: str,
    role_mask: torch.Tensor,
    graph_stats: torch.Tensor,
    perm: list[int] | tuple[int, ...],
) -> tuple[list[dict], str, torch.Tensor, torch.Tensor]:
    """Synchronously permute A-D option texts, label, role_mask[:, 1:5], and graph_stats[:, 1:5, :].

    ``perm[j]`` is the original option index placed into new slot ``j``.
    """
    if sorted(perm) != [0, 1, 2, 3]:
        raise ValueError(f"Expected a permutation of [0, 1, 2, 3], got {perm}.")
    new_choices = [
        {"label": CHOICE_LABELS[j], "text": choices[perm[j]]["text"]}
        for j in range(4)
    ]
    orig_gold_idx = CHOICE_LABELS.index(str(label).strip().upper())
    new_gold_idx = list(perm).index(orig_gold_idx)
    new_label = CHOICE_LABELS[new_gold_idx]

    col_idx = torch.tensor([0] + [1 + p for p in perm], dtype=torch.long)
    new_role_mask = role_mask[:, col_idx].clone() if role_mask.numel() > 0 else role_mask.clone()
    new_graph_stats = graph_stats[:, col_idx, :].clone()
    return new_choices, new_label, new_role_mask, new_graph_stats


def _build_derangement(n: int, seed: int) -> list[int]:
    """Deterministic permutation perm[i] != i for Graph-Shuffle causal diagnostics."""
    if n <= 1:
        return list(range(n))
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    for i in range(n):
        if order[i] == i:
            j = (i + 1) % n
            order[i], order[j] = order[j], order[i]
    return order


class MedQAUMLSDataset(Dataset):
    """MedQA-USMLE dataset backed by Stage 0 MedCPT-encoded UMLS PyG cache.

    Always instantiate separate dataset objects for train/dev/test so train-time
    option permutation never leaks into validation or evaluation.
    """

    def __init__(
        self,
        path: str = "",
        split: str = "train",
        option_perm: bool = False,
        cyclic_shift: int = 0,
        use_sem_bridge: bool = True,
        use_reranked_text: bool = True,
        ensure_non_empty_for_vanilla: bool = False,
        shuffle_graphs_seed: int | None = None,
        records: list[dict] | None = None,
    ):
        super().__init__()
        self.split = split
        self.option_perm = bool(option_perm) and (split == "train")
        self.cyclic_shift = int(cyclic_shift) % 4
        self.use_sem_bridge = bool(use_sem_bridge)
        self.use_reranked_text = bool(use_reranked_text)
        self.ensure_non_empty_for_vanilla = bool(ensure_non_empty_for_vanilla)
        self.graph_type = "Full UMLS 2026AB Biomedical Knowledge Graph"
        self.prompt = (
            "Select the single best option (A, B, C, or D). "
            "Do not explain. Answer with only one capital letter:"
        )

        if records is not None:
            self.records = records
            self.path = Path(path) if path else Path(".")
        else:
            self.path = Path(path)
            pt_file = self.path / f"{split}.pt"
            if not pt_file.is_file():
                raise FileNotFoundError(f"Missing MedQA-UMLS cache file: {pt_file}")
            self.records = torch.load(pt_file, map_location="cpu", weights_only=False)

        self.graph_shuffle_map = (
            _build_derangement(len(self.records), int(shuffle_graphs_seed))
            if shuffle_graphs_seed is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        rec = self.records[index]
        g_rec = self.records[self.graph_shuffle_map[index]] if self.graph_shuffle_map is not None else rec

        choices = _normalize_choices(rec["choices"])
        label = str(rec["answerKey"]).strip().upper()

        x = g_rec["x"]
        edge_index = g_rec["edge_index"]
        edge_attr = g_rec["edge_attr"]
        edge_kind = g_rec["edge_kind"]
        role_mask = g_rec["role_mask"]
        graph_stats = g_rec["graph_stats"]
        q_emb = g_rec["q_emb"]

        if graph_stats.dim() == 2:
            graph_stats = graph_stats.unsqueeze(0)
        if q_emb.dim() == 1:
            q_emb = q_emb.unsqueeze(0)

        if not self.use_sem_bridge and edge_kind.numel() > 0:
            keep = edge_kind == 0
            edge_index = edge_index[:, keep]
            edge_attr = edge_attr[keep]
            edge_kind = edge_kind[keep]
            graph_stats = graph_stats.clone()
            graph_stats[:, :, 3] = 0.0

        if self.cyclic_shift != 0:
            perm = [(j + self.cyclic_shift) % 4 for j in range(4)]
        elif self.option_perm:
            perm = list(range(4))
            random.shuffle(perm)
        else:
            perm = [0, 1, 2, 3]

        if perm != [0, 1, 2, 3]:
            choices, label, role_mask, graph_stats = permute_umls_sample(
                choices, label, role_mask, graph_stats, perm
            )

        graph_kwargs = dict(
            x=x.clone(),
            edge_index=edge_index.clone(),
            edge_attr=edge_attr.clone(),
            edge_kind=edge_kind.clone(),
            role_mask=role_mask.clone(),
            graph_stats=graph_stats.clone(),
            q_emb=q_emb.clone(),
        )

        # Compatibility shim for legacy Run 3 (Vanilla GRAG)
        if self.ensure_non_empty_for_vanilla:
            dim = int(q_emb.size(-1))
            vx = graph_kwargs["x"].float()
            vei = graph_kwargs["edge_index"].long()
            vea = graph_kwargs["edge_attr"].float()
            if vx.size(0) == 0:
                vx = torch.zeros((1, dim), dtype=torch.float32)
                graph_kwargs["role_mask"] = torch.zeros((1, 5), dtype=torch.bool)
            if vei.numel() == 0:
                n = vx.size(0)
                idx = torch.arange(n, dtype=torch.long)
                vei = torch.stack([idx, idx], dim=0)
                vea = torch.zeros((n, dim), dtype=torch.float32)
                graph_kwargs["edge_kind"] = torch.zeros((n,), dtype=torch.int8)
            vq = q_emb.float().view(1, dim)
            graph_kwargs["x"] = vx
            graph_kwargs["edge_index"] = vei
            graph_kwargs["edge_attr"] = vea
            graph_kwargs["question_node"] = vq.repeat(vx.size(0), 1)
            graph_kwargs["question_edge"] = vq.repeat(vei.size(1), 1)

        desc = rec.get("reranked_meta_text", "") if self.use_reranked_text else rec.get("neutral_meta_text", "")
        question = format_medqa_umls_question(rec["stem"], choices)

        return {
            "id": rec.get("id", f"{self.split}-{index:05d}"),
            "idx": int(rec.get("idx", index)),
            "label": label,
            "desc": str(desc or ""),
            "question": question,
            "graph": make_graph_data(**graph_kwargs),
            "tier": str(rec.get("tier", "unknown")),
            "orig_tier": str(rec.get("orig_tier", rec.get("tier", "unknown"))),
            "perm": perm,
        }
