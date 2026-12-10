import json
import os
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

PATH = "dataset/medqa_usmle"


class MedQAUSMLEDataset(Dataset):
    """MedQA-USMLE 4-option clinical QA dataset backed by unioned upstream DDB subgraphs."""

    def __init__(self, mode: str = "auto", path: str = PATH):
        super().__init__()
        self.path = Path(path)
        self.prompt = (
            "Based on the medical knowledge graph and clinical vignette, choose the single best option "
            "(A, B, C, or D). Answer with only the option letter."
        )
        self.graph = None
        self.graph_type = "Biomedical Knowledge Graph"

        with open(self.path / "questions.jsonl", encoding="utf-8") as f:
            self.records = [json.loads(line) for line in f]
        self.q_embs = torch.load(self.path / "q_embs.pt", map_location="cpu", weights_only=False)

        if mode == "auto":
            has_cached = all(
                (self.path / "cached_graphs" / f"{i}.pt").is_file()
                and (self.path / "cached_desc" / f"{i}.txt").is_file()
                for i in range(len(self.records))
            ) and bool(self.records)
            self.mode = "2hop" if has_cached else "full"
        else:
            if mode not in ("full", "2hop"):
                raise ValueError(f"Unsupported medqa_usmle mode '{mode}'. Choose 'auto', 'full', or '2hop'.")
            self.mode = mode
        graph_folder = "cached_graphs" if self.mode == "2hop" else "graphs"
        for i in range(len(self.records)):
            if not (self.path / graph_folder / f"{i}.pt").is_file():
                raise FileNotFoundError(f"Incomplete MedQA {self.mode} cache at sample {i}.")
            if self.mode == "2hop" and not (self.path / "cached_desc" / f"{i}.txt").is_file():
                raise FileNotFoundError(f"Missing MedQA retrieved description at sample {i}.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rec = self.records[index]
        if self.mode == "2hop":
            graph = torch.load(self.path / "cached_graphs" / f"{index}.pt", weights_only=False)
            desc = (self.path / "cached_desc" / f"{index}.txt").read_text(encoding="utf-8")
        else:
            graph = torch.load(self.path / "graphs" / f"{index}.pt", weights_only=False)
            nodes = pd.read_csv(self.path / "nodes" / f"{index}.csv")
            edges = pd.read_csv(self.path / "edges" / f"{index}.csv")
            desc = nodes.to_csv(index=False) + "\n" + edges.to_csv(index=False)

        if graph.x.dtype != torch.float32:
            graph.x = graph.x.float()
        if getattr(graph, "edge_attr", None) is not None and graph.edge_attr.dtype != torch.float32:
            graph.edge_attr = graph.edge_attr.float()
        if not hasattr(graph, "question_node") or graph.question_node is None:
            q_emb = self.q_embs[index].float()
            graph.question_node = q_emb.unsqueeze(0).repeat(graph.num_nodes, 1)
            num_edges = graph.edge_index.size(1)
            if getattr(graph, "edge_attr", None) is not None and torch.any(graph.edge_attr):
                graph.question_edge = q_emb.unsqueeze(0).repeat(num_edges, 1)
            else:
                graph.question_edge = torch.zeros((num_edges, q_emb.shape[0]), dtype=torch.float32)

        return {
            "id": index,
            "label": rec["answerKey"],
            "desc": desc,
            "graph": graph,
            "question": rec["question_text"],
        }

    def get_idx_split(self):
        splits = {}
        for split_name in ("train", "val", "test"):
            split_file = self.path / "split" / f"{split_name}_indices.txt"
            with open(split_file, encoding="utf-8") as f:
                splits[split_name] = [int(line.strip()) for line in f if line.strip()]
        return splits


if __name__ == "__main__":
    mode = os.environ.get("MEDQA_MODE", "auto")
    dataset = MedQAUSMLEDataset(mode=mode)
    print(f"Loaded MedQAUSMLEDataset(mode={dataset.mode}, len={len(dataset)})")
