from __future__ import annotations

import argparse
import json
import os
import pickle
import warnings
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

warnings.filterwarnings("ignore")

DEFAULT_PATH = "dataset/medqa_usmle"
DDB_RELATIONS = [
    "belongs to the category of",
    "is a category",
    "may cause",
    "is a subtype of",
    "is a risk factor of",
    "is associated with",
    "may contraindicate",
    "interacts with",
    "belongs to the drug family of",
    "belongs to drug super family",
    "is a vector for",
    "may be allelic with",
    "see also",
    "is an ingredient of",
    "may treat",
]


def resolve_qagnn_data_dir(qagnn_data_dir: str | None) -> Path:
    """Resolve the QA-GNN data directory containing medqa_usmle/ and ddb/."""
    candidates = []
    if qagnn_data_dir:
        candidates.append(Path(qagnn_data_dir))
    candidates.extend([
        Path(DEFAULT_PATH) / "raw",
        Path("../qagnn/data"),
        Path("data"),
    ])
    for cand in candidates:
        if (cand / "medqa_usmle").is_dir() and (cand / "ddb").is_dir():
            return cand
    raise FileNotFoundError(
        "Could not locate QA-GNN data directory containing 'medqa_usmle/' and 'ddb/'. "
        "Pass --qagnn_data_dir pointing to qagnn/data/."
    )


def format_medqa_question(stem: str, choices: list[dict]) -> str:
    """Format a 4-option MedQA-USMLE clinical vignette into a deterministic prompt."""
    options_block = "\n".join(f"{c['label']}. {c['text']}" for c in choices)
    return (
        f"Question: {stem}\n"
        f"Options:\n{options_block}\n\n"
        "Based on the medical knowledge graph and clinical vignette, choose the single best option "
        "(A, B, C, or D). Answer with only the option letter.\n\nAnswer:"
    )


def _decode_unioned_question_graph(choice_entries: list[dict], vocab: list[str]):
    """Union the 4 QA-GNN per-choice subgraphs of one question into one deduplicated graph."""
    n_rel = len(DDB_RELATIONS)
    global_nodes: list[int] = []
    seen_nodes: set[int] = set()
    seen_edges: set[tuple[int, int, int]] = set()
    raw_edges: list[tuple[int, int, int]] = []

    for entry in choice_entries:
        concepts = [int(c) for c in entry["concepts"]]
        for gid in concepts:
            if gid not in seen_nodes:
                seen_nodes.add(gid)
                global_nodes.append(gid)

        n_local = len(concepts)
        if n_local == 0:
            continue
        coo = entry["adj"]
        for r, c in zip(coo.row.tolist(), coo.col.tolist()):
            rel_id = r // n_local
            if rel_id < 0 or rel_id >= n_rel:
                continue
            u_global = concepts[r % n_local]
            v_global = concepts[c]
            key = (u_global, rel_id, v_global)
            if key not in seen_edges:
                seen_edges.add(key)
                raw_edges.append(key)

    gid_to_local = {gid: idx for idx, gid in enumerate(global_nodes)}
    nodes_df = pd.DataFrame(
        [{"node_id": idx, "node_attr": vocab[gid]} for idx, gid in enumerate(global_nodes)],
        columns=["node_id", "node_attr"],
    )
    edges_rows = [
        {"src": gid_to_local[u], "edge_attr": DDB_RELATIONS[rel_id], "dst": gid_to_local[v]}
        for (u, rel_id, v) in raw_edges
    ]
    edges_df = pd.DataFrame(edges_rows, columns=["src", "edge_attr", "dst"])
    return nodes_df, edges_df


def step_one(qagnn_data_dir: str | None = None, out_dir: str = DEFAULT_PATH, limit_per_split: int | None = None):
    """Convert QA-GNN medqa_usmle statements and .adj.pk subgraphs to BioGRAG-QA CSVs and splits."""
    data_root = resolve_qagnn_data_dir(qagnn_data_dir)
    out_path = Path(out_dir)
    for sub in ("nodes", "edges", "split"):
        (out_path / sub).mkdir(parents=True, exist_ok=True)

    with open(data_root / "ddb" / "vocab.txt", encoding="utf-8") as f:
        vocab = [line.strip() for line in f]

    split_map = [("train", "train"), ("dev", "val"), ("test", "test")]
    split_indices = {"train": [], "val": [], "test": []}
    records = []
    global_idx = 0

    for src_split, dst_split in split_map:
        stmt_file = data_root / "medqa_usmle" / "statement" / f"{src_split}.statement.jsonl"
        adj_file = data_root / "medqa_usmle" / "graph" / f"{src_split}.graph.adj.pk"

        with open(stmt_file, encoding="utf-8") as f:
            stmts = [json.loads(line) for line in f]
        with open(adj_file, "rb") as f:
            adj_list = pickle.load(f)

        n_questions = len(stmts)
        if len(adj_list) != n_questions * 4:
            raise ValueError(f"Expected {n_questions * 4} choice graphs in {adj_file}, got {len(adj_list)}.")

        if limit_per_split is not None:
            n_questions = min(n_questions, limit_per_split)

        for i in tqdm(range(n_questions), desc=f"Converting {src_split}"):
            stmt = stmts[i]
            stem = stmt["question"]["stem"]
            choices = stmt["question"]["choices"]
            prompt = format_medqa_question(stem, choices)

            nodes_df, edges_df = _decode_unioned_question_graph(adj_list[4 * i : 4 * i + 4], vocab)
            nodes_df.to_csv(out_path / "nodes" / f"{global_idx}.csv", index=False)
            edges_df.to_csv(out_path / "edges" / f"{global_idx}.csv", index=False)

            records.append({
                "id": global_idx,
                "orig_id": stmt["id"],
                "split": dst_split,
                "stem": stem,
                "choices": choices,
                "answerKey": stmt["answerKey"],
                "question_text": prompt,
            })
            split_indices[dst_split].append(global_idx)
            global_idx += 1

    with open(out_path / "questions.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    for dst_split, idxs in split_indices.items():
        with open(out_path / "split" / f"{dst_split}_indices.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(map(str, idxs)))

    print(f"Step 1 complete: {global_idx} MedQA-USMLE graphs saved to {out_path}")


def ensure_non_empty_edges(x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, q_emb: torch.Tensor):
    """Add self-loops with zero edge_attr when a graph has 0 edges so GATConv never fails."""
    from torch_geometric.data import Data

    num_nodes = x.size(0)
    if edge_index.size(1) == 0:
        self_loops = torch.arange(num_nodes, dtype=torch.long)
        edge_index = torch.stack([self_loops, self_loops], dim=0)
        edge_attr = torch.zeros((num_nodes, q_emb.shape[0]), dtype=q_emb.dtype)
        question_edge = torch.zeros((num_nodes, q_emb.shape[0]), dtype=q_emb.dtype)
    else:
        question_edge = q_emb.unsqueeze(0).repeat(edge_attr.size(0), 1)
    question_node = q_emb.unsqueeze(0).repeat(num_nodes, 1)
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        question_node=question_node,
        question_edge=question_edge,
        num_nodes=num_nodes,
    )


def step_two(out_dir: str = DEFAULT_PATH, model_name: str = "sbert"):
    """Encode unique entities, relations, and questions once, then assemble graphs/{i}.pt."""
    from src.utils.lm_modeling import load_model, load_text2embedding

    out_path = Path(out_dir)
    (out_path / "graphs").mkdir(parents=True, exist_ok=True)

    with open(out_path / "questions.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    unique_nodes: list[str] = []
    seen_node_strs: set[str] = set()
    for i in range(len(records)):
        df_n = pd.read_csv(out_path / "nodes" / f"{i}.csv")
        for txt in df_n["node_attr"].fillna("").astype(str).tolist():
            if txt not in seen_node_strs:
                seen_node_strs.add(txt)
                unique_nodes.append(txt)

    model, tokenizer, device = load_model[model_name]()
    text2embedding = load_text2embedding[model_name]

    print(f"Encoding {len(records)} MedQA questions...")
    q_embs = text2embedding(model, tokenizer, device, [r["question_text"] for r in records])
    torch.save(q_embs, out_path / "q_embs.pt")

    print(f"Encoding {len(unique_nodes)} unique biomedical node texts and {len(DDB_RELATIONS)} relations...")
    node_embs_tensor = text2embedding(model, tokenizer, device, unique_nodes)
    rel_embs_tensor = text2embedding(model, tokenizer, device, DDB_RELATIONS)

    node_lookup = {txt: node_embs_tensor[idx] for idx, txt in enumerate(unique_nodes)}
    rel_lookup = {txt: rel_embs_tensor[idx] for idx, txt in enumerate(DDB_RELATIONS)}

    for i in tqdm(range(len(records)), desc="Building PyG graphs"):
        nodes_df = pd.read_csv(out_path / "nodes" / f"{i}.csv")
        edges_df = pd.read_csv(out_path / "edges" / f"{i}.csv")

        node_texts = nodes_df["node_attr"].fillna("").astype(str).tolist()
        x = torch.stack([node_lookup[t] for t in node_texts], dim=0)

        if len(edges_df) > 0:
            edge_index = torch.tensor([edges_df["src"].tolist(), edges_df["dst"].tolist()], dtype=torch.long)
            edge_attr = torch.stack([rel_lookup[str(r)] for r in edges_df["edge_attr"].tolist()], dim=0)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, q_embs.shape[1]), dtype=q_embs.dtype)

        pyg_graph = ensure_non_empty_edges(x, edge_index, edge_attr, q_embs[i])
        torch.save(pyg_graph, out_path / "graphs" / f"{i}.pt")

    print(f"Step 2 complete: {len(records)} PyG graphs saved to {out_path / 'graphs'}")


def step_three_retrieve(out_dir: str = DEFAULT_PATH, topk: int = 20, k: int = 2, topk_entity: int = 10, augment: str = "none"):
    """Run GRAG ego-graph retrieval + subgraph description caching for 2-hop mode."""
    from torch_geometric.data import Data
    from src.utils.graph_retrieval import retrive_on_graphs

    out_path = Path(out_dir)
    cached_graph_dir = out_path / "cached_graphs"
    cached_desc_dir = out_path / "cached_desc"
    sims_dir = out_path / f"sims_{k}hop_{augment}"
    cached_graph_dir.mkdir(parents=True, exist_ok=True)
    cached_desc_dir.mkdir(parents=True, exist_ok=True)
    sims_dir.mkdir(parents=True, exist_ok=True)

    q_embs = torch.load(out_path / "q_embs.pt", weights_only=False)
    for index in tqdm(range(len(q_embs)), desc="Running GRAG 2-hop retrieval"):
        graph_file = cached_graph_dir / f"{index}.pt"
        desc_file = cached_desc_dir / f"{index}.txt"
        if graph_file.exists() and desc_file.exists():
            continue

        graph = torch.load(out_path / "graphs" / f"{index}.pt", weights_only=False)
        nodes = pd.read_csv(out_path / "nodes" / f"{index}.csv")
        edges = pd.read_csv(out_path / "edges" / f"{index}.csv")
        q_emb = q_embs[index]

        sims_file = sims_dir / f"{index}.pt"
        if sims_file.exists():
            sims = torch.load(sims_file, weights_only=False)
            subg, desc = retrive_on_graphs(
                graph, q_emb, nodes, edges, topk=topk, k=k, topk_entity=topk_entity, augment=augment, sims=sims
            )
        else:
            sims, subgraph = retrive_on_graphs(
                graph, q_emb, nodes, edges, topk=topk, k=k, topk_entity=topk_entity, augment=augment
            )
            subg, desc = subgraph
            torch.save(sims, sims_file)

        if subg.edge_index.size(1) == 0:
            data = ensure_non_empty_edges(subg.x, subg.edge_index, subg.edge_attr, q_emb)
        else:
            data = Data(
                x=subg.x,
                edge_index=subg.edge_index,
                edge_attr=subg.edge_attr,
                question_node=q_emb.unsqueeze(0).repeat(subg.x.size(0), 1),
                question_edge=q_emb.unsqueeze(0).repeat(subg.edge_attr.size(0), 1)
                if subg.edge_attr is not None
                else torch.zeros((subg.edge_index.size(1), q_emb.shape[0]), dtype=q_emb.dtype),
                num_nodes=subg.num_nodes,
            )

        torch.save(data, graph_file)
        desc_file.write_text(desc, encoding="utf-8")

    print(f"Step 3 complete: cached retrieved graphs saved to {cached_graph_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess QA-GNN MedQA-USMLE subgraphs for GRAG.")
    parser.add_argument("--qagnn_data_dir", type=str, default=None, help="Path to qagnn/data containing medqa_usmle/ and ddb/")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_PATH)
    parser.add_argument("--mode", type=str, default="both", choices=["full", "2hop", "both"])
    parser.add_argument("--limit_per_split", type=int, default=None, help="Optional cap per split for smoke tests")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--topk_entity", type=int, default=10)
    args = parser.parse_args()

    step_one(args.qagnn_data_dir, args.out_dir, args.limit_per_split)
    step_two(args.out_dir)
    if args.mode in ("2hop", "both"):
        step_three_retrieve(args.out_dir, topk=args.topk, k=args.k, topk_entity=args.topk_entity)
