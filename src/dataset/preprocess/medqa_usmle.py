from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from src.utils.medqa_notebook import checksum

DEFAULT_PATH = "dataset/medqa_usmle"
PIPELINE_VERSION = 3
GRAPH_STORAGE_FORMAT = "compact-fp16"
EXPECTED_SPLITS = {"train": 10178, "val": 1272, "test": 1273}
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
    """Resolve the MedQA-USMLE bundle in QA-GNN format containing medqa_usmle/ and ddb/."""
    candidates = []
    if qagnn_data_dir:
        candidates.append(Path(qagnn_data_dir))
        candidates.append(Path(qagnn_data_dir) / "data_preprocessed_biomed")
        candidates.append(Path(qagnn_data_dir) / "data")
    else:
        candidates.extend([
            Path(DEFAULT_PATH) / "raw",
            Path("../qagnn/data"),
            Path("data"),
        ])
    for cand in candidates:
        if (cand / "medqa_usmle").is_dir() and (cand / "ddb").is_dir():
            return cand
    raise FileNotFoundError(
        "Could not locate MedQA-USMLE data directory containing 'medqa_usmle/' and 'ddb/'. "
        "Pass --medqa_data_dir pointing to the extracted biomedical bundle."
    )


def format_medqa_question(stem: str, choices: list[dict]) -> str:
    """Format a 4-option MedQA-USMLE clinical vignette into a deterministic prompt."""
    if not isinstance(stem, str) or not stem.strip():
        raise ValueError("MedQA question stem must be non-empty text.")
    if [c["label"] for c in choices] != list("ABCD") or any(
        not isinstance(c["text"], str) or not c["text"].strip() for c in choices
    ):
        raise ValueError("MedQA requires four non-empty choices in A, B, C, D order.")
    options_block = "\n".join(f"{c['label']}. {c['text']}" for c in choices)
    return (
        f"Question: {stem}\n"
        f"Options:\n{options_block}\n\n"
        "Based on the medical knowledge graph and clinical vignette, choose the single best option "
        "(A, B, C, or D). Answer with only the option letter.\n\nAnswer:"
    )


def _decode_unioned_question_graph(choice_entries: list[dict], vocab: list[str]):
    """Union the 4 MedQA-USMLE per-choice subgraphs into one deduplicated question graph."""
    n_rel = len(DDB_RELATIONS)
    global_nodes: list[int] = []
    seen_nodes: set[int] = set()
    seen_edges: set[tuple[int, int, int]] = set()
    raw_edges: list[tuple[int, int, int]] = []

    for entry in choice_entries:
        concepts = [int(c) for c in entry["concepts"]]
        if any(gid < 0 or gid >= len(vocab) for gid in concepts):
            raise ValueError("MedQA-USMLE graph concept ID is outside the DDB vocabulary.")
        for gid in concepts:
            if gid not in seen_nodes:
                seen_nodes.add(gid)
                global_nodes.append(gid)

        n_local = len(concepts)
        coo = entry["adj"].tocoo()
        if coo.shape != (n_rel * n_local, n_local):
            raise ValueError(f"Invalid MedQA-USMLE graph adjacency shape: {coo.shape}.")
        if n_local == 0:
            continue
        for r, c, value in zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()):
            if value == 0:
                continue
            rel_id = r // n_local
            u_global = concepts[r % n_local]
            v_global = concepts[c]
            key = (u_global, rel_id, v_global)
            if key not in seen_edges:
                seen_edges.add(key)
                raw_edges.append(key)

    if not global_nodes:
        raise ValueError("All four MedQA-USMLE choice graphs are empty; cannot train a graph encoder.")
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


def source_config(data_root, limit_per_split, mode, embedding_batch_size, topk, k, topk_entity,
                  embedding_revision="main"):
    if limit_per_split is not None and limit_per_split < 1:
        raise ValueError("limit_per_split must be positive.")
    if min(embedding_batch_size, topk, k, topk_entity) < 1:
        raise ValueError("Embedding and retrieval parameters must be positive.")
    paths = ["ddb/vocab.txt"] + [
        f"medqa_usmle/{folder}/{split}.{suffix}"
        for split in ("train", "dev", "test")
        for folder, suffix in (("statement", "statement.jsonl"), ("graph", "graph.adj.pk"))
    ]
    return {
        "pipeline_version": PIPELINE_VERSION, "graph_storage_format": GRAPH_STORAGE_FORMAT,
        "mode": mode,
        "limit_per_split": limit_per_split, "embedding_model": "sentence-transformers/all-roberta-large-v1",
        "embedding_revision": embedding_revision,
        "embedding_batch_size": embedding_batch_size, "topk": topk, "k": k,
        "topk_entity": topk_entity,
        "source_sha256": {name: checksum(data_root / name) for name in paths},
    }


def validate_prepared(out_dir, config=None, verify_checksums=True):
    out_path = Path(out_dir)
    metadata = json.loads((out_path / "prepared.json").read_text())
    if metadata["config"]["pipeline_version"] != PIPELINE_VERSION:
        raise ValueError("Obsolete MedQA cache; use a fresh output directory.")
    if metadata["config"].get("graph_storage_format") != GRAPH_STORAGE_FORMAT:
        raise ValueError("Incompatible MedQA graph storage format; use a fresh output directory.")
    if config is not None and metadata["config"] != config:
        raise ValueError("MedQA preprocessing configuration/source changed; use a fresh output directory.")
    records = [json.loads(line) for line in (out_path / "questions.jsonl").read_text().splitlines()]
    if len(records) != sum(metadata["counts"].values()) or not records:
        raise ValueError("MedQA record count does not match the completed cache.")
    all_ids = []
    for split in ("train", "val", "test"):
        ids = [int(line) for line in (out_path / "split" / f"{split}_indices.txt").read_text().splitlines()]
        if len(ids) != metadata["counts"][split] or not ids:
            raise ValueError(f"Incomplete MedQA {split} split.")
        if any(i < 0 or i >= len(records) or records[i]["split"] != split for i in ids):
            raise ValueError(f"Invalid MedQA {split} split indices.")
        all_ids.extend(ids)
    if sorted(all_ids) != list(range(len(records))):
        raise ValueError("MedQA splits must be disjoint and cover all records.")
    expected = {"questions.jsonl", "q_embs.pt"}
    expected.update(f"split/{split}_indices.txt" for split in ("train", "val", "test"))
    folders = [("nodes", "csv"), ("edges", "csv"), ("graphs", "pt")]
    if metadata["config"]["mode"] in ("2hop", "both"):
        folders += [("cached_graphs", "pt"), ("cached_desc", "txt")]
    for folder, suffix in folders:
        names = {f"{i}.{suffix}" for i in range(len(records))}
        if {p.name for p in (out_path / folder).glob(f"*.{suffix}")} != names:
            raise ValueError(f"Incomplete or stale MedQA {folder} cache.")
        expected.update(f"{folder}/{name}" for name in names)
    if set(metadata["files"]) != expected:
        raise ValueError("MedQA manifest does not describe every required artifact.")
    for name, digest in metadata["files"].items():
        path = out_path / name
        if not path.is_file() or (verify_checksums and checksum(path) != digest):
            raise ValueError(f"Missing or changed MedQA artifact: {name}")
    return metadata


def step_one(qagnn_data_dir: str | None = None, out_dir: str = DEFAULT_PATH, limit_per_split: int | None = None):
    """Convert MedQA-USMLE statements and upstream .adj.pk subgraphs to GRAG CSVs and splits."""
    data_root = resolve_qagnn_data_dir(qagnn_data_dir)
    if limit_per_split is not None and limit_per_split < 1:
        raise ValueError("limit_per_split must be positive.")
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
        if not n_questions:
            raise ValueError(f"Empty MedQA source split: {stmt_file}")
        if len(adj_list) != n_questions * 4:
            raise ValueError(f"Expected {n_questions * 4} choice graphs in {adj_file}, got {len(adj_list)}.")

        if limit_per_split is not None:
            n_questions = min(n_questions, limit_per_split)

        for i in tqdm(range(n_questions), desc=f"Converting {src_split}"):
            stmt = stmts[i]
            stem = stmt["question"]["stem"]
            choices = stmt["question"]["choices"]
            prompt = format_medqa_question(stem, choices)
            if stmt["answerKey"] not in "ABCD" or len(stmt["answerKey"]) != 1:
                raise ValueError(f"Invalid answerKey in {src_split} question {i}.")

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


def _to_compact_disk_graph(graph):
    """Strip redundant per-node/per-edge q_emb copies and downcast to fp16 for disk storage."""
    from torch_geometric.data import Data

    edge_attr = graph.edge_attr.to(torch.float16) if getattr(graph, "edge_attr", None) is not None else None
    return Data(
        x=graph.x.to(torch.float16),
        edge_index=graph.edge_index,
        edge_attr=edge_attr,
        num_nodes=graph.num_nodes,
    )


def step_two(out_dir: str = DEFAULT_PATH, model_name: str = "sbert", embedding_batch_size: int = 32,
             embedding_revision: str = "main"):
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

    model_kwargs = {"revision": embedding_revision} if model_name == "sbert" else {}
    model, tokenizer, device = load_model[model_name](**model_kwargs)
    text2embedding = load_text2embedding[model_name]
    embedding_kwargs = {"batch_size": embedding_batch_size} if model_name == "sbert" else {}

    def encode(texts):
        result = text2embedding(model, tokenizer, device, texts, **embedding_kwargs)
        if result.ndim != 2 or result.shape[0] != len(texts) or not torch.isfinite(result).all():
            raise ValueError("Embedding failed: incorrect shape or non-finite values.")
        return result

    print(f"Encoding {len(records)} MedQA questions...")
    q_embs = encode([r["question_text"] for r in records])
    torch.save(q_embs, out_path / "q_embs.pt")

    print(f"Encoding {len(unique_nodes)} unique biomedical node texts and {len(DDB_RELATIONS)} relations...")
    node_embs_tensor = encode(unique_nodes)
    rel_embs_tensor = encode(DDB_RELATIONS)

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
        torch.save(_to_compact_disk_graph(pyg_graph), out_path / "graphs" / f"{i}.pt")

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
        graph.x = graph.x.float()
        if getattr(graph, "edge_attr", None) is not None:
            graph.edge_attr = graph.edge_attr.float()
        nodes = pd.read_csv(out_path / "nodes" / f"{index}.csv")
        edges = pd.read_csv(out_path / "edges" / f"{index}.csv")
        q_emb = q_embs[index].float()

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

        torch.save(_to_compact_disk_graph(data), graph_file)
        desc_file.write_text(desc, encoding="utf-8")

    print(f"Step 3 complete: cached retrieved graphs saved to {cached_graph_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess MedQA-USMLE subgraphs for GRAG.")
    parser.add_argument("--medqa_data_dir", "--qagnn_data_dir", dest="medqa_data_dir",
                        type=str, default=None,
                        help="Path to the extracted MedQA-USMLE bundle containing medqa_usmle/ and ddb/")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_PATH)
    parser.add_argument("--mode", type=str, default="both", choices=["full", "2hop", "both"])
    parser.add_argument("--limit_per_split", type=int, default=None, help="Optional cap per split for smoke tests")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--topk_entity", type=int, default=10)
    parser.add_argument("--embedding_batch_size", type=int, default=32)
    parser.add_argument("--embedding_revision", type=str, default="main")
    args = parser.parse_args()

    data_root = resolve_qagnn_data_dir(args.medqa_data_dir)
    config = source_config(data_root, args.limit_per_split, args.mode, args.embedding_batch_size,
                           args.topk, args.k, args.topk_entity, args.embedding_revision)
    out_path = Path(args.out_dir)
    if (out_path / "prepared.json").exists():
        print("Validated existing cache:", validate_prepared(out_path, config)["counts"])
        raise SystemExit(0)
    if out_path.exists() and any(out_path.iterdir()):
        raise ValueError("Incomplete/legacy MedQA cache; choose a fresh --out_dir instead of overwriting it.")
    step_one(args.medqa_data_dir, args.out_dir, args.limit_per_split)
    records = [json.loads(line) for line in (out_path / "questions.jsonl").read_text().splitlines()]
    counts = {split: sum(r["split"] == split for r in records) for split in ("train", "val", "test")}
    if args.limit_per_split is None and counts != EXPECTED_SPLITS:
        raise ValueError(f"Expected the official MedQA-USMLE split counts {EXPECTED_SPLITS}, got {counts}.")
    step_two(args.out_dir, embedding_batch_size=args.embedding_batch_size,
             embedding_revision=args.embedding_revision)
    if args.mode in ("2hop", "both"):
        step_three_retrieve(args.out_dir, topk=args.topk, k=args.k, topk_entity=args.topk_entity)
    folders = ["nodes", "edges", "graphs", "split"]
    if args.mode in ("2hop", "both"):
        folders += ["cached_graphs", "cached_desc"]
    files = [out_path / "questions.jsonl", out_path / "q_embs.pt"]
    files += [p for folder in folders for p in sorted((out_path / folder).iterdir()) if p.is_file()]
    metadata = {"config": config, "counts": counts,
                "files": {p.relative_to(out_path).as_posix(): checksum(p) for p in files}}
    temporary = out_path / "prepared.json.tmp"
    temporary.write_text(json.dumps(metadata, sort_keys=True, indent=2))
    os.replace(temporary, out_path / "prepared.json")
    print("Completed cache:", validate_prepared(out_path)["counts"])
