"""Observed MedQA diagnostics, not a certificate of biomedical reasoning quality."""

from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import pickle

import networkx as nx
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def distribution(values):
    values = np.asarray(list(values), dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Statistics require non-empty, finite observations.")
    return {
        "min": float(values.min()), "median": float(np.median(values)),
        "mean": float(values.mean()), "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def graph_topology(num_nodes, pairs):
    if num_nodes < 1:
        raise ValueError("Cannot summarize an empty graph.")
    pairs = [tuple(pair) for pair in pairs]
    if any(u < 0 or v < 0 or u >= num_nodes or v >= num_nodes for u, v in pairs):
        raise ValueError("Graph edge endpoint is outside its node table.")
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from((u, v) for u, v in pairs if u != v)
    components = list(nx.connected_components(graph))
    return {
        "nodes": num_nodes, "edges": len(pairs),
        "weak_components": len(components),
        "isolated_nodes": nx.number_of_isolates(graph),
        "largest_component_fraction": max(map(len, components)) / num_nodes,
        "self_loop_edges": sum(u == v for u, v in pairs),
        "extra_parallel_edges": len(pairs) - len(set(pairs)),
    }


def union_statistics(path, source="raw"):
    """Measure unions before loading an encoder; raw input scans every source question."""
    from src.dataset.preprocess.medqa_usmle import (
        _decode_unioned_question_graph, resolve_qagnn_data_dir,
    )

    path = Path(path)
    rows = []

    def append_row(split, index, nodes, edges, choice_nodes=None):
        sizes = graph_topology(len(nodes), zip(edges.src.tolist(), edges.dst.tolist()))
        n, e = sizes["nodes"], sizes["edges"]
        active_edges = e if e else n
        row = {
            "split": split, "source_row": index, **sizes,
            "description_characters": len(nodes.to_csv(index=False) + "\n" + edges.to_csv(index=False)),
            "estimated_fp32_graph_bytes": 2 * (n + active_edges) * 1024 * 4 + 2 * active_edges * 8,
        }
        if choice_nodes is not None:
            row["sum_choice_nodes_before_union"] = choice_nodes
            row["node_deduplication_fraction"] = 1 - n / choice_nodes
        rows.append(row)

    if source == "raw":
        path = resolve_qagnn_data_dir(str(path))
        vocab = (path / "ddb/vocab.txt").read_text().splitlines()
        for original, split in (("train", "train"), ("dev", "val"), ("test", "test")):
            with (path / f"medqa_usmle/statement/{original}.statement.jsonl").open() as handle:
                count = sum(1 for line in handle if line.strip())
            with (path / f"medqa_usmle/graph/{original}.graph.adj.pk").open("rb") as handle:
                entries = pickle.load(handle)
            if not count or len(entries) != count * 4:
                raise ValueError(f"Invalid MedQA {split} statement/choice-graph alignment.")
            for index in tqdm(range(count), desc=f"Raw union sizes: {split}"):
                choices = entries[4 * index:4 * index + 4]
                nodes, edges = _decode_unioned_question_graph(choices, vocab)
                append_row(split, index, nodes, edges, sum(len(entry["concepts"]) for entry in choices))
            del entries
        scope = "all raw questions, including when SMOKE_TEST=True"
    elif source == "prepared":
        with (path / "questions.jsonl").open() as handle:
            records = [json.loads(line) for line in handle]
        for record in tqdm(records, desc="Cached union sizes"):
            index = record["id"]
            append_row(
                record["split"], index, pd.read_csv(path / f"nodes/{index}.csv"),
                pd.read_csv(path / f"edges/{index}.csv"),
            )
        scope = "all cached questions; a smoke snapshot cannot establish full-dataset sizes"
    else:
        raise ValueError("Union size source must be 'raw' or 'prepared'.")
    frame = pd.DataFrame(rows)
    if frame.empty or set(frame.split) != {"train", "val", "test"}:
        raise ValueError("Union statistics require all three non-empty splits.")
    measures = [name for name in frame.columns if name not in ("split", "source_row")]
    summary = {
        split: {
            "count": len(group),
            "estimated_fp32_graph_bytes_total": int(group.estimated_fp32_graph_bytes.sum()),
            "distributions": {name: distribution(group[name]) for name in measures},
        }
        for split, group in frame.groupby("split", sort=False)
    }
    return {
        "source": source, "scope": scope, "splits": summary,
        "interpretation": {
            "size": "One deduplicated union per question, not one union across the dataset.",
            "edges": "Directed relation triples before synthetic fallback self-loops.",
            "memory": "Estimated 1024-D FP32 node/edge/question features and int64 edges; not activation/optimizer memory or peak VRAM.",
            "decision": "No automatic size threshold. Inspect train/validation size and token tails; 2hop may repeat overlapping ego-graphs rather than shrink the input.",
        },
    }, frame


def validate_graph(graph, dimension):
    n = graph.num_nodes
    if not isinstance(n, int) or n < 1:
        raise ValueError("Graph must have at least one node.")
    edge_index = graph.edge_index
    if (edge_index is None or edge_index.ndim != 2 or edge_index.shape[0] != 2
            or edge_index.dtype != torch.long):
        raise ValueError("Graph edge_index must be a 2-by-E long tensor.")
    if edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= n):
        raise ValueError("Graph edge endpoint is outside the feature matrix.")
    e = edge_index.shape[1]
    tensors = {
        "x": (n, dimension), "edge_attr": (e, dimension),
        "question_node": (n, dimension), "question_edge": (e, dimension),
    }
    tensor_bytes = edge_index.numel() * edge_index.element_size()
    for name, shape in tensors.items():
        tensor = getattr(graph, name, None)
        if tensor is None or tuple(tensor.shape) != shape:
            raise ValueError(f"Graph {name} must have shape {shape}.")
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError(f"Graph {name} must contain finite floating-point values.")
        tensor_bytes += tensor.numel() * tensor.element_size()
    return tensor_bytes


def dataset_statistics(dataset, splits, dimension=1024):
    """Scan all selected samples, retaining scalar rows rather than graph tensors."""
    split_names = ("train", "val", "test")
    if set(splits) != set(split_names) or any(not splits[name] for name in split_names):
        raise ValueError("Statistics require non-empty train, val, and test splits.")
    selected = [i for name in split_names for i in splits[name]]
    if (len(selected) != len(set(selected))
            or any(i < 0 or i >= len(dataset) for i in selected)):
        raise ValueError("Statistics split indices must be disjoint and in range.")
    rows = []
    label_counts = {name: Counter() for name in split_names}
    relation_counts = {name: Counter() for name in split_names}
    content = defaultdict(list)
    stems = defaultdict(set)
    for split in split_names:
        for i in tqdm(splits[split], desc=f"Statistics: {split}"):
            record = dataset.records[i]
            choices = record["choices"]
            if [choice["label"] for choice in choices] != list("ABCD") or record["answerKey"] not in list("ABCD"):
                raise ValueError(f"Invalid MedQA choices/label at sample {i}.")
            label_counts[split][record["answerKey"]] += 1
            normalized_stem = " ".join(record["stem"].casefold().split())
            normalized_choices = [" ".join(choice["text"].casefold().split()) for choice in choices]
            identity = (normalized_stem, *normalized_choices)
            content[identity].append((split, record["answerKey"]))
            stems[normalized_stem].add(split)
            nodes = pd.read_csv(dataset.path / "nodes" / f"{i}.csv")
            edges = pd.read_csv(dataset.path / "edges" / f"{i}.csv")
            if nodes.node_id.tolist() != list(range(len(nodes))):
                raise ValueError(f"Node table IDs are not contiguous at sample {i}.")
            source = graph_topology(len(nodes), zip(edges.src.tolist(), edges.dst.tolist()))
            relation_counts[split].update(edges.edge_attr.astype(str))
            item = dataset[i]
            graph = item["graph"]
            tensor_bytes = validate_graph(graph, dimension)
            active = graph_topology(graph.num_nodes, graph.edge_index.t().tolist())
            row = {
                "id": i, "split": split, "label": record["answerKey"],
                "stem_words": len(record["stem"].split()),
                "question_words": len(item["question"].split()),
                "description_characters": len(item["desc"]), "graph_tensor_bytes": tensor_bytes,
                "source_edgeless": source["edges"] == 0,
            }
            row.update({f"source_{name}": value for name, value in source.items()})
            row.update({f"active_{name}": value for name, value in active.items()})
            rows.append(row)
    per_sample = pd.DataFrame(rows)
    numeric = [name for name in per_sample.columns if name not in ("id", "split", "label", "source_edgeless")]
    majority_label = max("ABCD", key=lambda label: label_counts["train"][label])
    summary = {}
    for split in split_names:
        group = per_sample[per_sample.split == split]
        summary[split] = {
            "count": len(group),
            "labels": {label: label_counts[split][label] for label in "ABCD"},
            "uniform_random_expected_accuracy": 0.25,
            "train_majority_label": majority_label,
            "train_majority_accuracy": label_counts[split][majority_label] / len(group),
            "source_edgeless_graphs": int(group.source_edgeless.sum()),
            "source_disconnected_graphs": int((group.source_weak_components > 1).sum()),
            "active_graph_tensor_bytes_total": int(group.graph_tensor_bytes.sum()),
            "distributions": {name: distribution(group[name]) for name in numeric},
        }
    overlaps = {}
    for left, right in combinations(split_names, 2):
        exact = [entries for entries in content.values()
                 if left in {split for split, _ in entries} and right in {split for split, _ in entries}]
        overlaps[f"{left}:{right}"] = {
            "normalized_stems": sum(left in present and right in present for present in stems.values()),
            "normalized_stem_and_ordered_choices": len(exact),
        }
    duplicates = {
        split: sum(max(0, sum(name == split for name, _ in entries) - 1) for entries in content.values())
        for split in split_names
    }
    conflicts = sum(len({label for _, label in entries}) > 1 for entries in content.values())
    warnings = []
    if any(item["normalized_stems"] for item in overlaps.values()):
        warnings.append("Normalized question stems overlap across splits. Review duplicates; official splits were not modified.")
    if conflicts:
        warnings.append("Identical normalized questions/ordered choices have conflicting labels.")
    if any(item["source_edgeless_graphs"] for item in summary.values()):
        warnings.append("Some source graphs have no relations; active tensors may contain synthetic self-loops only.")
    if any(item["source_disconnected_graphs"] for item in summary.values()):
        warnings.append("Some source graphs are disconnected; this does not prove that a reasoning path exists.")
    return {
        "scope": "all selected rows; smoke is a prefix subset, not a full-dataset audit",
        "graph_mode": dataset.mode, "embedding_dimension_checked": dimension,
        "splits": summary,
        "source_relation_counts": {name: dict(sorted(counts.items())) for name, counts in relation_counts.items()},
        "within_split_duplicate_rows": duplicates, "cross_split_overlap": overlaps,
        "conflicting_label_question_groups": conflicts, "warnings": warnings,
        "interpretation": {
            "components": "Weak connectivity; edge direction and multiplicity ignored only for connectivity.",
            "source_edges": "CSV biomedical triples; excludes synthetic fallback self-loops.",
            "active_edges": "Actual model input, including self-loops and any duplicated retrieval neighborhoods.",
            "memory": "Stored graph tensor bytes, not GPU peak or total training memory. Training materializes all splits.",
            "duplicates": "Case/whitespace-normalized stem and ordered choices; original IDs are not global IDs.",
            "not_measured": "Medical correctness, reasoning-path sufficiency, entity-linking recall, choice grounding masks, LM pretraining contamination.",
        },
    }, per_sample


def token_statistics(dataset, splits, tokenizer, *, max_description_tokens, max_answer_tokens,
                     context_tokens, encoder_tokenizer=None):
    if min(max_description_tokens, max_answer_tokens, context_tokens) < 1:
        raise ValueError("Token budgets must be positive.")
    special = sum(len(tokenizer.encode(text, add_special_tokens=False))
                  for text in ("<s>[INST]", "[/INST]", "</s>")) + 1
    report, rows = {}, []
    for split, ids in splits.items():
        if not ids:
            raise ValueError(f"Cannot summarize an empty token split: {split}")
        for i in tqdm(ids, desc=f"Token statistics: {split}"):
            item = dataset[i]
            lengths = {name: len(tokenizer.encode(item[field], add_special_tokens=False))
                       for name, field in (("description", "desc"), ("question", "question"), ("target", "label"))}
            used = min(lengths["description"], max_description_tokens)
            sequence = used + lengths["question"] + special + max(lengths["target"], max_answer_tokens)
            row = {
                "id": i, "split": split, **lengths, "description_used": used,
                "description_truncated": lengths["description"] > used,
                "description_retained_fraction": used / max(1, lengths["description"]),
                "sequence_with_generation": sequence,
                "context_overflow": sequence > context_tokens,
                "target_overflow": lengths["target"] > max_answer_tokens,
            }
            if encoder_tokenizer is not None:
                encoder_length = len(encoder_tokenizer.encode(item["question"], add_special_tokens=True))
                row["encoder_question_tokens"] = encoder_length
                row["encoder_question_truncated"] = encoder_length > encoder_tokenizer.model_max_length
            rows.append(row)
        group = [row for row in rows if row["split"] == split]
        metrics = ["description", "question", "target", "description_retained_fraction", "sequence_with_generation"]
        counts = ["description_truncated", "context_overflow", "target_overflow"]
        if encoder_tokenizer is not None:
            metrics.append("encoder_question_tokens")
            counts.append("encoder_question_truncated")
        report[split] = {
            "count": len(group), **{name: sum(row[name] for row in group) for name in counts},
            "max_sequence_with_generation": max(row["sequence_with_generation"] for row in group),
            "distributions": {name: distribution(row[name] for row in group) for name in metrics},
        }
    return report, pd.DataFrame(rows)
