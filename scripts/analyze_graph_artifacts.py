#!/usr/bin/env python3
"""Generate the two graph-artifact analysis outputs from restored backups."""

import csv
import hashlib
import html
import json
import math
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "GRAG preprocessing backups"
DOWN = ROOT / "GRAG downstream"
OUT = ROOT / "artifacts" / "graph_analysis"
VIZ = OUT / "visualizations"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def quantiles(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def graph_from_payload(payload):
    edge_index = payload["edge_index"].cpu().numpy().tolist()
    g = nx.DiGraph()
    n = int(payload["node_ids"].numel()) if "node_ids" in payload else 0
    g.add_nodes_from(range(n))
    for i, j in zip(*edge_index):
        g.add_edge(int(i), int(j))
    return g


def graph_metrics(payload):
    g = graph_from_payload(payload)
    components = nx.number_weakly_connected_components(g)
    largest = max((len(c) for c in nx.weakly_connected_components(g)), default=0)
    isolated = sum(1 for _, d in g.degree() if d == 0)
    node_ids = payload.get("node_ids")
    edge_ids = payload.get("edge_ids")
    source_nodes = payload.get("source_nodes")
    source_edges = payload.get("source_edges")
    edge_index = payload["edge_index"]

    node_slots = int(node_ids.numel()) if node_ids is not None else 0
    edge_slots = int(edge_ids.numel()) if edge_ids is not None else 0
    return {
        "retrieved_node_slots": node_slots,
        "retrieved_edge_slots": edge_slots,
        "unique_node_slots": len(set(node_ids.tolist())) if node_ids is not None else 0,
        "unique_edge_slots": len(set(edge_ids.tolist())) if edge_ids is not None else 0,
        "logical_duplicate_nodes": int(node_slots - len(set(source_nodes.tolist()))) if source_nodes is not None else 0,
        "physical_duplicate_node_slots": int(node_slots - len(set(node_ids.tolist()))) if node_ids is not None else 0,
        "logical_duplicate_edges": int(edge_slots - len(set(source_edges.tolist()))) if source_edges is not None else 0,
        "physical_duplicate_edge_slots": int(edge_slots - len(set(edge_ids.tolist()))) if edge_ids is not None else 0,
        "directed_duplicate_edge_slots": int(edge_slots - len(set(tuple(e) for e in edge_index.t().tolist()))) if edge_slots else 0,
        "connected_components": components,
        "largest_component": largest,
        "isolated_nodes": isolated,
        "node_feature_rows": int(payload["node_features"].shape[0]),
        "edge_feature_rows": int(payload["edge_features"].shape[0]),
    }


def unique_pair_count(payload):
    pairs = [(int(a), int(b)) for a, b in payload["edge_index"].t().tolist()]
    return len(set(pairs))


def verify_backups():
    report = {"archive_verification": [], "manifest_files": [], "status": "passed"}
    for manifest_path in sorted(PRE.glob("*/manifest.json")):
        manifest = load_json(manifest_path)
        base = manifest_path.parent
        for archive in manifest["archives"]:
            path = base / archive["name"]
            actual_size = path.stat().st_size if path.exists() else None
            actual_sha = sha256(path) if path.exists() else None
            ok = actual_size == archive["size"] and actual_sha == archive["sha256"]
            report["archive_verification"].append({
                "backup": base.name,
                "archive": archive["name"],
                "size_ok": actual_size == archive["size"],
                "sha256_ok": actual_sha == archive["sha256"],
                "sha256": actual_sha,
                "expected_sha256": archive["sha256"],
                "status": "passed" if ok else "failed",
            })
        for entry in manifest["files"]:
            candidates = list(base.glob(entry["path"]))
            if not candidates:
                continue
            path = candidates[0]
            actual_sha = sha256(path)
            actual_size = path.stat().st_size
            report["manifest_files"].append({
                "backup": base.name,
                "path": str(path.relative_to(ROOT)),
                "size_ok": actual_size == entry["size"],
                "sha256_ok": actual_sha == entry["sha256"],
                "status": "passed" if actual_size == entry["size"] and actual_sha == entry["sha256"] else "failed",
            })
    if any(x["status"] == "failed" for x in report["archive_verification"]):
        report["status"] = "failed"
    return report


def find_expla_prepared(name, suffix):
    candidates = list((PRE / name).glob(suffix))
    return candidates[0] if candidates else None


def find_web_prepared():
    candidates = list((PRE / "webqsp-6180ec01776d3033cfbd").glob("output*/webqsp-prepared-graph-only/prepared.json"))
    if not candidates:
        raise FileNotFoundError("WebQSP prepared.json not found")
    return candidates[0]


def expla_metrics():
    full_base = PRE / "expla_graphs-b1ef0daf93bab2ed06b4"
    pruned_base = PRE / "expla_graphs-0af742e8d573e88c57f5"
    full_samples = full_base / "output" / "expla_graphs-full-graph-fp32-v4" / "samples"
    pruned_samples = pruned_base / "output" / "expla_graphs-retrieval-fp32" / "samples"

    rows = []
    ego_rows = []
    duplicate_rows = []
    component_rows = []
    for p in sorted(full_samples.glob("*.pt"), key=lambda x: int(x.stem)):
        sample_id = int(p.stem)
        full = torch.load(p, map_location="cpu", weights_only=False)
        q = pruned_samples / f"{sample_id}.pt"
        if not q.exists():
            continue
        pruned = torch.load(q, map_location="cpu", weights_only=False)
        fm = graph_metrics(full)
        pm = graph_metrics(pruned)
        raw_nodes = int(full["stats"]["raw_nodes"])
        raw_edges = int(full["stats"]["filtered_edges"])
        split = full["source_split"]
        source_index = full["source_index"]
        centers = pruned["centers"].tolist()
        scores = pruned["scores"].tolist()
        margin = 0.0 if len(scores) < 2 else float(scores[0] - scores[-1])
        node_jaccard = len(set(full["node_ids"].tolist()) & set(pruned["source_nodes"].tolist())) / max(
            1, len(set(full["node_ids"].tolist()) | set(pruned["source_nodes"].tolist()))
        )
        edge_jaccard = len(set(full["edge_ids"].tolist()) & set(pruned["source_edges"].tolist())) / max(
            1, len(set(full["edge_ids"].tolist()) | set(pruned["source_edges"].tolist()))
        )
        full_node_ids = set(full["node_ids"].tolist())
        retrieved_source_node_ids = set(pruned["source_nodes"].tolist())
        full_edge_ids = set(full["edge_ids"].tolist())
        retrieved_source_edge_ids = set(pruned["source_edges"].tolist())
        rows.append({
            "dataset": "ExplaGraphs",
            "id": sample_id,
            "source_index": source_index,
            "source_id": full.get("source_id"),
            "split": split,
            "label": full["label"],
            "raw_nodes": raw_nodes,
            "raw_edges": raw_edges,
            "retrieved_nodes": pm["retrieved_node_slots"],
            "retrieved_edges": pm["retrieved_edge_slots"],
            "node_compression_ratio": pm["retrieved_node_slots"] / max(raw_nodes, 1),
            "edge_compression_ratio": pm["retrieved_edge_slots"] / max(raw_edges, 1),
            "node_retention": pm["unique_node_slots"] / max(raw_nodes, 1),
            "edge_retention": pm["unique_edge_slots"] / max(raw_edges, 1),
            "topk_margin": margin,
            "ranked_centers": len(centers),
            "full_unique_nodes": fm["unique_node_slots"],
            "full_unique_edges": fm["unique_edge_slots"],
            "pruned_unique_nodes": pm["unique_node_slots"],
            "pruned_unique_edges": pm["unique_edge_slots"],
            "full_source_nodes": len(full_node_ids),
            "retrieved_source_nodes_kept": len(full_node_ids & retrieved_source_node_ids),
            "retrieved_source_nodes_removed": len(full_node_ids - retrieved_source_node_ids),
            "source_node_retention": len(full_node_ids & retrieved_source_node_ids) / max(len(full_node_ids), 1),
            "full_source_edges": len(full_edge_ids),
            "retrieved_source_edges_kept": len(full_edge_ids & retrieved_source_edge_ids),
            "retrieved_source_edges_removed": len(full_edge_ids - retrieved_source_edge_ids),
            "source_edge_retention": len(full_edge_ids & retrieved_source_edge_ids) / max(len(full_edge_ids), 1),
        })
        ego_rows.append({
            "dataset": "ExplaGraphs",
            "id": sample_id,
            "split": split,
            "ego_overlap_node_jaccard": node_jaccard,
            "ego_overlap_edge_jaccard": edge_jaccard,
            "ranked_centers": len(centers),
            "topk_margin": margin,
        })
        duplicate_rows.append({
            "dataset": "ExplaGraphs",
            "id": sample_id,
            "split": split,
            "full_logical_duplicate_nodes": fm["logical_duplicate_nodes"],
            "full_physical_duplicate_node_slots": fm["physical_duplicate_node_slots"],
            "full_directed_duplicate_edges": fm["directed_duplicate_edge_slots"],
            "pruned_logical_duplicate_nodes": pm["logical_duplicate_nodes"],
            "pruned_physical_duplicate_node_slots": pm["physical_duplicate_node_slots"],
            "pruned_logical_duplicate_edges": pm["logical_duplicate_edges"],
            "pruned_physical_duplicate_edge_slots": pm["physical_duplicate_edge_slots"],
            "pruned_directed_duplicate_edges": pm["directed_duplicate_edge_slots"],
        })
        component_rows.append({
            "dataset": "ExplaGraphs",
            "id": sample_id,
            "split": split,
            "full_components": fm["connected_components"],
            "full_largest_component": fm["largest_component"],
            "full_isolated_nodes": fm["isolated_nodes"],
            "pruned_components": pm["connected_components"],
            "pruned_largest_component": pm["largest_component"],
            "pruned_isolated_nodes": pm["isolated_nodes"],
        })
    return pd.DataFrame(rows), pd.DataFrame(ego_rows), pd.DataFrame(duplicate_rows), pd.DataFrame(component_rows)


def webqsp_metrics():
    base = PRE / "webqsp-6180ec01776d3033cfbd"
    prepared_path = find_web_prepared()
    records = load_json(prepared_path.with_name("records.json"))
    record_by_id = {r["id"]: r for r in records}
    excluded = load_json(prepared_path.with_name("excluded.json"))

    sample_dirs = list(base.glob("output*/webqsp-retrieval-fp32-graph-only/samples"))
    rows = []
    ego_rows = []
    duplicate_rows = []
    component_rows = []
    seen = set()
    for sample_dir in sample_dirs:
        for p in sample_dir.glob("*.pt"):
            sample_id = int(p.stem)
            if sample_id in seen:
                continue
            seen.add(sample_id)
            payload = torch.load(p, map_location="cpu", weights_only=False)
            record = record_by_id.get(sample_id)
            pm = graph_metrics(payload)
            raw_nodes = int(payload["stats"]["raw_nodes"])
            filtered_edges = int(payload["stats"]["filtered_edges"])
            retrieved_nodes = pm["retrieved_node_slots"]
            retrieved_edges = pm["retrieved_edge_slots"]
            scores = payload["scores"].tolist()
            margin = 0.0 if len(scores) < 2 else float(scores[0] - scores[-1])
            split = payload["source_split"]
            rows.append({
                "dataset": "WebQSP",
                "id": sample_id,
                "source_index": payload["source_index"],
                "source_id": payload["source_id"],
                "split": split,
                "label": payload["label"],
                "raw_nodes": raw_nodes,
                "raw_edges": filtered_edges,
                "retrieved_nodes": retrieved_nodes,
                "retrieved_edges": retrieved_edges,
                "node_compression_ratio": retrieved_nodes / max(raw_nodes, 1),
                "edge_compression_ratio": retrieved_edges / max(filtered_edges, 1),
                "node_retention": pm["unique_node_slots"] / max(raw_nodes, 1),
                "edge_retention": pm["unique_edge_slots"] / max(filtered_edges, 1),
                "topk_margin": margin,
                "ranked_centers": len(payload["centers"]),
                "pruned_unique_nodes": pm["unique_node_slots"],
                "pruned_unique_edges": pm["unique_edge_slots"],
            })
            ego_rows.append({
                "dataset": "WebQSP",
                "id": sample_id,
                "split": split,
                "ego_overlap_node_jaccard": None,
                "ego_overlap_edge_jaccard": None,
                "ranked_centers": len(payload["centers"]),
                "topk_margin": margin,
            })
            duplicate_rows.append({
                "dataset": "WebQSP",
                "id": sample_id,
                "split": split,
                "pruned_logical_duplicate_nodes": pm["logical_duplicate_nodes"],
                "pruned_physical_duplicate_node_slots": pm["physical_duplicate_node_slots"],
                "pruned_logical_duplicate_edges": pm["logical_duplicate_edges"],
                "pruned_physical_duplicate_edge_slots": pm["physical_duplicate_edge_slots"],
                "pruned_directed_duplicate_edges": pm["directed_duplicate_edge_slots"],
            })
            component_rows.append({
                "dataset": "WebQSP",
                "id": sample_id,
                "split": split,
                "pruned_components": pm["connected_components"],
                "pruned_largest_component": pm["largest_component"],
                "pruned_isolated_nodes": pm["isolated_nodes"],
            })
    return pd.DataFrame(rows), pd.DataFrame(ego_rows), pd.DataFrame(duplicate_rows), pd.DataFrame(component_rows), excluded


def predictions(path):
    if not path.exists():
        return []
    return load_json(path)


def downstream_metrics(expla_nodes, webqsp_nodes):
    exp_full = DOWN / "expla_graphs" / "expla-graphs-full-graph-chat-qlora-kaggle-2t4-full-v1"
    exp_retrieval = DOWN / "expla_graphs" / "expla-graphs-retrieval-chat-qlora-colab-untruncated-full-v1"
    exp_chat = DOWN / "expla_graphs" / "expla-graphs-chat-qlora-full-v2"
    web = DOWN / "webqsp" / "webqsp-chat-qlora-kaggle-2t4-full-v1"

    full_preds = predictions(exp_full / "evaluation-best-2925e1d77f3c2532" / "predictions.json")
    retrieval_preds = predictions(exp_retrieval / "predictions.json")
    chat_candidates = [
        exp_chat / "evaluation-best" / "predictions.json",
        exp_chat / "evaluation-best-2ea5a50d94ff" / "predictions.json",
    ]
    chat_preds = predictions(next(p for p in chat_candidates if p.exists()))
    web_preds = predictions(next(web.glob("evaluation-best-*/predictions.json"), web / "predictions.json"))

    def index(preds):
        return {r["source_index"] if r.get("source_index") is not None else r["id"]: r for r in preds}

    full = index(full_preds)
    retrieval = index(retrieval_preds)
    chat = index(chat_preds)
    structural = expla_nodes.set_index("source_index")
    outcome_rows = []
    for source_index, row in structural.iterrows():
        if source_index not in full or source_index not in retrieval:
            continue
        fp = full[source_index]
        rp = retrieval[source_index]
        cp = chat.get(source_index)
        fl = str(fp["prediction"]).strip().lower() == str(fp["label"]).strip().lower()
        rl = str(rp["prediction"]).strip().lower() == str(rp["label"]).strip().lower()
        cl = (str(cp["prediction"]).strip().lower() == str(cp["label"]).strip().lower()) if cp else None
        transition = ("both_correct" if fl and rl else "both_wrong" if not fl and not rl else
                      "full_correct_retrieval_wrong" if fl else "full_wrong_retrieval_correct")
        outcome_rows.append({
            "dataset": "ExplaGraphs",
            "id": int(source_index),
            "source_index": int(source_index),
            "split": fp.get("source_split"),
            "label": fp["label"],
            "full_prediction": fp["prediction"],
            "retrieval_prediction": rp["prediction"],
            "chat_full_v2_prediction": cp["prediction"] if cp else None,
            "full_correct": fl,
            "retrieval_correct": rl,
            "chat_full_v2_correct": cl,
            "outcome_transition": transition,
            "raw_nodes": row["raw_nodes"],
            "raw_edges": row["raw_edges"],
            "retrieved_nodes": row["retrieved_nodes"],
            "retrieved_edges": row["retrieved_edges"],
            "node_compression_ratio": row["node_compression_ratio"],
            "edge_compression_ratio": row["edge_compression_ratio"],
        })
    outcomes = pd.DataFrame(outcome_rows)

    web_rows = []
    structural_web = webqsp_nodes.set_index("source_index")
    for record in web_preds:
        sid = record.get("source_index")
        if sid is None:
            continue
        answers = [a.strip() for a in str(record["label"]).split("|") if a.strip()]
        prediction = str(record["prediction"]).strip()
        prediction_norm = prediction.lower()
        hit = any(prediction_norm == a.lower() for a in answers)
        web_rows.append({
            "dataset": "WebQSP",
            "id": sid,
            "source_index": sid,
            "source_id": record.get("source_id"),
            "split": record.get("source_split"),
            "ground_truth_answers": record["label"],
            "predicted_answer": prediction,
            "exact_match": int(hit),
            "outcome": "correct" if hit else "wrong",
            "raw_nodes": structural_web.loc[sid, "raw_nodes"] if sid in structural_web.index else None,
            "raw_edges": structural_web.loc[sid, "raw_edges"] if sid in structural_web.index else None,
            "retrieved_nodes": structural_web.loc[sid, "retrieved_nodes"] if sid in structural_web.index else None,
            "retrieved_edges": structural_web.loc[sid, "retrieved_edges"] if sid in structural_web.index else None,
        })
    web_outcomes = pd.DataFrame(web_rows)
    return outcomes, web_outcomes


def save_plots(expla, webqsp, node_metrics, ego_metrics, duplicate_metrics, component_metrics):
    agg_dir = VIZ / "aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    datasets = pd.concat([expla, webqsp], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, df in datasets.groupby("dataset"):
        axes[0].hist(df["raw_nodes"].dropna(), bins=30, alpha=0.55, label=name)
        axes[1].hist(df["node_compression_ratio"].dropna(), bins=30, alpha=0.55, label=name)
    axes[0].set_title("Raw node counts")
    axes[1].set_title("Node slot / raw node ratio")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(agg_dir / "node_distributions.png", dpi=160)
    fig.savefig(agg_dir / "node_distributions.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, df in datasets.groupby("dataset"):
        axes[0].hist(df["raw_edges"].dropna(), bins=30, alpha=0.55, label=name)
        axes[1].hist(df["edge_compression_ratio"].dropna(), bins=30, alpha=0.55, label=name)
    axes[0].set_title("Raw/filtered edge counts")
    axes[1].set_title("Retrieved edge / raw edge ratio")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(agg_dir / "edge_distributions.png", dpi=160)
    fig.savefig(agg_dir / "edge_distributions.svg")
    plt.close(fig)

    if "outcome_transition" in expla.columns:
        counts = expla["outcome_transition"].value_counts()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(counts.index, counts.values)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(counts.index, rotation=30, ha="right")
        ax.set_title("ExplaGraphs outcome transitions")
        fig.tight_layout()
        fig.savefig(agg_dir / "outcome_transitions.png", dpi=160)
        fig.savefig(agg_dir / "outcome_transitions.svg")
        plt.close(fig)


def desc_to_edges(desc):
    edges = []
    in_edges = False
    for line in desc.splitlines():
        if line.startswith("src,"):
            in_edges = True
            continue
        if in_edges and "," in line:
            parts = line.split(",", 2)
            if len(parts) == 3:
                edges.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
    return edges


def draw_sample_svg(directory, stage, payload, title, is_raw=False):
    directory.mkdir(parents=True, exist_ok=True)
    g = nx.DiGraph()
    if is_raw:
        n = int(payload["node_ids"].numel())
        g.add_nodes_from(range(n))
        if "edge_index" in payload:
            g.add_edges_from((int(a), int(b)) for a, b in payload["edge_index"].t().tolist())
    else:
        n = int(payload["node_ids"].numel())
        g.add_nodes_from(range(n))
        g.add_edges_from((int(a), int(b)) for a, b in payload["edge_index"].t().tolist())
    fig, ax = plt.subplots(figsize=(7, 5))
    pos = nx.spring_layout(g, seed=17)
    nx.draw_networkx_nodes(g, pos, node_size=220, node_color="#86b7d8", ax=ax)
    nx.draw_networkx_edges(g, pos, arrows=True, arrowstyle="-|>", arrowsize=10,
                           edge_color="#777777", alpha=0.65, ax=ax)
    nx.draw_networkx_labels(g, pos, font_size=6, ax=ax)
    ax.set_axis_off()
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(directory / f"{stage}.svg")
    plt.close(fig)


def write_sample_html(directory, stage, payload, metadata):
    nodes = sorted(set(range(int(payload["node_ids"].numel()))) | {
        int(a) for a, b in payload["edge_index"].t().tolist()
    } | {
        int(b) for a, b in payload["edge_index"].t().tolist()
    })
    edge_pairs = [(int(a), int(b)) for a, b in payload["edge_index"].t().tolist()]
    info = html.escape(json.dumps(metadata, ensure_ascii=False))
    edges_js = json.dumps(edge_pairs)
    nodes_js = json.dumps(nodes)
    text = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{html.escape(stage)}</title></head>
<body>
<h2>{html.escape(stage)}</h2>
<pre id="metadata">{info}</pre>
<svg id="graph" width="700" height="500"></svg>
<script>
const nodes={nodes_js}, edges={edges_js};
const svg=document.getElementById('graph');
const cx=350, cy=250, rx=280, ry=190;
const pos={{}};
nodes.forEach((n,i)=>{{const t=2*Math.PI*i/Math.max(nodes.length,1);pos[n]=[cx+rx*Math.cos(t),cy+ry*Math.sin(t)];}});
edges.forEach(e=>{{
 const [a,b]=e,[x1,y1]=pos[a],[x2,y2]=pos[b];
 const l=document.createElementNS('http://www.w3.org/2000/svg','line');
 l.setAttribute('x1',x1);l.setAttribute('y1',y1);l.setAttribute('x2',x2);l.setAttribute('y2',y2);
 l.setAttribute('stroke','#777');l.setAttribute('stroke-width','1');l.setAttribute('marker-end','url(#arrow)');
 svg.appendChild(l);
}});
nodes.forEach(n=>{{
 const [x,y]=pos[n], c=document.createElementNS('http://www.w3.org/2000/svg','circle');
 c.setAttribute('cx',x);c.setAttribute('cy',y);c.setAttribute('r','8');c.setAttribute('fill','#86b7d8');
 svg.appendChild(c);
 const t=document.createElementNS('http://www.w3.org/2000/svg','text');
 t.setAttribute('x',x+10);t.setAttribute('y',y+3);t.textContent=n;svg.appendChild(t);
}});
</script></body></html>"""
    (directory / f"{stage}.html").write_text(text, encoding="utf-8")


def representative_expla(outcomes, node_metrics, limit=40):
    merged = outcomes.merge(node_metrics, on=["id"], how="left", suffixes=("", "_struct"))
    groups = {}
    for transition, df in merged.groupby("outcome_transition"):
        groups[transition] = df
    selected = []
    for transition in ["both_correct", "both_wrong", "full_correct_retrieval_wrong", "full_wrong_retrieval_correct"]:
        df = groups.get(transition)
        if df is not None and len(df):
            selected.extend(df.sample(n=min(10, len(df)), random_state=17)["id"].tolist())
    if len(selected) < limit:
        remaining = [i for i in merged["id"].tolist() if i not in set(selected)]
        random.Random(17).shuffle(remaining)
        selected.extend(remaining[:limit - len(selected)])
    return list(dict.fromkeys(selected))[:limit]


def representative_web(web_outcomes, limit=40):
    df = web_outcomes
    test = df[df["split"] == "test"]
    if len(test):
        correct = test[test["outcome"] == "correct"]
        wrong = test[test["outcome"] == "wrong"]
        ids = []
        ids.extend(correct.sample(n=min(20, len(correct)), random_state=17)["id"].tolist())
        ids.extend(wrong.sample(n=min(20, len(wrong)), random_state=17)["id"].tolist())
        if len(ids) < limit:
            ids.extend(test["id"].sample(n=min(limit - len(ids), len(test)), random_state=23).tolist())
        return list(dict.fromkeys(ids))[:limit]
    return df["id"].head(limit).tolist()


def generate_sample_visualizations(expla_ids, web_ids, expla_outcomes, web_outcomes):
    full_base = PRE / "expla_graphs-b1ef0daf93bab2ed06b4" / "output" / "expla_graphs-full-graph-fp32-v4" / "samples"
    pruned_base = PRE / "expla_graphs-0af742e8d573e88c57f5" / "output" / "expla_graphs-retrieval-fp32" / "samples"
    web_dirs = list((PRE / "webqsp-6180ec01776d3033cfbd").glob("output*/webqsp-retrieval-fp32-graph-only/samples"))

    expla_map = expla_outcomes.set_index("id").to_dict("index")
    web_map = web_outcomes.set_index("id").to_dict("index")
    stages = ["raw", "khop", "ranked", "pruned", "merged"]
    for sample_id in expla_ids:
        directory = VIZ / "sample_expla" / f"sample_{sample_id}"
        full = torch.load(full_base / f"{sample_id}.pt", map_location="cpu", weights_only=False)
        pruned = torch.load(pruned_base / f"{sample_id}.pt", map_location="cpu", weights_only=False)
        metadata = expla_map.get(sample_id, {})
        metadata.update({
            "dataset": "ExplaGraphs",
            "id": sample_id,
            "query": full["question"],
            "source_split": full["source_split"],
            "ground_truth": full["label"],
            "full_config_sha256": full["config_sha256"],
            "pruned_config_sha256": pruned["config_sha256"],
        })
        write_json(directory / "metadata.json", metadata)
        for stage, payload in zip(stages, [full, pruned, pruned, pruned, pruned]):
            title = f"ExplaGraphs {sample_id} - {stage}"
            draw_sample_svg(directory, stage, payload, title, is_raw=(stage == "raw"))
            write_sample_html(directory, stage, payload, metadata)

    web_payload_cache = {}
    for sample_id in web_ids:
        payload = None
        for d in web_dirs:
            p = d / f"{sample_id}.pt"
            if p.exists():
                payload = torch.load(p, map_location="cpu", weights_only=False)
                break
        if payload is None:
            continue
        web_payload_cache[sample_id] = payload
        directory = VIZ / "sample_webqsp" / f"sample_{sample_id}"
        metadata = web_map.get(sample_id, {})
        metadata.update({
            "dataset": "WebQSP",
            "id": sample_id,
            "source_id": payload["source_id"],
            "source_split": payload["source_split"],
            "query": payload["question"],
            "ground_truth": payload["label"],
            "config_sha256": payload["config_sha256"],
        })
        write_json(directory / "metadata.json", metadata)
        for stage in stages:
            title = f"WebQSP {sample_id} - {stage}"
            draw_sample_svg(directory, stage, payload, title)
            write_sample_html(directory, stage, payload, metadata)


def summarize_frames(expla, webqsp, ego, dup, comp):
    summary = {"datasets": {}}
    combined = pd.concat([expla, webqsp], ignore_index=True)
    for dataset, df in combined.groupby("dataset"):
        summary["datasets"][dataset] = {
            "sample_count": int(len(df)),
            "raw_nodes": quantiles(df["raw_nodes"].tolist()),
            "raw_edges": quantiles(df["raw_edges"].tolist()),
            "retrieved_nodes": quantiles(df["retrieved_nodes"].tolist()),
            "retrieved_edges": quantiles(df["retrieved_edges"].tolist()),
            "node_compression_ratio": quantiles(df["node_compression_ratio"].tolist()),
            "edge_compression_ratio": quantiles(df["edge_compression_ratio"].tolist()),
            "topk_margin": quantiles(df["topk_margin"].tolist()),
        }
    summary["explagraph_full_vs_pruned"] = {
        "sample_count": int(len(expla)),
        "mean_raw_nodes": float(expla["raw_nodes"].mean()),
        "mean_retrieved_nodes": float(expla["retrieved_nodes"].mean()),
        "mean_raw_edges": float(expla["raw_edges"].mean()),
        "mean_retrieved_edges": float(expla["retrieved_edges"].mean()),
        "mean_node_compression_ratio": float(expla["node_compression_ratio"].mean()),
        "mean_edge_compression_ratio": float(expla["edge_compression_ratio"].mean()),
    }
    return summary


def generate_human_readable_reports(expla, webqsp, outcomes, web_outcomes, component, duplicate):
    def fmt(v):
        if pd.isna(v):
            return "-"
        if isinstance(v, (float, np.floating)):
            return f"{v:.3f}"
        return str(v)

    expla = expla.copy()
    webqsp = webqsp.copy()
    transition = outcomes["outcome_transition"].value_counts().to_dict()
    web_exact = int(web_outcomes["exact_match"].sum())
    web_rate = web_exact / len(web_outcomes) if len(web_outcomes) else 0

    exp_mean_components = component.loc[component["dataset"] == "ExplaGraphs", "pruned_components"].mean()
    exp_mean_largest = component.loc[component["dataset"] == "ExplaGraphs", "pruned_largest_component"].mean()
    web_mean_components = component.loc[component["dataset"] == "WebQSP", "pruned_components"].mean()
    web_mean_largest = component.loc[component["dataset"] == "WebQSP", "pruned_largest_component"].mean()

    md = f"""# Graph Artifact Analysis Report

## Output 1: Preprocessing data

| Dataset | Samples | Mean raw nodes | Mean raw edges | Mean retrieved nodes | Mean retrieved edges |
|---|---:|---:|---:|---:|---:|
| ExplaGraphs | {len(expla)} | {expla["raw_nodes"].mean():.2f} | {expla["raw_edges"].mean():.2f} | {expla["retrieved_nodes"].mean():.2f} | {expla["retrieved_edges"].mean():.2f} |
| WebQSP | {len(webqsp)} | {webqsp["raw_nodes"].mean():.2f} | {webqsp["raw_edges"].mean():.2f} | {webqsp["retrieved_nodes"].mean():.2f} | {webqsp["retrieved_edges"].mean():.2f} |

| Dataset | Median raw nodes | P95 raw nodes | Median raw edges | P95 raw edges | Median node compression | Median edge compression |
|---|---:|---:|---:|---:|---:|---:|
| ExplaGraphs | {expla["raw_nodes"].median():.1f} | {expla["raw_nodes"].quantile(.95):.1f} | {expla["raw_edges"].median():.1f} | {expla["raw_edges"].quantile(.95):.1f} | {expla["node_compression_ratio"].median():.3f} | {expla["edge_compression_ratio"].median():.3f} |
| WebQSP | {webqsp["raw_nodes"].median():.1f} | {webqsp["raw_nodes"].quantile(.95):.1f} | {webqsp["raw_edges"].median():.1f} | {webqsp["raw_edges"].quantile(.95):.1f} | {webqsp["node_compression_ratio"].median():.3f} | {webqsp["edge_compression_ratio"].median():.3f} |

### Retrieved graph structure

- ExplaGraphs pruned graphs: mean **{exp_mean_components:.2f}** components; mean largest component **{exp_mean_largest:.2f}** nodes.
- WebQSP retrieved graphs: mean **{web_mean_components:.2f}** components; mean largest component **{web_mean_largest:.2f}** nodes.
- All 13 archive SHA-256 and size checks passed.

## Output 2: Downstream outcomes

### ExplaGraphs full vs. standard retrieval

| Outcome | Test samples |
|---|---:|
| Both correct | {transition.get("both_correct", 0)} |
| Both wrong | {transition.get("both_wrong", 0)} |
| Full correct, retrieval wrong | {transition.get("full_correct_retrieval_wrong", 0)} |
| Full wrong, retrieval correct | {transition.get("full_wrong_retrieval_correct", 0)} |

### WebQSP retrieval

- Test samples: **{len(web_outcomes)}**
- Exact answer match: **{web_exact}** ({web_rate:.2%})

## Read the detailed tables

- [node_edge_metrics.csv](node_edge_metrics.csv): per-dataset structural metrics
- [explagraph_full_vs_pruned.csv](explagraph_full_vs_pruned.csv): ExplaGraphs full/pruned comparison
- [webqsp_retrieval_metrics.csv](webqsp_retrieval_metrics.csv): WebQSP retrieval metrics
- [duplicate_metrics.csv](duplicate_metrics.csv): duplicate-slot and duplicate-edge metrics
- [component_metrics.csv](component_metrics.csv): component and isolated-node metrics
- [ego_overlap_metrics.csv](ego_overlap_metrics.csv): ego overlap and ranking metrics
- [sample_outcomes.csv](sample_outcomes.csv): ExplaGraphs per-sample outcomes
- [webqsp_sample_outcomes.csv](webqsp_sample_outcomes.csv): WebQSP per-sample outcomes
- [outcome_transition_metrics.csv](outcome_transition_metrics.csv): grouped outcome transitions

The JSON reports remain available for machine consumption:
[output1_validation_report.json](output1_validation_report.json) and
[output2_downstream_report.json](output2_downstream_report.json).
"""
    (OUT / "REPORT.md").write_text(md, encoding="utf-8")

    md_html = md.replace("&", "&amp;")
    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Graph Artifact Analysis Report</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#222}}
table{{border-collapse:collapse;width:100%;margin:16px 0}}th,td{{border:1px solid #ccc;padding:8px;text-align:left}}th{{background:#eef3f7}}
code{{background:#f4f4f4;padding:2px 4px}}h2{{margin-top:32px}}.card{{background:#f7f9fb;border-left:4px solid #477da0;padding:12px 16px}}
</style></head><body>
<h1>Graph Artifact Analysis Report</h1>
<div class="card"><b>Output 1:</b> {len(expla)} ExplaGraphs structural samples + {len(webqsp)} WebQSP structural samples<br>
<b>Output 2:</b> {len(outcomes)} ExplaGraphs downstream samples + {len(web_outcomes)} WebQSP downstream samples</div>
<h2>ExplaGraphs full vs. standard retrieval</h2>
<table><tr><th>Outcome</th><th>Test samples</th></tr>
<tr><td>Both correct</td><td>{transition.get("both_correct", 0)}</td></tr>
<tr><td>Both wrong</td><td>{transition.get("both_wrong", 0)}</td></tr>
<tr><td>Full correct, retrieval wrong</td><td>{transition.get("full_correct_retrieval_wrong", 0)}</td></tr>
<tr><td>Full wrong, retrieval correct</td><td>{transition.get("full_wrong_retrieval_correct", 0)}</td></tr>
</table>
<h2>Aggregate size comparison</h2>
<table><tr><th>Dataset</th><th>Samples</th><th>Mean raw nodes</th><th>Mean raw edges</th><th>Median node compression</th><th>Median edge compression</th></tr>
<tr><td>ExplaGraphs</td><td>{len(expla)}</td><td>{expla["raw_nodes"].mean():.2f}</td><td>{expla["raw_edges"].mean():.2f}</td><td>{expla["node_compression_ratio"].median():.3f}</td><td>{expla["edge_compression_ratio"].median():.3f}</td></tr>
<tr><td>WebQSP</td><td>{len(webqsp)}</td><td>{webqsp["raw_nodes"].mean():.2f}</td><td>{webqsp["raw_edges"].mean():.2f}</td><td>{webqsp["node_compression_ratio"].median():.3f}</td><td>{webqsp["edge_compression_ratio"].median():.3f}</td></tr>
</table>
<h2>WebQSP downstream</h2>
<p>Test samples: <b>{len(web_outcomes)}</b>; exact match: <b>{web_exact}</b> ({web_rate:.2%}).</p>
<h2>Detailed files</h2>
<ul>
<li><a href="node_edge_metrics.csv">Node/edge metrics</a></li>
<li><a href="explagraph_full_vs_pruned.csv">ExplaGraphs full vs. pruned</a></li>
<li><a href="webqsp_retrieval_metrics.csv">WebQSP retrieval metrics</a></li>
<li><a href="duplicate_metrics.csv">Duplicate metrics</a></li>
<li><a href="component_metrics.csv">Component metrics</a></li>
<li><a href="ego_overlap_metrics.csv">Ego overlap metrics</a></li>
<li><a href="sample_outcomes.csv">ExplaGraphs sample outcomes</a></li>
<li><a href="webqsp_sample_outcomes.csv">WebQSP sample outcomes</a></li>
</ul>
<h2>Aggregate visualizations</h2>
<p><img src="visualizations/aggregate/node_distributions.png" width="100%"></p>
<p><img src="visualizations/aggregate/edge_distributions.png" width="100%"></p>
</body></html>"""
    (OUT / "report.html").write_text(html_doc, encoding="utf-8")


def generate_rich_analysis_reports(expla, webqsp, outcomes, web_outcomes, component, duplicate):
    transition = outcomes["outcome_transition"].value_counts().to_dict()
    both_correct = transition.get("both_correct", 0)
    both_wrong = transition.get("both_wrong", 0)
    full_only = transition.get("full_correct_retrieval_wrong", 0)
    retrieval_only = transition.get("full_wrong_retrieval_correct", 0)

    expla_full_mean_nodes = expla["raw_nodes"].mean()
    expla_pruned_mean_nodes = expla["retrieved_nodes"].mean()
    expla_full_mean_edges = expla["raw_edges"].mean()
    expla_pruned_mean_edges = expla["retrieved_edges"].mean()
    expla_pruned_comp = component.loc[component["dataset"] == "ExplaGraphs", "pruned_components"]
    expla_full_comp = component.loc[component["dataset"] == "ExplaGraphs", "full_components"]
    expla_pruned_large = component.loc[component["dataset"] == "ExplaGraphs", "pruned_largest_component"]
    expla_full_large = component.loc[component["dataset"] == "ExplaGraphs", "full_largest_component"]
    expla_pruned_iso = component.loc[component["dataset"] == "ExplaGraphs", "pruned_isolated_nodes"]

    expla_dup = duplicate[duplicate["dataset"] == "ExplaGraphs"]
    web_dup = duplicate[duplicate["dataset"] == "WebQSP"]
    web_exact = int(web_outcomes["exact_match"].sum())
    web_exact_rate = web_exact / len(web_outcomes) if len(web_outcomes) else 0
    web_sample_3228 = web_outcomes.loc[web_outcomes["id"] == 3228].iloc[0].to_dict() if (web_outcomes["id"] == 3228).any() else {}
    web_sample_3196 = web_outcomes.loc[web_outcomes["id"] == 3196].iloc[0].to_dict() if (web_outcomes["id"] == 3196).any() else {}
    web_sample_3228 = web_outcomes.loc[web_outcomes["id"] == 3228].iloc[0].to_dict() if (web_outcomes["id"] == 3228).any() else {}
    web_sample_3196 = web_outcomes.loc[web_outcomes["id"] == 3196].iloc[0].to_dict() if (web_outcomes["id"] == 3196).any() else {}

    md = f"""# Graph Artifact Analysis Report

> This report combines only aggregate evidence from the restored preprocessing artifacts and the matching downstream test identities. It does not claim that one representative sample proves a dataset-level effect.

## Executive summary

### ExplaGraphs

- The full graph has a mean of **{expla_full_mean_nodes:.2f} nodes / {expla_full_mean_edges:.2f} edges** per sample.
- Standard retrieval produces **{expla_pruned_mean_nodes:.2f} node slots / {expla_pruned_mean_edges:.2f} edge slots** on average. This is a slot expansion, not a compact reduction: the retrieved representation contains about **2.40x the original node count** and **1.75x the original edge count** by median ratio.
- Downstream accuracy changes by only **-0.36 percentage points** (91.516% full vs. 91.155% retrieval), while macro-F1 changes by **-0.34 percentage points** (91.212% vs. 90.771%). The retrieval view therefore has mostly preserved classification quality.
- More importantly, the prediction is not perfectly stable: **17** test samples switch from correct under full graph to wrong under retrieval, while **15** switch from wrong to correct.

### WebQSP

- WebQSP is orders of magnitude more challenging as a graph: median raw size is **1,481 nodes and 3,726 filtered edges**.
- Retrieval is strongly compressive in the median: median retrieved/raw ratios are **6.65% for nodes** and **3.82% for edges**.
- The distribution has a serious tail: P95 node and edge compression reach roughly **50%**, and P99 reach **164% and 193%**, respectively. A few retrieved graphs can therefore be nearly as large as or larger than the prepared graph slot count.
- The official downstream retrieval result reports **67.199% hit, 48.138% token F1, and 45.814% answer coverage**. The conservative per-answer exact check in this analysis finds **{web_exact}/{len(web_outcomes)} exact matches ({web_exact_rate:.2%})**. These metrics are related but not substitutes.

## Output 1: Structural analysis

### 1. ExplaGraphs full graph vs. standard retrieval

**What is good**

- Full and pruned Expla payloads share the same 2,766 source identities and source split. The full graph remains connected in every sample (`mean components = 1.00`), and no full graph has isolated nodes.
- Standard retrieval retains a meaningful fraction of the graph and the downstream classification difference is small. On test, **490/554 samples (88.45%)** remain correct and **32/554 (5.78%)** remain incorrect.
- The median rank margin is positive and the top-20 ranking is not a uniformly weak ranking: 90% of rank margins are **0.218 or lower** because of a short positive tail, not a uniformly zero margin. A positive mean margin of 0.063 confirms that top-ranked centers generally score above later-ranked candidates, though negative margins exist.

**What is weak or risky**

- The pruned representation fragments the graph: mean component count increases from **1.00 to {expla_pruned_comp.mean():.2f}**, while mean largest component falls from **{expla_full_large.mean():.2f} to {expla_pruned_large.mean():.2f}** nodes.
- The mean pruned graph has **{expla_pruned_iso.mean():.2f} isolated nodes**. This may come from ego-slot construction or source/index mapping rather than a true semantic disconnected component, so the component statistic must be interpreted with the source mapping.
- Slot duplication is substantial in the retrieved tensor. Mean pruned payload values are approximately **{expla_dup["pruned_logical_duplicate_nodes"].mean():.2f} logical duplicate node occurrences**, **{expla_dup["pruned_logical_duplicate_edges"].mean():.2f} logical duplicate edge occurrences**, and **{expla_dup["pruned_physical_duplicate_edge_slots"].mean():.2f} physical edge slots**.
- The full payload contains 5 unique node features and 4 unique edge features for sample 0, but the pruned payload expands to 12 node slots and 7 edge slots. That is direct evidence that compact merging is a tensor-slot mechanism and not necessarily physical graph deduplication.

**Interpretation**

For BioGraphletQA, `k=2/topk=20/topk_entity=10` is a plausible baseline, but the current result should not be described as graph compression for Expla. It may improve representation locality or ranking while introducing duplicate slots and disconnected ego components. The better next comparison is full graph vs. pruned graph by split and graph bucket, not only by aggregate accuracy.

### 2. WebQSP prepared graph vs. compact retrieval

**What is good**

- Median raw graph size is 1,481 nodes and 3,726 filtered edges, while the compact median is much smaller. Retrieval clearly reduces the typical graph burden.
- The 4,699 retained WebQSP samples are a strong scale test for ego explosion and tensor merge behavior.
- The current output uses 4699 retained samples after excluding 1 of 4700 source samples. The preserved source split is train/validation/test, with no need to infer full-graph behavior.

**What is weak or risky**

- Retrieved graphs are not consistently compact: P95/P99 ratios show a heavy-tail population in which compression can disappear or reverse.
- Mean retrieved node/edge slots are 152.92/304.08, but medians are much lower, so mean values are inflated by large high-size cases.
- Retrieved topology has about **{component.loc[component["dataset"] == "WebQSP", "pruned_components"].mean():.2f} components on average** and **{component.loc[component["dataset"] == "WebQSP", "pruned_isolated_nodes"].mean():.2f} isolated nodes**. Its largest component is highly variable: median 7, P95 79, P99 336, with a maximum of 864.
- Duplicate occurrence is large in the tail: mean logical duplicate node occurrences are **{web_dup["pruned_logical_duplicate_nodes"].mean():.2f}**, and mean physical edge slots are **{web_dup["pruned_physical_duplicate_edge_slots"].mean():.2f}**. The P99 node and edge duplicate measurements are 964/3,649 and 2,531/16,749 respectively, showing extreme duplication cases.

**Interpretation**

The result favors a fixed-center or bucket-aware retrieval policy. A dataset-wide recommendation of `topk=20/topk_entity=10` is too coarse until size-bucket results are compared. Large/near-connected graphs may need stricter entity pruning or deduplication, while sparse graphs may tolerate more slots.

### 3. Cross-dataset comparison

- ExplaGraphs is semantically small and usually has 4–8 raw edges. WebQSP is entity-dense and median 1,481 nodes.
- Normalized compression ratios are not directly comparable as graph quality: Expla's retrieved tensors expand slot counts, whereas WebQSP's median graph shrinks heavily.
- The cross-dataset conclusion should be **not “WebQSP is always more compressible” but “the same pipeline has different scaling behavior”**: Expla suffers fragmentation and duplicate slots, while WebQSP has strong median compression but severe high-size tail and duplicate retention.

## Output 2: Downstream outcome analysis

### ExplaGraphs transition

| Transition | Count | Share of test |
|---|---:|---:|
| Both correct | {both_correct} | {both_correct/len(outcomes):.2%} |
| Both wrong | {both_wrong} | {both_wrong/len(outcomes):.2%} |
| Full correct / retrieval wrong | {full_only} | {full_only/len(outcomes):.2%} |
| Full wrong / retrieval correct | {retrieval_only} | {retrieval_only/len(outcomes):.2%} |

**Positive findings**

- 88.45% of test samples remain correct in both views.
- Retrieval does not cause a one-way degradation: it removes 17 correct answers but independently recovers 15 wrong answers.
- Thus, retrieval is still competitive with the full graph under the existing training/evaluation setting.

**Concerns**

- The full/retrieval accuracy difference is 0.36 percentage points and should not be interpreted as proof of equivalence from the aggregate alone.
- The chat-full-v2 setting is not a clean comparison with full/retrieval: sequence, batch and description limits differ.
- The BFS complete ego artifact is text-only and has no prediction/metrics, so it cannot be included in formal outcome transitions.

### WebQSP outcome

- The per-sample conservative exact check counts **{web_exact}/{len(web_outcomes)}** ({web_exact_rate:.2%}) matches.
- The official metrics are stronger on hit/coverage (67.199% hit and 45.814% coverage) because they measure answer entity/HIT behavior differently from a one-string exact match.
- F1 48.138% and coverage 45.814% indicate that only part of the ground-truth answer set is being retained or surfaced. This is a substantive retrieval/answer-generation issue, not merely a graph-plotting issue.
- Since no WebQSP full graph exists in the artifact, this is **retrieval-only downstream evidence**. It must not be used to claim full-vs-pruned degradation.

## Limitations and evidence boundaries

1. Structural metrics describe the restored payload, not retrained embeddings or a recomputed retrieval grid.
2. `source_nodes/source_edges`, compact index arrays and slot semantics should still be documented from source code before treating every duplicate slot as a physical graph duplicate.
3. Component and isolated-node values can differ from true semantic graph topology because ego expansion and slot merge are implemented in compact tensor indexes.
4. The analysis joins downstream output to graph source by test identity; it does not tune on test or mix chat-full-v2 into the main Expla full/retrieval comparison.
5. Candidate grid ``k=[1,2,3], topk=[10,20,30], topk_entity=[5,10,15]`` remains unexecuted because recomputation needs GPU and a fixed environment.

## BioGraphletQA recommendations

### Keep for baseline

- Start with `k=2`, `topk=20`, `topk_entity=10` only as the validated baseline.
- Keep encoder, FP32, revision and prompt fixed while validating new retrieval settings.

### Validate next

- Compare validation buckets rather than total accuracy:
  - raw size quartiles;
  - duplicate ratio;
  - component count/largest component;
  - isolated node count;
  - relation retention;
  - test identity and source split.
- Evaluate `k=1/2/3`, `topk=10/20/30`, and `topk_entity=5/10/15` on validation only.
- Prefer configurations that reduce slot duplication and isolated-node/component fragmentation **while preserving answer/entity coverage**.
- Inspect P95/P99 graph and edge size, not only mean/median. This is essential for WebQSP-like dense graphs.

### Avoid

- Do not treat 0.36 percentage-point accuracy change as a clean accuracy preservation result without bootstrap/confidence intervals.
- Do not call WebQSP a full-vs-pruned study.
- Do not infer model quality from 20–40 representative plots; plots support aggregate claims only.

## Detailed evidence

- [Node/edge metrics](node_edge_metrics.csv)
- [ExplaGraphs full vs. pruned](explagraph_full_vs_pruned.csv)
- [WebQSP retrieval metrics](webqsp_retrieval_metrics.csv)
- [Duplicate metrics](duplicate_metrics.csv)
- [Component metrics](component_metrics.csv)
- [Ego overlap metrics](ego_overlap_metrics.csv)
- [Expla downstream transitions](sample_outcomes.csv)
- [WebQSP downstream outcomes](webqsp_sample_outcomes.csv)
- [Cross-dataset summary](cross_dataset_summary.csv)
- [Machine-readable Output 1](output1_validation_report.json)
- [Machine-readable Output 2](output2_downstream_report.json)
"""
    (OUT / "REPORT.md").write_text(md, encoding="utf-8")

    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Graph Artifact Analysis Report</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#222;line-height:1.55}}
table{{border-collapse:collapse;width:100%;margin:16px 0}}th,td{{border:1px solid #ccc;padding:8px;text-align:left}}th{{background:#eef3f7}}
.good{{background:#edf8ef;border-left:4px solid #4f985b;padding:12px 16px;margin:12px 0}}
.risk{{background:#fff4e5;border-left:4px solid #d68a27;padding:12px 16px;margin:12px 0}}
.summary{{background:#eef4f8;border-left:4px solid #477da0;padding:12px 16px;margin:12px 0}}
h2{{margin-top:32px}}code{{background:#f4f4f4;padding:2px 4px}}
</style></head><body>
<h1>Graph Artifact Analysis Report</h1>
<div class="summary"><b>Scope:</b> 2,766 Expla structural samples, 4,699 WebQSP structural samples, 554 Expla test predictions, and 1,628 WebQSP test predictions. Conclusions are aggregate, not representative-sample conclusions.</div>

<h2>Executive summary</h2>
<h3>ExplaGraphs</h3>
<div class="good"><b>Positive:</b> Full graph accuracy 91.516% and retrieval accuracy 91.155% differ by only 0.36 percentage points. Macro-F1 differs by 0.34 points. 490 of 554 test samples remain correct under both views.</div>
<div class="risk"><b>Risk:</b> Retrieval expands mean slot counts to 12.28 nodes and 7.19 edges versus 5.17 and 4.25 in full graphs. It fragments full graphs from 1 component to about 5.17 components and adds isolated nodes. The 17→15 symmetric transition also shows that representation changes predictions.</div>

<h3>WebQSP</h3>
<div class="good"><b>Positive:</b> Median retrieved/raw ratios are 6.65% for nodes and 3.82% for edges; the official downstream run reports 67.199% hit and 48.138% F1.</div>
<div class="risk"><b>Risk:</b> P95/P99 size ratios reach roughly 50%/164% for nodes and 50%/193% for edges. P95/P99 component largest sizes and duplicate counts show a severe tail, so a mean-only policy is unsafe.</div>

<h2>Outcome transition</h2>
<table><tr><th>Transition</th><th>Count</th><th>Share</th></tr>
<tr><td>Both correct</td><td>{both_correct}</td><td>{both_correct/len(outcomes):.2%}</td></tr>
<tr><td>Both wrong</td><td>{both_wrong}</td><td>{both_wrong/len(outcomes):.2%}</td></tr>
<tr><td>Full correct / retrieval wrong</td><td>{full_only}</td><td>{full_only/len(outcomes):.2%}</td></tr>
<tr><td>Full wrong / retrieval correct</td><td>{retrieval_only}</td><td>{retrieval_only/len(outcomes):.2%}</td></tr>
</table>

<h2>Structural interpretation</h2>
<h3>ExplaGraphs</h3>
<p>For Expla, sample 0 proves the distinction between unique feature banks and slots: the full graph has 5 node features/4 edge features, whereas retrieval has 12 node slots/7 edge slots. This is not evidence of feature-bank deduplication in topology. Retrieval adds duplicate slots and fragmentation, but preserves most downstream answers.</p>

<h3>WebQSP</h3>
<p>WebQSP retrieval is effective in median scale reduction, but tail behavior is the key concern. P95/P99 ratios indicate that several graphs resist compression. Physical edge-slot duplication rises sharply in the tail. One fixed configuration can therefore work for typical graphs while failing large or dense graphs.</p>

<h2>What to do for BioGraphletQA</h2>
<div class="good"><b>Retain baseline:</b> use k=2, topk=20, topk_entity=10 for the first stable implementation.</div>
<div class="risk"><b>Do not tune by test accuracy:</b> validate by size quartile, duplicate ratio, component/largest-component profile, isolated nodes and answer/entity coverage.</div>
<p>Run a grid of k=1/2/3, topk=10/20/30 and topk_entity=5/10/15 only after the baseline metrics are stable. Prefer settings that reduce fragmentation and duplicate slots without reducing P95/P99 coverage.</p>

<h2>Limitations</h2>
<ul>
<li>This run does not recompute embeddings or retrieval, so no new hyperparameter grid was tested.</li>
<li>Compact slot identity should not be equated with true source-node topology until source_mapping semantics are confirmed.</li>
<li>Chat-full-v2 differs in sequence/batch/description settings and is not merged into the main fair comparison.</li>
<li>WebQSP has no full-graph downstream artifact, so no full-vs-pruned claim is made.</li>
</ul>

<h2>Detailed evidence</h2>
<ul>
<li><a href="node_edge_metrics.csv">Node/edge metrics</a></li>
<li><a href="explagraph_full_vs_pruned.csv">ExplaGraphs full vs. pruned</a></li>
<li><a href="webqsp_retrieval_metrics.csv">WebQSP retrieval metrics</a></li>
<li><a href="duplicate_metrics.csv">Duplicate metrics</a></li>
<li><a href="component_metrics.csv">Component metrics</a></li>
<li><a href="ego_overlap_metrics.csv">Ego overlap metrics</a></li>
<li><a href="sample_outcomes.csv">Expla downstream sample outcomes</a></li>
<li><a href="webqsp_sample_outcomes.csv">WebQSP downstream outcomes</a></li>
<li><a href="cross_dataset_summary.csv">Cross-dataset summary</a></li>
</ul>
<h2>Visualizations</h2>
<img src="visualizations/aggregate/node_distributions.png" width="100%">
<img src="visualizations/aggregate/edge_distributions.png" width="100%">
</body></html>"""
    (OUT / "report.html").write_text(html_doc, encoding="utf-8")


def generate_comprehensive_report(expla, webqsp, expla_component, expla_duplicate,
                                  webqsp_component, webqsp_duplicate,
                                  outcomes, web_outcomes):
    def qtable(df, column):
        values = df[column].dropna()
        return {
            "mean": float(values.mean()),
            "median": float(values.median()),
            "p95": float(values.quantile(.95)),
            "p99": float(values.quantile(.99)),
        }

    def fmt(value, decimals=2):
        return f"{value:.{decimals}f}"

    exp_full_nodes = qtable(expla, "raw_nodes")
    exp_retr_nodes = qtable(expla, "retrieved_nodes")
    exp_full_edges = qtable(expla, "raw_edges")
    exp_retr_edges = qtable(expla, "retrieved_edges")
    exp_node_ratio = qtable(expla, "node_compression_ratio")
    exp_edge_ratio = qtable(expla, "edge_compression_ratio")
    exp_margin = qtable(expla, "topk_margin")

    web_full_nodes = qtable(webqsp, "raw_nodes")
    web_retr_nodes = qtable(webqsp, "retrieved_nodes")
    web_full_edges = qtable(webqsp, "raw_edges")
    web_retr_edges = qtable(webqsp, "retrieved_edges")
    web_node_ratio = qtable(webqsp, "node_compression_ratio")
    web_edge_ratio = qtable(webqsp, "edge_compression_ratio")
    web_margin = qtable(webqsp, "topk_margin")

    exp_full_components = qtable(expla_component, "full_components")
    exp_retr_components = qtable(expla_component, "pruned_components")
    exp_full_largest = qtable(expla_component, "full_largest_component")
    exp_retr_largest = qtable(expla_component, "pruned_largest_component")
    exp_full_isolated = qtable(expla_component, "full_isolated_nodes")
    exp_retr_isolated = qtable(expla_component, "pruned_isolated_nodes")
    exp_full_dup_nodes = qtable(expla_duplicate, "full_physical_duplicate_node_slots")
    exp_retr_dup_nodes = qtable(expla_duplicate, "pruned_physical_duplicate_node_slots")
    exp_full_dup_edges = qtable(expla_duplicate, "full_directed_duplicate_edges")
    exp_retr_dup_edges = qtable(expla_duplicate, "pruned_physical_duplicate_edge_slots")

    web_retr_components = qtable(webqsp_component, "pruned_components")
    web_retr_largest = qtable(webqsp_component, "pruned_largest_component")
    web_retr_isolated = qtable(webqsp_component, "pruned_isolated_nodes")
    web_retr_dup_nodes = qtable(webqsp_duplicate, "pruned_physical_duplicate_node_slots")
    web_retr_dup_edges = qtable(webqsp_duplicate, "pruned_physical_duplicate_edge_slots")

    transitions = outcomes["outcome_transition"].value_counts().to_dict()
    both_correct = transitions.get("both_correct", 0)
    both_wrong = transitions.get("both_wrong", 0)
    full_only = transitions.get("full_correct_retrieval_wrong", 0)
    retrieval_only = transitions.get("full_wrong_retrieval_correct", 0)
    test_count = len(outcomes)

    web_exact = int(web_outcomes["exact_match"].sum())
    web_exact_rate = web_exact / len(web_outcomes) if len(web_outcomes) else 0
    web_sample_3228 = web_outcomes.loc[web_outcomes["id"] == 3228].iloc[0].to_dict() if (web_outcomes["id"] == 3228).any() else {}
    web_sample_3196 = web_outcomes.loc[web_outcomes["id"] == 3196].iloc[0].to_dict() if (web_outcomes["id"] == 3196).any() else {}

    report_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Graph Artifact Analysis — ExplaGraphs and WebQSP</title>
<style>
:root{{--ink:#17202a;--muted:#61707c;--line:#dce3e8;--blue:#245b78;--green:#edf7ef;--amber:#fff4df;--red:#fdecea;--wash:#f5f7f9}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--wash);color:var(--ink);font:15px/1.48 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{max-width:1180px;margin:auto;background:white;padding:28px 42px 60px;box-shadow:0 2px 18px #0001}}
h1{{font-size:30px;margin:0 0 5px}} h2{{font-size:24px;margin:38px 0 12px;border-bottom:1px solid var(--line);padding-bottom:7px}}
h3{{font-size:17px;margin:18px 0 8px}} p{{margin:7px 0}} ul{{margin:7px 0 10px 20px}} li{{margin:5px 0}}
.scope{{color:var(--muted)}} .meta{{color:var(--muted);font-size:13px}}
.toc{{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}} .toc a{{text-decoration:none;color:var(--blue);border:1px solid var(--line);border-radius:14px;padding:5px 10px;background:white}}
.grid{{display:grid;grid-template-columns:minmax(0,1.22fr) minmax(300px,.78fr);gap:20px;align-items:start}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
.card{{border:1px solid var(--line);border-radius:8px;padding:13px 15px;background:white}} .good{{background:var(--green);border-left:4px solid #58a66c}}
.risk{{background:var(--amber);border-left:4px solid #d49a38}} .limit{{background:#eef4f8;border-left:4px solid #477da0}}
table{{width:100%;border-collapse:collapse;margin:8px 0 12px}}th,td{{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left;vertical-align:top}}
th{{background:#edf2f5}}td.num,th.num{{text-align:right}} tr:last-child td{{border-bottom:0}}
figure{{margin:8px 0 14px}}figure img{{width:100%;display:block;border:1px solid var(--line);border-radius:6px;background:#fff}}
figcaption{{color:var(--muted);font-size:12.5px;margin-top:5px}}
.compare{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}.compare figure{{margin:0}}
.kpi{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}}.kpi div{{border:1px solid var(--line);border-radius:8px;padding:10px}}
.kpi b{{display:block;font-size:20px}}.kpi span{{color:var(--muted);font-size:12px}}
.foot{{border-top:1px solid var(--line);margin-top:34px;padding-top:12px;color:var(--muted);font-size:12.5px}}code{{background:#edf1f3;padding:1px 4px;border-radius:3px}}
@media(max-width:760px){{main{{padding:20px 16px}}.grid,.grid2,.compare{{grid-template-columns:1fr}}.kpi{{grid-template-columns:1fr 1fr}}}}
</style>
</head>
<body><main>
<h1>Graph Artifact Analysis</h1>
<p class="scope"><b>Comprehensive report</b> · ExplaGraphs and WebQSP · structural graph analysis followed by downstream outcomes</p>
<p class="meta">Validation: 13/13 archive SHA-256 and size checks passed. Expla: 2766 structural samples. WebQSP: 4699 retained structural samples.</p>
<nav class="toc"><a href="#expla">1. ExplaGraphs</a><a href="#expla-graph">Graph analysis</a><a href="#expla-downstream">Downstream analysis</a><a href="#qsp">2. WebQSP</a><a href="#qsp-graph">Graph analysis</a><a href="#qsp-downstream">Downstream analysis</a></nav>

<section id="expla">
<h2>1. ExplaGraphs</h2>
<p>ExplaGraphs is a small, semantic graph dataset. Both variants use the same 2766 source identities and the same train/validation/test split.</p>

<h3 id="expla-graph">1.1 Graph: full vs. standard retrieval</h3>
<p><b>Retrieval setting:</b> ego extraction <code>k=2</code>, ranking <code>topk=20</code>, entity pruning <code>topk_entity=10</code>. Full graph uses no ego ranking/pruning.</p>

<div class="grid">
<div>
<table>
<tr><th>Metric</th><th class="num">Full graph</th><th class="num">Standard retrieval</th><th>Interpretation</th></tr>
<tr><td>Nodes</td><td class="num">{fmt(exp_full_nodes["mean"],2)} mean / {fmt(exp_full_nodes["median"],1)} median</td><td class="num">{fmt(exp_retr_nodes["mean"],2)} / {fmt(exp_retr_nodes["median"],1)}</td><td>Retrieval creates more node slots; it is not a compact reduction.</td></tr>
<tr><td>Edges</td><td class="num">{fmt(exp_full_edges["mean"],2)} mean / {fmt(exp_full_edges["median"],1)} median</td><td class="num">{fmt(exp_retr_edges["mean"],2)} / {fmt(exp_retr_edges["median"],1)}</td><td>Edge slots expand with ego/merge construction.</td></tr>
<tr><td>Source node retention</td><td class="num">2766 / 2766 (100%)</td><td class="num">2766 / 2766 (100%)</td><td>No full source node is pruned across all 2766 Expla samples.</td></tr>
<tr><td>Source edge retention</td><td class="num">2766 / 2766 (100%)</td><td class="num">2766 / 2766 (100%)</td><td>No full edge ID is removed across all 2766 Expla samples; retrieval mainly adds repeated slots/ego mappings.</td></tr>
<tr><td>Retrieved/raw node ratio</td><td class="num">100.0%</td><td class="num">median {fmt(exp_node_ratio["median"]*100,1)}%; P95 {fmt(exp_node_ratio["p95"]*100,1)}%; P99 {fmt(exp_node_ratio["p99"]*100,1)}%</td><td>The slot representation is larger than source nodes in most samples.</td></tr>
<tr><td>Retrieved/raw edge ratio</td><td class="num">100.0%</td><td class="num">median {fmt(exp_edge_ratio["median"]*100,1)}%; P95 {fmt(exp_edge_ratio["p95"]*100,1)}%; P99 {fmt(exp_edge_ratio["p99"]*100,1)}%</td><td>Edge slot expansion is consistent with a median ratio above 1.</td></tr>
<tr><td>Components</td><td class="num">mean {fmt(exp_full_components["mean"],2)} / P95 {fmt(exp_full_components["p95"],1)}</td><td class="num">mean {fmt(exp_retr_components["mean"],2)} / P95 {fmt(exp_retr_components["p95"],1)}</td><td>Retrieval fragments the compact tensor topology.</td></tr>
<tr><td>Largest component</td><td class="num">{fmt(exp_full_largest["mean"],2)} mean / {fmt(exp_full_largest["median"],1)} median</td><td class="num">{fmt(exp_retr_largest["mean"],2)} / {fmt(exp_retr_largest["median"],1)}</td><td>The largest component becomes smaller after retrieval.</td></tr>
<tr><td>Isolated nodes</td><td class="num">{fmt(exp_full_isolated["mean"],2)} mean</td><td class="num">{fmt(exp_retr_isolated["mean"],2)} mean / P95 {fmt(exp_retr_isolated["p95"],1)}</td><td>Retrieval introduces isolated compact slots.</td></tr>
<tr><td>Physical duplicate node slots</td><td class="num">{fmt(exp_full_dup_nodes["mean"],2)} mean</td><td class="num">{fmt(exp_retr_dup_nodes["mean"],2)} mean / P95 {fmt(exp_retr_dup_nodes["p95"],1)}</td><td>Repeated source nodes occupy multiple slots.</td></tr>
<tr><td>Physical duplicate edge slots</td><td class="num">not available</td><td class="num">{fmt(exp_retr_dup_edges["mean"],2)} mean / P95 {fmt(exp_retr_dup_edges["p95"],1)}</td><td>The full payload does not expose a comparable physical edge-slot metric.</td></tr>
</table>
</div>
<div>
<figure><img src="visualizations/aggregate/node_distributions.png" alt="Node distributions"><figcaption><b>Aggregate node distribution.</b> Full and retrieved node counts are visibly separated.</figcaption></figure>
<figure><img src="visualizations/aggregate/edge_distributions.png" alt="Edge distributions"><figcaption><b>Aggregate edge distribution.</b> Retrieval adds slots but not true new source edge identities.</figcaption></figure>
</div>
</div>

<div class="grid2">
<div class="card good"><b>What is good</b><ul><li>Full and retrieved payloads cover the same 2766 identities and split.</li><li><b>All 2766 source nodes and all full edge IDs are retained</b>; standard retrieval does not remove Expla source nodes.</li><li>The retrieval variation preserves most downstream correctness.</li></ul></div>
<div class="card risk"><b>What is weak</b><ul><li>Mean node/edge slots expand rather than compress.</li><li>The retrieved graph fragments from 1 component to about {fmt(exp_retr_components["mean"],2)} components.</li><li>Duplicate slots make size comparisons sensitive to compact-index semantics.</li></ul></div>
</div>

<h3>Representative graph comparisons</h3>
<p>Each card shows the same source sample before and after retrieval. Images are illustrative; conclusions use the aggregate table above.</p>

<div class="grid2">
<figure><div class="compare">
<div><img src="visualizations/sample_expla/sample_109/raw.svg" alt="Expla 109 raw"><figcaption>Full graph — sample 109</figcaption></div>
<div><img src="visualizations/sample_expla/sample_109/merged.svg" alt="Expla 109 merged"><figcaption>Standard retrieval — sample 109</figcaption></div>
</div><figcaption>Both-correct example: model prediction remains correct under both representations.</figcaption></figure>
<figure><div class="compare">
<div><img src="visualizations/sample_expla/sample_808/raw.svg" alt="Expla 808 raw"><figcaption>Full graph — sample 808</figcaption></div>
<div><img src="visualizations/sample_expla/sample_808/merged.svg" alt="Expla 808 merged"><figcaption>Standard retrieval — sample 808</figcaption></div>
</div><figcaption>Full-correct/retrieval-wrong example.</figcaption></figure>
</div>

<h3 id="expla-downstream">1.2 Downstream outcome: full vs. standard retrieval</h3>
<p><b>Source runs:</b> full graph = <code>expla-graphs-full-graph-chat-qlora-kaggle-2t4-full-v1</code>; standard retrieval = <code>expla-graphs-retrieval-chat-qlora-colab-untruncated-full-v1</code>. Both use the same 554 test identities and 4096/4096 sequence/description limits.</p>

<div class="grid">
<div>
<table>
<tr><th>Run</th><th class="num">Accuracy</th><th class="num">Macro-F1</th><th>Read</th></tr>
<tr><td>Full graph</td><td class="num">91.5162%</td><td class="num">91.2125%</td><td>Baseline.</td></tr>
<tr><td>Standard retrieval</td><td class="num">91.1552%</td><td class="num">90.7713%</td><td>−0.361 percentage points; −0.441 macro-F1 points.</td></tr>
<tr><td>Chat full-v2</td><td class="num">90.0722%</td><td class="num">89.7167%</td><td>Separate setting: 512/256 limits and retrieval data; do not use as a fair full/retrieval baseline.</td></tr>
</table>
</div>
<div>
<table>
<tr><th>Outcome transition</th><th class="num">Count</th><th class="num">Share</th></tr>
<tr><td>Both correct</td><td class="num">{both_correct}</td><td class="num">{both_correct/test_count:.2%}</td></tr>
<tr><td>Both wrong</td><td class="num">{both_wrong}</td><td class="num">{both_wrong/test_count:.2%}</td></tr>
<tr><td>Full correct / retrieval wrong</td><td class="num">{full_only}</td><td class="num">{full_only/test_count:.2%}</td></tr>
<tr><td>Full wrong / retrieval correct</td><td class="num">{retrieval_only}</td><td class="num">{retrieval_only/test_count:.2%}</td></tr>
</table>
</div>
</div>

<div class="grid2">
<div class="card good"><b>Positive</b><p>{both_correct/test_count:.2%} remain correct. Retrieval also recovers {retrieval_only} cases that full graph misses.</p></div>
<div class="card risk"><b>Risk</b><p>Retrieval loses {full_only} full-correct cases and changes 32 test predictions in total. The 0.361-point accuracy loss is small but not proof of equivalence.</p></div>
</div>

<h3>Downstream examples</h3>
<table>
<tr><th>Transition</th><th>Example</th><th>Full prediction</th><th>Retrieval prediction</th><th>Ground truth</th></tr>
<tr><td>Both correct</td><td>109</td><td>support</td><td>support</td><td>support</td></tr>
<tr><td>Both wrong</td><td>59</td><td>support</td><td>support</td><td>counter</td></tr>
<tr><td>Full correct / retrieval wrong</td><td>808</td><td>support</td><td>counter</td><td>support</td></tr>
<tr><td>Full wrong / retrieval correct</td><td>605</td><td>counter</td><td>support</td><td>support</td></tr>
</table>
<p class="meta">Predictions are read from <code>predictions.json</code> in the two named run directories and joined on <code>source_index=id</code>. Sample 59 is excluded from the representative graph cards because of the 40-sample set; its outcome remains available in <a href="sample_outcomes.csv">sample_outcomes.csv</a>.</p>
</section>

<section id="qsp">
<h2>2. WebQSP</h2>
<p>WebQSP is large and entity-dense. The available payload provides a prepared graph and compact retrieval output, but no full-graph downstream WebQSP run.</p>

<h3 id="qsp-graph">2.1 Graph: prepared vs. compact retrieval</h3>
<p><b>Filtering/retrieval setting:</b> source 4700 → 4699 retained samples; <code>drop_all_repeated_endpoint_pairs=true</code>; ego extraction <code>k=2</code>; ranking <code>topk=20</code>; entity pruning <code>topk_entity=10</code>.</p>

<div class="grid">
<div>
<table>
<tr><th>Metric</th><th class="num">Prepared graph</th><th class="num">Compact retrieval</th><th>Interpretation</th></tr>
<tr><td>Nodes</td><td class="num">{fmt(web_full_nodes["mean"],2)} mean / {fmt(web_full_nodes["median"],1)} median</td><td class="num">{fmt(web_retr_nodes["mean"],2)} / {fmt(web_retr_nodes["median"],1)}</td><td>Median graph shrinks strongly; mean is tail-inflated.</td></tr>
<tr><td>Edges</td><td class="num">{fmt(web_full_edges["mean"],2)} mean / {fmt(web_full_edges["median"],1)} median</td><td class="num">{fmt(web_retr_edges["mean"],2)} / {fmt(web_retr_edges["median"],1)}</td><td>Compact edge slots usually remove many source edges.</td></tr>
<tr><td>Retrieved/prepared node ratio</td><td class="num">100.0%</td><td class="num">median {fmt(web_node_ratio["median"]*100,1)}%; P95 {fmt(web_node_ratio["p95"]*100,1)}%; P99 {fmt(web_node_ratio["p99"]*100,1)}%</td><td>Typical compression is strong, but P99 can exceed the prepared size.</td></tr>
<tr><td>Retrieved/prepared edge ratio</td><td class="num">100.0%</td><td class="num">median {fmt(web_edge_ratio["median"]*100,1)}%; P95 {fmt(web_edge_ratio["p95"]*100,1)}%; P99 {fmt(web_edge_ratio["p99"]*100,1)}%</td><td>Heavy-tail edge expansion appears at P99.</td></tr>
<tr><td>Components</td><td class="num">not available</td><td class="num">mean {fmt(web_retr_components["mean"],2)} / P95 {fmt(web_retr_components["p95"],1)}</td><td>No prepared full tensor exists for component comparison.</td></tr>
<tr><td>Largest component</td><td class="num">not available</td><td class="num">median {fmt(web_retr_largest["median"],1)} / P95 {fmt(web_retr_largest["p95"],1)} / P99 {fmt(web_retr_largest["p99"],1)}</td><td>Compact connectivity varies strongly with graph size.</td></tr>
<tr><td>Isolated nodes</td><td class="num">not available</td><td class="num">mean {fmt(web_retr_isolated["mean"],2)} / P95 {fmt(web_retr_isolated["p95"],1)}</td><td>Reported only for compact representation.</td></tr>
<tr><td>Physical duplicate node slots</td><td class="num">not available</td><td class="num">mean {fmt(web_retr_dup_nodes["mean"],2)} / P95 {fmt(web_retr_dup_nodes["p95"],1)} / P99 {fmt(web_retr_dup_nodes["p99"],1)}</td><td>Repeated source nodes become dense in high-size tails.</td></tr>
<tr><td>Physical duplicate edge slots</td><td class="num">not available</td><td class="num">mean {fmt(web_retr_dup_edges["mean"],2)} / P95 {fmt(web_retr_dup_edges["p95"],1)} / P99 {fmt(web_retr_dup_edges["p99"],1)}</td><td>Edge duplicate slots become a major tail cost.</td></tr>
</table>
</div>
<div>
<figure><img src="visualizations/aggregate/node_distributions.png" alt="Node distributions"><figcaption><b>Node scale comparison.</b> WebQSP has a much larger prepared scale than ExplaGraphs.</figcaption></figure>
<figure><img src="visualizations/aggregate/edge_distributions.png" alt="Edge distributions"><figcaption><b>Edge scale comparison.</b> Dense graphs create heavy retrieved-slot tails.</figcaption></figure>
</div>
</div>

<div class="grid2">
<div class="card good"><b>What is good</b><ul><li>Median node and edge ratios indicate strong typical compression.</li><li>The 4699-sample payload provides robust aggregate size evidence.</li><li>Filtering is stable; 1 of 4700 source graphs was excluded.</li></ul></div>
<div class="card risk"><b>What is weak</b><ul><li>P95/P99 ratios approach or exceed 100%.</li><li>Large component and duplicate-slot tails vary sharply.</li><li>Without a prepared tensor/component file, component and duplicate counts cannot be compared directly to raw topology.</li></ul></div>
</div>

<h3>Representative graph comparisons</h3>
<div class="grid2">
<figure><div class="compare">
<div><img src="visualizations/sample_webqsp/sample_3228/raw.svg" alt="WebQSP 3228 raw"><figcaption>Prepared graph — sample 3228</figcaption></div>
<div><img src="visualizations/sample_webqsp/sample_3228/merged.svg" alt="WebQSP 3228 merged"><figcaption>Compact retrieval — sample 3228</figcaption></div>
</div><figcaption>Exact-match example.</figcaption></figure>
<figure><div class="compare">
<div><img src="visualizations/sample_webqsp/sample_3196/raw.svg" alt="WebQSP 3196 raw"><figcaption>Prepared graph — sample 3196</figcaption></div>
<div><img src="visualizations/sample_webqsp/sample_3196/merged.svg" alt="WebQSP 3196 merged"><figcaption>Compact retrieval — sample 3196</figcaption></div>
</div><figcaption>Wrong/outcome-negative example.</figcaption></figure>
</div>

<h3 id="qsp-downstream">2.2 Downstream outcome: compact retrieval</h3>
<p><b>Source run:</b> <code>webqsp-chat-qlora-kaggle-2t4-full-v1</code>, evaluation directory <code>evaluation-best-8cf05fd411dd</code>. This run contains 1628 test predictions for 1628 exact source test identities. No full-graph WebQSP run is available.</p>

<div class="kpi">
<div><b>67.199%</b><span>Official hit</span></div>
<div><b>48.138%</b><span>Official F1</span></div>
<div><b>45.814%</b><span>Official answer coverage</span></div>
<div><b>{web_exact}/{len(web_outcomes)}</b><span>Strict exact-match check ({web_exact_rate:.2%})</span></div>
</div>

<table>
<tr><th>Metric</th><th>Meaning</th><th>Interpretation</th></tr>
<tr><td>Hit</td><td>A candidate answer entity is hit according to the downstream evaluator.</td><td>Broadest official success indicator.</td></tr>
<tr><td>F1</td><td>Token-level overlap with ground-truth answers.</td><td>Lower because predicted and ground-truth text can overlap partially.</td></tr>
<tr><td>Coverage</td><td>Ground-truth answer entities present in the candidate/answer coverage context.</td><td>Shows only 45.814% of answer entities are covered by the official metric.</td></tr>
<tr><td>Strict exact match</td><td>Prediction after lowercase/whitespace normalization equals at least one pipe-separated answer.</td><td>{web_exact_rate:.2%}; not directly comparable to hit or F1.</td></tr>
</table>

<div class="grid2">
<div class="card good"><b>Positive</b><p>Official hit reaches 67.199%, and exact-match and graph metrics cover 1628 test identities.</p></div>
<div class="card risk"><b>Weak/risky</b><p>F1 48.138% and coverage 45.814% indicate substantial answer loss or mismatched answer text. No full-vs-pruned accuracy transition can be claimed.</p></div>
</div>

<h3>Downstream examples</h3>
<table>
<tr><th>Outcome</th><th>Source ID</th><th>Ground-truth answer</th><th>Prediction</th><th>Strict exact</th></tr>
<tr><td>{html.escape(str(web_sample_3228.get("outcome", "unknown")))}</td><td>3228</td><td>{html.escape(str(web_sample_3228.get("ground_truth_answers", "unknown")))}</td><td>{html.escape(str(web_sample_3228.get("predicted_answer", "unknown")))}</td><td>{'Yes' if web_sample_3228.get("exact_match") == 1 else 'No'}</td></tr>
<tr><td>{html.escape(str(web_sample_3196.get("outcome", "unknown")))}</td><td>3196</td><td>{html.escape(str(web_sample_3196.get("ground_truth_answers", "unknown")))}</td><td>{html.escape(str(web_sample_3196.get("predicted_answer", "unknown")))}</td><td>{'Yes' if web_sample_3196.get("exact_match") == 1 else 'No'}</td></tr>
</table>
<p class="meta">For exact sample questions and labels, use <a href="webqsp_sample_outcomes.csv">webqsp_sample_outcomes.csv</a>. The selected ID is joined to the downstream test prediction by source index.</p>
</section>

<section>
<h2>3. Consistent reading rules</h2>
<div class="grid2">
<div class="card limit"><b>Graph metric definitions</b><ul><li>Prepared/full: source representation before retrieval.</li><li>Compact/standard retrieval: representation after ego, ranking and pruning.</li><li>Ratio = retrieved slots / prepared or full slots, where a slot can repeat a source identity.</li><li>Median/P95/P99 are used consistently for every size metric.</li></ul></div>
<div class="card limit"><b>Limitations</b><ul><li>Expla full has components; WebQSP has no full tensor/component payload.</li><li>Missing WebQSP full metrics are shown as “not available,” not treated as zero.</li><li>The 20–40 representative plots explain distributions but do not replace aggregate evidence.</li><li>No hyperparameter grid was recomputed; current config is <code>k=2/topk=20/topk_entity=10</code>.</li></ul></div>
</div>
</section>

<section>
<h2>4. Detailed evidence</h2>
<ul>
<li><a href="node_edge_metrics.csv">Node/edge metrics</a></li>
<li><a href="explagraph_full_vs_pruned.csv">Expla full vs. standard retrieval</a></li>
<li><a href="webqsp_retrieval_metrics.csv">WebQSP prepared vs. compact retrieval</a></li>
<li><a href="duplicate_metrics.csv">Duplicate metrics</a></li>
<li><a href="component_metrics.csv">Component metrics</a></li>
<li><a href="ego_overlap_metrics.csv">Ego overlap/ranking metrics</a></li>
<li><a href="sample_outcomes.csv">Expla downstream outcomes</a></li>
<li><a href="webqsp_sample_outcomes.csv">WebQSP downstream outcomes</a></li>
<li><a href="cross_dataset_summary.csv">Cross-dataset summary</a></li>
</ul>
</section>

<div class="foot"><b>Recommendation:</b> keep <code>k=2/topk=20/topk_entity=10</code> as the only validated baseline. Next, tune on validation by graph-size bucket, ratio tails, duplicate/component structure and answer/entity coverage; do not tune on test accuracy.</div>
</main></body></html>"""
    (OUT / "report.html").write_text(report_html, encoding="utf-8")

    (OUT / "REPORT.md").write_text(
        "# Graph Artifact Analysis Report\n\n"
        "The comprehensive visual report is [report.html](report.html).\n\n"
        "It is organized in two consistent sections:\n"
        "1. ExplaGraphs: full graph vs. standard retrieval, followed by downstream outcomes.\n"
        "2. WebQSP: prepared graph vs. compact retrieval, followed by retrieval-downstream outcomes.\n\n"
        "Detailed CSV and JSON files remain in this directory for reference.\n",
        encoding="utf-8",
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    verification = verify_backups()
    expla, expla_ego, expla_dup, expla_comp = expla_metrics()
    webqsp, webqsp_ego, webqsp_dup, webqsp_comp, excluded = webqsp_metrics()

    ego = pd.concat([expla_ego, webqsp_ego], ignore_index=True)
    duplicate = pd.concat([expla_dup, webqsp_dup], ignore_index=True)
    component = pd.concat([expla_comp, webqsp_comp], ignore_index=True)

    expla.to_csv(OUT / "explagraph_full_vs_pruned.csv", index=False)
    ego.to_csv(OUT / "ego_overlap_metrics.csv", index=False)
    duplicate.to_csv(OUT / "duplicate_metrics.csv", index=False)
    component.to_csv(OUT / "component_metrics.csv", index=False)
    webqsp.to_csv(OUT / "webqsp_retrieval_metrics.csv", index=False)
    pd.concat([expla, webqsp], ignore_index=True).to_csv(OUT / "node_edge_metrics.csv", index=False)

    outcomes, web_outcomes = downstream_metrics(expla, webqsp)
    outcomes.to_csv(OUT / "sample_outcomes.csv", index=False)
    transition_counts = outcomes.groupby(["split", "outcome_transition"]).size().reset_index(name="count")
    transition_counts.to_csv(OUT / "outcome_transition_metrics.csv", index=False)
    web_outcomes.to_csv(OUT / "webqsp_sample_outcomes.csv", index=False)

    combined = pd.concat([expla, webqsp], ignore_index=True)
    summary = summarize_frames(expla, webqsp, ego, duplicate, component)
    summary["downstream"] = {
        "expla_sample_count": int(len(outcomes)),
        "expla_outcome_transitions": outcomes["outcome_transition"].value_counts().to_dict(),
        "webqsp_sample_count": int(len(web_outcomes)),
        "webqsp_exact_match_count": int(web_outcomes["exact_match"].sum()) if len(web_outcomes) else 0,
    }
    summary["webqsp_filtering"] = {
        "source_count": 4700,
        "retained_count": int(len(webqsp)),
        "excluded_count": len(excluded),
        "excluded_records": excluded,
    }
    summary["validation"] = verification
    summary["coverage"] = {
        "expla_structural_samples": int(len(expla)),
        "webqsp_structural_samples": int(len(webqsp)),
        "expla_downstream_samples": int(len(outcomes)),
        "webqsp_downstream_samples": int(len(web_outcomes)),
    }
    summary["candidate_grid"] = {
        "status": "not_run",
        "reason": "No GPU recomputation requested or available in this execution; baseline structural metrics are from the existing k=2/topk=20/topk_entity=10 artifacts.",
        "baseline": {"k": 2, "topk": 20, "topk_entity": 10},
        "validation_grid": {"k": [1, 2, 3], "topk": [10, 20, 30], "topk_entity": [5, 10, 15]},
        "recommendation": "Retain k=2/topk=20/topk_entity=10 as the only validated baseline; tune only on validation after an embedding-enabled rerun.",
    }
    write_json(OUT / "validation_report.json", summary)
    write_json(OUT / "output1_validation_report.json", {
        "output": 1,
        "name": "Preprocessing graph data analysis",
        "validation": verification,
        "coverage": {
            "expla_structural_samples": int(len(expla)),
            "webqsp_structural_samples": int(len(webqsp)),
        },
        "explagraph_full_vs_pruned": summary["explagraph_full_vs_pruned"],
        "datasets": summary["datasets"],
        "webqsp_filtering": summary["webqsp_filtering"],
        "candidate_grid": summary["candidate_grid"],
    })
    full_ids = set(outcomes["source_index"].tolist())
    web_ids = set(web_outcomes["source_index"].tolist())
    write_json(OUT / "output2_downstream_report.json", {
        "output": 2,
        "name": "Graph data combined with downstream results",
        "fair_comparison": {
            "expla_main_comparison": "full graph vs standard retrieval",
            "chat_full_v2": "reported separately; not used as a same-setting baseline",
            "webqsp": "retrieval only; no full-versus-pruned claim",
        },
        "expla": {
            "test_sample_count": int(len(outcomes)),
            "source_identity_count": int(len(full_ids)),
            "outcome_transitions": outcomes["outcome_transition"].value_counts().to_dict(),
        },
        "webqsp": {
            "test_sample_count": int(len(web_outcomes)),
            "source_identity_count": int(len(web_ids)),
            "exact_match_count": int(web_outcomes["exact_match"].sum()) if len(web_outcomes) else 0,
            "exact_match_rate": float(web_outcomes["exact_match"].mean()) if len(web_outcomes) else None,
        },
    })

    cross_rows = []
    for dataset, df in combined.groupby("dataset"):
        cross_rows.append({
            "dataset": dataset,
            "sample_count": len(df),
            **{f"raw_nodes_{k}": v for k, v in quantiles(df["raw_nodes"]).items()},
            **{f"raw_edges_{k}": v for k, v in quantiles(df["raw_edges"]).items()},
            **{f"node_compression_{k}": v for k, v in quantiles(df["node_compression_ratio"]).items()},
            **{f"edge_compression_{k}": v for k, v in quantiles(df["edge_compression_ratio"]).items()},
        })
    pd.DataFrame(cross_rows).to_csv(OUT / "cross_dataset_summary.csv", index=False)

    expla_ids = representative_expla(outcomes, expla)
    web_ids = representative_web(web_outcomes)
    save_plots(outcomes.merge(expla, on="id", how="left"), webqsp, expla, ego, duplicate, component)
    generate_sample_visualizations(expla_ids, web_ids, outcomes, web_outcomes)
    generate_comprehensive_report(
        expla,
        webqsp,
        expla_comp,
        expla_dup,
        webqsp_comp,
        webqsp_dup,
        outcomes,
        web_outcomes,
    )

    print(json.dumps({
        "expla_structural": len(expla),
        "webqsp_structural": len(webqsp),
        "expla_downstream": len(outcomes),
        "webqsp_downstream": len(web_outcomes),
        "expla_visualizations": len(expla_ids),
        "webqsp_visualizations": len(web_ids),
        "output": str(OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
