"""Build or verify a local, explicitly non-training-ready MCQ candidate pool."""

import argparse
import collections
import hashlib
import itertools
import json
import logging
import platform
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Tuple

from src.utils import biographletqa as data

LOGGER = logging.getLogger(__name__)
RAW_FILES = {
    "templates.jsonl": {
        "bytes": 200785508, "md5": "360a97031b24d32c4a325f0114b0387d",
        "sha256": "3a4f5823fb722444e0708f8bc236d1916357c29634e3fc7ac6d43d33612e2573",
    },
    "filtered_ds.jsonl": {
        "bytes": 974793273, "md5": "8308bbf1f24fae96909a7a63ad7a9158",
        "sha256": "aa8053ce4070c7c8a92567fbc2e3e09117ea2b88f02797ac0ebd797df222b07b",
    },
    "20_000_qwen3_MedQA_rephrase.jsonl": {
        "bytes": 221576076, "md5": "ad393a8bffd17160e7358af619c490cb",
        "sha256": "dd01c571ac6787cbe09ff0a54eb38fb356583abe8ad10de107d535b01f37ae90",
    },
}
CATALOGUE_SHA256 = "a9b4e858fd607ad55eeb95ec308fbf299923afb0a7777017b4fcbb769e62f4ee"
POLICY = {
    "version": data.POLICY_VERSION, "k_hop": 2, "flow": "incoming/source_to_target",
    "induced_directed_facts": True, "topk_ego": 2, "merge": "disjoint_no_dedup",
    "bfs": "weak-adjacency, center-first, sorted local-index neighbors and forest roots; all facts",
    "csv": "escaped separate node/fact tables; decoded as one CSV stream",
    "model": data.MODEL, "revision": data.REVISION, "chat_date_string": data.CHAT_DATE,
    "instruction": data.SYSTEM, "total_positions": 8192, "generation_reserve": 8,
    "soft_prefix_positions": 1, "support": "retain_unreviewed_without_entailment_claim",
    "grouping": "provisional_normalized_original_and_mcq_questions_plus_lexical_review_queue",
    "final_sampling_seed": 42, "training_seed": 3,
}


def check_file(path: Path, expected: Mapping[str, Any]) -> Dict[str, Any]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
            md5.update(block)
    observed = {"bytes": path.stat().st_size, "sha256": sha.hexdigest(), "md5": md5.hexdigest()}
    if any(observed[key] != value for key, value in expected.items() if key in observed):
        raise ValueError(f"{path}: integrity mismatch; expected {dict(expected)}, observed {observed}")
    return observed


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(data.canonical_json(value) + "\n")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(data.canonical_json(row) + "\n")
            count += 1
    return count


def seal_snapshot(root: Path, metadata: Dict[str, Any]) -> None:
    if metadata.get("status") not in ("candidate_pool_complete", "sampled_splits_complete") or metadata.get("training_ready") is not False:
        raise ValueError("unsupported preprocessing snapshot status")
    if (root / "manifest.json").exists() or (root / "COMPLETE.json").exists():
        raise ValueError("refusing to overwrite an existing snapshot manifest/completion marker")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"snapshot contains symlink: {path}")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = check_file(path, {})
    write_json(root / "manifest.json", {**metadata, "files": files})
    write_json(root / "COMPLETE.json", {
        "manifest_sha256": check_file(root / "manifest.json", {})["sha256"],
        "status": metadata["status"], "training_ready": False,
    })


def verify_snapshot(root: Path) -> Dict[str, Any]:
    root = root.resolve()
    if not (root / "COMPLETE.json").is_file() or not (root / "manifest.json").is_file():
        raise ValueError("snapshot is incomplete: manifest/completion marker missing")
    if (root / "COMPLETE.json").is_symlink() or (root / "manifest.json").is_symlink():
        raise ValueError("snapshot manifest/completion path must not be a symlink")
    completion = json.loads((root / "COMPLETE.json").read_text())
    check_file(root / "manifest.json", {"sha256": completion["manifest_sha256"]})
    manifest = json.loads((root / "manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        path = root / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts or path.is_symlink() or root not in path.resolve().parents:
            raise ValueError(f"invalid snapshot path: {relative}")
        check_file(path, expected)
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"invalid snapshot symlink path: {path}")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != set(manifest["files"]) | {"manifest.json", "COMPLETE.json"}:
        raise ValueError("snapshot contains unlisted or missing files")
    if (manifest.get("training_ready") is not False
            or manifest.get("status") not in ("candidate_pool_complete", "sampled_splits_complete")
            or completion.get("status") != manifest["status"]
            or completion.get("training_ready") is not False):
        raise ValueError("unexpected preprocessing completion status")
    return manifest


def load_sources(raw: Path, shapes: Mapping[int, set]) -> Tuple[dict, dict, dict, dict, list, dict]:
    import ijson

    valid, rejected, source_ids = {}, [], set()
    entries = 0
    with (raw / "20_000_qwen3_MedQA_rephrase.jsonl").open("rb") as handle:
        for key, row in ijson.kvitems(handle, ""):
            entries += 1
            if not key.isdecimal() or int(key) in source_ids:
                raise ValueError(f"duplicate/non-numeric MCQ source key: {key}")
            source_ids.add(int(key))
            qa, reasons = data.validate_mcq(key, row)
            if reasons:
                rejected.append({"source_key": key, "reasons": reasons})
            else:
                valid[qa["id"]] = qa
    if entries != 20000 or len(valid) != 19958 or len(rejected) != 42:
        raise ValueError(f"MCQ accounting differs from pinned release: {entries}/{len(valid)}/{len(rejected)}")
    accepted, original_questions, accepted_lines = {}, {}, {}
    accepted_ids = set()
    for line_number, row in data.iter_jsonl(raw / "filtered_ds.jsonl"):
        data.validate_graph(row, shapes)
        source_id = row["id"]
        if source_id in accepted_ids:
            raise ValueError(f"duplicate accepted source ID {source_id}")
        accepted_ids.add(source_id)
        if any(not isinstance(row.get(field), str) or not row[field].strip() for field in ("question", "answer")):
            raise ValueError(f"record {source_id}: invalid accepted question/answer")
        if source_id in source_ids:
            accepted[source_id] = {field: row[field] for field in data.GRAPH_FIELDS}
            original_questions[source_id] = row["question"]
            accepted_lines[source_id] = line_number
    if len(accepted_ids) != 119856 or set(accepted) != source_ids:
        raise ValueError("accepted count or full MCQ/accepted join differs from release")
    records, graphs, template_ids = {}, {}, set()
    for line_number, row in data.iter_jsonl(raw / "templates.jsonl"):
        data.validate_graph(row, shapes)
        source_id = row["id"]
        if source_id in template_ids:
            raise ValueError(f"duplicate template source ID {source_id}")
        template_ids.add(source_id)
        if source_id in valid:
            qa, graph = data.canonical_pair(valid[source_id], accepted[source_id], row)
            qa["provenance"].update({"accepted_line": accepted_lines[source_id], "template_line": line_number})
            records[source_id], graphs[source_id] = qa, graph
    if len(template_ids) != 269574 or set(records) != set(valid):
        raise ValueError("template count or valid-MCQ/template join differs from release")
    counts = {
        "mcq_entries": entries, "schema_rejected": len(rejected), "schema_valid_joined": len(records),
        "accepted_records": len(accepted_ids), "template_records": len(template_ids),
        "all_mcq_accepted_joins": len(accepted),
    }
    return records, graphs, original_questions, accepted_lines, rejected, counts


def token_budget(qa: dict, graph: dict, tokenizer: Any) -> dict:
    strings, tags = [], []
    selections = 0
    for centers in itertools.permutations(range(graph["num_nodes"]), min(POLICY["topk_ego"], graph["num_nodes"])):
        selections += 1
        expected = data.disjoint_occurrences(graph, centers)
        views = data.serialize_views(graph, centers)
        if data.decode_bfs(views["BFS"]) != expected or data.decode_csv(views["CSV"]) != expected:
            raise ValueError(f"record {qa['id']}, centers {centers}: paired occurrence round-trip failed")
        for view, graph_text in views.items():
            conversation = data.chat_messages(qa, graph_text)
            inference = tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True, date_string=data.CHAT_DATE
            )
            training = tokenizer.apply_chat_template(
                conversation + [{"role": "assistant", "content": qa["label"]}],
                tokenize=False, add_generation_prompt=False, date_string=data.CHAT_DATE
            )
            if training != inference + qa["label"] + "<|eot_id|>":
                raise ValueError("official chat template no longer has the approved letter/turn-end contract")
            strings.extend((inference, training))
            tags.extend(((view, "infer"), (view, "train")))
    encodings = tokenizer(strings, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    maxima = collections.defaultdict(int)
    target_ids = tokenizer.encode(qa["label"] + "<|eot_id|>", add_special_tokens=False)
    if len(target_ids) != 2 or target_ids[-1] != 128009 or POLICY["generation_reserve"] < len(target_ids):
        raise ValueError("invalid label/end-token encoding or insufficient generation reserve")
    if len(encodings) != len(tags):
        raise ValueError("tokenizer dropped prompt variants")
    for token_ids, (view, mode) in zip(encodings, tags):
        if mode == "train" and token_ids[-2:] != target_ids:
            raise ValueError("training target suffix changed tokenization at the chat boundary")
        length = len(token_ids) + POLICY["soft_prefix_positions"]
        if mode == "infer":
            length += POLICY["generation_reserve"]
        key = mode + "_" + view
        maxima[key] = max(maxima[key], length)
    maximum = max(maxima.values())
    return {
        "id": qa["id"], "graph_sha256": graph["graph_sha256"], "max_positions": dict(maxima),
        "paired_max_positions": maximum, "ordered_selections": selections,
        "eligible_for_sampling_token_gate": maximum <= POLICY["total_positions"],
        "reasons": [] if maximum <= POLICY["total_positions"] else ["paired_token_overflow"],
    }


def summarize(values: list) -> dict:
    ordered = sorted(values)
    return {
        "min": ordered[0], "p50": ordered[(len(ordered) - 1) // 2],
        "p95": ordered[int((len(ordered) - 1) * 0.95)],
        "p99": ordered[int((len(ordered) - 1) * 0.99)], "max": ordered[-1],
    }


def build_pool(raw: Path, output_root: Path, catalogue_path: Path) -> Path:
    import huggingface_hub
    import jinja2
    import tokenizers
    import transformers
    from transformers import AutoTokenizer

    raw, output_root = raw.resolve(), output_root.resolve()
    if raw == output_root or raw in output_root.parents or output_root in raw.parents:
        raise ValueError("output root must be separate from immutable raw storage")
    receipts = {}
    for name, expected in RAW_FILES.items():
        LOGGER.info("Checking immutable raw integrity: %s", name)
        receipts[name] = check_file(raw / name, expected)
    catalogue_receipt = check_file(catalogue_path, {"sha256": CATALOGUE_SHA256})
    catalogue = json.loads(catalogue_path.read_text())
    shapes = data.motif_shapes(catalogue)
    if set(shapes) != set(range(30)):
        raise ValueError("official catalogue must contain IDs 0-29; only 1-29 are retained")
    LOGGER.info("Validating and joining full released MCQ, accepted QA and templates")
    records, graphs, originals, _, rejected, counts = load_sources(raw, shapes)
    LOGGER.info("Canonical pool: %d; schema exclusions: %d", len(records), len(rejected))
    tokenizer = AutoTokenizer.from_pretrained(data.MODEL, revision=data.REVISION)
    versions = {
        "python": platform.python_version(), "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__, "huggingface_hub": huggingface_hub.__version__,
        "jinja2": jinja2.__version__,
    }
    import ijson
    versions["ijson"] = ijson.__version__
    identity = {
        "policy": POLICY, "raw_receipts": receipts, "catalogue": catalogue_receipt,
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "code_sha256": {path.name: check_file(path, {})["sha256"]
                        for path in (Path(__file__), Path(data.__file__))},
        "versions": versions,
    }
    snapshot_id = "mcq-pool-v1-" + data.digest(identity)[:16]
    output = output_root / snapshot_id
    output.mkdir(parents=True, exist_ok=False)
    LOGGER.info("Writing new snapshot %s; existing snapshots will never be overwritten", output)
    write_json(output / "policy.json", identity)
    write_json(output / "raw-receipts.json", {
        "release": "10.5281/zenodo.17381119",
        "files": {name: {**receipt, "url": f"https://zenodo.org/api/records/17381119/files/{name}/content"}
                  for name, receipt in receipts.items()},
        "motif_catalogue": {
            **catalogue_receipt,
            "upstream": "BioGraphletQA/1-kg_processing/graphlet_extraction/graphlets.json",
            "repository_revision": "b3d3e3d69787a7e639a0b1453efc6f536cfd488d",
        },
    })
    write_json(output / "motif-catalogue.json", catalogue)
    tokenizer.save_pretrained(output / "tokenizer")
    ordered_ids = sorted(records)
    write_jsonl(output / "canonical/qa.jsonl", (records[source_id] for source_id in ordered_ids))
    write_jsonl(output / "canonical/record-graphlets.jsonl", (graphs[source_id] for source_id in ordered_ids))
    write_jsonl(output / "candidates/record-egos.jsonl", (
        {"id": source_id, "graph_sha256": graphs[source_id]["graph_sha256"],
         "k_hop": 2, "flow": POLICY["flow"], "egos": data.build_candidates(graphs[source_id])}
        for source_id in ordered_ids
    ))
    write_jsonl(output / "audit/rejections.jsonl", sorted(rejected, key=lambda row: int(row["source_key"])))
    groups = data.build_groups(records.values(), originals)
    write_jsonl(output / "groups/provisional.jsonl", groups)
    write_jsonl(output / "groups/question-fingerprints.jsonl", (
        {"id": source_id,
         "mcq_question_sha256": data.digest(data.normalize_question(records[source_id]["question"])),
         "original_question_sha256": data.digest(data.normalize_question(originals[source_id]))}
        for source_id in ordered_ids
    ))
    pair_count = write_jsonl(output / "groups/review-candidates.jsonl", data.review_pairs(records.values()))
    metrics, eligible_motifs, eligible_labels = collections.defaultdict(list), collections.Counter(), collections.Counter()
    budget_path = output / "audit/token-eligibility.jsonl"
    budget_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_selections = 0
    with budget_path.open("x", encoding="utf-8", newline="\n") as handle:
        for index, source_id in enumerate(ordered_ids, 1):
            budget = token_budget(records[source_id], graphs[source_id], tokenizer)
            handle.write(data.canonical_json(budget) + "\n")
            ordered_selections += budget["ordered_selections"]
            for key, length in {**budget["max_positions"], "paired": budget["paired_max_positions"]}.items():
                metrics[key].append(length)
            if budget["eligible_for_sampling_token_gate"]:
                eligible_motifs[records[source_id]["graphlet_id"]] += 1
                eligible_labels[records[source_id]["label"]] += 1
            if index % 1000 == 0:
                LOGGER.info("Paired exact-tokenizer/occurrence preflight: %d/%d", index, len(records))
    candidate_counts = collections.Counter()
    for graph in graphs.values():
        for candidate in data.build_candidates(graph):
            candidate_counts["egos"] += 1
            candidate_counts["node_occurrences"] += len(candidate["node_indices"])
            candidate_counts["fact_occurrences"] += len(candidate["edge_indices"])
            candidate_counts["edge_free_egos"] += not candidate["edge_indices"]
    group_sizes = [len(group["qa_ids"]) for group in groups]
    summary = {
        **counts, "support_status_counts": {"unreviewed": len(records)},
        "motif_counts": dict(sorted(collections.Counter(row["graphlet_id"] for row in records.values()).items())),
        "label_counts": dict(sorted(collections.Counter(row["label"] for row in records.values()).items())),
        "token_eligible": sum(eligible_motifs.values()),
        "token_overflow": len(records) - sum(eligible_motifs.values()),
        "token_eligible_motif_counts": dict(sorted(eligible_motifs.items())),
        "token_eligible_label_counts": dict(sorted(eligible_labels.items())),
        "token_positions": {key: summarize(values) for key, values in metrics.items()},
        "ordered_selections_preflighted": ordered_selections,
        "full_prompt_tokenizations": ordered_selections * 4,
        "candidate_counts": dict(candidate_counts), "provisional_groups": len(groups),
        "nonsingleton_groups": sum(size > 1 for size in group_sizes),
        "largest_group": max(group_sizes), "lexical_review_pairs": pair_count,
        "paraphrase_review_complete": False,
    }
    write_json(output / "audit/summary.json", summary)
    write_json(output / "audit/gates.json", {
        "raw_integrity_and_full_schema": "PASS", "canonical_joins_and_identity": "PASS",
        "all_local_ego_memberships": "PASS",
        "all_admissible_top2_paired_occurrence_roundtrips_and_token_preflight": "PASS",
        "graph_support": "UNREVIEWED_RETAINED_BY_APPROVAL", "group_review": "BLOCKED_PENDING_REVIEW",
        "final_3000_sampling_and_splits": "NOT_RUN", "feature_embeddings": "NOT_RUN",
        "cosine_retrieval_and_frozen_selected_views": "NOT_RUN", "pyg_runtime_parity": "UNVERIFIED",
        "training_gpu_fit": "NOT_RUN", "drive_upload_readback": "NOT_RUN",
    })
    write_json(output / "groups/review-status.json", {
        "status": "pending_review", "provisional_groups": len(groups), "lexical_pairs": pair_count,
        "screen": "NFKC/casefold/whitespace exact closure plus MCQ word-trigram Jaccard >=0.8",
        "limitations": "Lexical candidates are not exhaustive semantic paraphrases; no reviewer decisions were fabricated.",
        "blocks": ["final_3000_sampling", "final_splits", "training_ready_publication"],
    })
    seal_snapshot(output, {
        "schema_version": 1, "snapshot_id": snapshot_id, "status": "candidate_pool_complete",
        "training_ready": False, "identity": identity, "counts": summary,
        "missing_for_training": [
            "approved grouping review", "joint 3000 sampling/splits",
            "pinned feature extraction", "cosine selections and actual selected-view caches",
            "model integration and GPU validation",
        ],
    })
    verify_snapshot(output)
    LOGGER.info("Candidate pool sealed and verified; NOT training-ready: %s", output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--build", action="store_true", help="build the entire approved candidate pool")
    operation.add_argument("--verify", type=Path, metavar="SNAPSHOT", help="verify full snapshot read-back checksums")
    parser.add_argument("--raw-dir", type=Path, default=Path("dataset/biographletqa/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("dataset/biographletqa/processed"))
    parser.add_argument("--motif-catalogue", type=Path,
                        default=Path("BioGraphletQA/1-kg_processing/graphlet_extraction/graphlets.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.verify:
        manifest = verify_snapshot(args.verify)
        print(data.canonical_json({
            "verified": True, "status": manifest["status"], "training_ready": manifest["training_ready"],
            "files": len(manifest["files"]),
        }))
    else:
        output = build_pool(args.raw_dir, args.output_root, args.motif_catalogue)
        print(data.canonical_json({"snapshot": str(output), "training_ready": False}))


if __name__ == "__main__":
    main()
