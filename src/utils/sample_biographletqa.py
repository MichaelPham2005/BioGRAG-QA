"""Freeze approved whole-group BioGraphletQA-3000 IDs and stratified splits."""

import argparse
import collections
import json
import logging
import platform
import random
import shutil
from pathlib import Path
from typing import Dict, Mapping

from src.utils import biographletqa as data
from src.utils.preprocess_biographletqa import (
    check_file,
    seal_snapshot,
    summarize,
    verify_snapshot,
    write_json,
    write_jsonl,
)

LOGGER = logging.getLogger(__name__)
SPLITS = ("train", "validation", "test")
VERSION = "biographletqa-grouped-sampling-v1"
SEED = 42


def _index_inputs(records: list, groups: list, eligible: Mapping[int, bool], cells: dict) -> dict:
    index = {}
    for row in records:
        source_id, motif = row["id"], row["graphlet_id"]
        if type(source_id) is not int or type(motif) is not int or not 1 <= motif <= 29 or source_id in index:
            raise ValueError("invalid or duplicate canonical source ID/motif")
        index[source_id] = row
    if not index or set(eligible) != set(index) or any(type(value) is not bool for value in eligible.values()):
        raise ValueError("eligibility must cover every canonical source ID exactly")
    motifs = {row["graphlet_id"] for row in records}
    if (set(cells) != set(SPLITS)
            or any(set(cells[split]) != motifs for split in SPLITS)
            or any(type(value) is not int or value <= 0 for split in SPLITS for value in cells[split].values())):
        raise ValueError("split/motif quotas must be positive integers covering every motif")
    members, group_ids = set(), set()
    for group in groups:
        ids = group["qa_ids"]
        if (not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids)
                or len(set(ids)) != len(ids) or members.intersection(ids)
                or group["group_id"] in group_ids or group["group_id"] != data.digest(sorted(ids))):
            raise ValueError("invalid group partition or group identity")
        members.update(ids)
        group_ids.add(group["group_id"])
    if members != set(index):
        raise ValueError("group partition must cover all canonical records without extras")
    return index


def allocate_groups(records: list, groups: list, eligible: Mapping[int, bool], cells: dict, seed: int) -> Dict[int, str]:
    index = _index_inputs(records, groups, eligible, cells)
    remaining = {split: dict(cells[split]) for split in SPLITS}
    singleton_counts = collections.Counter(
        index[group["qa_ids"][0]]["graphlet_id"]
        for group in groups if len(group["qa_ids"]) == 1 and eligible[group["qa_ids"][0]]
    )
    required = {motif: sum(cells[split][motif] for split in SPLITS) for motif in cells["train"]}
    # This bound guarantees completion even if every non-singleton is skipped.
    shortages = {motif: [singleton_counts[motif], count]
                 for motif, count in required.items() if singleton_counts[motif] < count}
    if shortages:
        raise ValueError(
            f"insufficient singleton capacity for guaranteed-completion allocator: {shortages}; "
            "this is not a proof of global infeasibility; stop for a joint-solver/policy review"
        )
    ordered = sorted(groups, key=lambda group: group["group_id"])
    rng = random.Random(seed)
    rng.shuffle(ordered)
    assignments = {}
    for group in ordered:
        ids = sorted(group["qa_ids"])
        if not all(eligible[source_id] for source_id in ids):
            continue
        needs = collections.Counter(index[source_id]["graphlet_id"] for source_id in ids)
        choices = [split for split in SPLITS if all(
            remaining[split][motif] >= count for motif, count in needs.items()
        )]
        if not choices:
            continue
        weights = [sum(remaining[split].values()) for split in choices]
        draw = rng.randrange(sum(weights))
        chosen = choices[-1]
        for split, weight in zip(choices, weights):
            if draw < weight:
                chosen = split
                break
            draw -= weight
        for motif, count in needs.items():
            remaining[chosen][motif] -= count
        assignments.update({source_id: chosen for source_id in ids})
        if not any(value for split in SPLITS for value in remaining[split].values()):
            break
    if any(value for split in SPLITS for value in remaining[split].values()):
        raise ValueError(f"grouped allocation did not fill declared cells: {remaining}")
    validate_allocation(records, groups, eligible, cells, assignments)
    return dict(sorted(assignments.items()))


def validate_allocation(records: list, groups: list, eligible: Mapping[int, bool], cells: dict, assignments: dict) -> None:
    index = _index_inputs(records, groups, eligible, cells)
    observed = {split: collections.Counter() for split in SPLITS}
    for source_id, split in assignments.items():
        if source_id not in index or split not in SPLITS or not eligible[source_id]:
            raise ValueError("assignment references an unknown/ineligible record or invalid split")
        observed[split][index[source_id]["graphlet_id"]] += 1
    for group in groups:
        selected = set(group["qa_ids"]).intersection(assignments)
        if selected and selected != set(group["qa_ids"]):
            raise ValueError(f"partially selected group: {group['group_id']}")
        if len({assignments[source_id] for source_id in selected}) > 1:
            raise ValueError(f"group crosses splits: {group['group_id']}")
    if any(dict(observed[split]) != cells[split] for split in SPLITS):
        raise ValueError("actual motif/split counts do not match frozen quotas")


def make_quotas() -> dict:
    rng = random.Random(SEED)
    motifs = list(range(1, 30))
    rng.shuffle(motifs)
    remainder = motifs[:13]
    totals = {motif: 103 + (motif in remainder) for motif in range(1, 30)}
    cells = {split: {} for split in SPLITS}
    for split in ("validation", "test"):
        order = list(range(1, 30))
        rng.shuffle(order)
        extra = set(order[:10])
        cells[split] = {motif: 10 + (motif in extra) for motif in range(1, 30)}
    cells["train"] = {
        motif: totals[motif] - cells["validation"][motif] - cells["test"][motif]
        for motif in range(1, 30)
    }
    return {
        "seed": SEED, "remainder_motifs_in_seeded_order": remainder,
        "motif_totals": totals, "split_motif_counts": cells,
        "split_totals": {split: sum(cells[split].values()) for split in SPLITS},
        "method": "seeded 13 remainder motifs; 10/11 rows per motif in validation and test; train receives the remainder",
    }


def load_index(path: Path) -> dict:
    index = {}
    for _, row in data.iter_jsonl(path):
        source_id = row["id"]
        if type(source_id) is not int or source_id in index:
            raise ValueError(f"{path}: invalid/duplicate source ID")
        index[source_id] = row
    return index


def approve_groups(groups: list, review: dict, snapshot_id: str) -> list:
    approval = review.get("sampling_approval", {})
    if (review.get("snapshot_id") != snapshot_id or review.get("final_sampling_unblocked") is not True
            or approval.get("approved") is not True
            or approval.get("grouping_policy") != "reviewed_normalized_questions_conservative_uncertain"
            or approval.get("keep_uncertain_together") is not True
            or approval.get("remaining_paraphrase_risk_accepted") is not True
            or review.get("semantic_paraphrase_separation_certified") is not False):
        raise ValueError("explicit, matching grouping-risk/sampling approval is required")
    decisions = {}
    for decision in review["decisions"]:
        group_id = decision["group_id"]
        if group_id in decisions:
            raise ValueError("repeated group review decision")
        decisions[group_id] = decision
    non_singletons = {group["group_id"] for group in groups if len(group["qa_ids"]) > 1}
    if set(decisions) != non_singletons:
        raise ValueError("review decisions must cover exactly the non-singleton pool groups")
    approved = []
    for group in sorted(groups, key=lambda row: row["group_id"]):
        ids = sorted(group["qa_ids"])
        decision = decisions.get(group["group_id"])
        if decision is not None:
            if sorted(decision["qa_ids"]) != ids or decision["decision"] not in ("keep_together", "uncertain"):
                raise ValueError("review does not match the retained whole-group constraint")
            semantic_status = decision["decision"]
        else:
            semantic_status = "not_semantically_reviewed_singleton"
        approved.append({
            **group, "qa_ids": ids, "status": "approved_split_constraint_with_disclosed_risk",
            "semantic_duplicate_status": semantic_status,
        })
    return approved


def _int_cells(quotas: dict) -> dict:
    return {split: {int(motif): count for motif, count in quotas["split_motif_counts"][split].items()}
            for split in SPLITS}


def verify_sample(root: Path) -> dict:
    manifest = verify_snapshot(root)
    validate_sample_contents(root, manifest)
    return manifest


def validate_sample_contents(root: Path, manifest: dict) -> None:
    if manifest["status"] != "sampled_splits_complete":
        raise ValueError("not a frozen sampled/split snapshot")
    identity = manifest["identity"]
    if manifest["snapshot_id"] != "mcq-3000-v1-" + data.digest(identity)[:16]:
        raise ValueError("snapshot ID does not bind its sampling identity")
    check_file(root / "input-pool-manifest.json", {"sha256": identity["parent_manifest_sha256"]})
    check_file(root / "grouping-review.json", {"sha256": identity["review_sha256"]})
    qas = load_index(root / "canonical/qa.jsonl")
    graphs = load_index(root / "canonical/record-graphlets.jsonl")
    candidates = load_index(root / "candidates/record-egos.jsonl")
    budgets = load_index(root / "audit/token-eligibility.jsonl")
    fingerprints = load_index(root / "audit/question-fingerprints.jsonl")
    if len(qas) != 3000 or any(set(rows) != set(qas) for rows in (graphs, candidates, budgets, fingerprints)):
        raise ValueError("sample must contain exactly 3000 aligned unique records")
    pool_groups = [row for _, row in data.iter_jsonl(root / "audit/pool-group-constraints.jsonl")]
    group_for_id = {}
    for group in pool_groups:
        if group["group_id"] != data.digest(sorted(group["qa_ids"])):
            raise ValueError("invalid parent group identity")
        for source_id in group["qa_ids"]:
            if source_id in group_for_id:
                raise ValueError("parent group partition overlaps")
            group_for_id[source_id] = group["group_id"]
    review = json.loads((root / "grouping-review.json").read_text())
    approved = approve_groups(pool_groups, review, manifest["identity"]["parent_snapshot_id"])
    selected_groups = [group for group in approved if set(group["qa_ids"]).intersection(qas)]
    stored_groups = [row for _, row in data.iter_jsonl(root / "groups.jsonl")]
    if stored_groups != selected_groups:
        raise ValueError("stored selected groups differ from approved whole-group constraints")
    eligible = {}
    for source_id, qa in qas.items():
        graph, budget = graphs[source_id], budgets[source_id]
        payload = {key: value for key, value in graph.items() if key != "graph_sha256"}
        graph_sha = data.digest(payload)
        if any(row["graph_sha256"] != graph_sha for row in (graph, qa, candidates[source_id], budget)):
            raise ValueError("canonical/candidate/eligibility graph signature mismatch")
        if budget["paired_max_positions"] != max(budget["max_positions"].values()):
            raise ValueError("invalid paired token maximum")
        eligible[source_id] = (
            budget["eligible_for_sampling_token_gate"] is True
            and budget["paired_max_positions"] <= 8192 and not budget["reasons"]
        )
        if qa["support_status"] != "unreviewed":
            raise ValueError("sample silently changed the approved graph-support policy")
    assignments = {}
    for split in SPLITS:
        for _, row in data.iter_jsonl(root / "splits" / f"{split}.jsonl"):
            source_id = row["id"]
            if source_id not in qas or source_id in assignments:
                raise ValueError("split membership is unknown or duplicated")
            if row["group_id"] != group_for_id[source_id] or row["graph_sha256"] != qas[source_id]["graph_sha256"]:
                raise ValueError("split row has incorrect group/graph identity")
            assignments[source_id] = split
    quotas = json.loads((root / "quotas.json").read_text())
    if quotas != json.loads(data.canonical_json(make_quotas())):
        raise ValueError("quota policy differs from the frozen seed-42 contract")
    validate_allocation(list(qas.values()), selected_groups, eligible, _int_cells(quotas), assignments)
    seen = {}
    for source_id, row in fingerprints.items():
        if row["mcq_question_sha256"] != data.digest(data.normalize_question(qas[source_id]["question"])):
            raise ValueError("selected question differs from its grouping fingerprint")
        for key in ("mcq_question_sha256", "original_question_sha256"):
            fingerprint = row[key]
            if fingerprint in seen and seen[fingerprint] != assignments[source_id]:
                raise ValueError("normalized original/MCQ question fingerprint crosses splits")
            seen[fingerprint] = assignments[source_id]
    parent = json.loads((root / "input-pool-manifest.json").read_text())
    if (parent["snapshot_id"] != identity["parent_snapshot_id"]
            or len(group_for_id) != parent["counts"]["schema_valid_joined"]
            or len(pool_groups) != parent["counts"]["provisional_groups"]):
        raise ValueError("child constraints do not cover the declared parent pool")
    if (manifest["counts"]["selected_records"] != len(assignments)
            or manifest["counts"]["split_counts"] != quotas["split_totals"]):
        raise ValueError("manifest counts disagree with verified sample/splits")


def build_sample(pool: Path, review_path: Path, output_root: Path) -> Path:
    pool, output_root = pool.resolve(), output_root.resolve()
    if pool == output_root or pool in output_root.parents:
        raise ValueError("derived output must not be written inside the sealed source pool")
    parent = verify_snapshot(pool)
    if parent["status"] != "candidate_pool_complete":
        raise ValueError("sampling requires the complete canonical input pool")
    review = json.loads(review_path.read_text())
    groups = [row for _, row in data.iter_jsonl(pool / "groups/provisional.jsonl")]
    approved_groups = approve_groups(groups, review, parent["snapshot_id"])
    qas = load_index(pool / "canonical/qa.jsonl")
    graphs = load_index(pool / "canonical/record-graphlets.jsonl")
    candidates = load_index(pool / "candidates/record-egos.jsonl")
    budgets = load_index(pool / "audit/token-eligibility.jsonl")
    fingerprints = load_index(pool / "groups/question-fingerprints.jsonl")
    if any(set(rows) != set(qas) for rows in (graphs, candidates, budgets, fingerprints)):
        raise ValueError("parent canonical/candidate/token inputs are not aligned")
    if check_file(Path(data.__file__), {})["sha256"] != parent["identity"]["code_sha256"]["biographletqa.py"]:
        raise ValueError("serializer/chat code changed; repeat full preselection token eligibility first")
    eligible = {
        source_id: row["eligible_for_sampling_token_gate"] is True
        and row["paired_max_positions"] <= 8192 and not row["reasons"]
        for source_id, row in budgets.items()
    }
    quotas = make_quotas()
    cells = quotas["split_motif_counts"]
    chosen = allocate_groups(list(qas.values()), approved_groups, eligible, cells, SEED)
    replay = allocate_groups(list(reversed(list(qas.values()))), list(reversed(approved_groups)), eligible, cells, SEED)
    if replay != chosen:
        raise ValueError("source-order-independent sampling replay failed")
    identity = {
        "version": VERSION, "seed": SEED, "python": platform.python_version(),
        "parent_snapshot_id": parent["snapshot_id"],
        "parent_manifest_sha256": check_file(pool / "manifest.json", {})["sha256"],
        "review_sha256": check_file(review_path, {})["sha256"],
        "code_sha256": {path.name: check_file(path, {})["sha256"]
                        for path in (Path(__file__), Path(data.__file__),
                                     Path(__file__).with_name("preprocess_biographletqa.py"))},
        "group_sampling": "sorted group-ID order shuffled once; first fitting whole groups; integer-weighted remaining split capacity",
        "completion_proof": "eligible singleton count per motif >= full motif quota; all groups scanned without replacement",
        "risk": "known normalized-question groups retained; uncertain group kept conservatively; residual semantic paraphrase risk explicitly accepted",
        "quotas": quotas,
    }
    identity = json.loads(data.canonical_json(identity))
    output = output_root / ("mcq-3000-v1-" + data.digest(identity)[:16])
    output.mkdir(parents=True, exist_ok=False)
    ids = sorted(chosen)
    group_for_id = {source_id: group["group_id"] for group in approved_groups for source_id in group["qa_ids"]}
    selected_groups = [group for group in approved_groups if any(source_id in chosen for source_id in group["qa_ids"])]
    for relative, rows in (
        ("canonical/qa.jsonl", qas), ("canonical/record-graphlets.jsonl", graphs),
        ("candidates/record-egos.jsonl", candidates), ("audit/token-eligibility.jsonl", budgets),
        ("audit/question-fingerprints.jsonl", fingerprints),
    ):
        write_jsonl(output / relative, (rows[source_id] for source_id in ids))
    write_jsonl(output / "groups.jsonl", selected_groups)
    write_jsonl(output / "audit/pool-group-constraints.jsonl", approved_groups)
    shutil.copyfile(review_path, output / "grouping-review.json")
    write_json(output / "quotas.json", quotas)
    for split in SPLITS:
        write_jsonl(output / "splits" / f"{split}.jsonl", (
            {"id": source_id, "group_id": group_for_id[source_id],
             "graph_sha256": qas[source_id]["graph_sha256"], "graphlet_id": qas[source_id]["graphlet_id"]}
            for source_id in ids if chosen[source_id] == split
        ))
    for source, destination in (
        ("manifest.json", "input-pool-manifest.json"), ("policy.json", "source-pool-policy.json"),
        ("raw-receipts.json", "raw-receipts.json"), ("motif-catalogue.json", "motif-catalogue.json"),
        ("audit/rejections.jsonl", "audit/source-rejections.jsonl"),
    ):
        shutil.copyfile(pool / source, output / destination)
    shutil.copytree(pool / "tokenizer", output / "tokenizer")
    summary = {
        "selected_records": len(chosen), "unselected_records": len(qas) - len(chosen),
        "pool_records": len(qas), "eligible_pool_records": sum(eligible.values()),
        "source_schema_rejected": parent["counts"]["schema_rejected"],
        "individual_token_ineligible_records": len(qas) - sum(eligible.values()),
        "group_excluded_records": sum(len(group["qa_ids"]) for group in approved_groups
                                      if not all(eligible[source_id] for source_id in group["qa_ids"])),
        "pool_motif_capacity": dict(sorted(collections.Counter(row["graphlet_id"] for row in qas.values()).items())),
        "eligible_singleton_capacity": dict(sorted(collections.Counter(
            qas[group["qa_ids"][0]]["graphlet_id"] for group in approved_groups
            if len(group["qa_ids"]) == 1 and eligible[group["qa_ids"][0]]
        ).items())),
        "selected_groups": len(selected_groups),
        "selected_nonsingleton_groups": [group["qa_ids"] for group in selected_groups if len(group["qa_ids"]) > 1],
        "selected_motif_counts": dict(sorted(collections.Counter(qas[source_id]["graphlet_id"] for source_id in ids).items())),
        "selected_label_counts": dict(sorted(collections.Counter(qas[source_id]["label"] for source_id in ids).items())),
        "pool_label_counts": dict(sorted(collections.Counter(row["label"] for row in qas.values()).items())),
        "selected_paired_positions": summarize([budgets[source_id]["paired_max_positions"] for source_id in ids]),
        "pool_paired_positions": summarize([row["paired_max_positions"] for row in budgets.values()]),
        "split_counts": {split: sum(value == split for value in chosen.values()) for split in SPLITS},
        "split_label_counts": {
            split: dict(sorted(collections.Counter(qas[source_id]["label"] for source_id in ids if chosen[source_id] == split).items()))
            for split in SPLITS
        },
        "all_29_motifs_per_split": True, "cross_split_groups": 0, "partially_selected_groups": 0,
        "order_independent_replay": True, "seed_search_or_retries": 0,
        "semantic_paraphrase_separation_certified": False,
        "support_status_counts": {"unreviewed": len(chosen)},
    }
    write_json(output / "audit/sampling.json", summary)
    write_json(output / "audit/gates.json", {
        "grouping_policy": "APPROVED_WITH_DISCLOSED_PARAPHRASE_RISK",
        "uncertain_pair": "CONSERVATIVE_KEEP_TOGETHER_NOT_CONFIRMED_DUPLICATE",
        "motif_quotas_and_unique_ids": "PASS", "grouped_splits_and_all_motif_coverage": "PASS",
        "preselection_token_eligibility": "INHERITED_UNCHANGED_FROM_VERIFIED_POOL",
        "source_order_replay": "PASS", "feature_embeddings": "NOT_RUN",
        "learned_retrieval_selected_views": "NOT_RUN", "training_gpu_fit": "NOT_RUN",
        "drive_upload_readback": "NOT_RUN",
    })
    metadata = {
        "schema_version": 1, "snapshot_id": output.name, "status": "sampled_splits_complete",
        "training_ready": False, "ready_for_feature_extraction": True, "identity": identity,
        "counts": summary,
        "missing_for_training": ["feature embeddings", "cosine selections and actual paired views",
                                 "model integration/gradient/GPU validation"],
    }
    validate_sample_contents(output, metadata)
    seal_snapshot(output, metadata)
    verify_sample(output)
    LOGGER.info("Frozen 3000 IDs and 2400/300/300 grouped splits: %s", output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--build", action="store_true")
    operation.add_argument("--verify", type=Path, metavar="SNAPSHOT")
    parser.add_argument("--pool", type=Path,
                        default=Path("dataset/biographletqa/processed/mcq-pool-v1-d1b1828c8a22ff75"))
    parser.add_argument("--review", type=Path,
                        default=Path("docs/biographletqa_experiments/grouping_review_decisions.json"))
    parser.add_argument("--output-root", type=Path, default=Path("dataset/biographletqa/processed"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.verify:
        manifest = verify_sample(args.verify)
        print(data.canonical_json({
            "verified": True, "status": manifest["status"], "training_ready": False,
            "records": manifest["counts"]["selected_records"], "splits": manifest["counts"]["split_counts"],
        }))
    else:
        output = build_sample(args.pool, args.review, args.output_root)
        print(data.canonical_json({"snapshot": str(output), "training_ready": False}))


if __name__ == "__main__":
    main()
