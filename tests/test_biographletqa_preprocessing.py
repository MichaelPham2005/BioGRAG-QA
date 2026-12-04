import copy
import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from src.utils.biographletqa import (
    build_candidates,
    build_groups,
    canonical_pair,
    decode_bfs,
    decode_csv,
    disjoint_occurrences,
    iter_jsonl,
    motif_shapes,
    normalize_question,
    review_pairs,
    serialize_views,
    validate_graph,
    validate_mcq,
)
from src.utils.preprocess_biographletqa import check_file, seal_snapshot, verify_snapshot
from src.utils.sample_biographletqa import allocate_groups, approve_groups, validate_allocation
from src.utils.biographletqa import digest


def graph():
    return {
        "id": 7, "graphlet_id": 2, "num_nodes": 3,
        "nodes": ["GENE:a", "GENE:b", "PATHWAY:c"],
        "node_names": ['Same | "name"\nFacts', 'Same | "name"\nFacts', "C"],
        "edges": [[0, 1], [1, 0], [1, 2], [2, 0], [0, 1]],
        "edge_labels": ["r", "inverse", 'p | "-->\n', "cycle", "parallel"],
    }


def mcq():
    return {
        "id": 7, "status": "success",
        "medQA_rephrase": {
            "question": "Which protein is not active?",
            "opa": "A. Alpha", "opb": "Beta", "opc": "Gamma",
            "opd": "Delta", "ope": "Epsilon", "cop": " b ",
            "reasoning": "MUST NOT ENTER INPUT",
        },
        "qa": "AUDIT ONLY", "snippets": ["AUDIT ONLY"],
    }


class CanonicalTests(unittest.TestCase):
    def test_strict_mcq_rejections_do_not_repair_targets(self):
        source = mcq()
        parsed, reasons = validate_mcq("7", source)
        self.assertEqual(reasons, [])
        self.assertEqual(parsed["label"], "B")
        self.assertEqual(parsed["options"][0], "A. Alpha")
        for invalid in ("abc", "a,d", "", None):
            source["medQA_rephrase"]["cop"] = invalid
            self.assertIn("invalid_cop", validate_mcq("7", source)[1])
        source = mcq()
        source["medQA_rephrase"]["opb"] = "a. alpha"
        self.assertIn("duplicate_options", validate_mcq("7", source)[1])
        source["medQA_rephrase"]["opb"] = "B."
        self.assertIn("empty_normalized_option", validate_mcq("7", source)[1])
        source = mcq()
        source["id"] = True
        self.assertIn("key_id_mismatch", validate_mcq("7", source)[1])

    def test_roundtrip_preserves_ids_facts_and_target_exclusion(self):
        source = graph()
        qa, _ = validate_mcq("7", mcq())
        accepted = dict(source, question="Original question", answer="AUDIT ONLY")
        canonical_qa, canonical_graph = canonical_pair(qa, accepted, source)
        for field in ("nodes", "node_names", "edges", "edge_labels"):
            self.assertEqual(canonical_graph[field], source[field])
        self.assertEqual(canonical_graph["edge_ids"], list(range(5)))
        self.assertEqual(canonical_qa["support_status"], "unreviewed")
        self.assertNotIn("AUDIT ONLY", json.dumps((canonical_qa, canonical_graph)))
        self.assertNotIn("reasoning", json.dumps(canonical_qa))
        bad = copy.deepcopy(source)
        bad["edge_labels"][0] = "changed"
        with self.assertRaisesRegex(ValueError, "graph mismatch"):
            canonical_pair(qa, accepted, bad)

    def test_graph_validation_checks_shape_and_endpoint_types(self):
        shapes = motif_shapes({"3": [{"id": 2, "nodes": [0, 1, 2],
                                     "edges": [[0, 1], [1, 2], [2, 0]]}]})
        validate_graph(graph(), shapes)
        bad = graph()
        bad["edges"][0][0] = True
        with self.assertRaises(ValueError):
            validate_graph(bad, shapes)
        bad = graph()
        bad["edges"] = [[0, 1], [1, 2]]
        bad["edge_labels"] = ["r", "s"]
        with self.assertRaisesRegex(ValueError, "motif"):
            validate_graph(bad, shapes)
        bad = graph()
        bad["num_nodes"] = 4
        bad["nodes"].append("isolated")
        bad["node_names"].append("isolated")
        with self.assertRaisesRegex(ValueError, "motif"):
            validate_graph(bad, shapes)

    def test_streaming_reader_rejects_oversize_blank_and_nonobjects(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            for content, limit in ((b'{"id":7}\n', 4), (b"\n", 100), (b"[]\n", 100)):
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    list(iter_jsonl(path, max_line_bytes=limit))


class EvidenceTests(unittest.TestCase):
    def test_incoming_two_hops_and_edge_free_center(self):
        source = {
            "nodes": ["a", "b", "c", "d"], "node_names": ["a", "b", "c", "d"],
            "num_nodes": 4, "edges": [[0, 1], [1, 2]], "edge_labels": ["r", "s"],
        }
        candidates = build_candidates(source)
        self.assertEqual(candidates[0], {"center": 0, "node_indices": [0], "edge_indices": []})
        self.assertEqual(candidates[2]["node_indices"], [0, 1, 2])
        self.assertEqual(candidates[2]["edge_indices"], [0, 1])
        self.assertEqual(candidates[3]["node_indices"], [3])
        with self.assertRaises(ValueError):
            disjoint_occurrences(source, (0, 0))
        with self.assertRaises(ValueError):
            disjoint_occurrences(source, (4,))

    def test_both_views_roundtrip_parallel_cycles_names_and_disjoint_copies(self):
        source = graph()
        untouched = copy.deepcopy(source)
        for centers in itertools.permutations(range(3), 2):
            views = serialize_views(source, centers)
            expected = disjoint_occurrences(source, centers)
            self.assertEqual(decode_bfs(views["BFS"]), expected)
            self.assertEqual(decode_csv(views["CSV"]), expected)
            self.assertEqual(len(expected["nodes"]), 6)
            self.assertEqual(len(expected["facts"]), 10)
        self.assertEqual(source, untouched)
        changed = dict(source, answer="different", reasoning="different", snippets=["different"])
        self.assertEqual(serialize_views(source, (0, 1)), serialize_views(changed, (0, 1)))

    def test_decoders_reject_dropped_or_duplicate_occurrences(self):
        views = serialize_views(graph(), (0, 1))
        first_node = next(line for line in views["BFS"].splitlines() if line.startswith("Node "))
        with self.assertRaises(ValueError):
            decode_bfs(views["BFS"] + "\n" + first_node)
        with self.assertRaises(ValueError):
            decode_csv('Nodes\nwrong,header\nFacts\n')


class GroupAndSnapshotTests(unittest.TestCase):
    def test_groups_and_review_queue_are_deterministic_not_semantic_certificates(self):
        records = [
            {"id": 2, "question": "Which Protein is active?"},
            {"id": 1, "question": " which protein IS active? "},
            {"id": 3, "question": "Which protein is not active?"},
        ]
        groups = build_groups(records, {1: "original", 2: "different", 3: "original"})
        self.assertEqual(groups, build_groups(list(reversed(records)), {3: "original", 2: "different", 1: "original"}))
        self.assertEqual(groups[0]["qa_ids"], [1, 2, 3])
        self.assertEqual(groups[0]["status"], "provisional")
        self.assertNotEqual(normalize_question(records[0]["question"]), normalize_question(records[2]["question"]))
        a = "one two three four five six seven eight nine ten"
        queue = list(review_pairs([{"id": 1, "question": a}, {"id": 2, "question": a + " eleven"}]))
        self.assertEqual(len(queue), 1)
        self.assertEqual(queue[0]["status"], "pending_review")

    def test_integrity_and_snapshot_verification_detect_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data.jsonl"
            path.write_bytes(b'{"id":7}\n')
            expected = {"bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            check_file(path, expected)
            seal_snapshot(root, {"status": "candidate_pool_complete", "training_ready": False})
            self.assertFalse(verify_snapshot(root)["training_ready"])
            path.write_bytes(b'{"id":8}\n')
            with self.assertRaisesRegex(ValueError, "integrity"):
                verify_snapshot(root)

    def test_verify_requires_completion_and_rejects_external_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                verify_snapshot(root)
            manifest = {"files": {"../outside": {"bytes": 0, "sha256": "bad"}}}
            text = json.dumps(manifest)
            (root / "manifest.json").write_text(text)
            (root / "COMPLETE.json").write_text(json.dumps({
                "manifest_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }))
            with self.assertRaisesRegex(ValueError, "path"):
                verify_snapshot(root)

    def test_sample_snapshot_has_its_own_completion_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data.jsonl").write_text('{"id":7}\n')
            seal_snapshot(root, {"status": "sampled_splits_complete", "training_ready": False})
            manifest = verify_snapshot(root)
            self.assertEqual(manifest["status"], "sampled_splits_complete")
            completion = json.loads((root / "COMPLETE.json").read_text())
            self.assertEqual(completion["status"], manifest["status"])


class SamplingTests(unittest.TestCase):
    def fixture(self):
        records = [{"id": motif * 100 + index, "graphlet_id": motif, "label": "A"}
                   for motif in (1, 2, 3) for index in range(12)]
        pair = [100, 200]
        groups = [{"group_id": digest(pair), "qa_ids": pair}] + [
            {"group_id": digest([row["id"]]), "qa_ids": [row["id"]]}
            for row in records if row["id"] not in pair
        ]
        eligible = {row["id"]: True for row in records}
        cells = {split: {motif: 2 for motif in (1, 2, 3)}
                 for split in ("train", "validation", "test")}
        return records, groups, eligible, cells

    def test_whole_group_allocation_replays_independent_of_order_and_labels(self):
        records, groups, eligible, cells = self.fixture()
        original = copy.deepcopy((records, groups, eligible, cells))
        chosen = allocate_groups(records, groups, eligible, cells, seed=42)
        validate_allocation(records, groups, eligible, cells, chosen)
        mutated = [{**row, "label": "E", "question": "different", "options": ["different"]}
                   for row in reversed(records)]
        reordered_groups = [{**group, "qa_ids": list(reversed(group["qa_ids"]))}
                            for group in reversed(groups)]
        self.assertEqual(chosen, allocate_groups(mutated, reordered_groups, eligible, cells, seed=42))
        self.assertEqual((records, groups, eligible, cells), original)
        self.assertEqual(len(chosen), 18)
        self.assertEqual(100 in chosen, 200 in chosen)
        if 100 in chosen:
            self.assertEqual(chosen[100], chosen[200])

    def test_ineligible_member_excludes_the_whole_group(self):
        records, groups, eligible, cells = self.fixture()
        eligible[100] = False
        chosen = allocate_groups(records, groups, eligible, cells, seed=42)
        self.assertNotIn(100, chosen)
        self.assertNotIn(200, chosen)
        validate_allocation(records, groups, eligible, cells, chosen)

    def test_allocation_validator_rejects_partial_or_cross_split_groups(self):
        records, groups, eligible, cells = self.fixture()
        chosen = allocate_groups(records, groups, eligible, cells, seed=42)
        partial = {**chosen, 100: "train"}
        partial.pop(200, None)
        with self.assertRaises(ValueError):
            validate_allocation(records, groups, eligible, cells, partial)
        crossed = {**chosen, 100: "train", 200: "test"}
        with self.assertRaises(ValueError):
            validate_allocation(records, groups, eligible, cells, crossed)

    def test_bad_group_partition_or_unsupported_capacity_fails_explicitly(self):
        records, groups, eligible, cells = self.fixture()
        with self.assertRaisesRegex(ValueError, "partition"):
            allocate_groups(records, groups + [groups[0]], eligible, cells, seed=42)
        for source_id in eligible:
            eligible[source_id] = False
        with self.assertRaisesRegex(ValueError, "singleton capacity"):
            allocate_groups(records, groups, eligible, cells, seed=42)

    def test_explicit_approval_retains_uncertainty_and_rejects_missing_review(self):
        _, groups, _, _ = self.fixture()
        pair = groups[0]
        review = {
            "snapshot_id": "parent", "final_sampling_unblocked": True,
            "semantic_paraphrase_separation_certified": False,
            "sampling_approval": {
                "approved": True, "keep_uncertain_together": True,
                "remaining_paraphrase_risk_accepted": True,
                "grouping_policy": "reviewed_normalized_questions_conservative_uncertain",
            },
            "decisions": [{**pair, "decision": "uncertain"}],
        }
        approved = approve_groups(groups, review, "parent")
        result = next(group for group in approved if group["group_id"] == pair["group_id"])
        self.assertEqual(result["semantic_duplicate_status"], "uncertain")
        self.assertEqual(result["qa_ids"], pair["qa_ids"])
        review["sampling_approval"]["remaining_paraphrase_risk_accepted"] = False
        with self.assertRaisesRegex(ValueError, "approval"):
            approve_groups(groups, review, "parent")
        review["sampling_approval"]["remaining_paraphrase_risk_accepted"] = True
        review["decisions"] = []
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            approve_groups(groups, review, "parent")


if __name__ == "__main__":
    unittest.main()
