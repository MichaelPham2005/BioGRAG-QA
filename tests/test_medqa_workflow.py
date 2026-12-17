import io
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import nbformat
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
import torch
from torch_geometric.data import Data

from src.dataset.medqa_usmle import MedQAUSMLEDataset
from src.dataset.preprocess.medqa_usmle import (
    _decode_unioned_question_graph, checksum, ensure_non_empty_edges,
    format_medqa_question, source_config, step_one, step_two, validate_prepared,
    PIPELINE_VERSION, GRAPH_STORAGE_FORMAT,
)
from src.utils.graph_retrieval import retrive_on_graphs
from src.utils.lm_modeling import sber_text2embedding
from src.utils.medqa_notebook import (
    DriveFolder, atomic_json, initialize_run, obtain_raw, restore_snapshot,
    run_training, write_snapshot, gpu_profile,
)
from src.utils.medqa_statistics import dataset_statistics, graph_topology, token_statistics, union_statistics


def entry(concepts=(0, 1), edges=((0, 1), (2, 1))):
    n = len(concepts)
    rows, cols = zip(*edges) if edges else ([], [])
    return {"concepts": np.array(concepts), "adj": coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(15 * n, n),
    )}


class MedQATests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def raw(self):
        raw = self.root / "raw"
        (raw / "ddb").mkdir(parents=True)
        (raw / "ddb/vocab.txt").write_text("first\nsecond\n")
        choices = [{"label": label, "text": "Option " + label} for label in "ABCD"]
        for split in ("train", "dev", "test"):
            for folder in ("statement", "graph"):
                (raw / "medqa_usmle" / folder).mkdir(parents=True, exist_ok=True)
            statement = {"id": "train-00000", "question": {"stem": "Which option?", "choices": choices},
                         "answerKey": "B"}
            (raw / f"medqa_usmle/statement/{split}.statement.jsonl").write_text(json.dumps(statement) + "\n")
            with (raw / f"medqa_usmle/graph/{split}.graph.adj.pk").open("wb") as handle:
                pickle.dump([entry()] * 4, handle)
        return raw

    def prepared(self):
        raw, prepared = self.raw(), self.root / "prepared"
        step_one(str(raw), str(prepared), limit_per_split=1)
        from src.utils.lm_modeling import load_model, load_text2embedding

        def embeddings(model, tokenizer, device, texts, **kwargs):
            return torch.ones((len(texts), 1024))

        with patch.dict(load_model, {"sbert": lambda **kwargs: (None, None, "cpu")}), \
                patch.dict(load_text2embedding, {"sbert": embeddings}):
            step_two(str(prepared), embedding_batch_size=8)
        config = source_config(raw, 1, "full", 8, 20, 2, 10)
        files = [p for p in prepared.rglob("*") if p.is_file()]
        atomic_json({"config": config, "counts": {"train": 1, "val": 1, "test": 1},
                     "files": {p.relative_to(prepared).as_posix(): checksum(p) for p in files}},
                    prepared / "prepared.json")
        return prepared

    def test_union_preserves_parallel_relations_without_choice_duplication(self):
        nodes, edges = _decode_unioned_question_graph([entry()] * 4, ["first", "second"])
        self.assertEqual(nodes.node_attr.tolist(), ["first", "second"])
        self.assertEqual(len(edges), 2)
        self.assertEqual(edges.edge_attr.tolist(), ["belongs to the category of", "is a category"])

    def test_invalid_graphs_and_choices_are_explicit_errors(self):
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            _decode_unioned_question_graph([entry(concepts=(-1, 1))], ["first", "second"])
        with self.assertRaisesRegex(ValueError, "empty"):
            _decode_unioned_question_graph([entry(concepts=(), edges=())] * 4, ["first"])
        with self.assertRaisesRegex(ValueError, "shape"):
            _decode_unioned_question_graph([{"concepts": [0], "adj": coo_matrix((30, 1))}], ["first"])
        with self.assertRaisesRegex(ValueError, "four"):
            format_medqa_question("Question", [{"label": "A", "text": "one"}])

    def test_official_choice_alignment_is_required(self):
        raw = self.raw()
        with (raw / "medqa_usmle/graph/train.graph.adj.pk").open("wb") as handle:
            pickle.dump([entry()] * 3, handle)
        with self.assertRaisesRegex(ValueError, "Expected 4 choice graphs"):
            step_one(str(raw), str(self.root / "bad"), 1)

    def test_complete_cache_roundtrip_and_corruption(self):
        prepared = self.prepared()
        self.assertEqual(validate_prepared(prepared)["counts"], {"train": 1, "val": 1, "test": 1})
        archive = self.root / "prepared.tar.gz"
        write_snapshot(prepared, archive)
        restored = self.root / "restored"
        restore_snapshot(archive, restored)
        dataset = MedQAUSMLEDataset(path=str(restored))
        self.assertEqual(dataset.get_idx_split(), {"train": [0], "val": [1], "test": [2]})
        self.assertEqual(dataset[2]["label"], "B")
        from src.model.gnn import GAT
        graph = dataset[2]["graph"]
        encoder = GAT(1024, 16, 16, 2, 0.0, num_heads=2)
        encoded, _ = encoder(graph.x, graph.edge_index, graph.question_node,
                             graph.edge_attr, graph.question_edge)
        self.assertEqual(tuple(encoded.shape), (2, 16))
        self.assertTrue(torch.isfinite(encoded).all())
        (restored / "nodes/2.csv").write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "changed"):
            validate_prepared(restored)

    def test_preprocessing_accepts_medqa_and_legacy_source_directory_flags(self):
        prepared = self.prepared()
        for flag in ("--medqa_data_dir", "--qagnn_data_dir"):
            with self.subTest(flag=flag):
                result = subprocess.run(
                    [sys.executable, "-m", "src.dataset.preprocess.medqa_usmle",
                     flag, str(self.root / "raw"), "--out_dir", str(prepared),
                     "--mode", "full", "--limit_per_split", "1", "--embedding_batch_size", "8"],
                    cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Validated existing cache:", result.stdout)

    def test_smoke_full_cache_and_stale_files_are_rejected(self):
        prepared = self.prepared()
        config = json.loads((prepared / "prepared.json").read_text())["config"]
        config["limit_per_split"] = None
        with self.assertRaisesRegex(ValueError, "configuration"):
            validate_prepared(prepared, config)
        (prepared / "graphs/99.pt").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "stale"):
            validate_prepared(prepared)

    def test_legacy_or_incompatible_storage_caches_cannot_be_reused_or_backed_up(self):
        prepared = self.prepared()
        manifest = prepared / "prepared.json"
        metadata = json.loads(manifest.read_text())
        original_config = metadata["config"].copy()
        cases = [
            ({key: value for key, value in original_config.items()
              if key != "graph_storage_format"} | {"pipeline_version": 2}, "Obsolete"),
            ({key: value for key, value in original_config.items()
              if key != "graph_storage_format"}, "storage format"),
            (original_config | {"graph_storage_format": "fp32"}, "storage format"),
        ]
        for index, (config, message) in enumerate(cases):
            with self.subTest(config=config):
                metadata["config"] = config
                atomic_json(metadata, manifest)
                with self.assertRaisesRegex(ValueError, message):
                    validate_prepared(prepared)
                with self.assertRaisesRegex(ValueError, message):
                    write_snapshot(prepared, self.root / "invalid.tar.gz")
                self.assertFalse((self.root / "invalid.tar.gz").exists())
                archive = self.root / f"incompatible-{index}.tar.gz"
                with tarfile.open(archive, "w:gz") as bundle:
                    for name in ["prepared.json", *metadata["files"]]:
                        bundle.add(prepared / name, arcname=name)
                with self.assertRaisesRegex(ValueError, message):
                    restore_snapshot(archive, self.root / f"restored-{index}")

    def test_notebook_cache_and_run_paths_separate_compact_storage_from_legacy_profiles(self):
        import ast
        from notebook.generate_medqa_notebooks import notebook

        for platform in ("kaggle", "colab"):
            cells = notebook(platform)["cells"]
            config_source = next("".join(cell["source"]) for cell in cells
                                 if cell["cell_type"] == "code" and "PROFILE =" in "".join(cell["source"]))
            archive_source = next("".join(cell["source"]) for cell in cells
                                  if cell["cell_type"] == "code" and "\nARCHIVE =" in "".join(cell["source"]))
            names = {"PROFILE", "RUN_NAME", "LOCAL_MEDQA", "LOCAL_OUT", "ARCHIVE"}
            assignments = [node for source in (config_source, archive_source)
                           for node in ast.parse(source).body
                           if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)]
            program = compile(ast.Module(body=assignments, type_ignores=[]), "profile-paths", "exec")
            paths = set()
            for smoke, mode in ((True, "full"), (False, "full"), (True, "2hop")):
                namespace = dict(
                    ROOT=self.root, BASE=self.root, SCRATCH=self.root, PIPELINE_VERSION=PIPELINE_VERSION,
                    GRAPH_STORAGE_FORMAT=GRAPH_STORAGE_FORMAT, SMOKE_TEST=smoke, MEDQA_MODE=mode,
                    EMBEDDING_BATCH_SIZE=16, TOPK=20, K=2, TOPK_ENTITY=10,
                    GPU_PROFILE={"name": "l4"}, BATCH_SIZE=2, GRAD_STEPS=2, RUN_OWNER="",
                )
                exec(program, namespace)
                expected = (f"medqa-usmle_v{PIPELINE_VERSION}_compact-fp16"
                            f"_{'smoke50' if smoke else 'all-splits'}_union-{mode}"
                            "_embed-batch16_topk20_hops2_entities10")
                self.assertEqual(namespace["LOCAL_MEDQA"].name, expected)
                self.assertEqual(namespace["ARCHIVE"].name, f"prepared_{expected}.tar.gz")
                self.assertTrue(namespace["LOCAL_OUT"].name.endswith("_l4_train-batch2_accum2"))
                self.assertNotEqual(namespace["ARCHIVE"].name,
                                    f"prepared_v2_{'smoke50' if smoke else 'full'}_{mode}_b16_t20_k2_e10.tar.gz")
                paths.add(namespace["LOCAL_MEDQA"])
            self.assertEqual(len(paths), 3)

    def test_statistics_measure_topology_balance_memory_and_duplicate_content(self):
        prepared = self.prepared()
        dataset = MedQAUSMLEDataset(path=str(prepared))
        dataset.records[1]["answerKey"] = "A"
        report, rows = dataset_statistics(dataset, dataset.get_idx_split())
        self.assertEqual(len(rows), 3)
        self.assertEqual(report["splits"]["train"]["labels"], {"A": 0, "B": 1, "C": 0, "D": 0})
        self.assertEqual(report["splits"]["val"]["train_majority_label"], "B")
        self.assertEqual(report["splits"]["val"]["train_majority_accuracy"], 0.0)
        self.assertEqual(report["splits"]["train"]["distributions"]["source_edges"]["median"], 2.0)
        self.assertEqual(report["splits"]["train"]["distributions"]["source_extra_parallel_edges"]["max"], 1.0)
        self.assertEqual(report["cross_split_overlap"]["train:test"]["normalized_stem_and_ordered_choices"], 1)
        self.assertEqual(report["conflicting_label_question_groups"], 1)
        self.assertEqual(rows.iloc[0].graph_tensor_bytes, 2 * 2 * 8 + (2 + 2 + 2 + 2) * 1024 * 4)
        json.dumps(report, allow_nan=False)

    def test_raw_union_preflight_measures_deduplicated_graphs_without_an_encoder(self):
        raw = self.raw()
        with patch("src.utils.lm_modeling.load_model", side_effect=AssertionError("Must not load an encoder")):
            report, rows = union_statistics(raw)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows.nodes.tolist(), [2, 2, 2])
        self.assertEqual(rows.edges.tolist(), [2, 2, 2])
        self.assertEqual(rows.sum_choice_nodes_before_union.tolist(), [8, 8, 8])
        self.assertEqual(rows.node_deduplication_fraction.tolist(), [0.75] * 3)
        self.assertEqual(report["splits"]["train"]["distributions"]["nodes"]["p99"], 2.0)
        self.assertIn("all raw", report["scope"])
        self.assertEqual(rows.iloc[0].estimated_fp32_graph_bytes, 2 * (2 + 2) * 1024 * 4 + 2 * 2 * 8)
        self.assertFalse((raw / "graphs").exists())

    def test_cached_union_preflight_never_loads_embedded_graph_tensors(self):
        prepared = self.prepared()
        with patch("torch.load", side_effect=AssertionError("Must not load embeddings")):
            report, rows = union_statistics(prepared, source="prepared")
        self.assertEqual(rows.nodes.tolist(), [2, 2, 2])
        self.assertEqual(report["source"], "prepared")
        self.assertIn("smoke", report["scope"])
        self.assertNotIn("node_deduplication_fraction", rows)
        with self.assertRaisesRegex(ValueError, "source"):
            union_statistics(prepared, source="wrong")

    def test_raw_union_preflight_rejects_misaligned_choice_graphs(self):
        raw = self.raw()
        with (raw / "medqa_usmle/graph/train.graph.adj.pk").open("wb") as handle:
            pickle.dump([entry()], handle)
        with self.assertRaisesRegex(ValueError, "alignment"):
            union_statistics(raw)

    def test_notebook_raw_preflight_runs_before_creating_an_embedding_cache(self):
        from notebook.generate_medqa_notebooks import notebook

        self.raw().rename(self.root / "medqa-raw")
        output = self.root / "run"
        output.mkdir()
        prepared = self.root / "not-yet-prepared"
        namespace = {
            "BASE": self.root, "SCRATCH": self.root, "PROFILE": "fixture", "LOCAL_MEDQA": prepared,
            "LOCAL_MEDQA_ARCHIVE": None, "prep_drive": None, "run_drive": None,
            "OUT_SUBDIR": output,
        }
        source = next("".join(cell["source"]) for cell in notebook("colab")["cells"]
                      if cell["cell_type"] == "code" and "union_report, union_rows =" in "".join(cell["source"]))
        with patch("IPython.display.display"), \
                patch("subprocess.run", side_effect=AssertionError("Must not embed yet")):
            exec(compile(source, "raw-preflight-cell", "exec"), namespace)
        self.assertFalse(prepared.exists())
        self.assertEqual(json.loads((output / "union-statistics.json").read_text())["source"], "raw")
        self.assertEqual(len(pd.read_csv(output / "union-statistics.csv")), 3)

    def test_notebook_cached_preflight_does_not_download_raw_data(self):
        from notebook.generate_medqa_notebooks import notebook

        prepared = self.prepared()
        output = self.root / "run"
        output.mkdir()
        namespace = {
            "BASE": self.root, "SCRATCH": self.root, "PROFILE": "fixture", "LOCAL_MEDQA": prepared,
            "LOCAL_MEDQA_ARCHIVE": None, "prep_drive": None, "run_drive": None,
            "OUT_SUBDIR": output,
        }
        source = next("".join(cell["source"]) for cell in notebook("colab")["cells"]
                      if cell["cell_type"] == "code" and "union_report, union_rows =" in "".join(cell["source"]))
        with patch("IPython.display.display"), \
                patch("src.utils.medqa_notebook.obtain_raw", side_effect=AssertionError("Use cached CSVs")), \
                patch("torch.load", side_effect=AssertionError("No embedded tensors needed")):
            exec(compile(source, "cached-preflight-cell", "exec"), namespace)
        self.assertEqual(json.loads((output / "union-statistics.json").read_text())["source"], "prepared")

    def test_l4_profile_increases_batches_without_increasing_effective_batch(self):
        profile = gpu_profile(["NVIDIA L4"])
        self.assertGreater(profile["batch_size"], gpu_profile(["Tesla T4"])["batch_size"])
        self.assertEqual(profile["batch_size"] * profile["grad_steps"], 4)
        self.assertEqual(profile["eval_batch_size"], 2)
        self.assertEqual(profile["embedding_batch_size"], 16)
        self.assertEqual(profile["attn_implementation"], "sdpa")
        self.assertTrue(profile["tf32"])
        for names in (["NVIDIA L40"], ["Tesla T4", "Tesla T4"], ["NVIDIA L4", "NVIDIA L4"]):
            self.assertEqual(gpu_profile(names)["name"], "standard")

    def test_l4_loader_uses_sdpa_and_bfloat16_for_4bit_compute(self):
        from types import SimpleNamespace
        from src.model.llm import load_backbone_llm
        args = SimpleNamespace(
            llm_model_path="test-model", llm_revision="pinned", load_in_4bit="True",
            llm_frozen="False", attn_implementation="sdpa",
        )
        with patch("src.model.llm.torch.cuda.device_count", return_value=1), \
                patch("src.model.llm.torch.cuda.is_available", return_value=True), \
                patch("src.model.llm.torch.cuda.get_device_capability", return_value=(8, 9)), \
                patch("src.model.llm.AutoTokenizer.from_pretrained"), \
                patch("src.model.llm.AutoModelForCausalLM.from_pretrained") as load, \
                patch("src.model.llm.BitsAndBytesConfig") as quantization, \
                patch("src.model.llm.prepare_model_for_kbit_training") as prepare, \
                patch("src.model.llm.get_peft_model"):
            load_backbone_llm(args)
        self.assertEqual(load.call_args.kwargs["attn_implementation"], "sdpa")
        self.assertEqual(load.call_args.kwargs["torch_dtype"], torch.bfloat16)
        self.assertEqual(quantization.call_args.kwargs["bnb_4bit_compute_dtype"], torch.bfloat16)
        self.assertEqual(prepare.call_args.kwargs["gradient_checkpointing_kwargs"], {"use_reentrant": False})

    def test_training_applies_tf32_before_loading_data_and_rejects_unsupported_gpus(self):
        import train
        from types import SimpleNamespace
        from src.utils.config import parse_args_llama

        class StopBeforeLoadingData(Exception):
            pass

        with patch.object(sys, "argv", ["train.py", "--dataset", "medqa_usmle", "--tf32", "True"]):
            args = parse_args_llama()
        with patch.object(train, "wandb"), patch.object(train, "seed_everything"), \
                patch("train.torch.cuda.is_available", return_value=True), \
                patch("train.torch.cuda.get_device_capability", return_value=(8, 9)), \
                patch.object(torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=False)), \
                patch.object(torch.backends, "cudnn", SimpleNamespace(allow_tf32=False)), \
                patch.dict(train.load_dataset, {"medqa_usmle": Mock(side_effect=StopBeforeLoadingData)}):
            with self.assertRaises(StopBeforeLoadingData):
                train.main(args)
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
            self.assertTrue(torch.backends.cudnn.allow_tf32)
        with patch.object(train, "wandb"), patch.object(train, "seed_everything"), \
                patch("train.torch.cuda.is_available", return_value=True), \
                patch("train.torch.cuda.get_device_capability", return_value=(7, 5)):
            with self.assertRaisesRegex(ValueError, "Ampere"):
                train.main(args)

    def test_statistics_distinguish_edgeless_source_from_synthetic_model_loops(self):
        prepared = self.prepared()
        pd.DataFrame(columns=["src", "edge_attr", "dst"]).to_csv(prepared / "edges/0.csv", index=False)
        graph = ensure_non_empty_edges(torch.ones((2, 1024)), torch.empty((2, 0), dtype=torch.long),
                                       torch.empty((0, 1024)), torch.ones(1024))
        torch.save(graph, prepared / "graphs/0.pt")
        dataset = MedQAUSMLEDataset(path=str(prepared))
        report, rows = dataset_statistics(dataset, dataset.get_idx_split())
        self.assertEqual(report["splits"]["train"]["source_edgeless_graphs"], 1)
        self.assertEqual(rows.iloc[0].source_edges, 0)
        self.assertEqual(rows.iloc[0].active_edges, 2)
        self.assertEqual(rows.iloc[0].active_self_loop_edges, 2)
        self.assertEqual(rows.iloc[0].active_isolated_nodes, 2)
        self.assertEqual(graph_topology(3, [(0, 1)])["weak_components"], 2)
        self.assertAlmostEqual(graph_topology(3, [(0, 1)])["largest_component_fraction"], 2 / 3)
        self.assertTrue(report["warnings"])

    def test_statistics_do_not_treat_reused_original_ids_as_content_leakage(self):
        prepared = self.prepared()
        dataset = MedQAUSMLEDataset(path=str(prepared))
        for i, record in enumerate(dataset.records):
            record["stem"] = f"Different clinical question {i}"
        report, _ = dataset_statistics(dataset, dataset.get_idx_split())
        self.assertTrue(all(values["normalized_stems"] == 0 for values in report["cross_split_overlap"].values()))
        self.assertEqual(report["conflicting_label_question_groups"], 0)

    def test_statistics_fail_on_bad_feature_values_instead_of_reporting_success(self):
        prepared = self.prepared()
        graph = torch.load(prepared / "graphs/1.pt", weights_only=False)
        graph.x[0, 0] = float("nan")
        torch.save(graph, prepared / "graphs/1.pt")
        dataset = MedQAUSMLEDataset(path=str(prepared))
        with self.assertRaisesRegex(ValueError, "finite"):
            dataset_statistics(dataset, dataset.get_idx_split())
        with self.assertRaisesRegex(ValueError, "disjoint"):
            dataset_statistics(dataset, {"train": [0], "val": [0], "test": [2]})

    def test_token_statistics_measure_truncation_retention_and_overflow(self):
        class WordTokenizer:
            model_max_length = 4

            def encode(self, text, add_special_tokens=False):
                return list(range(len(text.split()) + (2 if add_special_tokens else 0)))

        dataset = [{"desc": "one two three four five six seven eight",
                    "question": "long medical question", "label": "A B C"}] * 3
        report, rows = token_statistics(
            dataset, {"train": [0], "val": [1], "test": [2]}, WordTokenizer(),
            max_description_tokens=4, max_answer_tokens=2, context_tokens=10,
            encoder_tokenizer=WordTokenizer(),
        )
        self.assertEqual(len(rows), 3)
        for values in report.values():
            self.assertEqual(values["description_truncated"], 1)
            self.assertEqual(values["encoder_question_truncated"], 1)
            self.assertEqual(values["context_overflow"], 1)
            self.assertEqual(values["target_overflow"], 1)
            self.assertEqual(values["distributions"]["description_retained_fraction"]["min"], 0.5)
        json.dumps(report, allow_nan=False)

    def test_notebook_statistics_cell_runs_and_saves_backed_up_reports(self):
        from notebook.generate_medqa_notebooks import notebook

        prepared = self.prepared()
        dataset = MedQAUSMLEDataset(path=str(prepared))
        output = self.root / "notebook-output"
        output.mkdir()
        source = next("".join(cell["source"]) for cell in notebook("colab")["cells"]
                      if cell["cell_type"] == "code" and "statistics, graph_rows =" in "".join(cell["source"]))
        drive = Mock()
        namespace = {
            "ds": dataset, "splits": dataset.get_idx_split(),
            "OUT_SUBDIR": output, "run_drive": drive, "json": json,
        }
        with patch("IPython.display.display"):
            exec(compile(source, "statistics-cell", "exec"), namespace)
        self.assertEqual(json.loads((output / "dataset-statistics.json").read_text())["splits"]["train"]["count"], 1)
        self.assertEqual(len(pd.read_csv(output / "graph-statistics.csv")), 3)
        self.assertEqual(drive.upload.call_count, 2)
        from src.utils.evaluate import get_accuracy_medqa
        get_accuracy_medqa([{"id": [0], "pred": ["B"], "label": ["B"]}], str(output / "model_name_test.csv"))
        inspection = "".join(notebook("colab")["cells"][-1]["source"])
        with patch("IPython.display.display"):
            exec(compile(inspection, "evaluation-statistics-cell", "exec"), namespace)

    def test_auto_mode_never_selects_a_partial_retrieval_cache(self):
        prepared = self.prepared()
        (prepared / "cached_graphs").mkdir()
        (prepared / "cached_desc").mkdir()
        shutil_graph = prepared / "graphs/0.pt"
        (prepared / "cached_graphs/0.pt").write_bytes(shutil_graph.read_bytes())
        (prepared / "cached_desc/0.txt").write_text("first only")
        self.assertEqual(MedQAUSMLEDataset(path=str(prepared)).mode, "full")
        with self.assertRaisesRegex(FileNotFoundError, "sample 1"):
            MedQAUSMLEDataset(mode="2hop", path=str(prepared))

    def test_edgeless_graph_receives_valid_self_loops(self):
        graph = ensure_non_empty_edges(torch.ones((2, 1024)), torch.empty((2, 0), dtype=torch.long),
                                       torch.empty((0, 1024)), torch.ones(1024))
        self.assertEqual(graph.edge_index.tolist(), [[0, 1], [0, 1]])
        self.assertEqual(tuple(graph.question_edge.shape), (2, 1024))

    def test_retrieval_keeps_parallel_edge_attributes_and_isolated_nodes(self):
        graph = Data(x=torch.ones((3, 1024)), edge_index=torch.tensor([[0, 0], [1, 1]]),
                     edge_attr=torch.stack([torch.ones(1024), torch.full((1024,), 2.0)]))
        nodes = pd.DataFrame({"node_id": [0, 1, 2], "node_attr": ["first", "second", "isolated"]})
        edges = pd.DataFrame({"src": [0, 0], "dst": [1, 1], "edge_attr": ["relation one", "relation two"]})
        _, (result, desc) = retrive_on_graphs(graph, torch.ones(1024), nodes, edges, topk=3)
        self.assertTrue((result.edge_attr == 2).all(dim=1).any())
        self.assertIn("relation two", desc)
        self.assertIn("isolated", desc)
        self.assertLess(int(result.edge_index.max()), result.num_nodes)

    def test_embedding_tokenization_is_batched_and_errors_propagate(self):
        tokenizer = Mock(return_value={"input_ids": torch.ones((2, 3), dtype=torch.long),
                                       "attention_mask": torch.ones((2, 3))})
        model = Mock(return_value=torch.ones((2, 1024)))
        result = sber_text2embedding(model, tokenizer, "cpu", ["a", "b", "c", "d"], batch_size=2)
        self.assertEqual(tuple(result.shape), (4, 1024))
        self.assertEqual(tokenizer.call_args_list[1].args[0], ["c", "d"])
        model.side_effect = RuntimeError("CUDA out of memory")
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            sber_text2embedding(model, tokenizer, "cpu", ["a"], batch_size=1)

    def test_archives_reject_traversal_before_writing(self):
        archive = self.root / "evil.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            info = tarfile.TarInfo("../escaped")
            info.size = 1
            bundle.addfile(info, io.BytesIO(b"x"))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            restore_snapshot(archive, self.root / "extract")
        raw_archive = self.root / "evil.zip"
        with zipfile.ZipFile(raw_archive, "w") as bundle:
            bundle.writestr("../escaped", b"x")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            obtain_raw(raw_archive, self.root / "raw-extract")
        self.assertFalse((self.root / "escaped").exists())

    def test_run_identity_allows_relocation_but_rejects_changed_data(self):
        output = self.root / "run"
        settings = {"prepared_sha256": "same", "checkpoint_names": {"last": "last.pt", "best": "checkpoint_best.pt"}}
        initialize_run(output, settings)
        (output / "last.pt").write_bytes(b"saved")
        initialize_run(output, settings)
        with self.assertRaisesRegex(ValueError, "settings/data"):
            initialize_run(output, {**settings, "prepared_sha256": "different"})
        with self.assertRaisesRegex(ValueError, "RESUME"):
            initialize_run(output, settings, resume=False)

    def test_checkpoint_filename_migration_restores_old_and_manually_renamed_drive_files(self):
        names = {"last": "last.pt", "best": "checkpoint_best.pt"}
        legacy = {suffix: f"model_name_legacy_checkpoint_{suffix}.pth" for suffix in names}
        settings = {"prepared_sha256": "same", "checkpoint_names": names}
        saved = {**settings, "checkpoint_names": legacy}
        for storage in ("legacy", "renamed", "local"):
            with self.subTest(storage=storage):
                output = self.root / storage
                output.mkdir()
                remote = {"run.json": json.dumps(saved).encode()}
                for suffix in names:
                    name = names[suffix] if storage == "renamed" else legacy[suffix]
                    if storage == "local":
                        (output / name).write_bytes(suffix.encode())
                    else:
                        remote[name] = suffix.encode()

                def download(name, destination):
                    if name not in remote:
                        return False
                    Path(destination).write_bytes(remote[name])
                    return True

                drive = Mock()
                drive.download.side_effect = download
                initialize_run(output, settings, drive, legacy_checkpoint_names=legacy)
                self.assertEqual(json.loads((output / "run.json").read_text()), settings)
                for suffix, name in names.items():
                    self.assertEqual((output / name).read_bytes(), suffix.encode())
                    self.assertFalse((output / legacy[suffix]).exists())
                drive.upload.assert_called_once_with(output / "run.json")
                with self.assertRaisesRegex(ValueError, "settings/data"):
                    initialize_run(output, {**settings, "prepared_sha256": "changed"}, drive,
                                   legacy_checkpoint_names=legacy)

    def test_medqa_short_checkpoint_saving_and_legacy_loading_preserve_training_state(self):
        from src.utils.config import parse_args_llama
        from src.utils.ckpt import (
            _checkpoint_path, _legacy_checkpoint_path, _load_last_checkpoint,
            _reload_best_model, _save_checkpoint, _save_last_checkpoint,
        )
        with patch.object(sys, "argv", ["train.py", "--dataset", "medqa_usmle",
                                       "--output_dir", str(self.root / "checkpoints")]):
            args = parse_args_llama()
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        expected = model.weight.detach().clone()
        _save_checkpoint(model, optimizer, 1, args, is_best=True)
        _save_last_checkpoint(model, optimizer, 2, 4, 0.62, 1, 2.0, 0.0, False, args)
        folder = Path(args.output_dir) / args.dataset
        self.assertEqual({path.name for path in folder.iterdir()}, {"checkpoint_best.pt", "last.pt"})
        for suffix in ("best", "last"):
            Path(_checkpoint_path(args, suffix)).rename(_legacy_checkpoint_path(args, suffix))
        with torch.no_grad():
            model.weight.zero_()
        state = _load_last_checkpoint(model, optimizer, args)
        self.assertEqual((state["epoch"], state["step"], state["training_done"]), (2, 4, False))
        torch.testing.assert_close(model.weight, expected)
        with torch.no_grad():
            model.weight.zero_()
        _reload_best_model(model, args)
        torch.testing.assert_close(model.weight, expected)
        self.assertEqual({path.name for path in folder.iterdir()}, {"checkpoint_best.pt", "last.pt"})

    def test_drive_upload_snapshots_file_and_verifies_remote_update(self):
        path = self.root / "last.pth"
        path.write_bytes(b"checkpoint")
        service = Mock()
        service.files().update().next_chunk.return_value = (None, {"id": "remote"})
        service.files().get().execute.return_value = {
            "size": path.stat().st_size, "md5Checksum": checksum(path, "md5"), "parents": ["parent"],
        }
        with patch("src.utils.medqa_notebook.find_remote", return_value={"id": "remote", "md5Checksum": "old"}), \
                patch("googleapiclient.http.MediaFileUpload") as media:
            media.side_effect = lambda filename, **kwargs: self.assertEqual(Path(filename).read_bytes(), b"checkpoint")
            DriveFolder(service, "parent").upload(path)
        service.files().update.assert_called()

    def test_sync_runs_while_child_is_quiet_and_nonzero_is_reported(self):
        output = self.root / "run"
        output.mkdir()
        drive = Mock()
        script = ("from pathlib import Path; import time; "
                  "Path('last.pt').write_bytes(b'checkpoint'); "
                  "Path('quiet.pth').write_bytes(b'legacy'); time.sleep(2.5)")
        with patch("src.utils.medqa_notebook.subprocess.Popen", wraps=subprocess.Popen) as popen:
            old_cwd = Path.cwd()
            try:
                import os
                os.chdir(output)
                run_training([sys.executable, "-c", script], output, drive, interval=0.1)
            finally:
                os.chdir(old_cwd)
            self.assertEqual(drive.upload.call_count, 2)
            drive.upload.assert_any_call(output / "last.pt")
            drive.upload.assert_any_call(output / "quiet.pth")
            self.assertEqual(popen.call_count, 1)
        with self.assertRaisesRegex(RuntimeError, "code 7"):
            run_training([sys.executable, "-c", "raise SystemExit(7)"], output, interval=0.1)

    def test_training_accumulates_gradients_and_flushes_partial_window(self):
        import train
        from src.utils.config import parse_args_llama

        class TinyDataset:
            graph_type, prompt = "test", ""

            def __getitem__(self, i):
                return {"id": i, "label": "A"}

            def get_idx_split(self):
                return {"train": list(range(6)), "val": [6], "test": [7]}

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.0))

            def forward(self, batch):
                return (self.weight - 1) ** 2

            def print_trainable_params(self):
                return 1, 1

            def inference(self, batch):
                return {"id": batch["id"], "label": batch["label"], "pred": ["A"]}

        model = TinyModel()
        windows = []

        def observe_gradient(parameters, max_norm):
            windows.append((model.weight.item(), model.weight.grad.item()))

        with patch.object(sys, "argv", ["train.py", "--dataset", "medqa_usmle", "--batch_size", "2",
                                       "--grad_steps", "2", "--num_epochs", "1", "--save_every_steps", "2",
                                       "--output_dir", str(self.root / "train-output")]):
            args = parse_args_llama()
        with patch.dict(train.load_dataset, {"medqa_usmle": lambda **kwargs: TinyDataset()}), \
                patch.dict(train.load_model, {"graph_llm": lambda **kwargs: model}), \
                patch.dict(train.eval_funcs, {"medqa_usmle": lambda *args: 1.0}), \
                patch.object(train, "wandb"), patch.object(train, "clip_grad_norm_", side_effect=observe_gradient), \
                patch.object(train, "adjust_learning_rate"), patch.object(train, "_save_checkpoint"), \
                patch.object(train, "_save_last_checkpoint") as save_last, \
                patch.object(train, "_reload_best_model", return_value=model):
            train.main(args)
        self.assertEqual(len(windows), 2)
        for weight, gradient in windows:
            self.assertAlmostEqual(gradient, 2 * (weight - 1), places=5)
        self.assertEqual(save_last.call_args_list[0].kwargs["step"], 2)
        self.assertEqual(save_last.call_args_list[-1].kwargs["step"], 0)

    def test_failed_optimizer_restore_does_not_resume_with_fresh_state(self):
        from types import SimpleNamespace
        from src.utils.ckpt import _load_last_checkpoint

        args = SimpleNamespace(grad_steps=4)
        optimizer = Mock()
        optimizer.load_state_dict.side_effect = ValueError("incompatible optimizer")
        with patch("src.utils.ckpt._checkpoint_path", return_value="saved.pth"), \
                patch("src.utils.ckpt.os.path.isfile", return_value=True), \
                patch("src.utils.ckpt.torch.load", return_value={
                    "model": {}, "optimizer": {}, "config": args,
                }):
            with self.assertRaisesRegex(ValueError, "incompatible optimizer"):
                _load_last_checkpoint(Mock(), optimizer, args)

    def test_generated_notebooks_have_valid_cells_and_cli_arguments(self):
        import ast
        from notebook.generate_medqa_notebooks import notebook
        from src.utils.config import parse_args_llama

        for platform in ("kaggle", "colab"):
            generated = notebook(platform)
            nbformat.validate(nbformat.from_dict(generated))
            path = Path(__file__).resolve().parents[1] / f"notebook/medqa_usmle_grag_{platform}.ipynb"
            self.assertEqual(json.loads(path.read_text()), generated)
            for i, cell in enumerate(generated["cells"]):
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]), filename=f"{platform}:cell{i}")
            preflight_index = next(i for i, cell in enumerate(generated["cells"])
                                   if cell["cell_type"] == "code" and "union_report, union_rows =" in "".join(cell["source"]))
            embedding_index = next(i for i, cell in enumerate(generated["cells"])
                                  if cell["cell_type"] == "code" and 'command = [sys.executable, "-u", "-m"' in "".join(cell["source"]))
            self.assertLess(preflight_index, embedding_index)
        with patch.object(sys, "argv", ["train.py", "--medqa_path", "/relocated", "--llm_revision", "pinned",
                                       "--attn_implementation", "sdpa", "--tf32", "True"]):
            args = parse_args_llama()
        self.assertEqual(args.medqa_path, "/relocated")
        self.assertEqual(args.llm_revision, "pinned")
        self.assertEqual(args.attn_implementation, "sdpa")
        self.assertEqual(args.tf32, "True")


if __name__ == "__main__":
    unittest.main()
