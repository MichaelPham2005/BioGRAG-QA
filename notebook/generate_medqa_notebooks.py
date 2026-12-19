"""Generate both hosted-runtime notebooks from one shared workflow."""

import json
from pathlib import Path
import textwrap


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": textwrap.dedent(source).strip().splitlines(True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook(platform):
    base = "/kaggle/working" if platform == "kaggle" else "/content"
    scratch = "/tmp" if platform == "kaggle" else base
    title = "Kaggle" if platform == "kaggle" else "Google Colab"
    secrets_import = (
        "from kaggle_secrets import UserSecretsClient\nsecret_store = UserSecretsClient()\n"
        "platform_secret = secret_store.get_secret"
        if platform == "kaggle" else
        "from google.colab import userdata\nplatform_secret = userdata.get"
    )
    cells = [
        cell("markdown", f"""
            # GRAG on MedQA-USMLE - {title}

            This evaluates **GRAG on MedQA-USMLE**, a four-choice medical QA dataset, using
            DDB/DrugBank subgraphs distributed by the QA-GNN repository. QA-GNN is the upstream
            model/data source, not the dataset name or the model being evaluated here.
            This is not a reproduction of the QA-GNN architecture. Official full splits:
            **10,178 train / 1,272 validation / 1,273 test**. All four option graphs are unioned,
            never selected using the correct answer.

            Start with `SMOKE_TEST=True`. Use an NVIDIA L4 (or T4+) GPU and enable Internet.
            This notebook keeps platform CUDA PyTorch and uses 4-bit Llama-2 + LoRA.
            Set secrets `HF_TOKEN`, `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`,
            `GDRIVE_REFRESH_TOKEN`; grant notebook access. Accept the Llama-2 license first.
            The three Google secrets must come from the same desktop OAuth client with
            **full Drive offline consent**, not an old `drive.file` refresh token.

            Create/share existing roots **GRAG preprocessing backups** and **GRAG downstream**.
            Folder/shortcut IDs may be set below for shared folders. No Drive mount is needed:
            both notebooks use the same checksummed Drive API backup protocol.
            Never paste tokens into cells. Do not run two sessions writing the same run.

            Dataset: [MedQA-USMLE](https://github.com/jind11/MedQA).
            Preprocessed graphs: [QA-GNN data instructions](https://github.com/michiyasunaga/qagnn#1-download-data).
            If Stanford is unavailable, attach the official `data_preprocessed_biomed.zip`
            as a Kaggle input / upload it to Colab, then set `LOCAL_MEDQA_ARCHIVE`.
            Only load trusted MedQA-USMLE graph pickles from this source and your own trusted
            Drive snapshots/checkpoints.
        """),
        cell("markdown", """
            ## What is being tested, and does it fit GRAG?

            **MedQA-USMLE is the dataset; QA-GNN is the model/repository providing these graphs.**
            Unlike ExplaGraphs' support/counter labels or WebQSP's answer entities, MedQA asks
            for one of four medical answer choices. Entity names become node text and the
            15 biomedical relation names become edge text, so the data fits GRAG's textual
            graph interface. That establishes format compatibility, not medical usefulness.

            | Stage | Current experiment | Important limitation |
            |---|---|---|
            | Evidence | Official DDB/DrugBank question-choice subgraphs | Not the full biomedical KG or textbook retrieval |
            | One training example | Vignette + all A-D options + union of all four choice graphs | Unlike QA-GNN, choice-specific masks/context nodes are discarded |
            | Graph selection | `full` by default; no second retrieval | Already upstream 2-hop extracted; `full` does not mean full global KG |
            | Optional `2hop` | Rank 2-hop ego-graphs, keep up to 20; text selects up to 10 nodes/edges per ego | Not a 20-node cap; neighborhoods may duplicate; not tuned for MedQA |
            | Embeddings | General-purpose all-roberta-large-v1, 1,024 dimensions | Not biomedical SapBERT; long query embeddings can be truncated |
            | Hard prompt | Node/edge CSV followed by the question/options | Not the paper's hierarchical serialization; description prefix is truncated at 1,536 LLM tokens |
            | Soft prompt | 4-layer, 4-head GAT -> mean pooling -> trainable projector -> one graph token | Not QA-GNN's joint QA-context graph |
            | Relation handling | Relation names in hard text and retrieval embeddings | Existing GATConv has no `edge_dim`; relation features do not enter its attention |
            | Output | Generate A-D; accuracy, macro-F1, invalid counts, confusion matrix | Not per-choice probability ranking; parser-based generated labels |

            The [GRAG paper](https://arxiv.org/abs/2405.16506) motivates hard + soft graph
            prompting; the [QA-GNN paper](https://arxiv.org/abs/2104.06378) describes
            choice-conditioned joint reasoning, with main experiments on CommonsenseQA and
            OpenBookQA, not MedQA-USMLE. The QA-GNN repository additionally provides a
            [MedQA-USMLE recipe](https://github.com/michiyasunaga/qagnn/blob/main/run_qagnn__medqa_usmle.sh) that
            uses SapBERT, 5 GNN layers, 200 hidden dimensions and 15 epochs. Those are **not**
            our settings and published scores are not directly comparable.

            **Status: exploratory transfer baseline, not a validated biomedical configuration.**
            The full archive has not been inspected by the notebook author. Run the statistics
            below on your actual data before interpreting training results. Smoke mode uses the
            first 50 rows per split, not a representative random sample. To establish usefulness,
            compare question/options-only, graph-text-only, and text+GNN runs with matched data,
            backbone, LoRA settings and seeds. Tune on validation only; reserve test for final
            comparisons. A no-GNN run still containing graph text is not a question-only baseline.
        """),
        cell("markdown", "## 1. Repository and dependencies"),
        cell("code", f"""
            import os, subprocess, sys
            from pathlib import Path
            import json

            BASE = Path("{base}")
            SCRATCH = Path("{scratch}")
            ROOT = BASE / "BioGRAG-QA"
            BRANCH = "MedQA-myan"
            if not ROOT.exists():
                subprocess.run(["git", "clone", "--branch", BRANCH,
                                "https://github.com/MichaelPham2005/BioGRAG-QA.git", str(ROOT)], check=True)
            else:
                current = subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()
                if current != BRANCH:
                    raise RuntimeError("Existing checkout is not GNN-QA; use a fresh runtime or correct it first.")
                if subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip():
                    raise RuntimeError("Existing checkout has local edits; preserve them before updating.")
                subprocess.run(["git", "-C", str(ROOT), "pull", "--ff-only", "origin", BRANCH], check=True)
            os.chdir(ROOT)
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                            str(ROOT / "notebook/requirements-medqa.txt")], check=True)
            os.environ["HF_HOME"] = str(SCRATCH / "hf-cache")
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            os.environ["WANDB_MODE"] = "disabled"
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("Select a GPU runtime before continuing.")
            print("PyTorch:", torch.__version__, "GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
            CODE_COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            print("Code commit:", CODE_COMMIT)
        """),
        cell("markdown", """
            ## 2. Secrets, experiment profile, and Drive

            `full` preserves each MedQA-USMLE question's complete union of already-extracted subgraphs.
            `2hop` additionally applies GRAG retrieval; it is a different experiment.
            Smoke/full and graph modes use separate caches and run folders.
            Cache names include the pipeline version and `compact-fp16` storage format.
            Version 2 caches/backups are left untouched and are not reused. This starts a new
            preprocessing/training profile; do not rename old caches or checkpoints into it.
            Use a stable `RUN_OWNER` for collaborators or a new experiment. Changing saved settings
            stops rather than silently resuming a different run. `USE_DRIVE=False` disables all
            remote restore/backup explicitly. GPU training has not been run by the generator.
            A single detected L4 uses batch **2**, accumulation **2** (still 4 examples/update),
            evaluation batch **2**, encoder batch **16**, BF16 compute, SDPA attention and TF32.
            Other GPU layouts retain conservative batch 1 / accumulation 4 / encoder batch 8.
            These are unbenchmarked starting points, not a guarantee of fitting every graph.
            The overrides below are explicit: if a long/large example OOMs, lower the batch and
            increase accumulation to preserve effective batch 4; start a new run for changed settings.
        """),
        cell("code", f"""
            {secrets_import.replace(chr(10), chr(10) + '            ')}
            from huggingface_hub import HfApi, hf_hub_download
            from src.utils.medqa_notebook import (connect_drive, resolve_folder, ensure_folder,
                                                  DriveFolder, checksum, gpu_profile)
            from src.dataset.preprocess.medqa_usmle import PIPELINE_VERSION, GRAPH_STORAGE_FORMAT

            def get_secret(name):
                value = os.environ.get(name) or platform_secret(name)
                if not value:
                    raise RuntimeError("Missing required secret: " + name)
                return value

            from src.model import llama_model_path
            os.environ["HF_TOKEN"] = get_secret("HF_TOKEN")
            MODEL_NAME = "graph_llm"  # "graph_llm" or "llm"
            LLM_MODEL_NAME = "llama3_8b_instruct"  # "llama3_8b_instruct", "llama3_8b", or "7b_chat"
            LLM_FROZEN = False  # True for frozen/zero-shot, False for QLoRA
            USE_GRAPH_TEXT = True  # Set False for question-only baseline (no CSV graph prompt)
            EVAL_MODE = "generate"  # "generate", "cot", or "mc_logits"
            SEED = 3
            if LLM_MODEL_NAME not in llama_model_path or MODEL_NAME not in ("graph_llm", "llm"):
                raise ValueError("Unsupported MODEL_NAME or LLM_MODEL_NAME.")
            MODEL_ID = llama_model_path[LLM_MODEL_NAME]
            hf_hub_download(MODEL_ID, "config.json", token=os.environ["HF_TOKEN"])
            SMOKE_TEST = True
            MEDQA_MODE = "full"  # "full" or "2hop"
            USE_DRIVE = True
            RESUME = True
            RUN_OWNER = ""  # Stable tag; use a new tag for changed settings.
            PREPROCESSING_ROOT_ID = None
            DOWNSTREAM_ROOT_ID = None
            LOCAL_MEDQA_ARCHIVE = None  # e.g. /kaggle/input/your-data/data_preprocessed_biomed.zip
            GPU_NAMES = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            GPU_PROFILE = gpu_profile(GPU_NAMES)
            BATCH_SIZE = GPU_PROFILE["batch_size"]
            GRAD_STEPS = GPU_PROFILE["grad_steps"]
            EVAL_BATCH_SIZE = GPU_PROFILE["eval_batch_size"]
            EMBEDDING_BATCH_SIZE = GPU_PROFILE["embedding_batch_size"]
            ATTENTION = GPU_PROFILE["attn_implementation"]
            TF32 = GPU_PROFILE["tf32"]
            # Override above values here only before creating/resuming a run.
            if min(BATCH_SIZE, GRAD_STEPS, EVAL_BATCH_SIZE, EMBEDDING_BATCH_SIZE) < 1:
                raise ValueError("Batch and accumulation settings must be positive.")
            print("Detected GPU profile:", GPU_PROFILE, "| GPUs:", GPU_NAMES)
            TOPK, K, TOPK_ENTITY = 20, 2, 10
            import re
            if MEDQA_MODE not in ("full", "2hop") or not re.fullmatch(r"[A-Za-z0-9_-]*", RUN_OWNER):
                raise ValueError("Invalid graph mode or RUN_OWNER.")
            PROFILE = (f"medqa-usmle_v{{PIPELINE_VERSION}}_{{GRAPH_STORAGE_FORMAT}}"
                       f"_{{'smoke50' if SMOKE_TEST else 'all-splits'}}_union-{{MEDQA_MODE}}"
                       f"_embed-batch{{EMBEDDING_BATCH_SIZE}}_topk{{TOPK}}_hops{{K}}_entities{{TOPK_ENTITY}}")
            tune_tag = "frozen" if LLM_FROZEN else "qlora"
            text_tag = "" if USE_GRAPH_TEXT else "_notext"
            eval_tag = "" if EVAL_MODE == "generate" else f"_{{EVAL_MODE}}"
            RUN_NAME = (PROFILE + f"_{{MODEL_NAME}}_{{LLM_MODEL_NAME}}_{{tune_tag}}{{text_tag}}{{eval_tag}}_seed{{SEED}}_{{GPU_PROFILE['name']}}_train-batch{{BATCH_SIZE}}_accum{{GRAD_STEPS}}"
                        + ("_" + RUN_OWNER if RUN_OWNER else ""))
            LOCAL_MEDQA = ROOT / "output" / "medqa-prepared" / PROFILE
            LOCAL_OUT = ROOT / "output" / "medqa-runs" / RUN_NAME
            OUT_SUBDIR = LOCAL_OUT / "medqa_usmle"
            OUT_SUBDIR.mkdir(parents=True, exist_ok=True)
            prep_drive = run_drive = None
            if USE_DRIVE:
                service = connect_drive(get_secret)
                prep_root = resolve_folder(service, "GRAG preprocessing backups", PREPROCESSING_ROOT_ID)
                downstream_root = resolve_folder(service, "GRAG downstream", DOWNSTREAM_ROOT_ID)
                prep_folder = ensure_folder(service, "medqa_usmle", prep_root)
                dataset_folder = ensure_folder(service, "medqa_usmle", downstream_root)
                run_folder = ensure_folder(service, RUN_NAME, dataset_folder)
                prep_drive, run_drive = DriveFolder(service, prep_folder), DriveFolder(service, run_folder)
                print("Run backup:", "https://drive.google.com/drive/folders/" + run_folder)
            else:
                print("Drive disabled: outputs are local only.")
        """),
        cell("markdown", """
            ## 3. Union-size preflight BEFORE embedding or retrieval

            Run this cell and inspect the tables **before proceeding to 3b**.
            It measures one union graph **per question**, not a union across the whole dataset.
            Raw-data analysis scans all questions even in smoke mode. A restored smoke snapshot
            only permits smoke statistics; that limitation is printed. No encoder is loaded here.
            Min/median/mean/p95/**p99**/max nodes and directed relation edges are reported separately
            by split, together with connectivity and an explicitly labelled FP32 tensor-storage estimate.

            Start with `full` if the train/validation size and token tails are manageable.
            Do not choose from node count alone: graph density, sequence lengths, RAM and peak VRAM
            all matter. Existing `2hop` concatenates ego-graphs and can duplicate shared nodes/edges;
            it is **not guaranteed to shrink** a graph or enforce a fixed node budget.
            To change mode, edit `MEDQA_MODE` in section 2 and rerun sections 2 and 3;
            raw data is reused and embeddings/retrieval have not started yet.

            Completion requires `prepared.json` plus every checksummed artifact. Directory existence
            alone is not success. Incomplete/old caches are never overwritten: inspect them and choose
            a fresh directory. Drive snapshots are restored **before** downloading raw data.
            A failed Stanford download is an explicit error; use `LOCAL_MEDQA_ARCHIVE` to retry.
        """),
        cell("code", """
            from src.utils.medqa_notebook import obtain_raw, write_snapshot, restore_snapshot
            from src.dataset.preprocess.medqa_usmle import (resolve_qagnn_data_dir, validate_prepared,
                                                          EXPECTED_SPLITS, source_config)
            from src.dataset.medqa_usmle import MedQAUSMLEDataset
            from src.utils.medqa_statistics import union_statistics
            from src.utils.medqa_notebook import atomic_json
            import pandas as pd
            from IPython.display import display

            ARCHIVE = SCRATCH / "medqa-cache" / ("prepared_" + PROFILE + ".tar.gz")
            raw = None
            if not (LOCAL_MEDQA / "prepared.json").exists():
                if LOCAL_MEDQA.exists() and any(LOCAL_MEDQA.iterdir()):
                    raise RuntimeError("Incomplete local cache; inspect it and choose a fresh LOCAL_MEDQA.")
                restored = prep_drive and prep_drive.download(ARCHIVE.name, ARCHIVE)
                if restored or ARCHIVE.exists():
                    restore_snapshot(ARCHIVE, LOCAL_MEDQA)
                else:
                    raw_directory = SCRATCH / "medqa-raw"
                    if not raw_directory.exists() or not any(raw_directory.iterdir()):
                        obtain_raw(SCRATCH / "medqa-cache/data_preprocessed_biomed.zip",
                                   raw_directory, LOCAL_MEDQA_ARCHIVE, prep_drive)
                    raw = resolve_qagnn_data_dir(str(raw_directory))
            if raw is not None:
                union_report, union_rows = union_statistics(raw, source="raw")
            else:
                validate_prepared(LOCAL_MEDQA)
                union_report, union_rows = union_statistics(LOCAL_MEDQA, source="prepared")
            print("MEASURED SCOPE:", union_report["scope"])
            display(pd.DataFrame([
                {"split": name, "count": item["count"], "measure": measure, **values}
                for name, item in union_report["splits"].items()
                for measure, values in item["distributions"].items()
            ]))
            print("Largest TRAIN/VALIDATION unions (not an automatic pruning rule):")
            display(union_rows[union_rows.split.isin(["train", "val"])].nlargest(10, "nodes"))
            print("FP32 graph tensor estimate, not peak VRAM:", {
                name: round(item["estimated_fp32_graph_bytes_total"] / 2**30, 3)
                for name, item in union_report["splits"].items()
            }, "GiB per split")
            atomic_json(union_report, OUT_SUBDIR / "union-statistics.json")
            union_rows.to_csv(OUT_SUBDIR / "union-statistics.csv", index=False)
            if run_drive:
                for name in ("union-statistics.json", "union-statistics.csv"):
                    run_drive.upload(OUT_SUBDIR / name)
        """),
        cell("markdown", """
            ## 3b. Build embeddings and the selected graph representation

            Proceed after inspecting the union-size preflight. Existing completed snapshots skip
            embedding. Fresh runs use the graph mode chosen in section 2 and separate cache paths.
            `full` keeps all source union nodes; it does not ensure the full CSV fits the text budget.
        """),
        cell("code", """
            if not (LOCAL_MEDQA / "prepared.json").exists():
                if raw is None:
                    raise RuntimeError("Run the union-size preflight first.")
                revision = HfApi().model_info("sentence-transformers/all-roberta-large-v1").sha
                command = [sys.executable, "-u", "-m", "src.dataset.preprocess.medqa_usmle",
                           "--medqa_data_dir", str(raw), "--out_dir", str(LOCAL_MEDQA),
                           "--mode", MEDQA_MODE, "--embedding_batch_size", str(EMBEDDING_BATCH_SIZE),
                           "--embedding_revision", revision, "--topk", str(TOPK), "--k", str(K),
                           "--topk_entity", str(TOPK_ENTITY)]
                if SMOKE_TEST:
                    command += ["--limit_per_split", "50"]
                subprocess.run(command, check=True)
            metadata = validate_prepared(LOCAL_MEDQA)
            expected = {"mode": MEDQA_MODE, "limit_per_split": 50 if SMOKE_TEST else None,
                        "embedding_batch_size": EMBEDDING_BATCH_SIZE, "topk": TOPK, "k": K,
                        "topk_entity": TOPK_ENTITY}
            if any(metadata["config"][name] != value for name, value in expected.items()):
                raise ValueError("Restored cache belongs to a different preprocessing profile.")
            expected_counts = {name: 50 for name in EXPECTED_SPLITS} if SMOKE_TEST else EXPECTED_SPLITS
            if metadata["counts"] != expected_counts:
                raise ValueError(f"Wrong MedQA split counts: {metadata['counts']}")
            write_snapshot(LOCAL_MEDQA, ARCHIVE)
            if prep_drive:
                prep_drive.upload(ARCHIVE)
            ds = MedQAUSMLEDataset(mode=MEDQA_MODE, path=str(LOCAL_MEDQA))
            splits = ds.get_idx_split()
            print("Validated splits:", {name: len(ids) for name, ids in splits.items()})
            sample = ds[0]
            print("First graph:", sample["graph"], "| answer:", sample["label"])
        """),
        cell("markdown", """
            ## 3c. Observed dataset and model-input graph statistics

            This scans **all rows of the selected profile**, not an arbitrary sample.
            It reports answer balance, a 25% uniform-random reference, a majority label learned
            from **training only**, graph-size quantiles, weak connectivity, isolated nodes,
            relation frequencies, and case/whitespace-normalized overlap between splits.
            Original upstream IDs are not globally unique, so ID collisions are not counted as leakage.

            Source CSV edges are biomedical triples; active tensors may also contain synthetic
            self-loops or duplicated retrieval neighborhoods. The memory figures are graph tensor
            storage, **not GPU peak estimates**. Training currently materializes all split samples.
            Shape/index/finite-value errors stop explicitly. Connectivity/overlap warnings do not
            silently alter official splits. No structural statistic proves clinical correctness,
            answer grounding, sufficient evidence, or absence of LM pretraining contamination.
        """),
        cell("code", """
            import pandas as pd
            from IPython.display import display
            from src.utils.medqa_statistics import dataset_statistics
            from src.utils.medqa_notebook import atomic_json

            statistics, graph_rows = dataset_statistics(ds, splits)
            atomic_json(statistics, OUT_SUBDIR / "dataset-statistics.json")
            graph_rows.to_csv(OUT_SUBDIR / "graph-statistics.csv", index=False)
            counts = pd.DataFrame({
                name: {key: value for key, value in item.items() if key not in ("labels", "distributions")}
                for name, item in statistics["splits"].items()
            }).T
            display(counts)
            print("Answer counts (A-D):")
            display(pd.DataFrame({name: item["labels"] for name, item in statistics["splits"].items()}).T)
            print("Per-split distributions; source = union before GRAG retrieval, active = actual model graph:")
            display(pd.DataFrame([
                {"split": name, "measure": measure, **values}
                for name, item in statistics["splits"].items()
                for measure, values in item["distributions"].items()
            ]))
            print("Source relation counts:")
            display(pd.DataFrame(statistics["source_relation_counts"]).fillna(0).astype(int))
            print("Cross-split overlaps (review, not automatic exclusion):")
            display(pd.DataFrame(statistics["cross_split_overlap"]).T)
            print("Within-split duplicate rows:", statistics["within_split_duplicate_rows"])
            print("Conflicting-label groups:", statistics["conflicting_label_question_groups"])
            for message in statistics["warnings"]:
                print("WARNING:", message)
            print("Not measured:", statistics["interpretation"]["not_measured"])
            example = ds[splits["train"][0]]
            print("Training example question/options (preview):", example["question"][:1200])
            print("Training graph description (preview):", example["desc"][:800])
            if run_drive:
                for name in ("dataset-statistics.json", "graph-statistics.csv"):
                    run_drive.upload(OUT_SUBDIR / name)
        """),
        cell("markdown", """
            ## 4. Pin the LLM and verify context before training

            Prints the actual resolved settings, including inherited GNN/optimizer defaults.
            These are starting settings, **not MedQA-tuned hyperparameters**: Llama-2-7b-chat,
            4-bit NF4 + LoRA (rank 8, alpha 16, dropout .05, q/v projections); GAT/projector train too.
            AdamW LR 1e-5, weight decay .05, effective batch 4, 1 smoke / 3 full epochs,
            warmup 1 epoch, validation-loss checkpoint selection, seed 3.
            L4 uses batch 2 x accumulation 2; 4-bit BF16 compute and SDPA reduce LLM memory pressure.
            TF32 is enabled in the **training subprocess** for FP32 matrix multiplications.
            Gradient checkpointing remains enabled by the existing QLoRA preparation.
            Learning rate, GNN dimensions and text budgets are not increased automatically.

            Checks every selected question/target, not just the first 200. Displays min/median/
            mean/p95/max token lengths, retained-description fractions and SBERT query truncation.
            Description and encoder-query truncation are warnings, not evidence that the full graph
            survived in the text view. Question/target/LLM-context overflow stops.
            A full run preserves the official held-out test split. Only validation selects checkpoints.
        """),
        cell("code", """
            from transformers import AutoConfig, AutoTokenizer
            from src.utils.medqa_notebook import initialize_run, atomic_json
            from src.utils.ckpt import _checkpoint_path, _legacy_checkpoint_path
            from src.utils.config import parse_args_llama

            if run_drive and RESUME:
                run_drive.download("run.json", OUT_SUBDIR / "run.json")
            saved = json.loads((OUT_SUBDIR / "run.json").read_text()) if (OUT_SUBDIR / "run.json").exists() else None
            MODEL_REVISION = saved["model_revision"] if saved else HfApi().model_info(MODEL_ID).sha
            SETTINGS = {
                "dataset": "medqa_usmle", "medqa_mode": MEDQA_MODE, "medqa_path": str(LOCAL_MEDQA),
                "model_name": MODEL_NAME, "llm_model_name": LLM_MODEL_NAME, "llm_frozen": str(LLM_FROZEN),
                "load_in_4bit": "True", "num_epochs": 1 if SMOKE_TEST else 3,
                "batch_size": BATCH_SIZE, "grad_steps": GRAD_STEPS, "eval_batch_size": EVAL_BATCH_SIZE,
                "attn_implementation": ATTENTION, "tf32": str(TF32),
                "lr": 1e-5, "max_txt_len": 1536, "max_new_tokens": 16, "seed": SEED,
                "wandb_mode": "disabled", "resume": str(RESUME), "save_every_steps": 24 * GRAD_STEPS // 4,
                "output_dir": str(LOCAL_OUT), "llm_revision": MODEL_REVISION,
                **({"use_graph_text": "False"} if not USE_GRAPH_TEXT else {}),
                **({"eval_mode": EVAL_MODE} if EVAL_MODE != "generate" else {}),
            }
            original_argv = sys.argv
            try:
                sys.argv = ["train.py"] + [part for name, value in SETTINGS.items() for part in ("--" + name, str(value))]
                args = parse_args_llama()
            finally:
                sys.argv = original_argv
            signature = {
                "settings": {name: value for name, value in SETTINGS.items()
                             if name not in ("medqa_path", "output_dir", "resume")},
                "prepared_sha256": checksum(LOCAL_MEDQA / "prepared.json"),
                "model_revision": MODEL_REVISION,
                "checkpoint_names": {suffix: Path(_checkpoint_path(args, suffix)).name for suffix in ("last", "best")},
            }
            legacy_checkpoint_names = {
                suffix: Path(_legacy_checkpoint_path(args, suffix)).name for suffix in ("last", "best")
            }
            initialize_run(OUT_SUBDIR, signature, run_drive, RESUME, legacy_checkpoint_names)
            print("Resolved preprocessing configuration:", json.dumps(metadata["config"], indent=2))
            print("Resolved training configuration:")
            display(pd.DataFrame(sorted(vars(args).items()), columns=["setting", "value"]))
            print("Effective microbatch accumulation:", args.batch_size * args.grad_steps,
                  "examples/update except the final partial window; GPUs use model sharding, not data parallelism.")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, token=os.environ["HF_TOKEN"], use_fast=False)
            context = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION).max_position_embeddings
            from src.utils.medqa_statistics import token_statistics
            encoder_tokenizer = AutoTokenizer.from_pretrained(
                metadata["config"]["embedding_model"], revision=metadata["config"]["embedding_revision"])
            report, token_rows = token_statistics(
                ds, splits, tokenizer, max_description_tokens=args.max_txt_len,
                max_answer_tokens=args.max_new_tokens, context_tokens=context,
                encoder_tokenizer=encoder_tokenizer)
            display(pd.DataFrame({name: {key: value for key, value in item.items() if key != "distributions"}
                                  for name, item in report.items()}).T)
            display(pd.DataFrame([
                {"split": name, "measure": measure, **values}
                for name, item in report.items() for measure, values in item["distributions"].items()
            ]))
            token_rows.to_csv(OUT_SUBDIR / "token-statistics.csv", index=False)
            atomic_json(report, OUT_SUBDIR / "token-report.json")
            atomic_json({"code_commit": CODE_COMMIT, "torch": torch.__version__,
                         "gpus": GPU_NAMES, "gpu_profile": GPU_PROFILE},
                        OUT_SUBDIR / "runtime.json")
            if run_drive:
                for name in ("token-report.json", "token-statistics.csv", "runtime.json"):
                    run_drive.upload(OUT_SUBDIR / name)
            if any(r["description_truncated"] or r["encoder_question_truncated"] for r in report.values()):
                print("WARNING: Some graph text or embedding queries are truncated; inspect retained fractions before training.")
            if any(r["context_overflow"] or r["target_overflow"] for r in report.values()):
                raise ValueError("Context/target preflight failed; lower description budget and use a new run name.")
        """),
        cell("markdown", """
            ## 5. Train, periodically back up, and evaluate

            Drive sync runs on a timer even when training emits no logs. Each atomic checkpoint
            is copied before transfer and verified against Drive MD5/size. Resume includes optimizer
            and RNG state. `last.pt` is the latest resumable state; `checkpoint_best.pt` is selected
            by validation loss for evaluation. Both are retained and updated in place.
            Older long filenames are accepted during restore; filename-only manifest migration
            does not permit changes to data or training settings. Stop older training sessions
            before renaming their Drive files so they cannot recreate the old names.
            L4 accumulates two microbatches of two examples per optimizer update;
            mid-epoch saves occur only at completed accumulation boundaries.
            L4 saves every 12 microbatches (24 examples), maintaining the previous example cadence.
            If OOM occurs, lower batches explicitly; no silent automatic retries change your experiment.
            Graceful completion/failure performs a final sync; a hard runtime kill
            can still lose work since the last successful sync. Re-run with unchanged settings.
        """),
        cell("code", """
            from src.utils.medqa_notebook import run_training
            command = [sys.executable, "-u", "train.py"] + [
                part for name, value in SETTINGS.items() for part in ("--" + name, str(value))
            ]
            run_training(command, OUT_SUBDIR, run_drive, interval=900)
        """),
        cell("markdown", "## 6. Inspect held-out metrics and predictions"),
        cell("code", """
            metrics = sorted(OUT_SUBDIR.glob("*.metrics.json"))
            if not metrics:
                raise FileNotFoundError("No held-out evaluation metrics were produced.")
            for path in metrics:
                result = json.loads(path.read_text())
                print(path.name)
                display(pd.DataFrame([{name: value for name, value in result.items() if name != "confusion"}]))
                if "confusion" in result:
                    print("Confusion matrix: gold rows, predicted columns (including invalid):")
                    display(pd.DataFrame(result["confusion"]).T)
            print("Reference baselines (majority chosen on training only):")
            display(pd.DataFrame({
                name: {"uniform_random_expected_accuracy": item["uniform_random_expected_accuracy"],
                       "train_majority_accuracy": item["train_majority_accuracy"]}
                for name, item in statistics["splits"].items()
            }).T)
            for path in sorted(OUT_SUBDIR.glob("model_name_*.csv")):
                with path.open() as handle:
                    for _, line in zip(range(5), handle):
                        row = json.loads(line)
                        print("id:", row["id"], "gold:", row["label"], "prediction:", row["pred"])
            print("Local outputs:", OUT_SUBDIR)
        """),
    ]
    return {
        "cells": cells, "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            **({"accelerator": "GPU"} if platform == "colab" else {}),
        }, "nbformat": 4, "nbformat_minor": 4,
    }


if __name__ == "__main__":
    for platform in ("kaggle", "colab"):
        path = Path(__file__).parent / f"medqa_usmle_grag_{platform}.ipynb"
        path.write_text(json.dumps(notebook(platform), indent=1) + "\n")
        print(path)
