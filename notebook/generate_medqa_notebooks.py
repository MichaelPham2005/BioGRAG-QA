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
    title = "Kaggle" if platform == "kaggle" else "Google Colab"
    secrets_import = (
        "from kaggle_secrets import UserSecretsClient\nsecret_store = UserSecretsClient()\n"
        "platform_secret = secret_store.get_secret"
        if platform == "kaggle" else
        "from google.colab import userdata\nplatform_secret = userdata.get"
    )
    cells = [
        cell("markdown", f"""
            # GRAG on QA-GNN MedQA-USMLE - {title}

            This runs **GRAG**, not a reproduction of the QA-GNN architecture, on QA-GNN's
            four-choice biomedical dataset and DDB/DrugBank subgraphs. Official full splits:
            **10,178 train / 1,272 validation / 1,273 test**. All four option graphs are unioned,
            never selected using the correct answer.

            Start with `SMOKE_TEST=True`. Use an NVIDIA T4 or newer GPU and enable Internet.
            This notebook keeps platform CUDA PyTorch and uses 4-bit Llama-2 + LoRA.
            Set secrets `HF_TOKEN`, `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`,
            `GDRIVE_REFRESH_TOKEN`; grant notebook access. Accept the Llama-2 license first.
            The three Google secrets must come from the same desktop OAuth client with
            **full Drive offline consent**, not an old `drive.file` refresh token.

            Create/share existing roots **GRAG preprocessing backups** and **GRAG downstream**.
            Folder/shortcut IDs may be set below for shared folders. No Drive mount is needed:
            both notebooks use the same checksummed Drive API backup protocol.
            Never paste tokens into cells. Do not run two sessions writing the same run.

            Source: [QA-GNN data instructions](https://github.com/michiyasunaga/qagnn#1-download-data).
            If Stanford is unavailable, attach the official `data_preprocessed_biomed.zip`
            as a Kaggle input / upload it to Colab, then set `LOCAL_QAGNN_ARCHIVE`.
            Only load trusted QA-GNN pickles and your own trusted Drive snapshots/checkpoints.
        """),
        cell("markdown", "## 1. Repository and dependencies"),
        cell("code", f"""
            import os, subprocess, sys
            from pathlib import Path
            import json

            BASE = Path("{base}")
            ROOT = BASE / "BioGRAG-QA"
            BRANCH = "GNN-QA"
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
            os.environ["HF_HOME"] = str(BASE / "hf-cache")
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

            `full` preserves the complete union of already-extracted QA-GNN subgraphs.
            `2hop` additionally applies GRAG retrieval; it is a different experiment.
            Smoke/full and graph modes use separate caches and run folders.
            Use a stable `RUN_OWNER` for collaborators or a new experiment. Changing saved settings
            stops rather than silently resuming a different run. `USE_DRIVE=False` disables all
            remote restore/backup explicitly. GPU training has not been run by the generator.
        """),
        cell("code", f"""
            {secrets_import.replace(chr(10), chr(10) + '            ')}
            from huggingface_hub import HfApi, hf_hub_download
            from src.utils.medqa_notebook import (connect_drive, resolve_folder, ensure_folder,
                                                  DriveFolder, checksum)

            def get_secret(name):
                value = os.environ.get(name) or platform_secret(name)
                if not value:
                    raise RuntimeError("Missing required secret: " + name)
                return value

            os.environ["HF_TOKEN"] = get_secret("HF_TOKEN")
            MODEL_ID = "meta-llama/Llama-2-7b-chat-hf"
            hf_hub_download(MODEL_ID, "config.json", token=os.environ["HF_TOKEN"])
            SMOKE_TEST = True
            MEDQA_MODE = "full"  # "full" or "2hop"
            USE_DRIVE = True
            RESUME = True
            RUN_OWNER = ""  # Stable tag; use a new tag for changed settings.
            PREPROCESSING_ROOT_ID = None
            DOWNSTREAM_ROOT_ID = None
            LOCAL_QAGNN_ARCHIVE = None  # e.g. /kaggle/input/your-data/data_preprocessed_biomed.zip
            EMBEDDING_BATCH_SIZE = 8  # Lower if encoder preprocessing runs out of GPU memory.
            TOPK, K, TOPK_ENTITY = 20, 2, 10
            import re
            if MEDQA_MODE not in ("full", "2hop") or not re.fullmatch(r"[A-Za-z0-9_-]*", RUN_OWNER):
                raise ValueError("Invalid graph mode or RUN_OWNER.")
            PROFILE = f"v2_{{'smoke50' if SMOKE_TEST else 'full'}}_{{MEDQA_MODE}}_b{{EMBEDDING_BATCH_SIZE}}_t{{TOPK}}_k{{K}}_e{{TOPK_ENTITY}}"
            RUN_NAME = PROFILE + "_llama2_qlora_seed3" + ("_" + RUN_OWNER if RUN_OWNER else "")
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
            ## 3. Restore or build a complete, verified dataset

            Completion requires `prepared.json` plus every checksummed artifact. Directory existence
            alone is not success. Incomplete/old caches are never overwritten: inspect them and choose
            a fresh directory. Drive snapshots are restored **before** downloading raw data.
            A failed Stanford download is an explicit error; use `LOCAL_QAGNN_ARCHIVE` to retry.
        """),
        cell("code", """
            from src.utils.medqa_notebook import obtain_raw, write_snapshot, restore_snapshot
            from src.dataset.preprocess.medqa_usmle import (resolve_qagnn_data_dir, validate_prepared,
                                                          EXPECTED_SPLITS, source_config)
            from src.dataset.medqa_usmle import MedQAUSMLEDataset

            ARCHIVE = BASE / "medqa-cache" / ("prepared_" + PROFILE + ".tar.gz")
            if not (LOCAL_MEDQA / "prepared.json").exists():
                if LOCAL_MEDQA.exists() and any(LOCAL_MEDQA.iterdir()):
                    raise RuntimeError("Incomplete local cache; inspect it and choose a fresh LOCAL_MEDQA.")
                restored = prep_drive and prep_drive.download(ARCHIVE.name, ARCHIVE)
                if restored or ARCHIVE.exists():
                    restore_snapshot(ARCHIVE, LOCAL_MEDQA)
                else:
                    raw = obtain_raw(BASE / "medqa-cache/data_preprocessed_biomed.zip",
                                     BASE / "medqa-raw", LOCAL_QAGNN_ARCHIVE, prep_drive)
                    raw = resolve_qagnn_data_dir(str(raw))
                    revision = HfApi().model_info("sentence-transformers/all-roberta-large-v1").sha
                    command = [sys.executable, "-u", "-m", "src.dataset.preprocess.medqa_usmle",
                               "--qagnn_data_dir", str(raw), "--out_dir", str(LOCAL_MEDQA),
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
            ## 4. Pin the LLM and verify context before training

            Checks every selected question/target, not just the first 200. Description truncation is
            reported (GRAG's configured text budget); question/target/context overflow stops.
            A full run preserves the official held-out test split. Only validation selects checkpoints.
        """),
        cell("code", """
            from transformers import AutoConfig, AutoTokenizer
            from src.utils.medqa_notebook import initialize_run, atomic_json
            from src.utils.ckpt import _checkpoint_path
            from src.utils.config import parse_args_llama

            if run_drive and RESUME:
                run_drive.download("run.json", OUT_SUBDIR / "run.json")
            saved = json.loads((OUT_SUBDIR / "run.json").read_text()) if (OUT_SUBDIR / "run.json").exists() else None
            MODEL_REVISION = saved["model_revision"] if saved else HfApi().model_info(MODEL_ID).sha
            SETTINGS = {
                "dataset": "medqa_usmle", "medqa_mode": MEDQA_MODE, "medqa_path": str(LOCAL_MEDQA),
                "model_name": "graph_llm", "llm_model_name": "7b_chat", "llm_frozen": "False",
                "load_in_4bit": "True", "num_epochs": 1 if SMOKE_TEST else 3,
                "batch_size": 1, "grad_steps": 4, "eval_batch_size": 1,
                "lr": 1e-5, "max_txt_len": 1536, "max_new_tokens": 16, "seed": 3,
                "wandb_mode": "disabled", "resume": str(RESUME), "save_every_steps": 24,
                "output_dir": str(LOCAL_OUT), "llm_revision": MODEL_REVISION,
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
            initialize_run(OUT_SUBDIR, signature, run_drive, RESUME)
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, token=os.environ["HF_TOKEN"], use_fast=False)
            context = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION).max_position_embeddings
            def tokens(text):
                return len(tokenizer.encode(text, add_special_tokens=False))
            special = tokens("<s>[INST]") + tokens("[/INST]") + tokens("</s>") + 1  # Includes graph embedding.
            report = {}
            for name, ids in splits.items():
                truncated = overflow = target_overflow = 0
                max_sequence = 0
                for i in ids:
                    item = ds[i]
                    description, question, target = tokens(item["desc"]), tokens(item["question"]), tokens(item["label"])
                    sequence = min(description, SETTINGS["max_txt_len"]) + question + special + max(target, SETTINGS["max_new_tokens"])
                    max_sequence = max(max_sequence, sequence)
                    truncated += description > SETTINGS["max_txt_len"]
                    overflow += sequence > context
                    target_overflow += target > SETTINGS["max_new_tokens"]
                report[name] = {"count": len(ids), "description_truncated": truncated,
                                "context_overflow": overflow, "target_overflow": target_overflow,
                                "max_sequence_with_generation": max_sequence}
            print(json.dumps(report, indent=2))
            if any(r["context_overflow"] or r["target_overflow"] for r in report.values()):
                raise ValueError("Context/target preflight failed; lower description budget and use a new run name.")
            atomic_json(report, OUT_SUBDIR / "token-report.json")
            atomic_json({"code_commit": CODE_COMMIT, "torch": torch.__version__,
                         "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]},
                        OUT_SUBDIR / "runtime.json")
            if run_drive:
                for name in ("token-report.json", "runtime.json"):
                    run_drive.upload(OUT_SUBDIR / name)
        """),
        cell("markdown", """
            ## 5. Train, periodically back up, and evaluate

            Drive sync runs on a timer even when training emits no logs. Each atomic checkpoint
            is copied before transfer and verified against Drive MD5/size. Resume includes optimizer
            and RNG state. `grad_steps=4` accumulates four microbatches per optimizer update;
            mid-epoch saves occur only at completed accumulation boundaries.
            Graceful completion/failure performs a final sync; a hard runtime kill
            can still lose work since the last successful sync. Re-run with unchanged settings.
        """),
        cell("code", """
            from src.utils.medqa_notebook import run_training
            command = [sys.executable, "-u", "train.py"] + [
                part for name, value in SETTINGS.items() for part in ("--" + name, str(value))
            ]
            run_training(command, OUT_SUBDIR, run_drive, interval=120)
        """),
        cell("markdown", "## 6. Inspect held-out metrics and predictions"),
        cell("code", """
            metrics = sorted(OUT_SUBDIR.glob("*.metrics.json"))
            if not metrics:
                raise FileNotFoundError("No held-out evaluation metrics were produced.")
            for path in metrics:
                print(path.name, path.read_text())
            for path in sorted(OUT_SUBDIR.glob("*.csv")):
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
