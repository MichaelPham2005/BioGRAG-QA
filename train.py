from __future__ import annotations

import csv
import gc
import json
import os
import time
from pathlib import Path

import torch
import wandb
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.dataset import load_dataset
from src.model import llama_model_path, load_model
from src.model.graph_llm import RGGraphBranch
from src.model.llm import select_autocast_dtype
from src.utils.ckpt import (
    _checkpoint_dir,
    _load_gnn_init_checkpoint,
    _load_last_checkpoint,
    _reload_best_model,
    _save_checkpoint,
    _save_last_checkpoint,
)
from src.utils.collate import collate_fn
from src.utils.config import parse_args_llama
from src.utils.evaluate import (
    CHOICE_LABELS,
    cyclic_calibrate_probs,
    eval_funcs,
    flatten_eval_batches,
    get_accuracy_medqa_umls,
    tune_aux_fusion_alpha,
    tune_aux_fusion_params,
)
from src.utils.lr_schedule import adjust_all_learning_rates, adjust_learning_rate
from src.utils.seed import seed_everything


def _format_hms(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _write_sheet_summary(args, epoch_history, best_epoch=None, metrics_path=None):
    """Write sheet_summary.csv and sheet_summary.metrics.json matching the tracking sheet."""
    out_dir = Path(_checkpoint_dir(args))
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = ([Path(metrics_path)] if metrics_path else []) + sorted(out_dir.glob("model_name_*.metrics.json")) + [out_dir / "test_metrics.json"]
    test_metrics_path = next((p for p in candidates if p.exists()), None)
    test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8")) if test_metrics_path else {}
    runtime_path = out_dir / "runtime.json"
    runtime = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.exists() else {}
    token_path = out_dir / "token-report.json"
    token_report = json.loads(token_path.read_text(encoding="utf-8")) if token_path.exists() else {}

    gpus = runtime.get("gpus", [])
    gpu_str = f"{len(gpus)} x {gpus[0].replace('Tesla ', '')}" if gpus else ""
    platform_str = "Kaggle" if "/kaggle/" in str(args.output_dir) else ("Colab" if "/content/" in str(args.output_dir) else "Local")
    lora_used = "No" if str(getattr(args, "llm_frozen", "False")).lower() == "true" else "Yes"
    use_graph_text = str(getattr(args, "use_graph_text", "True")).lower() == "true"
    eval_mode = getattr(args, "eval_mode", "generate")
    mode = getattr(args, "medqa_mode", "full")
    bfs_str = "Yes" if (mode == "2hop" and use_graph_text) else "No"
    acc_key = "accuracy_primary" if "accuracy_primary" in test_metrics else "accuracy"
    f1_key = "macro_f1_primary" if "macro_f1_primary" in test_metrics else "macro_f1"
    acc = round(test_metrics[acc_key] * 100, 2) if acc_key in test_metrics else ""
    f1 = round(test_metrics[f1_key] * 100, 2) if f1_key in test_metrics else ""

    comment_obj = {}
    if not use_graph_text:
        comment_obj["use_graph_text"] = False
    if eval_mode != "generate":
        comment_obj["eval_mode"] = eval_mode
    if token_report and use_graph_text:
        comment_obj["target_overflow"] = sum(v.get("target_overflow", 0) for v in token_report.values())
        comment_obj["context_overflow"] = sum(v.get("context_overflow", 0) for v in token_report.values())
        comment_obj["descriptions_truncated"] = {k: v.get("description_truncated", 0) for k, v in token_report.items()}
    if "invalid_outputs" in test_metrics:
        comment_obj["invalid_outputs"] = test_metrics["invalid_outputs"]

    rows = epoch_history or [{"epoch": 1, "running_time": "", "train_loss": "", "val_loss": ""}]
    headers = [
        "Notebook", "Commit", "Knowledge Graph (CSV)", "Hard-prompt BFS", "Objective", "Lora used ?", "Backbone", "Dataset",
        "Platform", "GPU", "F1 Score", "Hit@1", "Recall", "Accuracy",
        "Number of epoch", "Epoch", "Running time", "Train loss", "Val loss", "Comment",
    ]
    commit_hash = str(runtime.get("code_commit", ""))[:7]
    kg_csv_str = "Yes" if use_graph_text else "No"
    backbone_label = llama_model_path.get(args.llm_model_name, args.llm_model_name).split("/")[-1]
    mode_tag = mode if use_graph_text else "question-only"
    run_tag = str(getattr(args, "run_name", "") or mode_tag)
    notebook_label = f"{args.dataset} - {args.model_name} ({args.llm_model_name}, {run_tag})"
    objective = "Zero-shot Eval" if (lora_used == "No" and args.model_name == "llm") else "Training"
    dataset_label = f"{args.dataset} - {run_tag}"

    with (out_dir / "sheet_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for idx, item in enumerate(rows):
            ep_comment = json.dumps(comment_obj) if idx == 0 and comment_obj else (
                "Best Epoch (eval checkpoint)" if best_epoch is not None and item.get("epoch") == best_epoch + 1 else ""
            )
            writer.writerow([
                notebook_label if idx == 0 else "",
                commit_hash if idx == 0 else "",
                kg_csv_str if idx == 0 else "",
                bfs_str if idx == 0 else "",
                objective if idx == 0 else "",
                lora_used if idx == 0 else "",
                backbone_label if idx == 0 else "",
                dataset_label if idx == 0 else "",
                platform_str if idx == 0 else "",
                gpu_str if idx == 0 else "",
                f1 if idx == 0 else "",
                "",
                "",
                acc if idx == 0 else "",
                args.num_epochs if idx == 0 else "",
                item.get("epoch", ""),
                item.get("running_time", ""),
                item.get("train_loss", ""),
                item.get("val_loss", ""),
                ep_comment,
            ])

    summary_payload = {
        "notebook": notebook_label,
        "code_commit": runtime.get("code_commit", ""),
        "model_name": args.model_name,
        "llm_model_name": args.llm_model_name,
        "lora_used": lora_used == "Yes",
        "use_graph_text": use_graph_text,
        "eval_mode": eval_mode,
        "medqa_mode": mode,
        "platform": platform_str,
        "gpu": gpu_str,
        "num_epochs": args.num_epochs,
        "best_epoch": (best_epoch + 1) if best_epoch is not None else None,
        "test_metrics": test_metrics,
        "token_summary": comment_obj,
        "epochs": epoch_history,
    }
    (out_dir / "sheet_summary.metrics.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")


def _build_optimizer(model, args):
    """Build AdamW optimizer with optional differential LR for graph/projector/gate params."""
    lr_gnn = float(getattr(args, "lr_gnn", 0.0))
    lr_gate = float(getattr(args, "lr_gate", 0.0))
    if lr_gnn > 0.0 or lr_gate > 0.0:
        gnn_params = []
        gate_params = []
        llm_params = []
        gnn_markers = ("graph_branch", "graph_encoder", "projector", "conf_gate")
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if lr_gate > 0.0 and "conf_gate" in name:
                gate_params.append(param)
            elif any(marker in name for marker in gnn_markers):
                gnn_params.append(param)
            else:
                llm_params.append(param)
        param_groups = []
        if llm_params:
            param_groups.append({
                "params": llm_params,
                "lr": args.lr,
                "base_lr": args.lr,
                "weight_decay": args.wd,
                "name": "llm_lora",
            })
        if gnn_params:
            eff_lr_gnn = lr_gnn if lr_gnn > 0.0 else args.lr
            param_groups.append({
                "params": gnn_params,
                "lr": eff_lr_gnn,
                "base_lr": eff_lr_gnn,
                "weight_decay": args.wd,
                "name": "gnn_branch",
            })
        if gate_params:
            param_groups.append({
                "params": gate_params,
                "lr": lr_gate,
                "base_lr": lr_gate,
                "weight_decay": 0.0,
                "name": "conf_gate",
            })
        return torch.optim.AdamW(param_groups, betas=(0.9, 0.95)) if param_groups else None

    params = [p for _, p in model.named_parameters() if p.requires_grad]
    return (
        torch.optim.AdamW(
            [{'params': params, 'lr': args.lr, 'weight_decay': args.wd}],
            betas=(0.9, 0.95),
        )
        if params else None
    )


def _eval_medqa_umls_loader(
    model,
    loader,
    force_gate_zero: bool = False,
    force_mc_logits: bool = False,
) -> tuple[list[dict], float, list[list[float]] | None]:
    """Run inference over a MedQAUMLSDataset loader and return (outputs, acc, probs_raw)."""
    prev_mode = getattr(model, "eval_mode", None)
    model.eval()
    eval_output = []
    try:
        if force_mc_logits and prev_mode is not None:
            model.eval_mode = "mc_logits"
        for batch in loader:
            with torch.inference_mode():
                if force_gate_zero:
                    out = model.inference(batch, force_gate_zero=True)
                else:
                    out = model.inference(batch)
                eval_output.append(out)
    finally:
        if force_mc_logits and prev_mode is not None:
            model.eval_mode = prev_mode

    flat = flatten_eval_batches(eval_output)
    correct = 0
    probs_list: list[list[float]] = []
    has_all_probs = True
    for r in flat:
        gold = str(r["label"]).strip().upper()
        pred = r.get("pred_logits")
        if pred is None and r.get("probs_raw") is not None:
            pr = r["probs_raw"]
            pred = CHOICE_LABELS[max(range(4), key=lambda k: pr[k])]
        if pred is None:
            pred = str(r.get("pred", "")).strip().upper()[:1]
        if pred == gold:
            correct += 1
        if r.get("probs_raw") is not None:
            probs_list.append(r["probs_raw"])
        else:
            has_all_probs = False

    acc = (correct / len(flat)) if flat else 0.0
    return eval_output, acc, (probs_list if has_all_probs and flat else None)


def _run_gnn_pretrain(args, train_dataset, dev_dataset):
    """Stage 1: 1-min LLM-free standalone RGGraphBranch pretraining on T0+T1-masked L_graph_opt."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    branch = RGGraphBranch(
        gnn_in_dim=int(getattr(args, "gnn_in_dim", 768)),
        gnn_hidden_dim=int(getattr(args, "gnn_hidden_dim", 256)),
        gnn_num_layers=int(getattr(args, "gnn_num_layers", 2)),
        gnn_num_heads=int(getattr(args, "gnn_num_heads", 4)),
        gnn_dropout=float(getattr(args, "gnn_dropout", 0.1)),
        num_edge_kinds=2,
    ).to(device)

    bs = max(16, int(args.batch_size))
    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, drop_last=False, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=max(32, int(args.eval_batch_size)), shuffle=False, drop_last=False, collate_fn=collate_fn)

    epochs = int(getattr(args, "gnn_pretrain_epochs", 15))
    lr = float(getattr(args, "gnn_pretrain_lr", 1e-3))
    optimizer = torch.optim.AdamW(branch.parameters(), lr=lr, weight_decay=float(args.wd))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_score = -1.0
    best_metrics = {}
    history = []
    out_dir = Path(_checkpoint_dir(args))
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        t0 = time.time()
        branch.train()
        loss_sum = 0.0
        n_batches = 0
        for batch in train_loader:
            optimizer.zero_grad()
            _, aux_logits, graph_stats = branch(batch["graph"], batch_size=len(batch["id"]))
            loss, n_valid = branch.compute_aux_loss(aux_logits, batch["label"], graph_stats)
            if n_valid > 0:
                loss.backward()
                clip_grad_norm_(branch.parameters(), 1.0)
                optimizer.step()
                loss_sum += float(loss.item())
                n_batches += 1
        scheduler.step()

        branch.eval()
        t4_ok = t4_n = lnk_ok = lnk_n = 0
        with torch.no_grad():
            for batch in dev_loader:
                _, aux_logits, graph_stats = branch(batch["graph"], batch_size=len(batch["id"]))
                probs = branch.compute_aux_probs(aux_logits, graph_stats).cpu()
                preds = [CHOICE_LABELS[i] for i in probs.argmax(dim=-1).tolist()]
                for i, (pred, gold, tier) in enumerate(zip(preds, batch["label"], batch["tier"])):
                    g = str(gold).strip().upper()
                    opt_linked = graph_stats[i, 1:5, 0] > 0.5
                    g_idx = CHOICE_LABELS.index(g) if g in CHOICE_LABELS else -1
                    if g_idx >= 0 and bool(opt_linked[g_idx].item()):
                        lnk_n += 1
                        if pred == g:
                            lnk_ok += 1
                    if str(tier).startswith("T4"):
                        t4_n += 1
                        if pred == g:
                            t4_ok += 1

        t4_acc = (t4_ok / t4_n) if t4_n else 0.0
        lnk_acc = (lnk_ok / lnk_n) if lnk_n else 0.0
        train_loss = (loss_sum / n_batches) if n_batches else 0.0
        row = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "dev_t4_acc": round(t4_acc, 4),
            "dev_linked_acc": round(lnk_acc, 4),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        history.append(row)
        print(f"[GNN Pretrain] ep {epoch + 1}/{epochs} | loss={train_loss:.4f} | dev_T4={t4_acc:.4f} ({t4_ok}/{t4_n}) | dev_linked={lnk_acc:.4f}")

        score = t4_acc + 0.01 * lnk_acc
        if score > best_score:
            best_score = score
            best_metrics = row
            _save_checkpoint(branch, optimizer, epoch, args, suffix="gnn_pretrain_best")

    summary = {"best": best_metrics, "history": history, "config": vars(args)}
    (out_dir / "gnn_pretrain_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return best_metrics


def _main_medqa_umls(args):
    """Phase 3 RG-GRAG v2 training & evaluation flow with strict parity and diagnostics."""
    use_sem_bridge = str(getattr(args, "use_sem_bridge", "True")).lower() == "true"
    use_reranked_text = str(getattr(args, "use_reranked_text", "True")).lower() == "true"
    ensure_vanilla = (args.model_name == "graph_llm") and (str(getattr(args, "stage", "joint")) != "pretrain_gnn")
    ds_cls = load_dataset[args.dataset]

    # Always instantiate separate dataset objects so train option_perm never leaks to val/test
    train_dataset = ds_cls(
        path=args.medqa_path,
        split="train",
        option_perm=(str(getattr(args, "option_perm", "False")).lower() == "true"),
        use_sem_bridge=use_sem_bridge,
        use_reranked_text=use_reranked_text,
        ensure_non_empty_for_vanilla=ensure_vanilla,
    )
    dev_dataset = ds_cls(
        path=args.medqa_path,
        split="dev",
        option_perm=False,
        use_sem_bridge=use_sem_bridge,
        use_reranked_text=use_reranked_text,
        ensure_non_empty_for_vanilla=ensure_vanilla,
    )
    test_dataset = ds_cls(
        path=args.medqa_path,
        split="test",
        option_perm=False,
        use_sem_bridge=use_sem_bridge,
        use_reranked_text=use_reranked_text,
        ensure_non_empty_for_vanilla=ensure_vanilla,
    )

    if str(getattr(args, "stage", "joint")) == "pretrain_gnn":
        return _run_gnn_pretrain(args, train_dataset, dev_dataset)

    dev_loader = DataLoader(dev_dataset, batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)

    args.llm_model_path = llama_model_path[args.llm_model_name]
    model = load_model[args.model_name](graph_type=train_dataset.graph_type, args=args, init_prompt=train_dataset.prompt)
    if getattr(args, "init_gnn_ckpt", ""):
        _load_gnn_init_checkpoint(model, args.init_gnn_ckpt)

    optimizer = _build_optimizer(model, args)
    trainable_params, all_param = model.print_trainable_params()
    print(f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / max(1, all_param):.4f}")

    all_trainable_params = [p for group in optimizer.param_groups for p in group["params"]] if optimizer else []
    use_fp16_scaler = torch.cuda.is_available() and select_autocast_dtype() == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if optimizer else None

    steps_per_epoch = len(DataLoader(train_dataset, batch_size=args.batch_size, drop_last=True, collate_fn=collate_fn))
    if steps_per_epoch == 0 or len(dev_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError("Training requires non-empty train/dev/test loaders; lower batch_size if needed.")
    if args.grad_steps < 1:
        raise ValueError("grad_steps must be positive.")

    eval_every = int(getattr(args, "eval_every_steps", 0))
    if eval_every < 0:
        eval_every = max(args.grad_steps, (steps_per_epoch // 2 // args.grad_steps) * args.grad_steps)

    best_dev_acc = -1.0
    best_epoch = 0
    start_epoch = 0
    resume_step = 0
    resume_epoch_loss = 0.0
    resume_accum_loss = 0.0
    epoch_elapsed_sec = 0.0
    epoch_history = []
    training_done = (optimizer is None)

    if str(getattr(args, "resume", "False")).lower() == "true" and optimizer is not None:
        resume_state = _load_last_checkpoint(model, optimizer, args)
        if resume_state is not None:
            start_epoch = resume_state["epoch"]
            resume_step = resume_state["step"]
            best_dev_acc = resume_state.get("best_dev_acc", -1.0)
            best_epoch = resume_state["best_epoch"]
            resume_epoch_loss = resume_state["epoch_loss"]
            resume_accum_loss = resume_state["accum_loss"]
            epoch_elapsed_sec = resume_state.get("epoch_elapsed_sec", 0.0)
            epoch_history = resume_state.get("epoch_history", [])
            training_done = resume_state["training_done"]

    num_training_steps = args.num_epochs * steps_per_epoch
    progress_bar = tqdm(range(num_training_steps), initial=min(num_training_steps, start_epoch * steps_per_epoch + resume_step), mininterval=30.0)
    save_every_steps = int(getattr(args, "save_every_steps", 0))
    clip_max = float(getattr(args, "clip_grad_norm", 1.0))

    if not training_done:
        for epoch in range(start_epoch, args.num_epochs):
            epoch_wall_start = time.time()
            epoch_gen = torch.Generator().manual_seed(args.seed + epoch)
            epoch_train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                drop_last=True,
                pin_memory=True,
                shuffle=True,
                generator=epoch_gen,
                collate_fn=collate_fn,
            )

            model.train()
            optimizer.zero_grad()
            if epoch == start_epoch and resume_step > 0:
                epoch_loss, accum_loss = resume_epoch_loss, resume_accum_loss
            else:
                epoch_loss, accum_loss = 0.0, 0.0

            last_dev_acc = -1.0
            for step, batch in enumerate(epoch_train_loader):
                if epoch == start_epoch and step < resume_step:
                    continue

                loss = model(batch)
                window_size = min(args.grad_steps, steps_per_epoch - (step // args.grad_steps) * args.grad_steps)
                scaled_loss = loss / window_size
                scaler.scale(scaled_loss).backward()
                epoch_loss += float(loss.item())
                accum_loss += float(loss.item())

                update_step = (step + 1) % args.grad_steps == 0 or (step + 1) == steps_per_epoch
                if update_step:
                    scaler.unscale_(optimizer)
                    clip_grad_norm_(all_trainable_params, clip_max)
                    lrs = adjust_all_learning_rates(optimizer, args.lr, step / steps_per_epoch + epoch, args)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    log_dict = {"Lr": lrs[0], "Accum Loss": accum_loss / window_size}
                    if len(lrs) > 1:
                        log_dict["Lr_gnn"] = lrs[1]
                    wandb.log(log_dict)
                    accum_loss = 0.0

                progress_bar.update(1)

                should_mid_eval = (
                    eval_every > 0 and update_step and (step + 1) % eval_every == 0 and (step + 1) < steps_per_epoch
                )
                if should_mid_eval:
                    dev_out, dev_acc, _ = _eval_medqa_umls_loader(model, dev_loader, force_mc_logits=True)
                    last_dev_acc = dev_acc
                    gate_str = ""
                    if args.model_name == "rg_graph_llm":
                        g_vals = [g for r in flatten_eval_batches(dev_out) if r.get("gate_means") for g in r["gate_means"]]
                        if g_vals:
                            g_all = sum(g_vals) / len(g_vals)
                            g_pos = [g for g in g_vals if g > 0.0]
                            g_nz = (sum(g_pos) / len(g_pos)) if g_pos else 0.0
                            gate_str = f" | gate_mean={g_all:.4f} (linked={g_nz:.4f})"
                    print(f"[Mid-Eval] ep={epoch} step={step + 1}/{steps_per_epoch} | dev_acc={dev_acc:.4f} (best={best_dev_acc:.4f}){gate_str}")
                    wandb.log({"Dev Acc": dev_acc})
                    if dev_acc > best_dev_acc:
                        best_dev_acc = dev_acc
                        best_epoch = epoch
                        _save_checkpoint(model, optimizer, epoch, args, is_best=True)
                    model.train()

                if (
                    save_every_steps > 0 and update_step
                    and (step + 1) % save_every_steps == 0 and (step + 1) < steps_per_epoch
                ):
                    _save_last_checkpoint(
                        model, optimizer, epoch=epoch, step=step + 1,
                        best_val_loss=1.0 - max(0.0, best_dev_acc),
                        best_dev_acc=best_dev_acc,
                        best_epoch=best_epoch,
                        epoch_loss=epoch_loss, accum_loss=accum_loss,
                        training_done=False, args=args,
                        epoch_elapsed_sec=epoch_elapsed_sec + (time.time() - epoch_wall_start),
                        epoch_history=epoch_history,
                    )

            resume_step = 0
            dev_out, dev_acc, _ = _eval_medqa_umls_loader(model, dev_loader, force_mc_logits=True)
            last_dev_acc = dev_acc
            gate_str = ""
            if args.model_name == "rg_graph_llm":
                g_vals = [g for r in flatten_eval_batches(dev_out) if r.get("gate_means") for g in r["gate_means"]]
                if g_vals:
                    g_all = sum(g_vals) / len(g_vals)
                    g_pos = [g for g in g_vals if g > 0.0]
                    g_nz = (sum(g_pos) / len(g_pos)) if g_pos else 0.0
                    gate_str = f" | gate_mean={g_all:.4f} (linked={g_nz:.4f})"
            wandb.log({"Train Loss (Epoch Mean)": epoch_loss / steps_per_epoch, "Dev Acc": dev_acc})
            if dev_acc > best_dev_acc:
                best_dev_acc = dev_acc
                best_epoch = epoch
                _save_checkpoint(model, optimizer, epoch, args, is_best=True)

            total_epoch_sec = epoch_elapsed_sec + (time.time() - epoch_wall_start)
            epoch_elapsed_sec = 0.0
            epoch_history.append({
                "epoch": epoch + 1,
                "running_time": _format_hms(total_epoch_sec),
                "train_loss": round(epoch_loss / steps_per_epoch, 4),
                "val_loss": round(1.0 - last_dev_acc, 4),
                "dev_acc": round(last_dev_acc, 4),
            })
            _write_sheet_summary(args, epoch_history, best_epoch=best_epoch)
            print(f"Epoch {epoch} | Train Loss {epoch_loss / steps_per_epoch:.4f} | Dev Acc {dev_acc:.4f} | Best Dev Acc {best_dev_acc:.4f} (ep {best_epoch}){gate_str}")

            early_stop = (epoch - best_epoch >= args.patience)
            next_epoch = epoch + 1
            done_now = early_stop or (next_epoch >= args.num_epochs)
            _save_last_checkpoint(
                model, optimizer, epoch=next_epoch, step=0,
                best_val_loss=1.0 - max(0.0, best_dev_acc),
                best_dev_acc=best_dev_acc,
                best_epoch=best_epoch,
                epoch_loss=0.0, accum_loss=0.0,
                training_done=done_now, args=args,
                epoch_elapsed_sec=0.0, epoch_history=epoch_history,
            )
            if early_stop:
                print(f"Early stop at epoch {epoch}")
                break

    has_trainable = optimizer is not None
    del optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    if has_trainable:
        model = _reload_best_model(model, args)
    model.eval()

    # Tune post-hoc aux GNN logit fusion params on dev (0 GPU-h overhead)
    fusion_mode = str(getattr(args, "fusion_mode", "uniform"))
    fusion_alpha = 0.0
    fusion_gamma = 0.0
    if args.model_name == "rg_graph_llm":
        dev_out, _, dev_probs_llm = _eval_medqa_umls_loader(model, dev_loader, force_mc_logits=True)
        dev_flat = flatten_eval_batches(dev_out)
        if dev_probs_llm is not None and all(r.get("probs_gnn") is not None for r in dev_flat):
            fusion_alpha, fusion_gamma = tune_aux_fusion_params(
                dev_probs_llm,
                [r["probs_gnn"] for r in dev_flat],
                [r["label"] for r in dev_flat],
                tiers=[r.get("tier", "unknown") for r in dev_flat],
                fusion_mode=fusion_mode,
            )
            print(f"Tuned dev aux_pred fusion ({fusion_mode}): alpha={fusion_alpha:.2f}, gamma={fusion_gamma:.2f}")

    # Standard test evaluation (shift c = 0)
    eval_output, _, probs_c0 = _eval_medqa_umls_loader(model, test_loader)

    # Optional 4x cyclic permutation calibration (reuses c = 0)
    cyclic_probs = None
    if str(getattr(args, "eval_cyclic", "False")).lower() == "true" and probs_c0 is not None:
        shift_probs = [probs_c0]
        for c in (1, 2, 3):
            cyc_ds = ds_cls(
                path=args.medqa_path,
                split="test",
                option_perm=False,
                cyclic_shift=c,
                use_sem_bridge=use_sem_bridge,
                use_reranked_text=use_reranked_text,
                ensure_non_empty_for_vanilla=ensure_vanilla,
            )
            cyc_loader = DataLoader(cyc_ds, batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)
            _, _, probs_c = _eval_medqa_umls_loader(model, cyc_loader, force_mc_logits=True)
            shift_probs.append(probs_c)
        cyclic_probs, _ = cyclic_calibrate_probs(shift_probs)

    out_dir = Path(_checkpoint_dir(args))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = str(
        out_dir / (
            f"model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_"
            f"llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_"
            f"max_new_tokens_{args.max_new_tokens}_gnn_model_name_{args.gnn_model_name}_"
            f"patience_{args.patience}_num_epochs_{args.num_epochs}_seed{args.seed}.csv"
        )
    )
    acc = get_accuracy_medqa_umls(
        eval_output,
        path,
        cyclic_probs=cyclic_probs,
        fusion_alpha=fusion_alpha,
        fusion_gamma=fusion_gamma,
        fusion_mode=fusion_mode,
    )
    print(f"Test Acc (primary): {acc:.4f}")
    wandb.log({"Test Acc": acc})
    _write_sheet_summary(args, epoch_history, best_epoch=(best_epoch if has_trainable else None), metrics_path=Path(path).with_suffix(".metrics.json"))

    # Causal Diagnostics (Diag 4s)
    if str(getattr(args, "diag_shuffle", "False")).lower() == "true":
        shuf_ds = ds_cls(
            path=args.medqa_path,
            split="test",
            option_perm=False,
            use_sem_bridge=use_sem_bridge,
            use_reranked_text=use_reranked_text,
            ensure_non_empty_for_vanilla=ensure_vanilla,
            shuffle_graphs_seed=args.seed + 999,
        )
        shuf_loader = DataLoader(shuf_ds, batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)
        shuf_out, _, _ = _eval_medqa_umls_loader(model, shuf_loader)
        get_accuracy_medqa_umls(shuf_out, str(out_dir / "diag_graph_shuffle.csv"))

    if str(getattr(args, "diag_gate_zero", "False")).lower() == "true" and args.model_name == "rg_graph_llm":
        gz_out, _, _ = _eval_medqa_umls_loader(model, test_loader, force_gate_zero=True)
        get_accuracy_medqa_umls(gz_out, str(out_dir / "diag_gate_zero.csv"))


def main(args):
    # Step 1: Set up wandb
    wandb_mode = getattr(args, "wandb_mode", "online")
    os.environ["WANDB_MODE"] = wandb_mode
    seed = args.seed
    wandb.init(
        project=f"{args.project}",
        name=getattr(args, "run_name", "") or f"{args.dataset}_{args.model_name}_seed{seed}",
        config=args,
        mode=wandb_mode,
    )

    seed_everything(seed=args.seed)
    if getattr(args, "tf32", "False") == "True":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
            raise ValueError("--tf32 True requires an Ampere-or-newer CUDA GPU.")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(args)

    if args.dataset == "medqa_umls":
        return _main_medqa_umls(args)

    dataset_kwargs = {"mode": args.medqa_mode, "path": args.medqa_path} if args.dataset == "medqa_usmle" else {}
    dataset = load_dataset[args.dataset](**dataset_kwargs)
    idx_split = dataset.get_idx_split()

    # Step 2: Build Dataset (lazy Subset avoids materializing all FP32 graphs in CPU RAM)
    train_dataset = Subset(dataset, idx_split['train'])
    val_dataset = Subset(dataset, idx_split['val'])
    test_dataset = Subset(dataset, idx_split['test'])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, drop_last=True, pin_memory=True, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)

    # Step 3: Build Model
    args.llm_model_path = llama_model_path[args.llm_model_name]
    model = load_model[args.model_name](graph_type=dataset.graph_type, args=args, init_prompt=dataset.prompt)

    # Step 4 Set Optimizer
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    optimizer = (
        torch.optim.AdamW(
            [{'params': params, 'lr': args.lr, 'weight_decay': args.wd}],
            betas=(0.9, 0.95),
        )
        if params else None
    )
    trainable_params, all_param = model.print_trainable_params()
    print(f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}")

    # Step 5. Training
    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0 or not val_dataset or not test_dataset:
        raise ValueError("Training requires non-empty train/validation/test loaders; lower batch_size if needed.")
    if args.grad_steps < 1:
        raise ValueError("grad_steps must be positive.")
    num_training_steps = args.num_epochs * steps_per_epoch
    best_val_loss = float('inf')
    best_epoch = 0
    start_epoch = 0
    resume_step = 0
    resume_epoch_loss = 0.0
    resume_accum_loss = 0.0
    epoch_elapsed_sec = 0.0
    epoch_history = []
    training_done = (optimizer is None)

    if str(getattr(args, "resume", "False")).lower() == "true" and optimizer is not None:
        resume_state = _load_last_checkpoint(model, optimizer, args)
        if resume_state is not None:
            start_epoch = resume_state["epoch"]
            resume_step = resume_state["step"]
            best_val_loss = resume_state["best_val_loss"]
            best_epoch = resume_state["best_epoch"]
            resume_epoch_loss = resume_state["epoch_loss"]
            resume_accum_loss = resume_state["accum_loss"]
            epoch_elapsed_sec = resume_state.get("epoch_elapsed_sec", 0.0)
            epoch_history = resume_state.get("epoch_history", [])
            training_done = resume_state["training_done"]
            if resume_step > steps_per_epoch or (resume_step < steps_per_epoch and resume_step % args.grad_steps):
                raise ValueError("Resumed step is not a completed gradient-accumulation boundary.")

    initial_progress = min(num_training_steps, start_epoch * steps_per_epoch + resume_step)
    progress_bar = tqdm(range(num_training_steps), initial=initial_progress, mininterval=30.0)
    save_every_steps = int(getattr(args, "save_every_steps", 0))

    if not training_done:
        for epoch in range(start_epoch, args.num_epochs):
            epoch_wall_start = time.time()
            epoch_gen = torch.Generator().manual_seed(args.seed + epoch)
            epoch_train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                drop_last=True,
                pin_memory=True,
                shuffle=True,
                generator=epoch_gen,
                collate_fn=collate_fn,
            )

            model.train()
            optimizer.zero_grad()
            if epoch == start_epoch and resume_step > 0:
                epoch_loss = resume_epoch_loss
                accum_loss = resume_accum_loss
                print(f"Fast-forwarding epoch {epoch} to step {resume_step}/{steps_per_epoch}...")
            else:
                epoch_loss, accum_loss = 0.0, 0.0

            for step, batch in enumerate(epoch_train_loader):
                if epoch == start_epoch and step < resume_step:
                    continue

                loss = model(batch)
                window_size = min(args.grad_steps, steps_per_epoch - (step // args.grad_steps) * args.grad_steps)
                (loss / window_size).backward()
                epoch_loss, accum_loss = epoch_loss + loss.item(), accum_loss + loss.item()

                update_step = (step + 1) % args.grad_steps == 0 or step + 1 == steps_per_epoch
                if update_step:
                    clip_grad_norm_(optimizer.param_groups[0]['params'], 0.1)
                    adjust_learning_rate(optimizer.param_groups[0], args.lr, step / steps_per_epoch + epoch, args)
                    optimizer.step()
                    optimizer.zero_grad()
                    lr = optimizer.param_groups[0]["lr"]
                    wandb.log({'Lr': lr})
                    wandb.log({'Accum Loss': accum_loss / window_size})
                    accum_loss = 0.0

                progress_bar.update(1)

                if (save_every_steps > 0 and update_step
                        and (step + 1) % save_every_steps == 0 and (step + 1) < steps_per_epoch):
                    _save_last_checkpoint(
                        model,
                        optimizer,
                        epoch=epoch,
                        step=step + 1,
                        best_val_loss=best_val_loss,
                        best_epoch=best_epoch,
                        epoch_loss=epoch_loss,
                        accum_loss=accum_loss,
                        training_done=False,
                        args=args,
                        epoch_elapsed_sec=epoch_elapsed_sec + (time.time() - epoch_wall_start),
                        epoch_history=epoch_history,
                    )

            resume_step = 0
            print(f"Epoch: {epoch}|{args.num_epochs}: Train Loss (Epoch Mean): {epoch_loss / steps_per_epoch}")
            wandb.log({'Train Loss (Epoch Mean)': epoch_loss / steps_per_epoch})

            val_loss = 0.0
            model.eval()
            with torch.no_grad():
                for _, batch in enumerate(val_loader):
                    loss = model(batch)
                    val_loss += loss.item()
                val_loss = val_loss / len(val_loader)
                print(f"Epoch: {epoch}|{args.num_epochs}: Val Loss: {val_loss}")
                wandb.log({'Val Loss': val_loss})

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                _save_checkpoint(model, optimizer, epoch, args, is_best=True)
                best_epoch = epoch

            total_epoch_sec = epoch_elapsed_sec + (time.time() - epoch_wall_start)
            epoch_elapsed_sec = 0.0
            epoch_history.append({
                "epoch": epoch + 1,
                "running_time": _format_hms(total_epoch_sec),
                "train_loss": round(epoch_loss / steps_per_epoch, 4),
                "val_loss": round(val_loss, 4),
            })
            _write_sheet_summary(args, epoch_history, best_epoch=best_epoch)

            print(f'Epoch {epoch} Val Loss {val_loss} Best Val Loss {best_val_loss} Best Epoch {best_epoch}')

            early_stop = (epoch - best_epoch >= args.patience)
            next_epoch = epoch + 1
            done_now = early_stop or (next_epoch >= args.num_epochs)
            _save_last_checkpoint(
                model,
                optimizer,
                epoch=next_epoch,
                step=0,
                best_val_loss=best_val_loss,
                best_epoch=best_epoch,
                epoch_loss=0.0,
                accum_loss=0.0,
                training_done=done_now,
                args=args,
                epoch_elapsed_sec=0.0,
                epoch_history=epoch_history,
            )

            if early_stop:
                print(f'Early stop at epoch {epoch}')
                break
    else:
        print("Resumed checkpoint already completed training; proceeding directly to test evaluation.")

    has_trainable = optimizer is not None
    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Step 5. Evaluating
    if has_trainable:
        model = _reload_best_model(model, args)
    model.eval()
    eval_output = []
    progress_bar_test = tqdm(range(len(test_loader)), mininterval=30.0)
    for step, batch in enumerate(test_loader):
        with torch.inference_mode():
            output = model.inference(batch)
            eval_output.append(output)

        progress_bar_test.update(1)

    # Step 6. Post-processing & compute metrics
    os.makedirs(f'{args.output_dir}/{args.dataset}', exist_ok=True)
    path = f'{args.output_dir}/{args.dataset}/model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_max_new_tokens_{args.max_new_tokens}_gnn_model_name_{args.gnn_model_name}_patience_{args.patience}_num_epochs_{args.num_epochs}_seed{seed}.csv'
    acc = eval_funcs[args.dataset](eval_output, path)
    print(f'Test Acc {acc}')
    wandb.log({'Test Acc': acc})
    _write_sheet_summary(
        args,
        epoch_history,
        best_epoch=(best_epoch if has_trainable else None),
        metrics_path=Path(path).with_suffix(".metrics.json"),
    )


if __name__ == "__main__":
    args = parse_args_llama()
    main(args)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    gc.collect()
