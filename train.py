import csv
import json
import os
import time
import wandb
import gc
from pathlib import Path
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader, Subset
from torch.nn.utils import clip_grad_norm_

from src.model import load_model, llama_model_path
from src.dataset import load_dataset
from src.utils.evaluate import eval_funcs
from src.utils.config import parse_args_llama
from src.utils.ckpt import (
    _save_checkpoint,
    _save_last_checkpoint,
    _load_last_checkpoint,
    _reload_best_model,
)
from src.utils.collate import collate_fn
from src.utils.seed import seed_everything
from src.utils.lr_schedule import adjust_learning_rate


def _format_hms(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _write_sheet_summary(args, epoch_history, best_epoch=None, metrics_path=None):
    """Write sheet_summary.csv and sheet_summary.metrics.json matching the tracking sheet."""
    out_dir = Path(args.output_dir) / args.dataset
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
    acc = round(test_metrics["accuracy"] * 100, 2) if "accuracy" in test_metrics else ""
    f1 = round(test_metrics["macro_f1"] * 100, 2) if "macro_f1" in test_metrics else ""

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
    notebook_label = f"{args.dataset} - {args.model_name} ({args.llm_model_name}, {mode_tag})"
    objective = "Zero-shot Eval" if (lora_used == "No" and args.model_name == "llm") else "Training"
    dataset_label = f"{args.dataset} - {mode_tag}"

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


def main(args):

    # Step 1: Set up wandb
    wandb_mode = getattr(args, "wandb_mode", "online")
    os.environ["WANDB_MODE"] = wandb_mode
    seed = args.seed
    wandb.init(project=f"{args.project}",
               name=f"{args.dataset}_{args.model_name}_seed{seed}",
               config=args,
               mode=wandb_mode)

    seed_everything(seed=args.seed)
    if getattr(args, "tf32", "False") == "True":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
            raise ValueError("--tf32 True requires an Ampere-or-newer CUDA GPU.")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(args)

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
            [{'params': params, 'lr': args.lr, 'weight_decay': args.wd}, ],
            betas=(0.9, 0.95)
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
