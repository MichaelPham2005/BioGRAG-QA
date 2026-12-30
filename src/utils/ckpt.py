from __future__ import annotations

import os
import random
import numpy as np
import torch


_BNB_BUFFER_MARKERS = (
    "absmax",
    "quant_state",
    "quant_map",
    "nested_absmax",
    "nested_quant_map",
    "bitsandbytes",
    "SCB",
)
_TRAINABLE_BUFFER_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


def print_trainable_params(model):
    trainable_params = 0
    all_param = 0

    for _, param in model.named_parameters():
        num_params = param.numel()

        all_param += num_params
        if param.requires_grad:
            trainable_params += num_params

    return trainable_params, all_param


def _checkpoint_dir(args) -> str:
    run_name = str(getattr(args, "run_name", "") or "").strip()
    base = f"{args.output_dir}/{args.dataset}"
    if run_name:
        return f"{base}/{run_name}"
    return base


def _checkpoint_path(args, suffix):
    run_name = str(getattr(args, "run_name", "") or "").strip()
    if (args.dataset in ("medqa_usmle", "medqa_umls") or run_name) and suffix in ("best", "last", "gnn_pretrain_best"):
        out_dir = _checkpoint_dir(args)
        os.makedirs(out_dir, exist_ok=True)
        if suffix == "best":
            name = "checkpoint_best.pt"
        elif suffix == "last":
            name = "last.pt"
        else:
            name = "gnn_pretrain_best.pt"
        return f"{out_dir}/{name}"
    return _legacy_checkpoint_path(args, suffix)


def _legacy_checkpoint_path(args, suffix):
    os.makedirs(f'{args.output_dir}/{args.dataset}', exist_ok=True)
    return (
        f'{args.output_dir}/{args.dataset}/'
        f'model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_'
        f'llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_'
        f'max_new_tokens_{args.max_new_tokens}_gnn_model_name_{args.gnn_model_name}_'
        f'patience_{args.patience}_num_epochs_{args.num_epochs}_seed{args.seed}_'
        f'checkpoint_{suffix}.pth'
    )


def _checkpoint_load_path(args, suffix):
    path = _checkpoint_path(args, suffix)
    run_name = str(getattr(args, "run_name", "") or "").strip()
    if not os.path.isfile(path) and getattr(args, "dataset", None) == "medqa_usmle" and not run_name:
        legacy = _legacy_checkpoint_path(args, suffix)
        if os.path.isfile(legacy):
            os.replace(legacy, path)
            print(f"Renamed legacy checkpoint: {legacy} -> {path}")
    return path


def _extract_trainable_state_dict(model):
    """Extract trainable parameters and essential running-stat buffers, stripping bnb bloat."""
    param_grad_dic = {k: v.requires_grad for k, v in model.named_parameters()}
    trainable_prefixes = {
        k.rsplit(".", 1)[0]
        for k, req in param_grad_dic.items()
        if req and "." in k
    }
    state_dict = model.state_dict()
    filtered = {}
    for k, v in state_dict.items():
        if k in param_grad_dic:
            if param_grad_dic[k]:
                filtered[k] = v
            continue
        # Non-parameter buffer: exclude BitsAndBytes/quantization/RoPE caches
        if any(marker in k for marker in _BNB_BUFFER_MARKERS):
            continue
        if k.endswith(_TRAINABLE_BUFFER_SUFFIXES):
            parent = k.rsplit(".", 1)[0] if "." in k else ""
            if parent in trainable_prefixes or any(
                parent.startswith(tag) for tag in ("graph_encoder", "graph_branch", "projector")
            ):
                filtered[k] = v
    return filtered


def _atomic_torch_save(save_obj, path):
    tmp_path = f"{path}.tmp"
    torch.save(save_obj, tmp_path)
    os.replace(tmp_path, path)


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(rng_state):
    if not rng_state:
        return
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state:
        np.random.set_state(rng_state["numpy"])
    if "torch" in rng_state:
        torch.set_rng_state(rng_state["torch"])
    if torch.cuda.is_available() and "cuda" in rng_state:
        torch.cuda.set_rng_state_all(rng_state["cuda"])


def _save_checkpoint(model, optimizer, cur_epoch, args, is_best=False, suffix=None):
    """Save the checkpoint at the current epoch."""
    save_obj = {
        "model": _extract_trainable_state_dict(model),
        "optimizer": optimizer.state_dict() if optimizer is not None else {},
        "config": args,
        "epoch": cur_epoch,
    }
    if suffix is None:
        suffix = "best" if is_best else cur_epoch
    path = _checkpoint_path(args, suffix)
    print("Saving checkpoint at epoch {} to {}.".format(cur_epoch, path))
    _atomic_torch_save(save_obj, path)
    return path


def _save_last_checkpoint(
    model,
    optimizer,
    epoch,
    step,
    best_val_loss,
    best_epoch,
    epoch_loss,
    accum_loss,
    training_done,
    args,
    epoch_elapsed_sec=0.0,
    epoch_history=None,
    best_dev_acc=None,
):
    """Atomically save resumable mid-epoch or end-of-epoch training state."""
    save_obj = {
        "model": _extract_trainable_state_dict(model),
        "optimizer": optimizer.state_dict() if optimizer is not None else {},
        "config": args,
        "epoch": epoch,
        "step": step,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epoch_loss": epoch_loss,
        "accum_loss": accum_loss,
        "training_done": training_done,
        "epoch_elapsed_sec": float(epoch_elapsed_sec),
        "epoch_history": list(epoch_history or []),
        "rng_state": _capture_rng_state(),
    }
    if best_dev_acc is not None:
        save_obj["best_dev_acc"] = float(best_dev_acc)
    path = _checkpoint_path(args, "last")
    print(f"Saving resumable checkpoint (epoch={epoch}, step={step}, done={training_done}) to {path}.")
    _atomic_torch_save(save_obj, path)


def _load_last_checkpoint(model, optimizer, args):
    """Load the latest resumable checkpoint, migrating a legacy filename if needed."""
    path = _checkpoint_load_path(args, "last")
    if not os.path.isfile(path):
        print(f"No resumable checkpoint found at {path}; starting fresh.")
        return None
    print(f"Resuming training state from {path}.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved_args = checkpoint.get("config")
    if saved_args is not None and getattr(saved_args, "grad_steps", 1) != args.grad_steps:
        raise ValueError("Checkpoint grad_steps differs; restore the original accumulation settings.")
    if saved_args is not None and getattr(saved_args, "llm_frozen", None) != getattr(args, "llm_frozen", None):
        raise ValueError("Checkpoint llm_frozen differs; do not mix frozen and LoRA checkpoints.")
    model.load_state_dict(checkpoint["model"], strict=False)
    if optimizer is not None and checkpoint.get("optimizer"):
        optimizer.load_state_dict(checkpoint["optimizer"])
    _restore_rng_state(checkpoint.get("rng_state"))
    return {
        "epoch": int(checkpoint.get("epoch", 0)),
        "step": int(checkpoint.get("step", 0)),
        "best_val_loss": float(checkpoint.get("best_val_loss", float("inf"))),
        "best_dev_acc": float(checkpoint.get("best_dev_acc", -1.0)),
        "best_epoch": int(checkpoint.get("best_epoch", 0)),
        "epoch_loss": float(checkpoint.get("epoch_loss", 0.0)),
        "accum_loss": float(checkpoint.get("accum_loss", 0.0)),
        "training_done": bool(checkpoint.get("training_done", False)),
        "epoch_elapsed_sec": float(checkpoint.get("epoch_elapsed_sec", 0.0)),
        "epoch_history": list(checkpoint.get("epoch_history", [])),
    }


def _load_gnn_init_checkpoint(model, ckpt_path: str):
    """Load Stage 1 pretrained RGGraphBranch weights strictly into model.graph_branch."""
    if not ckpt_path:
        return model
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Stage 1 GNN checkpoint not found: {ckpt_path}")
    if not hasattr(model, "graph_branch"):
        raise ValueError("Target model does not have a 'graph_branch' attribute for --init_gnn_ckpt.")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_state = checkpoint.get("model", checkpoint)
    if not raw_state:
        raise RuntimeError(f"Stage 1 GNN checkpoint is empty: {ckpt_path}")

    remapped = {}
    for k, v in raw_state.items():
        if k.startswith("graph_branch."):
            remapped[k] = v
        else:
            remapped[f"graph_branch.{k}"] = v

    target_branch_keys = {
        f"graph_branch.{k}" for k, _ in model.graph_branch.named_parameters()
    }
    matched_keys = target_branch_keys & set(remapped.keys())
    if not matched_keys:
        raise RuntimeError(
            f"No graph_branch parameters matched when loading {ckpt_path}. "
            f"Sample ckpt keys: {list(raw_state.keys())[:5]}"
        )
    missing_branch_keys = sorted(target_branch_keys - set(remapped.keys()))
    if missing_branch_keys:
        raise RuntimeError(
            f"Incomplete Stage 1 GNN handoff from {ckpt_path}; missing keys: {missing_branch_keys[:8]}"
        )

    model.load_state_dict(remapped, strict=False)
    print(f"Loaded {len(matched_keys)} Stage 1 graph_branch parameter tensors from {ckpt_path}.")
    return model


def _reload_best_model(model, args):
    """Load the best checkpoint for evaluation, verifying trainable keys loaded."""
    checkpoint_path = _checkpoint_load_path(args, "best")
    print("Loading checkpoint from {}.".format(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_state = checkpoint["model"]
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    missing_trainable = sorted(trainable_keys - set(saved_state.keys()))
    if missing_trainable:
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} is missing {len(missing_trainable)} trainable parameters "
            f"(e.g. {missing_trainable[:5]})."
        )
    model.load_state_dict(saved_state, strict=False)
    return model


def _reload_model(model, checkpoint_path):
    """Load checkpoint from an explicit path for evaluation."""
    print("Loading checkpoint from {}.".format(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=False)
    return model
