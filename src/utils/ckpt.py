import os
import random
import numpy as np
import torch


def print_trainable_params(model):
    trainable_params = 0
    all_param = 0

    for _, param in model.named_parameters():
        num_params = param.numel()

        all_param += num_params
        if param.requires_grad:
            trainable_params += num_params

    return trainable_params, all_param


def _checkpoint_path(args, suffix):
    if args.dataset == "medqa_usmle" and suffix in ("best", "last"):
        os.makedirs(f'{args.output_dir}/{args.dataset}', exist_ok=True)
        name = "checkpoint_best.pt" if suffix == "best" else "last.pt"
        return f'{args.output_dir}/{args.dataset}/{name}'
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
    if not os.path.isfile(path) and getattr(args, "dataset", None) == "medqa_usmle":
        legacy = _legacy_checkpoint_path(args, suffix)
        if os.path.isfile(legacy):
            os.replace(legacy, path)
            print(f"Renamed legacy checkpoint: {legacy} -> {path}")
    return path


def _extract_trainable_state_dict(model):
    param_grad_dic = {k: v.requires_grad for k, v in model.named_parameters()}
    state_dict = model.state_dict()
    for k in list(state_dict.keys()):
        if k in param_grad_dic and not param_grad_dic[k]:
            del state_dict[k]
    return state_dict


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


def _save_checkpoint(model, optimizer, cur_epoch, args, is_best=False):
    """Save the checkpoint at the current epoch."""
    save_obj = {
        "model": _extract_trainable_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "config": args,
        "epoch": cur_epoch,
    }
    path = _checkpoint_path(args, "best" if is_best else cur_epoch)
    print("Saving checkpoint at epoch {} to {}.".format(cur_epoch, path))
    _atomic_torch_save(save_obj, path)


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
        "best_epoch": int(checkpoint.get("best_epoch", 0)),
        "epoch_loss": float(checkpoint.get("epoch_loss", 0.0)),
        "accum_loss": float(checkpoint.get("accum_loss", 0.0)),
        "training_done": bool(checkpoint.get("training_done", False)),
        "epoch_elapsed_sec": float(checkpoint.get("epoch_elapsed_sec", 0.0)),
        "epoch_history": list(checkpoint.get("epoch_history", [])),
    }


def _reload_best_model(model, args):
    """Load the best checkpoint for evaluation."""
    checkpoint_path = _checkpoint_load_path(args, "best")
    print("Loading checkpoint from {}.".format(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=False)
    return model


def _reload_model(model, checkpoint_path):
    """Load checkpoint from an explicit path for evaluation."""
    print("Loading checkpoint from {}.".format(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=False)
    return model
