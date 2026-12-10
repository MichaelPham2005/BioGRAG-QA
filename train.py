import os
import wandb
import gc
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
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

    # Step 2: Build Dataset
    train_dataset = [dataset[i] for i in idx_split['train']]
    val_dataset = [dataset[i] for i in idx_split['val']]
    test_dataset = [dataset[i] for i in idx_split['test']]

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, drop_last=True, pin_memory=True, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)

    # Step 3: Build Model
    args.llm_model_path = llama_model_path[args.llm_model_name]
    model = load_model[args.model_name](graph_type=dataset.graph_type, args=args, init_prompt=dataset.prompt)

    # Step 4 Set Optimizer
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{'params': params, 'lr': args.lr, 'weight_decay': args.wd}, ],
        betas=(0.9, 0.95)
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
    training_done = False

    if str(getattr(args, "resume", "False")).lower() == "true":
        resume_state = _load_last_checkpoint(model, optimizer, args)
        if resume_state is not None:
            start_epoch = resume_state["epoch"]
            resume_step = resume_state["step"]
            best_val_loss = resume_state["best_val_loss"]
            best_epoch = resume_state["best_epoch"]
            resume_epoch_loss = resume_state["epoch_loss"]
            resume_accum_loss = resume_state["accum_loss"]
            training_done = resume_state["training_done"]
            if resume_step > steps_per_epoch or (resume_step < steps_per_epoch and resume_step % args.grad_steps):
                raise ValueError("Resumed step is not a completed gradient-accumulation boundary.")

    initial_progress = min(num_training_steps, start_epoch * steps_per_epoch + resume_step)
    progress_bar = tqdm(range(num_training_steps), initial=initial_progress, mininterval=30.0)
    save_every_steps = int(getattr(args, "save_every_steps", 0))

    if not training_done:
        for epoch in range(start_epoch, args.num_epochs):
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
            )

            if early_stop:
                print(f'Early stop at epoch {epoch}')
                break
    else:
        print("Resumed checkpoint already completed training; proceeding directly to test evaluation.")

    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Step 5. Evaluating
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


if __name__ == "__main__":

    args = parse_args_llama()

    main(args)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    gc.collect()
