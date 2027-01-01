from __future__ import annotations

import argparse


def parse_args_llama():
    parser = argparse.ArgumentParser(description="GRAG")

    parser.add_argument("--model_name", type=str, default='graph_llm')
    parser.add_argument("--project", type=str, default="projection")
    parser.add_argument("--seed", type=int, default=3)

    parser.add_argument("--dataset", type=str, default='expla_graphs')
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--patience", type=float, default=5)

    # Model Training
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_steps", type=int, default=2)

    # Learning Rate Scheduler
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--warmup_epochs", type=float, default=1)

    # Inference
    parser.add_argument("--eval_batch_size", type=int, default=16)

    # LLM related
    parser.add_argument("--llm_model_name", type=str, default='7b')
    parser.add_argument("--llm_model_path", type=str, default='')
    parser.add_argument("--llm_revision", type=str, default='main')
    parser.add_argument("--attn_implementation", choices=["auto", "eager", "sdpa"], default="auto")
    parser.add_argument("--tf32", choices=["True", "False"], default="False")
    parser.add_argument("--llm_frozen", type=str, default='True')
    parser.add_argument("--load_in_4bit", type=str, default='False')
    parser.add_argument("--llm_num_virtual_tokens", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default='output')
    parser.add_argument("--max_txt_len", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=32)

    # Dataset / retrieval mode (used by medqa_usmle)
    parser.add_argument("--medqa_mode", type=str, default='auto')
    parser.add_argument("--medqa_path", type=str, default='dataset/medqa_usmle')
    parser.add_argument("--use_graph_text", choices=["True", "False"], default="True")
    parser.add_argument("--eval_mode", choices=["generate", "cot", "mc_logits", "dual"], default="generate")
    parser.add_argument("--wandb_mode", type=str, default='online')
    parser.add_argument("--resume", type=str, default='False')
    parser.add_argument("--save_every_steps", type=int, default=500)

    # GNN related
    parser.add_argument("--gnn_model_name", type=str, default='gat')
    parser.add_argument("--gnn_num_layers", type=int, default=4)
    parser.add_argument("--gnn_in_dim", type=int, default=1024)
    parser.add_argument("--gnn_hidden_dim", type=int, default=1024)
    parser.add_argument("--alignment_mlp_layers", type=int, default=3)
    parser.add_argument("--gnn_num_heads", type=int, default=4)
    parser.add_argument("--distance_operator", type=str, default='euclidean')
    parser.add_argument("--gnn_dropout", type=float, default=0.0)

    # Phase 3 (RG-GRAG v2) options
    parser.add_argument("--rg_grag", choices=["True", "False"], default="False")
    parser.add_argument("--stage", choices=["joint", "pretrain_gnn"], default="joint")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--question_first", choices=["True", "False"], default="False")
    parser.add_argument("--lr_gnn", type=float, default=0.0)
    parser.add_argument("--min_lr_ratio", type=float, default=0.05)
    parser.add_argument("--clip_grad_norm", type=float, default=0.1)
    parser.add_argument("--aux_loss_weight", type=float, default=0.3)
    parser.add_argument("--choice_loss_weight", type=float, default=0.0)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_targets", type=str, default="q_proj,v_proj")
    parser.add_argument("--grad_checkpointing_frozen", choices=["True", "False"], default="False")
    parser.add_argument("--use_sem_bridge", choices=["True", "False"], default="True")
    parser.add_argument("--use_conf_gate", choices=["True", "False"], default="True")
    parser.add_argument("--use_reranked_text", choices=["True", "False"], default="True")
    parser.add_argument("--option_perm", choices=["True", "False"], default="False")
    parser.add_argument("--eval_cyclic", choices=["True", "False"], default="False")
    parser.add_argument("--eval_every_steps", type=int, default=0)
    parser.add_argument("--init_gnn_ckpt", type=str, default="")
    parser.add_argument("--gnn_pretrain_epochs", type=int, default=15)
    parser.add_argument("--gnn_pretrain_lr", type=float, default=1e-3)
    parser.add_argument("--diag_shuffle", choices=["True", "False"], default="False")
    parser.add_argument("--diag_gate_zero", choices=["True", "False"], default="False")

    # Phase 3B (RG-GRAG v3) backward-compatible options
    parser.add_argument("--gate_bias_init", type=float, default=-3.0)
    parser.add_argument("--gate_mask_unlinked", choices=["True", "False"], default="False")
    parser.add_argument("--lr_gate", type=float, default=0.0)
    parser.add_argument("--fusion_mode", choices=["uniform", "pcc"], default="uniform")

    args = parser.parse_args()
    return args
