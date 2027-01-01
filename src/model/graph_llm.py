from __future__ import annotations

import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.model.gnn import EdgeAwareGATv2, load_gnn_model
from src.model.llm import (
    CHOICE_LETTERS,
    IGNORE_INDEX,
    build_prompt_token_ids,
    compute_choice_level_loss,
    infer_from_inputs_embeds,
    load_backbone_llm,
    prompt_template,
    select_autocast_dtype,
)

try:
    from torch_geometric.utils import scatter as _pyg_scatter
except ImportError:
    _pyg_scatter = None


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int | None = None) -> torch.Tensor:
    if _pyg_scatter is not None:
        return _pyg_scatter(src, index, dim=0, dim_size=dim_size, reduce="mean")
    size = int(index.max().item()) + 1 if (dim_size is None and index.numel() > 0) else int(dim_size or 0)
    out = src.new_zeros((size, src.size(-1)))
    if src.numel() == 0 or index.numel() == 0:
        return out
    counts = src.new_zeros((size, 1))
    out.index_add_(0, index.long(), src)
    counts.index_add_(0, index.long(), src.new_ones((src.size(0), 1)))
    return out / counts.clamp(min=1.0)


def _scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = src.new_zeros((dim_size, src.size(-1)))
    if src.numel() > 0 and index.numel() > 0:
        out.index_add_(0, index.long(), src)
    return out


class GraphLLM(torch.nn.Module):
    """Legacy / Fair Vanilla GRAG baseline (edge-blind GATConv + 1-token scatter_mean)."""

    def __init__(
        self,
        args,
        llm_model=None,
        tokenizer=None,
        **kwargs,
    ):
        super().__init__()
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens
        self.use_graph_text = str(getattr(args, "use_graph_text", "True")).lower() == "true"
        self.eval_mode = getattr(args, "eval_mode", "generate")
        self.question_first = str(getattr(args, "question_first", "False")).lower() == "true"
        self.choice_loss_weight = float(getattr(args, "choice_loss_weight", 0.0))
        self.label_smoothing = float(getattr(args, "label_smoothing", 0.05))

        if llm_model is not None and tokenizer is not None:
            self.model, self.tokenizer = llm_model, tokenizer
        else:
            self.model, self.tokenizer = load_backbone_llm(args)
        self.bos, self.eos_user, self.eos = prompt_template(args)

        target_device = next(self.model.parameters()).device
        self.graph_encoder = load_gnn_model[args.gnn_model_name](
            in_channels=args.gnn_in_dim,
            out_channels=args.gnn_hidden_dim,
            hidden_channels=args.gnn_hidden_dim,
            num_layers=args.gnn_num_layers,
            dropout=args.gnn_dropout,
            mlp_layers=args.alignment_mlp_layers,
            num_heads=args.gnn_num_heads,
            operator=args.distance_operator,
        ).to(target_device)

        llm_hidden_dim = self.model.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(args.gnn_hidden_dim, 2048),
            nn.Sigmoid(),
            nn.Linear(2048, llm_hidden_dim),
        ).to(target_device)

        self.word_embedding = self.model.get_input_embeddings()
        self.last_loss_components: dict[str, float] = {}

    @property
    def device(self):
        return list(self.parameters())[0].device

    def maybe_autocast(self, dtype=None):
        enable_autocast = self.device != torch.device("cpu")
        if enable_autocast:
            return torch.amp.autocast("cuda", dtype=dtype or select_autocast_dtype())
        else:
            return contextlib.nullcontext()

    def encode_graphs(self, samples, batch_size: int):
        graphs = samples['graph'].to(self.model.device)
        n_embeds, _ = self.graph_encoder(
            graphs.x.float(),
            graphs.edge_index.long(),
            graphs.question_node.float(),
            graphs.edge_attr.float(),
            graphs.question_edge.float(),
        )
        g_embeds = scatter_mean(n_embeds, graphs.batch, dim_size=batch_size)
        return g_embeds

    def _assemble_embeddings(self, samples, include_labels: bool = True):
        batch_size = len(samples['id'])
        descs = samples["desc"] if self.use_graph_text else [""] * batch_size
        eos_user_ids = self.tokenizer(self.eos_user, add_special_tokens=False).input_ids
        eos_ids = self.tokenizer(self.eos, add_special_tokens=False).input_ids
        labels_tok = self.tokenizer(samples["label"], add_special_tokens=False) if include_labels else None

        bos_embeds = self.word_embedding(
            self.tokenizer(self.bos, add_special_tokens=False, return_tensors='pt').input_ids[0].to(self.model.device)
        )
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id, device=self.model.device)).unsqueeze(0)

        graph_embeds = self.projector(self.encode_graphs(samples, batch_size=batch_size)).to(bos_embeds.dtype)

        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        label_lengths = []
        for i in range(batch_size):
            prompt_ids = build_prompt_token_ids(
                self.tokenizer,
                samples["question"][i],
                descs[i],
                use_graph_text=self.use_graph_text,
                max_txt_len=self.max_txt_len,
                question_first=self.question_first,
                eval_mode=("generate" if include_labels else self.eval_mode),
                eos_user_ids=eos_user_ids,
            )
            if include_labels:
                label_input_ids = labels_tok.input_ids[i][:self.max_new_tokens] + eos_ids
                input_ids = prompt_ids + label_input_ids
                label_lengths.append(len(label_input_ids))
            else:
                label_input_ids = []
                input_ids = prompt_ids

            inputs_embeds = self.word_embedding(torch.tensor(input_ids, device=self.model.device))
            inputs_embeds = torch.cat([bos_embeds, graph_embeds[i].unsqueeze(0), inputs_embeds], dim=0)
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            if include_labels:
                batch_label_input_ids.append(
                    [IGNORE_INDEX] * (inputs_embeds.shape[0] - len(label_input_ids)) + label_input_ids
                )

        max_length = max(x.shape[0] for x in batch_inputs_embeds)
        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            if pad_length > 0:
                batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]], dim=0)
                batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]
                if include_labels:
                    batch_label_input_ids[i] = [IGNORE_INDEX] * pad_length + batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask, device=self.model.device)
        label_tensor = torch.tensor(batch_label_input_ids, device=self.model.device) if include_labels else None
        return inputs_embeds, attention_mask, label_tensor, label_lengths, max_length

    def forward(self, samples):
        inputs_embeds, attention_mask, label_input_ids, label_lengths, max_length = self._assemble_embeddings(
            samples, include_labels=True
        )
        with self.maybe_autocast():
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_input_ids,
            )
            lm_loss = outputs.loss
            if self.choice_loss_weight > 0.0:
                batch_idx = torch.arange(len(label_lengths), device=outputs.logits.device)
                pred_pos = torch.tensor(
                    [max_length - t_len - 1 for t_len in label_lengths],
                    dtype=torch.long,
                    device=outputs.logits.device,
                )
                choice_loss = compute_choice_level_loss(
                    outputs.logits[batch_idx, pred_pos, :],
                    samples["label"],
                    self.tokenizer,
                    label_smoothing=self.label_smoothing,
                )
                total_loss = (1.0 - self.choice_loss_weight) * lm_loss + self.choice_loss_weight * choice_loss
                self.last_loss_components = {
                    "lm_loss": float(lm_loss.detach().item()),
                    "choice_loss": float(choice_loss.detach().item()),
                    "total_loss": float(total_loss.detach().item()),
                }
                return total_loss
        self.last_loss_components = {"lm_loss": float(lm_loss.detach().item()), "total_loss": float(lm_loss.detach().item())}
        return lm_loss

    def inference(self, samples):
        inputs_embeds, attention_mask, _, _, _ = self._assemble_embeddings(
            samples, include_labels=False
        )
        details = infer_from_inputs_embeds(
            self.model,
            self.tokenizer,
            self.maybe_autocast,
            inputs_embeds,
            attention_mask,
            self.max_new_tokens,
            eval_mode=self.eval_mode,
            eos_text=self.eos,
            return_details=(self.eval_mode in ("dual", "mc_logits")),
        )
        if isinstance(details, dict):
            return {
                'id': samples['id'],
                'idx': samples.get('idx', samples['id']),
                'pred': details['pred'],
                'pred_logits': details['pred_logits'],
                'probs_raw': details['probs_raw'],
                'label': samples['label'],
                'tier': samples.get('tier', ['unknown'] * len(samples['id'])),
                'orig_tier': samples.get('orig_tier', samples.get('tier', ['unknown'] * len(samples['id']))),
                'question': samples['question'],
                'desc': samples['desc'],
            }
        return {
            'id': samples['id'],
            'pred': details,
            'label': samples['label'],
            'question': samples['question'],
            'desc': samples['desc'],
        }

    def print_trainable_params(self):
        trainable_params = 0
        all_param = 0

        for _, param in self.named_parameters():
            num_params = param.numel()

            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params

        return trainable_params, all_param


class RGGraphBranch(nn.Module):
    """Standalone RG-GRAG v2 graph branch used for 1-min Stage 1 pretraining and Stage 2 joint training."""

    def __init__(
        self,
        gnn_in_dim: int = 768,
        gnn_hidden_dim: int = 256,
        gnn_num_layers: int = 2,
        gnn_num_heads: int = 4,
        gnn_dropout: float = 0.1,
        num_edge_kinds: int = 2,
    ):
        super().__init__()
        self.gnn_in_dim = gnn_in_dim
        self.gnn_hidden_dim = gnn_hidden_dim
        self.graph_encoder = EdgeAwareGATv2(
            in_channels=gnn_in_dim,
            hidden_channels=gnn_hidden_dim,
            out_channels=gnn_hidden_dim,
            num_layers=gnn_num_layers,
            dropout=gnn_dropout,
            num_heads=gnn_num_heads,
            edge_dim=gnn_in_dim,
            num_edge_kinds=num_edge_kinds,
        )
        # Learned fallback tokens for [Q, opt_A, opt_B, opt_C, opt_D]
        self.missing_role_emb = nn.Parameter(torch.randn(5, gnn_hidden_dim) * 0.02)
        self.aux_head = nn.Sequential(
            nn.Linear(4 * gnn_hidden_dim, gnn_hidden_dim),
            nn.LayerNorm(gnn_hidden_dim),
            nn.GELU(),
            nn.Dropout(gnn_dropout),
            nn.Linear(gnn_hidden_dim, 1),
        )

    def pool_roles(
        self,
        n_embeds: torch.Tensor,
        batch_idx: torch.Tensor,
        role_mask: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """Pool node embeddings into 5 role slots [Q, A, B, C, D] with learned fallbacks."""
        device = self.missing_role_emb.device
        dtype = torch.float32
        role_slots = []
        for r in range(5):
            fallback = self.missing_role_emb[r].to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1)
            if n_embeds.size(0) == 0 or role_mask is None or role_mask.size(0) == 0:
                role_slots.append(fallback)
                continue
            mask_r = role_mask[:, r].bool()
            if not mask_r.any():
                role_slots.append(fallback)
                continue
            sel_embeds = n_embeds[mask_r].float()
            sel_batch = batch_idx[mask_r].long()
            summed = _scatter_sum(sel_embeds, sel_batch, dim_size=batch_size)
            counts = _scatter_sum(sel_embeds.new_ones((sel_embeds.size(0), 1)), sel_batch, dim_size=batch_size)
            has_nodes = counts > 0.0
            pooled = summed / counts.clamp(min=1.0)
            role_slots.append(torch.where(has_nodes, pooled, fallback))
        return torch.stack(role_slots, dim=1)  # [B, 5, D]

    def compute_aux_logits(self, role_h: torch.Tensor) -> torch.Tensor:
        h_q = role_h[:, 0:1, :].expand(-1, 4, -1)
        h_opt = role_h[:, 1:5, :]
        feat = torch.cat([h_q, h_opt, h_q * h_opt, torch.abs(h_q - h_opt)], dim=-1)
        return self.aux_head(feat).squeeze(-1)  # [B, 4]

    def compute_aux_loss(
        self,
        aux_logits: torch.Tensor,
        labels: list[str],
        graph_stats: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Compute option-contrastive aux loss masked on BOTH T0 and T1 (gold unlinked).

        Also masks unlinked distractors to -1e4 so missing-role tokens never receive
        contradictory supervision against real UMLS-connected concepts.
        """
        device = aux_logits.device
        batch_size = aux_logits.size(0)
        target_indices = []
        valid_label_mask = []
        for raw in labels:
            letter = str(raw).strip().upper()
            if letter in CHOICE_LETTERS:
                target_indices.append(CHOICE_LETTERS.index(letter))
                valid_label_mask.append(True)
            else:
                target_indices.append(0)
                valid_label_mask.append(False)

        target_idx = torch.tensor(target_indices, dtype=torch.long, device=device)
        label_ok = torch.tensor(valid_label_mask, dtype=torch.bool, device=device)
        opt_linked = graph_stats[:, 1:5, 0] > 0.5  # [B, 4]
        gold_linked = opt_linked[torch.arange(batch_size, device=device), target_idx] & label_ok

        if not gold_linked.any():
            return aux_logits.sum() * 0.0, 0

        valid_logits = aux_logits[gold_linked]
        valid_targets = target_idx[gold_linked]
        valid_linked = opt_linked[gold_linked]
        masked_logits = valid_logits.masked_fill(~valid_linked, -1e4)
        loss = F.cross_entropy(masked_logits, valid_targets)
        return loss, int(gold_linked.sum().item())

    def compute_aux_probs(self, aux_logits: torch.Tensor, graph_stats: torch.Tensor) -> torch.Tensor:
        """Compute calibrated [B, 4] GNN probabilities (uniform when 0 options are linked)."""
        opt_linked = graph_stats[:, 1:5, 0] > 0.5
        any_linked = opt_linked.any(dim=-1, keepdim=True)
        masked = aux_logits.float().masked_fill(~opt_linked, -1e4)
        probs = F.softmax(masked, dim=-1)
        uniform = torch.full_like(probs, 0.25)
        return torch.where(any_linked, probs, uniform)

    def forward(self, graphs, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.missing_role_emb.device
        x = graphs.x.to(device=device, dtype=torch.float32)
        edge_index = graphs.edge_index.to(device=device, dtype=torch.long) if getattr(graphs, "edge_index", None) is not None else torch.empty((2, 0), dtype=torch.long, device=device)
        edge_attr = graphs.edge_attr.to(device=device, dtype=torch.float32) if getattr(graphs, "edge_attr", None) is not None else None
        edge_kind = graphs.edge_kind.to(device=device, dtype=torch.long) if getattr(graphs, "edge_kind", None) is not None else None
        batch_idx = graphs.batch.to(device=device, dtype=torch.long) if getattr(graphs, "batch", None) is not None else torch.empty((0,), dtype=torch.long, device=device)
        role_mask = graphs.role_mask.to(device=device, dtype=torch.bool) if getattr(graphs, "role_mask", None) is not None else torch.empty((0, 5), dtype=torch.bool, device=device)

        q_emb = graphs.q_emb.to(device=device, dtype=torch.float32).view(batch_size, self.gnn_in_dim)
        graph_stats = graphs.graph_stats.to(device=device, dtype=torch.float32).view(batch_size, 5, 4)

        n_embeds = self.graph_encoder(
            x=x,
            edge_index=edge_index,
            batch=batch_idx,
            q_emb=q_emb,
            edge_attr=edge_attr,
            edge_kind=edge_kind,
        )
        role_h = self.pool_roles(n_embeds, batch_idx, role_mask, batch_size)
        aux_logits = self.compute_aux_logits(role_h)
        return role_h, aux_logits, graph_stats


class RGGraphLLM(nn.Module):
    """Coverage-Calibrated Option-Equivariant Dual-View GRAG (RG-GRAG v2).

    Applies the confidence gate strictly AFTER the projector LayerNorm so that
    g_r = 0 produces exact zero soft tokens (no LayerNorm cancellation).
    """

    def __init__(
        self,
        args,
        llm_model=None,
        tokenizer=None,
        **kwargs,
    ):
        super().__init__()
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens
        self.use_graph_text = str(getattr(args, "use_graph_text", "True")).lower() == "true"
        self.eval_mode = getattr(args, "eval_mode", "dual")
        self.question_first = str(getattr(args, "question_first", "True")).lower() == "true"
        self.use_conf_gate = str(getattr(args, "use_conf_gate", "True")).lower() == "true"
        self.aux_loss_weight = float(getattr(args, "aux_loss_weight", 0.3))
        self.choice_loss_weight = float(getattr(args, "choice_loss_weight", 0.8))
        self.label_smoothing = float(getattr(args, "label_smoothing", 0.05))
        self.gate_bias_init = float(getattr(args, "gate_bias_init", -3.0))
        self.gate_mask_unlinked = str(getattr(args, "gate_mask_unlinked", "False")).lower() == "true"

        if llm_model is not None and tokenizer is not None:
            self.model, self.tokenizer = llm_model, tokenizer
        else:
            self.model, self.tokenizer = load_backbone_llm(args)
        self.bos, self.eos_user, self.eos = prompt_template(args)
        self.word_embedding = self.model.get_input_embeddings()

        target_device = next(self.model.parameters()).device
        d_g = int(getattr(args, "gnn_hidden_dim", 256))
        d_in = int(getattr(args, "gnn_in_dim", 768))
        self.graph_branch = RGGraphBranch(
            gnn_in_dim=d_in,
            gnn_hidden_dim=d_g,
            gnn_num_layers=int(getattr(args, "gnn_num_layers", 2)),
            gnn_num_heads=int(getattr(args, "gnn_num_heads", 4)),
            gnn_dropout=float(getattr(args, "gnn_dropout", 0.1)),
            num_edge_kinds=2,
        ).to(device=target_device, dtype=torch.float32)

        llm_hidden_dim = self.model.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(d_g, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(float(getattr(args, "gnn_dropout", 0.1))),
            nn.Linear(1024, llm_hidden_dim),
        ).to(device=target_device, dtype=torch.float32)

        # Post-Projector Confidence Gate (default bias=-3.0 for v2; -1.0 for v3)
        self.conf_gate = nn.Linear(4, 1).to(device=target_device, dtype=torch.float32)
        nn.init.zeros_(self.conf_gate.weight)
        nn.init.constant_(self.conf_gate.bias, self.gate_bias_init)

        self.last_loss_components: dict[str, float] = {}

    @property
    def device(self):
        return next(self.model.parameters()).device

    def maybe_autocast(self, dtype=None):
        enable_autocast = self.device != torch.device("cpu")
        if enable_autocast:
            return torch.amp.autocast("cuda", dtype=dtype or select_autocast_dtype())
        else:
            return contextlib.nullcontext()

    def encode_soft_tokens(
        self,
        samples,
        force_gate_zero: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = len(samples["id"])
        role_h, aux_logits, graph_stats = self.graph_branch(samples["graph"], batch_size=batch_size)
        proj_tokens = self.projector(role_h)  # [B, 5, d_LLM] in fp32

        if force_gate_zero:
            gates = torch.zeros((batch_size, 5, 1), device=proj_tokens.device, dtype=proj_tokens.dtype)
        elif not self.use_conf_gate:
            gates = torch.ones((batch_size, 5, 1), device=proj_tokens.device, dtype=proj_tokens.dtype)
        else:
            gates = torch.sigmoid(self.conf_gate(graph_stats))  # [B, 5, 1]
            if self.gate_mask_unlinked:
                slot_present = (graph_stats[:, :, 0:1] > 0.5).to(dtype=gates.dtype)
                gates = gates * slot_present

        soft_tokens = gates * proj_tokens  # Post-projector gate: g_r == 0 => exact zero vector
        return soft_tokens, aux_logits, graph_stats, gates

    def _assemble_embeddings(
        self,
        samples,
        include_labels: bool = True,
        force_gate_zero: bool = False,
    ):
        batch_size = len(samples["id"])
        descs = samples["desc"] if self.use_graph_text else [""] * batch_size
        eos_user_ids = self.tokenizer(self.eos_user, add_special_tokens=False).input_ids
        eos_ids = self.tokenizer(self.eos, add_special_tokens=False).input_ids
        labels_tok = self.tokenizer(samples["label"], add_special_tokens=False) if include_labels else None

        llm_device = self.word_embedding.weight.device
        bos_ids = self.tokenizer(self.bos, add_special_tokens=False, return_tensors='pt').input_ids[0].to(llm_device)
        bos_embeds = self.word_embedding(bos_ids)
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id, device=llm_device)).unsqueeze(0)

        soft_tokens, aux_logits, graph_stats, gates = self.encode_soft_tokens(samples, force_gate_zero=force_gate_zero)
        soft_tokens_llm = soft_tokens.to(device=llm_device, dtype=bos_embeds.dtype)

        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        label_lengths = []
        for i in range(batch_size):
            prompt_ids = build_prompt_token_ids(
                self.tokenizer,
                samples["question"][i],
                descs[i],
                use_graph_text=self.use_graph_text,
                max_txt_len=self.max_txt_len,
                question_first=self.question_first,
                eval_mode=("generate" if include_labels else self.eval_mode),
                eos_user_ids=eos_user_ids,
            )
            if include_labels:
                label_input_ids = labels_tok.input_ids[i][:self.max_new_tokens] + eos_ids
                input_ids = prompt_ids + label_input_ids
                label_lengths.append(len(label_input_ids))
            else:
                label_input_ids = []
                input_ids = prompt_ids

            text_embeds = self.word_embedding(torch.tensor(input_ids, device=llm_device))
            # Prepend 5 role-aware soft tokens immediately after BOS
            inputs_embeds = torch.cat([bos_embeds, soft_tokens_llm[i], text_embeds], dim=0)
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            if include_labels:
                batch_label_input_ids.append(
                    [IGNORE_INDEX] * (inputs_embeds.shape[0] - len(label_input_ids)) + label_input_ids
                )

        max_length = max(x.shape[0] for x in batch_inputs_embeds)
        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            if pad_length > 0:
                batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]], dim=0)
                batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]
                if include_labels:
                    batch_label_input_ids[i] = [IGNORE_INDEX] * pad_length + batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(llm_device)
        attention_mask = torch.tensor(batch_attention_mask, device=llm_device)
        label_tensor = torch.tensor(batch_label_input_ids, device=llm_device) if include_labels else None
        return inputs_embeds, attention_mask, label_tensor, label_lengths, max_length, aux_logits, graph_stats, gates

    def forward(self, samples):
        (
            inputs_embeds, attention_mask, label_input_ids, label_lengths,
            max_length, aux_logits, graph_stats, gates,
        ) = self._assemble_embeddings(samples, include_labels=True)

        aux_loss, n_valid_aux = self.graph_branch.compute_aux_loss(aux_logits, samples["label"], graph_stats)

        with self.maybe_autocast():
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_input_ids,
            )
            lm_loss = outputs.loss
            if self.choice_loss_weight > 0.0:
                batch_idx = torch.arange(len(label_lengths), device=outputs.logits.device)
                pred_pos = torch.tensor(
                    [max_length - t_len - 1 for t_len in label_lengths],
                    dtype=torch.long,
                    device=outputs.logits.device,
                )
                choice_loss = compute_choice_level_loss(
                    outputs.logits[batch_idx, pred_pos, :],
                    samples["label"],
                    self.tokenizer,
                    label_smoothing=self.label_smoothing,
                )
                main_loss = (1.0 - self.choice_loss_weight) * lm_loss + self.choice_loss_weight * choice_loss
            else:
                choice_loss = lm_loss.new_tensor(0.0)
                main_loss = lm_loss

        total_loss = main_loss + self.aux_loss_weight * aux_loss.to(main_loss.device, dtype=main_loss.dtype)
        self.last_loss_components = {
            "lm_loss": float(lm_loss.detach().item()),
            "choice_loss": float(choice_loss.detach().item()),
            "aux_loss": float(aux_loss.detach().item()),
            "n_valid_aux": n_valid_aux,
            "gate_mean": float(gates.detach().mean().item()),
            "total_loss": float(total_loss.detach().item()),
        }
        return total_loss

    def inference(self, samples, force_gate_zero: bool = False):
        (
            inputs_embeds, attention_mask, _, _, _,
            aux_logits, graph_stats, gates,
        ) = self._assemble_embeddings(samples, include_labels=False, force_gate_zero=force_gate_zero)

        details = infer_from_inputs_embeds(
            self.model,
            self.tokenizer,
            self.maybe_autocast,
            inputs_embeds,
            attention_mask,
            self.max_new_tokens,
            eval_mode=self.eval_mode,
            eos_text=self.eos,
            return_details=True,
        )
        probs_gnn = self.graph_branch.compute_aux_probs(aux_logits, graph_stats)
        aux_pred = [CHOICE_LETTERS[i] for i in probs_gnn.argmax(dim=-1).tolist()]
        gate_means = gates.squeeze(-1).detach().cpu().tolist()  # [B, 5]

        return {
            'id': samples['id'],
            'idx': samples.get('idx', samples['id']),
            'pred': details['pred'],
            'pred_logits': details['pred_logits'],
            'probs_raw': details['probs_raw'],
            'probs_gnn': probs_gnn.detach().cpu().tolist(),
            'aux_pred': aux_pred,
            'gate_means': gate_means,
            'label': samples['label'],
            'tier': samples.get('tier', ['unknown'] * len(samples['id'])),
            'orig_tier': samples.get('orig_tier', samples.get('tier', ['unknown'] * len(samples['id']))),
            'question': samples['question'],
            'desc': samples['desc'],
        }

    def print_trainable_params(self):
        trainable_params = 0
        all_param = 0

        for _, param in self.named_parameters():
            num_params = param.numel()

            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params

        return trainable_params, all_param
