from __future__ import annotations

import contextlib
import torch
import torch.nn as nn
from src.model.gnn import load_gnn_model
from src.model.llm import (
    infer_from_inputs_embeds,
    load_backbone_llm,
    prepare_question_texts,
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
    size = int(index.max().item()) + 1 if dim_size is None else dim_size
    out = src.new_zeros((size, src.size(-1)))
    counts = src.new_zeros((size, 1))
    out.index_add_(0, index, src)
    counts.index_add_(0, index, src.new_ones((src.size(0), 1)))
    return out / counts.clamp(min=1.0)

IGNORE_INDEX = -100

class GraphLLM(torch.nn.Module):

    def __init__(
        self,
        args,
        **kwargs
    ):
        super().__init__()
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens
        self.use_graph_text = str(getattr(args, "use_graph_text", "True")).lower() == "true"
        self.eval_mode = getattr(args, "eval_mode", "generate")

        self.model, self.tokenizer = load_backbone_llm(args)
        self.bos, self.eos_user, self.eos = prompt_template(args)

        self.graph_encoder = load_gnn_model[args.gnn_model_name](
            in_channels=args.gnn_in_dim,
            out_channels=args.gnn_hidden_dim,
            hidden_channels=args.gnn_hidden_dim,
            num_layers=args.gnn_num_layers,
            dropout=args.gnn_dropout,
            mlp_layers = args.alignment_mlp_layers,
            num_heads=args.gnn_num_heads,
            operator=args.distance_operator,
        ).to(self.model.device)

        llm_hidden_dim = self.model.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(args.gnn_hidden_dim, 2048),
            nn.Sigmoid(),
            nn.Linear(2048, llm_hidden_dim),
        ).to(self.model.device)

        self.word_embedding = self.model.get_input_embeddings()

    @property
    def device(self):
        return list(self.parameters())[0].device

    def maybe_autocast(self, dtype=None):
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.amp.autocast("cuda", dtype=dtype or select_autocast_dtype())
        else:
            return contextlib.nullcontext()

    def encode_graphs(self, samples):
        graphs = samples['graph']
        graphs = graphs.to(self.model.device)
        n_embeds, _ = self.graph_encoder(graphs.x, 
                                         graphs.edge_index.long(), 
                                         graphs.question_node,
                                         graphs.edge_attr, 
                                         graphs.question_edge)

        # mean pooling
        num_graphs = getattr(graphs, "num_graphs", None)
        g_embeds = scatter_mean(n_embeds, graphs.batch, dim_size=num_graphs)

        return g_embeds

    def forward(self, samples):
        # encode description, questions and labels
        questions = self.tokenizer(samples["question"], add_special_tokens=False)
        descriptions = self.tokenizer(samples["desc"], add_special_tokens=False) if self.use_graph_text else None
        labels = self.tokenizer(samples["label"], add_special_tokens=False)

        # encode special tokens
        eos_tokens = self.tokenizer(self.eos, add_special_tokens=False)
        eos_user_tokens = self.tokenizer(self.eos_user, add_special_tokens=False)
        bos_embeds = self.word_embedding(self.tokenizer(self.bos, add_special_tokens=False, return_tensors='pt').input_ids[0].to(self.model.device))
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0)

        # encode graphs
        graph_embeds = self.encode_graphs(samples)
        graph_embeds = self.projector(graph_embeds)

        batch_size = len(samples['id'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            if len(graph_embeds)!=batch_size and i>=batch_size-1: break
            # Add bos & eos token
            label_input_ids = labels.input_ids[i][:self.max_new_tokens] + eos_tokens.input_ids
            desc_ids = descriptions.input_ids[i][:self.max_txt_len] if self.use_graph_text else []
            input_ids = desc_ids + questions.input_ids[i] + eos_user_tokens.input_ids + label_input_ids
            inputs_embeds = self.word_embedding(torch.tensor(input_ids).to(self.model.device))
            inputs_embeds = torch.cat([bos_embeds, graph_embeds[i].unsqueeze(0), inputs_embeds], dim=0)

            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            label_input_ids = [IGNORE_INDEX] * (inputs_embeds.shape[0]-len(label_input_ids))+label_input_ids
            batch_label_input_ids.append(label_input_ids)

        # pad inputs_embeds
        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        for i in range(batch_size):
            if len(graph_embeds)!=batch_size and i>=batch_size-1: break
            pad_length = max_length-batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0]*pad_length+batch_attention_mask[i]
            batch_label_input_ids[i] = [IGNORE_INDEX] * pad_length+batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask).to(self.model.device)
        label_input_ids = torch.tensor(batch_label_input_ids).to(self.model.device)

        with self.maybe_autocast():
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_input_ids,
            )

        return outputs.loss

    def inference(self, samples):

        # encode description and questions
        raw_questions = prepare_question_texts(samples["question"], self.use_graph_text, self.eval_mode)
        questions = self.tokenizer(raw_questions, add_special_tokens=False)
        descriptions = self.tokenizer(samples["desc"], add_special_tokens=False) if self.use_graph_text else None

        # encode special tokens
        eos_user_tokens = self.tokenizer(self.eos_user, add_special_tokens=False)
        bos_embeds = self.word_embedding(self.tokenizer(self.bos, add_special_tokens=False, return_tensors='pt').input_ids[0].to(self.model.device))
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id).to(self.model.device)).unsqueeze(0)

        # encode graphs
        graph_embeds = self.encode_graphs(samples)
        graph_embeds = self.projector(graph_embeds)

        batch_size = len(samples['id'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        for i in range(batch_size):
            # Add bos & eos token
            desc_ids = descriptions.input_ids[i][:self.max_txt_len] if self.use_graph_text else []
            input_ids = desc_ids + questions.input_ids[i] + eos_user_tokens.input_ids
            inputs_embeds = self.word_embedding(torch.tensor(input_ids).to(self.model.device))
            inputs_embeds = torch.cat([bos_embeds, graph_embeds[i].unsqueeze(0), inputs_embeds], dim=0)
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])

        # pad inputs_embeds
        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        for i in range(batch_size):
            pad_length = max_length-batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0]*pad_length+batch_attention_mask[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask).to(self.model.device)

        pred = infer_from_inputs_embeds(
            self.model, self.tokenizer, self.maybe_autocast, inputs_embeds, attention_mask,
            self.max_new_tokens, eval_mode=self.eval_mode, eos_text=self.eos,
        )

        return {'id': samples['id'],
                'pred': pred,
                'label': samples['label'],
                'question': samples['question'],
                'desc': samples['desc'], }

    def print_trainable_params(self):
        trainable_params = 0
        all_param = 0

        for _, param in self.named_parameters():
            num_params = param.numel()

            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params

        return trainable_params, all_param
