from __future__ import annotations

import contextlib
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False
    LoraConfig = None
    get_peft_model = None
    prepare_model_for_kbit_training = None


CHOICE_LETTERS = ("A", "B", "C", "D")
ALL_LINEAR_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
QF_KG_PREFIX = (
    "\n\nOptional Background Medical Facts (automatically retrieved from UMLS and incomplete; "
    "an unmentioned option may still be correct):\n"
)
QF_INSTRUCTION_SUFFIX = (
    "\n\nSelect the single best option (A, B, C, or D). Do not explain. "
    "Answer with only one capital letter:"
)
IGNORE_INDEX = -100


def prompt_template(args):
    """Return (BOS, EOS_USER, EOS) tokens matching the selected LLM family."""
    name = getattr(args, "llm_model_name", "").lower()
    if "qwen" in name:
        return (
            "<|im_start|>user\n",
            "<|im_end|>\n<|im_start|>assistant\n",
            "<|im_end|>",
        )
    if any(tag in name for tag in ("llama3", "openbiollm", "ultramedical")):
        return (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n",
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
            "<|eot_id|>",
        )
    return "<s>[INST]", "[/INST]", "</s>"


def prepare_question_texts(questions, use_graph_text=True, eval_mode="generate"):
    """Adapt cached MedQA prompt instructions for question-only or CoT inference."""
    out = []
    for q in questions:
        text = str(q)
        if not use_graph_text:
            text = text.replace(
                "Based on the medical knowledge graph and clinical vignette,",
                "Based on the clinical vignette,",
            )
        if eval_mode == "cot":
            text = text.replace(
                "Answer with only the option letter.\n\nAnswer:",
                "Think step by step concisely, then end your response with 'Final Answer: X' where X is A, B, C, or D.\n\nReasoning:",
            )
            text = text.replace(
                "Do not explain. Answer with only one capital letter:",
                "Think step by step concisely, then end your response with 'Final Answer: X' where X is A, B, C, or D.",
            )
        out.append(text)
    return out


def get_choice_token_ids(tokenizer) -> list[list[int]]:
    """Return single-token IDs for ('A', ' A'), ..., ('D', ' D')."""
    choice_ids: list[list[int]] = []
    for letter in CHOICE_LETTERS:
        token_ids: list[int] = []
        for variant in (letter, f" {letter}"):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in token_ids:
                token_ids.append(ids[0])
        if not token_ids:
            raise ValueError(f"Tokenizer has no single-token ID for option {letter}.")
        choice_ids.append(token_ids)
    return choice_ids


def compute_choice_logits(next_token_logits: torch.Tensor, tokenizer) -> torch.Tensor:
    """Aggregate A/B/C/D logits via logsumexp over bare and leading-space variants."""
    choice_ids = get_choice_token_ids(tokenizer)
    scores = [
        torch.logsumexp(next_token_logits[:, tids].float(), dim=-1)
        for tids in choice_ids
    ]
    return torch.stack(scores, dim=-1)  # [B, 4]


def compute_choice_level_loss(
    next_token_logits: torch.Tensor,
    labels: list[str],
    tokenizer,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """Compute label-smoothed 4-way cross-entropy directly over A/B/C/D logits."""
    target_indices = []
    valid_mask = []
    for raw in labels:
        letter = str(raw).strip().upper()
        if letter in CHOICE_LETTERS:
            target_indices.append(CHOICE_LETTERS.index(letter))
            valid_mask.append(True)
        else:
            target_indices.append(0)
            valid_mask.append(False)

    valid_t = torch.tensor(valid_mask, dtype=torch.bool, device=next_token_logits.device)
    if not valid_t.any():
        return next_token_logits.sum() * 0.0

    choice_logits = compute_choice_logits(next_token_logits[valid_t], tokenizer)
    targets = torch.tensor(target_indices, dtype=torch.long, device=next_token_logits.device)[valid_t]
    return F.cross_entropy(choice_logits, targets, label_smoothing=float(label_smoothing))


def build_prompt_token_ids(
    tokenizer,
    question_text: str,
    desc_text: str | None,
    *,
    use_graph_text: bool,
    max_txt_len: int,
    question_first: bool,
    eval_mode: str = "generate",
    eos_user_ids: list[int] | None = None,
) -> list[int]:
    """Assemble prompt token IDs identically for both forward() and inference()."""
    if eos_user_ids is None:
        eos_user_ids = []

    if question_first:
        q_ids = tokenizer.encode(str(question_text), add_special_tokens=False)
        ev_ids: list[int] = []
        if use_graph_text and desc_text and str(desc_text).strip():
            prefix_ids = tokenizer.encode(QF_KG_PREFIX, add_special_tokens=False)
            desc_ids = tokenizer.encode(str(desc_text), add_special_tokens=False)[:max_txt_len]
            ev_ids = prefix_ids + desc_ids
        instr = QF_INSTRUCTION_SUFFIX
        if eval_mode == "cot":
            instr = (
                "\n\nThink step by step concisely, then end your response with "
                "'Final Answer: X' where X is A, B, C, or D."
            )
        instr_ids = tokenizer.encode(instr, add_special_tokens=False)
        return q_ids + ev_ids + instr_ids + eos_user_ids

    # Legacy KG-first order (with train/test prepare_question_texts parity)
    adapted_q = prepare_question_texts([question_text], use_graph_text, eval_mode)[0]
    q_ids = tokenizer.encode(adapted_q, add_special_tokens=False)
    desc_ids = (
        tokenizer.encode(str(desc_text or ""), add_special_tokens=False)[:max_txt_len]
        if use_graph_text
        else []
    )
    return desc_ids + q_ids + eos_user_ids


def infer_from_inputs_embeds(
    model,
    tokenizer,
    maybe_autocast,
    inputs_embeds,
    attention_mask,
    max_new_tokens,
    eval_mode="generate",
    eos_text="</s>",
    return_details: bool = False,
):
    """Run MCQ inference via choice logits, single-pass dual mode, or generation."""
    if eval_mode == "mc_logits":
        with maybe_autocast():
            try:
                out = model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    return_dict=True,
                    logits_to_keep=1,
                )
            except TypeError:
                out = model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    return_dict=True,
                )
            logits = out.logits[:, -1, :]
        choice_logits = compute_choice_logits(logits, tokenizer)
        probs = F.softmax(choice_logits, dim=-1)
        preds = [CHOICE_LETTERS[idx] for idx in choice_logits.argmax(dim=-1).tolist()]
        if return_details:
            return {
                "pred": preds,
                "pred_logits": preds,
                "probs_raw": probs.detach().cpu().tolist(),
            }
        return preds

    eos_ids = []
    for tid in ([tokenizer.eos_token_id] + tokenizer.encode(eos_text, add_special_tokens=False)):
        if tid is not None and tid not in eos_ids:
            eos_ids.append(tid)
    eos_arg = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None)

    if eval_mode == "dual":
        gen_tokens = max(3, min(max(int(max_new_tokens), 3), 8))
        with maybe_autocast():
            out = model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=gen_tokens,
                attention_mask=attention_mask,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_arg,
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=True,
            )
        decoded = tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
        first_scores = out.scores[0]
        choice_logits = compute_choice_logits(first_scores, tokenizer)
        probs = F.softmax(choice_logits, dim=-1)
        pred_logits = [CHOICE_LETTERS[idx] for idx in choice_logits.argmax(dim=-1).tolist()]
        if return_details:
            return {
                "pred": decoded,
                "pred_logits": pred_logits,
                "probs_raw": probs.detach().cpu().tolist(),
            }
        return decoded

    gen_tokens = max(max_new_tokens, 256) if eval_mode == "cot" else max_new_tokens
    with maybe_autocast():
        outputs = model.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=gen_tokens,
            attention_mask=attention_mask,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_arg,
            do_sample=False,
            use_cache=True,
        )
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    if return_details:
        return {
            "pred": decoded,
            "pred_logits": None,
            "probs_raw": None,
        }
    return decoded


def select_autocast_dtype():
    """Return bfloat16 on Ampere+ GPUs and float16 on older GPUs such as T4."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def _resolve_lora_targets(args) -> list[str]:
    raw = str(getattr(args, "lora_targets", "q_proj,v_proj") or "q_proj,v_proj").strip()
    if raw.lower() == "all-linear":
        return list(ALL_LINEAR_TARGETS)
    return [t.strip() for t in raw.split(",") if t.strip()]


def load_backbone_llm(args):
    """Load tokenizer and CausalLM with optional 4-bit QLoRA and single/multi-GPU support."""
    print('Loading LLAMA')
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    revision = getattr(args, "llm_revision", "main")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=False, revision=revision)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=True, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    tokenizer.padding_side = 'left'

    model_kwargs = {"low_cpu_mem_usage": True, "revision": revision}
    attention = getattr(args, "attn_implementation", "auto")
    if attention != "auto":
        model_kwargs["attn_implementation"] = attention
    use_4bit = str(getattr(args, "load_in_4bit", "False")).lower() == "true"
    if use_4bit and n_gpus > 0:
        model_kwargs["torch_dtype"] = select_autocast_dtype()
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=select_autocast_dtype(),
        )
        if n_gpus == 1:
            model_kwargs["device_map"] = {"": 0}
        else:
            model_kwargs["device_map"] = "auto"
            gpu0_gib = max(4, int(torch.cuda.get_device_properties(0).total_memory / 2**30) - 6)
            max_mem = {0: f"{gpu0_gib}GiB"}
            for i in range(1, n_gpus):
                gi_gib = max(6, int(torch.cuda.get_device_properties(i).total_memory / 2**30) - 2)
                max_mem[i] = f"{gi_gib}GiB"
            model_kwargs["max_memory"] = max_mem
    elif n_gpus == 1:
        model_kwargs["torch_dtype"] = torch.float16
        model_kwargs["device_map"] = {"": 0}
    elif n_gpus > 1:
        model_kwargs["torch_dtype"] = torch.float16
        model_kwargs["device_map"] = "auto"
        model_kwargs["max_memory"] = {i: '20GiB' for i in range(n_gpus)}
    else:
        model_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(args.llm_model_path, **model_kwargs)

    if str(args.llm_frozen) == 'True':
        print("Freezing LLAMA!")
        for _, param in model.named_parameters():
            param.requires_grad = False
        if str(getattr(args, "grad_checkpointing_frozen", "False")).lower() == "true":
            if hasattr(model, "gradient_checkpointing_enable"):
                try:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
    else:
        if not HAS_PEFT:
            raise ImportError("peft is required when llm_frozen=False.")
        print("Training LLAMA with LORA!")
        try:
            model = prepare_model_for_kbit_training(
                model,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        except TypeError:
            model = prepare_model_for_kbit_training(model)
        lora_r = int(getattr(args, "lora_r", 8))
        lora_alpha = int(getattr(args, "lora_alpha", 16))
        lora_dropout = float(getattr(args, "lora_dropout", 0.05))
        target_modules = _resolve_lora_targets(args)
        config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, config)

    print('Finish loading LLAMA!')
    return model, tokenizer


class LLM(torch.nn.Module):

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

    def _assemble_embeddings(self, samples, include_labels: bool = True):
        descs = samples["desc"] if self.use_graph_text else [""] * len(samples["id"])
        eos_user_ids = self.tokenizer(self.eos_user, add_special_tokens=False).input_ids
        eos_ids = self.tokenizer(self.eos, add_special_tokens=False).input_ids
        labels_tok = self.tokenizer(samples["label"], add_special_tokens=False) if include_labels else None

        bos_ids = self.tokenizer(self.bos, add_special_tokens=False, return_tensors='pt').input_ids[0].to(self.model.device)
        bos_embeds = self.word_embedding(bos_ids)
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id, device=self.model.device)).unsqueeze(0)

        batch_size = len(samples['id'])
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
            inputs_embeds = torch.cat([bos_embeds, inputs_embeds], dim=0)
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            if include_labels:
                padded_labels = [IGNORE_INDEX] * (inputs_embeds.shape[0] - len(label_input_ids)) + label_input_ids
                batch_label_input_ids.append(padded_labels)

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
                choice_next_logits = outputs.logits[batch_idx, pred_pos, :]
                choice_loss = compute_choice_level_loss(
                    choice_next_logits,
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
