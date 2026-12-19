import contextlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

def prompt_template(args):
    """Return (BOS, EOS_USER, EOS) tokens matching the selected Llama family."""
    name = getattr(args, "llm_model_name", "").lower()
    if "llama3" in name:
        return (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n",
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
            "<|eot_id|>",
        )
    return "<s>[INST]", "[/INST]", "</s>"

IGNORE_INDEX = -100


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
        out.append(text)
    return out


def infer_from_inputs_embeds(model, tokenizer, maybe_autocast, inputs_embeds, attention_mask,
                             max_new_tokens, eval_mode="generate", eos_text="</s>"):
    """Run MCQ inference via next-token choice logits or autoregressive generation."""
    if eval_mode == "mc_logits":
        choices = ("A", "B", "C", "D")
        with maybe_autocast():
            logits = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, return_dict=True).logits[:, -1, :]
        scores = []
        for letter in choices:
            token_ids = []
            for variant in (letter, f" {letter}"):
                ids = tokenizer.encode(variant, add_special_tokens=False)
                if len(ids) == 1:
                    token_ids.append(ids[0])
            if not token_ids:
                raise ValueError(f"Tokenizer has no single-token ID for option {letter}.")
            scores.append(logits[:, token_ids].max(dim=-1).values)
        best_idx = torch.stack(scores, dim=-1).argmax(dim=-1).tolist()
        return [choices[idx] for idx in best_idx]

    eos_ids = []
    for tid in ([tokenizer.eos_token_id] + tokenizer.encode(eos_text, add_special_tokens=False)):
        if tid is not None and tid not in eos_ids:
            eos_ids.append(tid)
    gen_tokens = max(max_new_tokens, 256) if eval_mode == "cot" else max_new_tokens
    with maybe_autocast():
        outputs = model.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=gen_tokens,
            attention_mask=attention_mask,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
            do_sample=False,
            use_cache=True,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def select_autocast_dtype():
    """Return bfloat16 on Ampere+ GPUs and float16 on older GPUs such as T4."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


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
            # Leave extra headroom on GPU 0 for GNN, projector, and inputs_embeds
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
    else:
        print("Training LLAMA with LORA!")
        try:
            model = prepare_model_for_kbit_training(
                model,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        except TypeError:
            model = prepare_model_for_kbit_training(model)
        config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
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
        **kwargs
    ):
        super().__init__()
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens
        self.use_graph_text = str(getattr(args, "use_graph_text", "True")).lower() == "true"
        self.eval_mode = getattr(args, "eval_mode", "generate")

        self.model, self.tokenizer = load_backbone_llm(args)
        self.bos, self.eos_user, self.eos = prompt_template(args)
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

        batch_size = len(samples['id'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            # Add bos & eos token
            label_input_ids = labels.input_ids[i][:self.max_new_tokens] + eos_tokens.input_ids
            desc_ids = descriptions.input_ids[i][:self.max_txt_len] if self.use_graph_text else []
            input_ids = desc_ids + questions.input_ids[i] + eos_user_tokens.input_ids + label_input_ids
            inputs_embeds = self.word_embedding(torch.tensor(input_ids).to(self.model.device))
            inputs_embeds = torch.cat([bos_embeds, inputs_embeds], dim=0)

            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            label_input_ids = [IGNORE_INDEX] * (inputs_embeds.shape[0]-len(label_input_ids)) + label_input_ids
            batch_label_input_ids.append(label_input_ids)

        # pad inputs_embeds
        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        for i in range(batch_size):
            pad_length = max_length-batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0]*pad_length + batch_attention_mask[i]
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

        batch_size = len(samples['id'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        for i in range(batch_size):
            # Add bos & eos token
            desc_ids = descriptions.input_ids[i][:self.max_txt_len] if self.use_graph_text else []
            input_ids = desc_ids + questions.input_ids[i] + eos_user_tokens.input_ids
            inputs_embeds = self.word_embedding(torch.tensor(input_ids).to(self.model.device))
            inputs_embeds = torch.cat([bos_embeds, inputs_embeds], dim=0)
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])

        # pad inputs_embeds
        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0]*pad_length + batch_attention_mask[i]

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
