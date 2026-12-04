# BioGraphletQA-Derived MCQ: Training Configuration Register

**Updated:** 26 November 2026  
**Status:** planning register, not an executed training run. Official tokenizer/config access succeeded; dual-T4 training memory has not been measured. No weights were downloaded by this audit.

Use this register with the [experiment plan](plan.md), [tokenizer/release audit](mcq_data_verification.md) and [implementation limitations](../biographletqa_grag_preprocessing_plan.md#11-current-code-limitations-and-proposed-changes). Proposed settings below require a train/validation-only pilot and must be identical across the paired BFS/CSV runs. Record actual resolved values and software versions in each future immutable run manifest; this table is not an executable configuration.

## 1. Previous run versus the new workload

The supplied WebQSP screenshot records the first five settings below. The approximately 6.5/15 GB per GPU figure is the user's observation, not a peak-memory log available to this audit.

| Setting | Previous WebQSP reference | BioGraphletQA-derived MCQ |
| --- | --- | --- |
| Epoch limit | 10 | Proposed: 10 |
| Early-stopping patience | 4 | Proposed: 4 validation checks, once per epoch |
| Graph-description cap | 512 tokens | Full selected graph evidence; no independent 512-token slicing |
| Generated-answer cap | 64 tokens | 8 new tokens maximum; valid target is one A-E letter |
| Total sequence budget | 1,024 positions | 8,192 operational ceiling, including soft prefix and output reserve |
| GPU memory | User reported about 6.5/15 GB on each GPU | Unmeasured; do not extrapolate linearly |
| Backbone, quantization, trainable modules, placement, batch and peak phase | Not established by screenshot | Must be logged explicitly below |

Low memory in the old run does not establish spare capacity for the new model. A frozen backbone, sharded weights, short actual sequences or inference-only readings can each produce different memory use from adapter training. Do not infer which applied to that run.

## 2. Configuration table

**Confirmed** means a user-selected experiment decision; **verified** means a downloaded official configuration/tokenizer fact; **proposed** means a pilot starting point, not an approved or measured result.

| Component | Setting | Status / constraint |
| --- | --- | --- |
| LLM | `meta-llama/Llama-3.1-8B-Instruct` | Confirmed |
| Model/tokenizer revision | `0e9e39f249a16976918f6564b8830bc894c89659` | Verified official revision used by audit; freeze for implementation unless deliberately revalidated |
| Native context | 131,072 positions | Verified `max_position_embeddings`; not a memory guarantee |
| Model shape | 32 layers; hidden size 4,096; 32 attention heads; 8 KV heads; vocabulary 128,256 | Verified; head dimension 128; untied input/output embeddings |
| Operational total ceiling | 8,192 positions | Confirmed; training and inference, both views, with output allowance |
| Actual allocation | Dynamic padding to the longest sequence in each microbatch; no padding to 8,192 | Proposed; never silently truncate evidence/options; audit actual lengths |
| Chat format | Pinned official chat template; one graph soft-prefix position | Template verified; graph placement/masks need integration tests |
| Supervision | Uppercase A-E only plus `<\|eot_id\|>` | Verified: one letter token plus one turn-end token; mask prompt/padding/graph positions |
| Generation | `max_new_tokens=8`, greedy, one beam; stop on configured end tokens | Reserve 8 approved for preprocessing; decoding settings proposed; reserve covers the 2-token target but does not force valid generation |
| Padding | Explicit pad ID and attention/loss masks; left padding for batched generation | Pending integration; tokenizer has no configured pad token; never assume ID 0 is padding |
| Base quantization | 4-bit NF4 with double quantization | Proposed QLoRA; base weights frozen, not full-model fine-tuning |
| Compute precision | FP16 autocast and gradient scaling on T4 | Proposed; override checkpoint's BF16 dtype; log all resolved parameter dtypes |
| Trainable modules | LLM LoRA plus GNN and graph projector | Confirmed; verify nonzero gradients and actual updates for all three |
| LoRA | Rank 8, alpha 16, dropout 0.05; `q_proj`, `v_proj`; no bias | Proposed, consistent with existing adapter configuration; approximately 3,407,872 adapter parameters from verified model shape |
| Graph features | `sentence-transformers/all-roberta-large-v1`; masked mean pooling, L2 normalization | Baseline; exact encoder revision pending; offline feature extraction, encoder not resident during LLM training |
| Retrieval | Own-graphlet incoming two-hop induced egos; approved top-k 2; disjoint merge retained | Approved CPU preprocessing policy; Torch/PyG parity and actual cosine selections pending; same selections for BFS/CSV |
| GNN | Existing GAT: 4 layers, input/hidden width 1,024, 4 heads, dropout 0; alignment MLP layers 3 | Proposed baseline defaults, not a new architecture; existing PyG/edge-feature compatibility gate still applies |
| Projector / graph prefix | 1,024 -> 2,048 -> 4,096; sigmoid intermediate; one pooled graph token/example | Proposed baseline structure; derive widths from actual encoder/LLM configs |
| GPU profile | Two NVIDIA T4 devices, typically about 15 GiB visible each | Example target, not available in this local audit; record exact device totals/free memory |
| Two-GPU training strategy | Candidate: two-process DDP, one complete 4-bit replica per GPU | Proposed only if one replica plus training state fits each T4; not implemented by current training script |
| Per-device train microbatch | 1 | Proposed conservative start |
| Gradient accumulation | 2 steps with two DDP workers | Proposed: effective global batch = 1 x 2 x 2 = 4; correct remainder scaling required |
| Single-GPU diagnostic | Microbatch 1, accumulation 4 | Same effective batch 4; separate pilot, not automatic model sharding |
| Evaluation microbatch | 1 per device initially | Proposed; no inference gradients; gather/deduplicate distributed outputs so every frozen ID is counted exactly once |
| Gradient checkpointing | Enabled, prefer tested non-reentrant mode | Proposed; prove gradient flow through `inputs_embeds` into GNN/projector and adapters |
| KV cache | `use_cache=False` during training; enable only for generation | Proposed; cache is not a training-memory solution |
| Attention backend | Start with PyTorch SDPA; record actual dispatched kernel | Proposed; test T4/dtype/mask compatibility and memory, not just the requested name |
| Optimizer | AdamW on trainable parameters only; LR `1e-5`, weight decay `0.05`, betas `(0.9, 0.95)` | Proposed repository baseline, not a tuned optimum; any changed parameter groups must be declared and paired |
| Schedule / clipping | One warmup epoch; cosine to `5e-6`; gradient-norm clip `0.1` | Proposed repository baseline; step schedule/clipping after real accumulation, with FP16 unscaling before clipping |
| Epochs / early stop | Maximum 10; patience 4; lowest validation loss, earliest checkpoint on ties | Proposed, retaining current loss-based selection and screenshot patience; report exact-letter accuracy separately |
| Seeds | Sampling/splits 42; training 3 | Confirmed; same splits, optimization budget and seed across paired views |
| Checkpoints | Fresh per view/intervention; save adapters, GNN/projector and restore/run signatures | Required; never initialize CSV from trained BFS |
| Software / device map | Pin tested Python, Torch/CUDA, Transformers, PEFT, bitsandbytes, Accelerate, PyG/scatter versions and per-rank placement | Pending GPU environment; tokenizer-audit versions are not a validated training stack |

Two DDP workers replicate weights; they do **not** make a single 30 GiB GPU. Set rank-local placement, not `device_map="auto"`. If a replica does not fit, stop and explicitly design/test a supported sharded-training alternative; do not relabel automatic inference dispatch as DDP. One-process model sharding would have different batch arithmetic (microbatch 1 x accumulation 4 = effective 4, not multiplied by two devices).

## 3. VRAM implications

An 8,192 ceiling is not an instruction to allocate 8,192 positions for every row. Full short MCQ/graph prompts with dynamic padding can use much less activation memory. Conversely, an actual 8,192-position batch can be substantially more expensive than the screenshot's 1,024-position workload.

The [completed reference audit](mcq_data_verification.md#5-exact-tokenizer-gate-and-complete-budget) measured all 19,958 schema-valid MCQs across every ordered top-2 local ego selection: paired worst-selection p50 **566**, p95 **1,368**, p99 **1,439**, maximum **1,635** positions, including one soft-prefix position and generation reserve. All fit 2,048; 3,200 fail 1,024 under this conservative reference policy. Production serializers must be remeasured, but these results support testing actual roughly 0.6k-1.6k lengths rather than assuming every example costs 8k. They do not authorize a silent reduction of the agreed ceiling or guarantee a T4 peak.

These are **analytical tensor sizes, not measured peak VRAM**, calculated from the pinned model configuration:

| Component / assumptions | 1,024 positions | 8,192 positions | Interpretation |
| --- | ---: | ---: | --- |
| One full `[1, sequence, vocabulary]` FP32 logits tensor | 0.489 GiB | 3.914 GiB | Loss masking does not necessarily avoid allocating prompt-position logits; FP16 tensor is half this size |
| FP16 KV cache, batch 1, all 32 layers, 8 KV heads x 128 | 0.125 GiB | 1.000 GiB | Generation only with caching enabled; excludes activations/weights/workspaces |
| Quantizable transformer linear weights, ideal packed 4-bit | 3.250 GiB | 3.250 GiB | Length-independent; excludes quantization metadata and every other tensor |
| Untied input embeddings plus output head, if retained in FP16 | 1.957 GiB | 1.957 GiB | Not necessarily 4-bit; if preparation upcasts both to FP32, this becomes 3.914 GiB |

Thus a simple idealized weight-only subtotal is already about **5.21 GiB** with FP16 embedding/head, or **7.16 GiB** with FP32 embedding/head, before quantization metadata, LoRA/GNN/projector, gradients, optimizer states, activations, CUDA context, DDP buffers and temporary allocations. Exact module conversion/upcasting depends on the pinned libraries; inspect it rather than promise either subtotal as a measured footprint. DDP repeats these costs on each GPU.

Ordinary eager attention can also materialize quadratic-size score tensors: increasing actual length from 1,024 to 8,192 can multiply that component by 64, not 8. A memory-efficient SDPA kernel must be verified on T4; do not assume standard CUDA FlashAttention-2 support on Turing. Avoid loading the offline embedding encoder alongside LLM training.

### Required GPU pilot and acceptance record

Before full training, run the real graph-plus-QLoRA path on train/validation-derived batches at typical, p95 and longest paired-view lengths. Exercise complete accumulation groups, the final partial group, multiple optimizer updates, validation and generation after optimizer state exists. To claim support for the full 8,192 ceiling, additionally stress-test that total length with synthetic/non-held-out input; fitting only short real rows proves only those lengths. Do not use test accuracy or held-out content to tune the configuration.

| Measurement to persist, separately for GPU 0 and GPU 1 | Acceptance / purpose |
| --- | --- |
| Total/free memory before load; memory after load | Establish actual capacity and other processes' usage |
| Peak allocated, peak reserved and device-wide used memory | Capture training/optimizer/validation/generation peaks, including non-PyTorch costs |
| Batch IDs or synthetic fixture, actual padded length, view, microbatch, accumulation, dtype, attention kernel, placement | Make each memory reading reproducible |
| Finite losses; LoRA/GNN/projector gradient norms and weight changes; updates per epoch | Prove this is training the intended modules, not just a successful forward pass |
| Steps/s, tokens/s, optimizer state size and checkpoint-restore result | Check usable throughput and complete state restoration |
| Free-memory headroom at the worst observed phase | Proposed gate: at least 2 GiB free on **each** GPU; not a claim that 13 GiB always suffices |

Synchronize each device around measurements; reset peak counters before each phase, not after training and before reporting its peak. Include the first optimizer step, which can allocate state lazily. Low utilization is not itself a reason to fill VRAM: increase microbatch only if throughput improves and the paired effective-batch/training protocol stays fixed. If the full cap fails, first inspect backend, checkpointing and dtype/placement; any lower common cap is a disclosed protocol change requiring renewed token eligibility, not silent truncation.

## 4. Sources and implementation boundary

- [Official pinned model configuration](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/0e9e39f249a16976918f6564b8830bc894c89659/config.json): architecture and tensor-size arithmetic.
- [Hugging Face bitsandbytes guidance](https://huggingface.co/docs/transformers/quantization/bitsandbytes): NF4/nested quantization, adapter-only quantized training and inference-only automatic dispatch caveat.
- [Distributed batch arithmetic](https://huggingface.co/docs/trl/main/en/distributing_training): per-device microbatch x worker count x accumulation. This is a reference for arithmetic, not a proposal to replace GRAG with TRL.
- [FlashAttention hardware support](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support): standard CUDA FlashAttention-2 targets Ampere/Ada/Hopper, not T4.
- Existing [argument defaults](../../src/utils/config.py), [model/adapter/projector](../../src/model/graph_llm.py), [optimizer and loop](../../train.py), and [LR schedule](../../src/utils/lr_schedule.py) establish prior art, not proof the proposed configuration is implemented.

The current GraphLLM still uses Llama-2 delimiters, FP16 loading without explicit 4-bit configuration, fixed four-device `20GiB` limits and a BF16 autocast default. The current loop does not implement true gradient accumulation or DDP. These are future integration repairs already covered by the experiment tasks. No training CLI in this document claims those repairs exist.
