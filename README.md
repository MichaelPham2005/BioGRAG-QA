## GRAG: Graph Retrieval-Augmented Generation

[![arXiv](https://img.shields.io/badge/arXiv-2402.07630-b31b1b.svg)](https://arxiv.org/abs/2405.16506)

Naive Retrieval-Augmented Generation (RAG) methods are not aware of the topological information of the retrieved documents / knowledge graphs, and using only text information cannot solve graph question answering scenarios:
<img src="figs/intro.png">

We introduce **GRAG**, retrieving relevant subgraphs instead of just discrete entities. The generation of LLM is controlled by the query and the relevant text subgraph:
<img src="figs/flow.png">

## Try GRAG

### 1) Data Preprocessing
```
python -m src.dataset.preprocess.expla_graphs
python -m src.dataset.expla_graphs
```

### Training
```
# GRAG with the frozen LLM
python train.py --dataset expla_graphs --model_name graph_llm

# GRAG with fine-tuned LLM by LoRA
python train.py --dataset expla_graphs --model_name graph_llm --llm_frozen False
```


## Citation
```
@article{hu2024grag,
  title={GRAG: Graph Retrieval-Augmented Generation},
  author={Hu, Yuntong and Lei, Zhihan and Zhang, Zheng and Pan, Bo and Ling, Chen and Zhao, Liang},
  journal={arXiv preprint arXiv:2405.16506},
  year={2024}
}
```

## GRAG on MedQA-USMLE on Kaggle / Colab

The `GNN-QA` branch evaluates **GRAG on MedQA-USMLE**, using the four-option
dataset and pre-extracted biomedical graphs distributed by the QA-GNN repository.
QA-GNN is an upstream model/data source, not the dataset name or the model evaluated here.
This workflow does not reproduce the QA-GNN model or its published accuracy.
The BioGraphletQA provisional MCQ pool is a separate dataset and is not an input to this pipeline.

- [Kaggle notebook](notebook/medqa_usmle_grag_kaggle.ipynb)
- [Colab notebook](notebook/medqa_usmle_grag_colab.ipynb)
- Regenerate both after modifying their shared workflow:
  `python3 notebook/generate_medqa_notebooks.py`.

### Data research and corrections

[QA-GNN's official instructions](https://github.com/michiyasunaga/qagnn#1-download-data)
link to [data_preprocessed_biomed.zip](https://nlp.stanford.edu/projects/myasu/QAGNN/data_preprocessed_biomed.zip).
The original notebook's Google Drive download ID could not be verified as this source
and is no longer used. The Stanford endpoint was unreachable during local validation;
the notebooks also accept an attached/uploaded official ZIP via `LOCAL_MEDQA_ARCHIVE`.
The actual full archive has **not** been downloaded or audited locally.

The [upstream preprocessing notebook](https://github.com/michiyasunaga/qagnn/blob/main/utils_biomed/preprocess_medqa_usmle.ipynb)
defines four ordered choices per question, four adjacency entries per question,
and 15 DDB relation types, encoded as a sparse matrix of shape
`(15 * number_of_concepts, number_of_concepts)`.
This adapter unions **all four choices**, deduplicating identical triples but preserving
parallel relations. It never selects a graph using the gold answer.
The expected full splits are **10,178 train / 1,272 validation / 1,273 test**;
smoke runs select **50 per split**. Invalid choice alignment, concept IDs, adjacency
shapes, empty question graphs, and unexpected full split counts stop explicitly.

`MEDQA_MODE="full"` preserves each MedQA-USMLE question's union of already-extracted subgraphs.
`"2hop"` adds GRAG retrieval and must be treated as a separate experiment.
Retrieval now preserves parallel-edge attributes and trailing isolated nodes.
Embedding tokenization/padding is per microbatch rather than across the entire dataset;
encoder errors are no longer silently converted to empty embeddings.

### What this adaptation establishes (and what it does not)

MedQA-USMLE is a clinical multiple-choice dataset. The
[original MedQA release](https://github.com/jind11/MedQA) includes a four-option version.
This is different from ExplaGraphs support/counter classification and WebQSP answer-entity
generation. Converting biomedical entity/relation names into node/edge text establishes
compatibility with GRAG's input interface, **not demonstrated medical reasoning quality**.

The [GRAG paper](https://arxiv.org/abs/2405.16506) motivates hard and soft graph prompts;
the [QA-GNN paper](https://arxiv.org/abs/2104.06378) describes choice-conditioned joint
reasoning, with main experiments on CommonsenseQA and OpenBookQA, not MedQA-USMLE.
The QA-GNN repository additionally provides a
[MedQA training recipe](https://github.com/michiyasunaga/qagnn/blob/main/run_qagnn__medqa_usmle.sh)
uses SapBERT, 5 GNN layers, 200 hidden dimensions and 15 epochs. Our starting settings
instead preserve the local GRAG backbone:

| Component | Current notebook configuration |
|---|---|
| Graph granularity | One sample per question; union all four upstream choice graphs; `full` by default |
| Optional retrieval | `2hop`: 2-hop ego-graphs, top 20, up to 10 node/edge text entries per ego; not a 20-node cap |
| Text encoder | `sentence-transformers/all-roberta-large-v1`, 1,024 dimensions; batch 16 on one L4, otherwise 8 |
| Graph encoder | GAT, 4 layers, 4 heads, hidden width 1,024, dropout 0; mean pool and trainable projector |
| LLM | Llama-2-7b-chat; 4-bit NF4 with double quantization |
| LoRA | Rank 8, alpha 16, dropout .05, q/v projections; GAT/projector also train |
| Optimizer | AdamW, LR 1e-5, weight decay .05, betas (.9, .95); gradient clipping .1 |
| Schedule | One L4: microbatch 2, accumulation 2, evaluation batch 2; otherwise 1/4/1. Effective batch 4; 1 smoke / 3 full epochs, warmup 1 epoch, seed 3 |
| Text budgets | Graph description prefix 1,536 LLM tokens; generation up to 16 tokens; question/options not deliberately truncated |
| Selection/evaluation | Best validation loss; generated A-D accuracy, macro-F1, invalid counts and confusion matrix on held-out test |

These are **exploratory settings, not MedQA-tuned or paper-reproduction settings**.
`full` means the union of already-extracted upstream subgraphs, not the global biomedical KG.
The adapter discards QA-GNN's question/answer masks and does not add its context nodes or
inverse-relation types. Hard text uses CSV rather than the GRAG paper's hierarchical
serialization. General-purpose SBERT may poorly represent medical terminology and truncates
long embedding queries. No current measurement establishes answer-grounding coverage.
The inherited GAT constructs `GATConv` without `edge_dim`, so supplied relation features
do **not** enter its attention; relation text still enters retrieval and hard prompts.
Changing this would be a separate architecture experiment, not a cosmetic adapter change.

### L4 configuration and choosing full vs 2-hop

Both notebooks detect a single NVIDIA L4 and use a conservative **starting** profile:
training batch **2**, accumulation **2**, evaluation batch **2**, encoder batch **16**.
The effective training batch remains **4**, so the learning rate remains `1e-5`.
The 4-bit LLM uses BF16 compute/non-quantized loading dtype on supported GPUs.
The L4 profile explicitly requests native PyTorch **SDPA** attention, retains QLoRA gradient
checkpointing, and passes `--tf32 True` into the actual training subprocess for FP32
matrix multiplication acceleration. No extra FlashAttention package is needed.
The GNN size, model, number of epochs and text budgets are unchanged.
L4 checkpoints are written every **12 microbatches / 24 examples** by default,
preserving the earlier example-based save cadence.

These settings have **not** been benchmarked on an L4; maximum feasible batch size depends
on the graph and token-length tails. Other GPU layouts keep conservative defaults.
Batch/profile overrides are visible in section 2. If OOM occurs, lower batches explicitly
(e.g. train 1 / accumulation 4 and eval 1) and choose a new run rather than silently
changing an existing experiment. Run names include the GPU profile and train batch/
accumulation; run signatures also guard attention and TF32 changes. Hardware detection
does not imply measured speedup or a VRAM-fit guarantee.

There is **one union graph per question**, not one union across the dataset.
Exact node/edge distributions of the real archive are not available locally.
Notebook section **3** now measures those sizes **before any embedding or retrieval**:
raw input scans all source questions even with `SMOKE_TEST=True`, while a restored
snapshot reports only the cached rows and explicitly labels the smoke limitation.
The scan runs on CPU and still must deserialize one trusted adjacency split at a time.
It preserves the adapter's exact concept/triple deduplication semantics.
It reports min/median/mean/p95/**p99**/max nodes/edges, choice-to-union node duplication
(raw input only), connectivity, description characters and an FP32 graph-tensor estimate.
The estimate includes 1,024-dimensional node, relation and repeated question features,
edge indices, and fallback self-loops; it excludes activations, optimizer state and LLM weights.

Inspect train/validation size tails before continuing to section **3b**. Keep `full`
as the initial baseline if graph and token budgets are manageable; additional retrieval
can remove useful evidence from already-extracted upstream graphs. Do not select solely
from node count: density, description truncation, CPU RAM and measured GPU memory matter.
The current `2hop` implementation concatenates ego-graphs, so overlapping neighborhoods
can **increase** model-input size; it is not a guaranteed size-reduction or fixed-node-budget
mechanism. Compare source vs active statistics and validation results before choosing it.
Change `MEDQA_MODE` in section 2 and rerun sections 2-3 to select a separate preprocessing
profile. Valid raw inputs are reused rather than extracted over a non-empty directory.

Both notebooks now include:

- **Pre-embedding union sizes:** `union-statistics.json` and `union-statistics.csv`,
  including the measured scope and estimated graph-tensor storage.
- **Dataset/graph statistics:** per-split answer balance and train-majority/uniform-random
  references; min/median/mean/p95/max nodes/edges, weak components, isolated nodes, largest
  component fraction, parallel edges, self-loops, relation frequencies and tensor-storage bytes.
- **Overlap diagnostics:** normalized stems and stem-plus-ordered-choice overlap across splits,
  within-split duplicates, and conflicting labels. Reused upstream IDs do not imply leakage.
- **Token statistics:** full selected-profile distributions, retained description fractions,
  LLM context/target overflow, and encoder-query truncation.
- **Readable settings and evaluation tables:** resolved training arguments and confusion matrices.

Reports are saved and, when enabled, backed up to the run's Drive folder as
`dataset-statistics.json`, `graph-statistics.csv`, `token-report.json`, and
`token-statistics.csv`. Statistics scan every selected row, but smoke's first 50 rows per
split are not representative of the full dataset. Source CSV topology is distinguished
from actual model tensors containing synthetic self-loops or repeated retrieval neighborhoods.
Tensor bytes are not peak GPU memory estimates; training materializes split samples in RAM.
Malformed tensors stop explicitly; overlap/connectivity/truncation warnings do not silently
filter official splits. No report certifies medical correctness, supporting-path sufficiency,
entity-linker recall, or absence of LM pretraining contamination.

Recommended evaluation before claiming benefit: compare **question/options only**, **graph
text without GNN**, and **graph text plus GNN** with matched splits, backbone, LoRA settings
and seeds. A no-GNN run with graph descriptions is not a question-only baseline. Use
validation for choices such as retrieval vs full graphs or a biomedical encoder; do not
tune on held-out test. The notebooks do not automatically run this ablation study.

### Running and resuming

1. Use a GPU runtime (T4 or newer) and Internet access. The notebooks install
   [notebook-specific dependencies](notebook/requirements-medqa.txt), retaining platform CUDA
   PyTorch; the root `requirements.txt` is a legacy shell recipe, not a pip requirements file.
   If imported packages were already loaded before installation, restart the runtime first.
2. Accept the gated Llama-2 license. Add `HF_TOKEN` to Kaggle Secrets or Colab Secrets
   and grant notebook access. Do not paste credentials into cells.
3. For Drive backup, add `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`, and
   `GDRIVE_REFRESH_TOKEN` from the same desktop OAuth client with **full Drive offline
   consent**. Existing `drive.file`-only consent is insufficient.
   Create/share writable roots named **GRAG preprocessing backups** and **GRAG downstream**.
   Set their folder/shortcut IDs for shared locations, or leave IDs unset for My Drive
   discovery. Both notebooks use Drive API transfers, not a filesystem mount.
   `USE_DRIVE=False` explicitly runs without remote backups.
4. Run cells in order with `SMOKE_TEST=True`. After a successful smoke run, set it
   to `False` and rerun: full/smoke and retrieval settings have separate cache/run paths.
   Set a stable `RUN_OWNER` to separate collaborators or changed training configurations.

A cache is complete only after `prepared.json` records configuration, source hashes,
split counts, and every required artifact checksum. Directory existence is not enough.
Incomplete/legacy caches stop without deleting or overwriting user data; inspect them
and choose a fresh output directory. Drive snapshots are restored before attempting
a raw download. LLM and encoder revisions are pinned by the generated workflow.
The token preflight checks every selected sample: description truncation is reported,
while question/target/context overflow stops.

Training uses real gradient accumulation (`grad_steps=2` on one L4, otherwise `4`),
including the final partial window. Checkpoints are saved at completed accumulation
boundaries and resume optimizer/RNG state; incompatible optimizer restoration fails
instead of silently starting fresh. A run manifest prevents resuming against changed
data or training settings and supports relocation between Kaggle and Colab.
Timer-based Drive sync works even while the child process is quiet; uploads copy the
atomic checkpoint before transfer and verify Drive MD5/size/parent.
Do not run concurrent writers to one run folder. A hard runtime termination can lose
work since the last completed checkpoint upload.

MedQA checkpoints use short names within each run: **`last.pt`** for the latest resumable
state and **`checkpoint_best.pt`** for the best validation result used in evaluation.
Keep both; they are not duplicate archives. Drive sync includes `.pt` files and updates
each filename in place. The notebooks accept the previous long `.pth` names when restoring
and migrate filename-only changes in `run.json`, while still rejecting changed data/settings.
Local legacy checkpoint files are renamed when restored/loaded. Stop an old training session
before renaming its Drive copies; otherwise its old code can recreate the long filenames.
This filename compatibility does not make v2 caches/checkpoints compatible with v3 data.

For local preprocessing with the official extracted `medqa_usmle/` and `ddb/` folders:

```bash
python -m src.dataset.preprocess.medqa_usmle \
  --medqa_data_dir /path/to/data_preprocessed_biomed \
  --out_dir output/medqa-prepared/local-smoke-full \
  --mode full --limit_per_split 50 --embedding_batch_size 8
python train.py --dataset medqa_usmle --medqa_mode full \
  --medqa_path output/medqa-prepared/local-smoke-full \
  --llm_model_name 7b_chat --llm_frozen False --load_in_4bit True \
  --batch_size 1 --grad_steps 4 --eval_batch_size 1 --num_epochs 1 \
  --resume True --save_every_steps 24 --wandb_mode disabled
```

`--medqa_data_dir` points to the extracted MedQA-USMLE bundle containing `medqa_usmle/`
and `ddb/`. The previous `--qagnn_data_dir` flag remains accepted for compatibility.
The notebooks now call the local ZIP setting `LOCAL_MEDQA_ARCHIVE`; when moving settings
from an older notebook, copy the previous `LOCAL_QAGNN_ARCHIVE` value to that variable.
Existing preprocessing caches, run folders and checkpoints are unchanged.

New caches use **pipeline v3, `compact-fp16` storage**: node/relation features are saved
as FP16, and question features are stored once in `q_embs.pt` and reconstructed as FP32
when loading. FP16 rounding is not lossless; this is a distinct preprocessing profile.
The manifest records both pipeline version and graph storage format, and rejects older
or incompatible caches, including during Drive snapshot restoration.

Readable cache names now look like
`medqa-usmle_v3_compact-fp16_smoke50_union-full_embed-batch16_topk20_hops2_entities10`.
`smoke50` becomes `all-splits` for full data; `union-full`/`union-2hop` identifies the graph
mode. Run names additionally label the training batch and accumulation, e.g.
`_llama2_qlora_seed3_l4_train-batch2_accum2`. These names apply to local paths and Drive
backup names. Old `v2_...` backups and checkpoints remain untouched but are **not reused**
by the new workflow. Rerun from section 2 to build a new cache/run; do not rename old
artifacts into the new paths. Compact storage does not guarantee that the complete
workflow fits Kaggle's disk quota or reduce reconstructed training tensors' RAM/VRAM.

Only load trusted MedQA-USMLE graph pickles from the upstream source and your own trusted checkpoints.
Focused validation: `python -m unittest discover -s tests -p 'test_medqa_workflow.py' -v`.
These tests use synthetic MedQA-USMLE fixtures in the upstream QA-GNN archive format and mocked Drive transfers;
actual authenticated Drive transfers and GPU/hosted training still need a smoke run.


## Acknowledgements

- Thanks to the [gpt-fast](https://github.com/pytorch-labs/gpt-fast) project for its code.
- Thanks to the [G-Retriever](https://github.com/XiaoxinHe/G-Retriever) contributors for their valuable work and open source contributions.

