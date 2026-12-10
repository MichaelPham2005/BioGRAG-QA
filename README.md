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

## QA-GNN MedQA-USMLE on Kaggle / Colab

The `GNN-QA` branch runs **GRAG on QA-GNN's pre-extracted biomedical data**;
it does not reproduce the QA-GNN model or its published accuracy.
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
the notebooks also accept an attached/uploaded official ZIP via `LOCAL_QAGNN_ARCHIVE`.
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

`MEDQA_MODE="full"` preserves the unioned, already-extracted QA-GNN graph.
`"2hop"` adds GRAG retrieval and must be treated as a separate experiment.
Retrieval now preserves parallel-edge attributes and trailing isolated nodes.
Embedding tokenization/padding is per microbatch rather than across the entire dataset;
encoder errors are no longer silently converted to empty embeddings.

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

Training uses real gradient accumulation (`grad_steps=4` by default in the notebooks),
including the final partial window. Checkpoints are saved at completed accumulation
boundaries and resume optimizer/RNG state; incompatible optimizer restoration fails
instead of silently starting fresh. A run manifest prevents resuming against changed
data or training settings and supports relocation between Kaggle and Colab.
Timer-based Drive sync works even while the child process is quiet; uploads copy the
atomic checkpoint before transfer and verify Drive MD5/size/parent.
Do not run concurrent writers to one run folder. A hard runtime termination can lose
work since the last completed checkpoint upload.

For local preprocessing with the official extracted `medqa_usmle/` and `ddb/` folders:

```bash
python -m src.dataset.preprocess.medqa_usmle \
  --qagnn_data_dir /path/to/qagnn/data \
  --out_dir output/medqa-prepared/local-smoke-full \
  --mode full --limit_per_split 50 --embedding_batch_size 8
python train.py --dataset medqa_usmle --medqa_mode full \
  --medqa_path output/medqa-prepared/local-smoke-full \
  --llm_model_name 7b_chat --llm_frozen False --load_in_4bit True \
  --batch_size 1 --grad_steps 4 --eval_batch_size 1 --num_epochs 1 \
  --resume True --save_every_steps 24 --wandb_mode disabled
```

Only load trusted QA-GNN pickles and your own trusted checkpoints.
Focused validation: `python -m unittest discover -s tests -p 'test_medqa_workflow.py' -v`.
These tests use synthetic QA-GNN-format fixtures and mocked Drive transfers;
actual authenticated Drive transfers and GPU/hosted training still need a smoke run.


## Acknowledgements

- Thanks to the [gpt-fast](https://github.com/pytorch-labs/gpt-fast) project for its code.
- Thanks to the [G-Retriever](https://github.com/XiaoxinHe/G-Retriever) contributors for their valuable work and open source contributions.

