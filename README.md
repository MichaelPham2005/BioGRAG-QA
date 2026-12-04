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

### BioGraphletQA-derived MCQ candidate-pool preprocessing (CPU)

Use an isolated Python environment, separate from the legacy training dependencies:

```bash
python -m pip install -r requirements-preprocessing.txt
hf auth login
python -m src.utils.preprocess_biographletqa --build
```

Official Llama-3.1 tokenizer access must be approved for your Hugging Face account.
The build reuses the three checksum-pinned raw releases in `dataset/biographletqa/raw/`
and the pinned official motif catalogue at
`BioGraphletQA/1-kg_processing/graphlet_extraction/graphlets.json`
(or `--motif-catalogue PATH`). It downloads no LLM weights and imports no Torch.
Existing output snapshots are never overwritten.

The output contains canonical MCQs/own-graphlets, local ego membership, provisional
duplicate groups, a lexical review queue, paired BFS/CSV token preflight, tokenizer
assets and checksums. **It is not training-ready:** grouped 3,000-ID sampling/splits
are a separate command below; embeddings, retrieval selections and training remain separate.
There is no Drive upload in this command.

After replacing `SNAPSHOT_ID` with the printed directory name, verify every file:

```bash
python -m src.utils.preprocess_biographletqa --verify dataset/biographletqa/processed/SNAPSHOT_ID
python -m unittest discover -s tests -p 'test_biographletqa_preprocessing.py'
```

#### Approved whole-group sampling and splits

The [review receipt](docs/biographletqa_experiments/grouping_review_decisions.json)
now permits sampling under the reviewed normalized-question policy, conservatively
keeping the uncertain pair together and accepting residual paraphrase risk.
This does not certify semantic separation or graph-answer support.

```bash
python -m src.utils.sample_biographletqa --build \
  --pool dataset/biographletqa/processed/mcq-pool-v1-d1b1828c8a22ff75
python -m src.utils.sample_biographletqa --verify \
  dataset/biographletqa/processed/mcq-3000-v1-c21eb0f069206215
```

The existing verified sample has 3,000 unchanged MCQs, exact 13x104+16x103 motif
quotas, and seed-42 **2,400/300/300** train/validation/test splits. A repeated build
refuses to overwrite it. Split `id` values are original QA IDs, not row numbers.
The portable bundle includes tokenizer assets, QA/graphs, local ego memberships,
review/group constraints, token eligibility, quotas, lineage receipts and checksums.
It is **ready for feature extraction, not training**; no embeddings, ranked selections
or final selected-view caches have been generated. No GPU or new downloads are needed
for this sampling command, and the original pool remains unchanged.

See the [task checklist and execution record](docs/biographletqa_experiments/plan.md)
and [training configuration register](docs/biographletqa_experiments/training_configuration.md).


## Citation
```
@article{hu2024grag,
  title={GRAG: Graph Retrieval-Augmented Generation},
  author={Hu, Yuntong and Lei, Zhihan and Zhang, Zheng and Pan, Bo and Ling, Chen and Zhao, Liang},
  journal={arXiv preprint arXiv:2405.16506},
  year={2024}
}
```


## Acknowledgements

- Thanks to the [gpt-fast](https://github.com/pytorch-labs/gpt-fast) project for its code.
- Thanks to the [G-Retriever](https://github.com/XiaoxinHe/G-Retriever) contributors for their valuable work and open source contributions.

