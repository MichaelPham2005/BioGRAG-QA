# BioGraphletQA -> GRAG: Data Acquisition, Preprocessing, and Grounded Evaluation Plan

**Research date:** 21 November 2026  
**Scope revision:** 26 November 2026; BioGraphletQA-derived MCQ, graph-conditioned QA with retrieval inside each input graphlet

**Working branch:** `GRAG/BioGraphletQA`  
**Inspected GRAG base:** `539deef6b0b13b14bf944e9aa3ac63971ef905f9`  
**Inspected BioGraphletQA code:** `b3d3e3d69787a7e639a0b1453efc6f536cfd488d`  
**Dataset release:** Zenodo v1, DOI `10.5281/zenodo.17381119`

## Executive recommendation

Adapt GRAG through a new, lossless BioGraphletQA dataset adapter and a small set of explicitly tested model/retrieval changes. **Do not rewrite the biomedical facts to fit the assumptions of the existing WebQSP loader.**

**BioGraphletQA is our primary source dataset, not additional training data for MedQA or PubMedQA.** Build a versioned **BioGraphletQA-derived MCQ benchmark** by joining/selecting/filtering existing released records and views. Each input contains the rephrased question, all options **and its own QA record's graphlet**. Retrieve egos inside that graphlet, then supply hard text and a soft graph prompt to GRAG. The selected supervised output is **one option letter only**, not the original explanation. No new QA generation, cross-record graph merging or external benchmark mixing is authorized.

Providing the associated graphlet is legitimate input for this graph-conditioned task, not answer leakage or an oracle-only diagnostic. The question scores candidates **within that input graphlet**; it does not search a union KG or other QA records' graphlets. The previous global-KG adaptation and whole-dataset graphlet fallback are removed.

No complete official three-way split was found in the inspected release/code. Preserve the confirmed seed 42, 3,000 unique QA IDs, motif quotas 13 x 104 + 16 x 103, and train/validation/test targets 2,400/300/300 with at most 60 entries' deviation per split. Grouping feasibility remains pending; Section 7 distinguishes this protocol from the authors' converter experiments.

**Updated model:** `meta-llama/Llama-3.1-8B-Instruct`. Its [official model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md) specifies 128k native context; our chosen **operational total budget is 8192 tokens**, subject to actual GPU training validation. This supersedes the earlier Llama-2/4096 decision, not the historical review prompt. Larger native context does not establish memory fit.

**Authorized preprocessing phase:** process the complete 19,958-row valid MCQ pool on CPU, retaining `support_status=unreviewed`. Incoming two-hop/top-2 egos, disjoint multiplicity and an 8-token generation reserve are approved. The user subsequently approved 3,000-ID sampling under reviewed original/MCQ normalized-question constraints, keeping the uncertain pair together conservatively and accepting residual semantic-paraphrase risk. The [updated task checklist](biographletqa_experiments/plan.md#frozen-3000-id-sampling-execution) records the verified 3,000-ID snapshot and exact 2400/300/300 splits; features/retrieval/training remain later gates. The user will handle subsequent Drive storage; these CPU batches perform no cloud writes.

**CPU phase completed:** the [execution record](biographletqa_experiments/plan.md#current-cpu-execution-record) documents the sealed 67.37 MiB candidate pool, 93,094 local egos, zero token overflows, 10 passing tests and independent full canonical/raw read-back. There are 8 non-singleton provisional groups; semantic grouping remains unverified. No final 3,000-ID dataset, splits, embeddings, learned selections, training or Drive upload was produced.

The most important findings are:

1. **BioGraphletQA is not simply an undirected relation graph.** Its motif enumeration uses an undirected projection, but the inspected exporter obtains labelled edges from a directed `NetworkX DiGraph`. A real release sample contains both directions of some pairs. Preserve the exported directions by default; do not blanket-apply `to_undirected`.
2. **Released supporting documents are answer-conditioned.** BM25 queries concatenate question and answer, and document annotation sees that same QA text. Use them for provenance/support audits, not default KG-RAG context or a leakage-free simulation of question-only retrieval.
3. **The answers are synthetic, not universally verified biomedical ground truth.** The paper reports limited expert validation; its generation stage omits relation types and lets the LLM infer relationships. Existing acceptance labels must not be treated as proof that every clinical claim follows from the supplied graph.
4. **Actual release filenames and schemas differ from the downloaded description.** Use the Zenodo manifest and inspected payloads, not illustrative paths or file extensions.
5. **This branch contains the original main-derived pipeline, not the recent Colab/Kaggle helpers.** It has silent embedding-error fallbacks, name-based identity, unsafe parallel-edge handling, incomplete BFS integration, fixed dimensions, short answer limits, and dataset-specific scoring.
6. **No preprocessing strategy can guarantee zero hallucination from a generative model.** The achievable engineering goals are lossless facts, explicit provenance, leak-resistant evaluation, measured unsupported-claim rates, and abstention when evidence is insufficient. This is research infrastructure, not a clinically validated decision system.

---

## Contents

1. [Evidence basis and unresolved discrepancies](#1-evidence-basis-and-unresolved-discrepancies)
2. [One task, alternative answer formats](#2-one-task-alternative-answer-formats)
3. [Download inventory and storage plan](#3-download-inventory-and-storage-plan)
4. [Directed facts versus undirected graphlet shapes](#4-directed-facts-versus-undirected-graphlet-shapes)
5. [Canonical data contract](#5-canonical-data-contract)
6. [Biomedical terminology and factual-grounding policy](#6-biomedical-terminology-and-factual-grounding-policy)
7. [Splits and contamination controls](#7-splits-and-contamination-controls)
8. [Preprocessing workflow](#8-preprocessing-workflow)
9. [CSV, BFS, and graph soft prompts](#9-csv-bfs-and-graph-soft-prompts)
10. [Embedding, retrieval, and storage equations](#10-embedding-retrieval-and-storage-equations)
11. [Current code limitations and proposed changes](#11-current-code-limitations-and-proposed-changes)
12. [Verified research and adoption decisions](#12-verified-research-and-adoption-decisions)
13. [Evaluation and controlled experiments](#13-evaluation-and-controlled-experiments)
14. [Phased implementation plan and gates](#14-phased-implementation-plan-and-gates)
15. [Open decisions and limitations](#15-open-decisions-and-limitations)
16. [Source register](#16-source-register)

## 1. Evidence basis and unresolved discrepancies

### 1.1 What was actually checked

This report uses four distinct evidence classes:

| Evidence class | What was inspected | What it does not establish |
| --- | --- | --- |
| Local implementation | Current tracked dataset, preprocessing, retrieval, GNN, LLM, training, and evaluation files | What the GRAG authors used for their published experiments |
| Release metadata | Zenodo v1 file names, exact byte sizes, MD5 checksums, license, and publication date | Complete row counts, join coverage, or quality of every row |
| Bounded payload inspection | The first 65,536 bytes of five release files, fetched with HTTP range requests | Corpus-wide distributions or completeness |
| Research sources | BioGraphletQA manuscript and official code; verified conference/proceedings sources and model documentation | Guaranteed gains on this dataset or clinical correctness |

Historical prefix inspection was followed by complete verified downloads of templates and accepted QA; see the [raw verification report](biographletqa_experiments/raw_data_verification.md). The 26 November follow-up authorizes a full released-MCQ and exact-tokenizer audit, not final dataset creation or training. Its [MCQ audit report](biographletqa_experiments/mcq_data_verification.md) distinguishes completed schema/join/capacity checks from tokenizer/support/grouping gates. No full PubMed index, model weights or OREGANO graph was acquired. Existing raw files and the ignored official checkout remain unchanged; no unnecessary redownloads.

The bounded inspections yielded:

| Release file | Observed sample | Confirmed characteristics |
| --- | --- | --- |
| `templates.jsonl` | 87 complete rows in the bounded prefix | Graph fields, original entity IDs, `graphlet_index`, and list-valued `graphlet_text` |
| `filtered_ds.jsonl` | 7 complete rows | Graph fields plus `question`, `answer`, `text`, `json_parsed`, and `filtering_text` |
| `dataset_with_snippets.jsonl` | 3 complete rows | `id`, `query_text`, `bm25`, `processed_documents`, and `processing_status`; no graph or separate question/answer in the first row |
| `20_000_qwen3_MedQA_rephrase.jsonl` | First complete object entry | Top-level object keyed by source ID; `status` and nested `medQA_rephrase` |
| `20_000_qwen3_PubMedQA_rephrase.jsonl` | First complete object entry | Top-level object keyed by source ID; nested `pubmedQA_rephrase` |

These are **historical sample observations**, not full-release audit statistics. Full templates/accepted counts, structural checks and joins are now reported separately; snippets still have only three sampled rows checked.

### 1.2 Direct GRAG trace and corrected interpretation

| Source | What current code does | Consequence for this adaptation |
| --- | --- | --- |
| [WebQSP preprocessing](../src/dataset/preprocess/webqsp.py#L34) | Iterates `dataset[i]['graph']`, writes nodes/edges and tensors separately for every RoG-WebQSP QA record | It does not build one global KG from all records |
| [WebQSP retrieval](../src/dataset/webqsp.py#L66) | Loads graph and question features for the same `index`, calls `retrive_on_graphs`, caches that record's graph/text | Graph-conditioned input and internal retrieval coexist |
| [Candidate scoring](../src/utils/graph_retrieval.py#L224) | One k-hop ego per graph node, mean node/relation features for `augment="none"`, cosine with question, top-k, merge | Use the same stages inside each BioGraphletQA graphlet |
| [ExplaGraphs preprocessing](../src/dataset/preprocess/expla_graphs.py#L47) and [loader](../src/dataset/expla_graphs.py#L20) | Cache/load the complete record graph and CSV; no cosine/top-k retrieval call | Do not claim ExplaGraphs automatically follows WebQSP retrieval |
| [GNN](../src/model/gnn.py#L63) and [GraphLLM](../src/model/graph_llm.py#L111) | Question-feature gating, message passing, mean pooling, projector, soft prefix | Question-conditioned GNN weighting is not cosine/top-k retrieval |

The [local paper](../../../Paper/BioGraphletQA.pdf), Sections 3.2/3.3, and inspected generation/filtering code establish a limitation, not a new retrieval task: generation omits predicates and filtering uses general biomedical knowledge independently of graph context. A graphlet may not support every target claim. That does not require constructing a global KG.

The paper's reduced KG has **41,115 nodes / 129,992 edges**; the audited released-template union has **23,019 IDs / 89,996 directed labelled facts**. These are different objects, not contradictory measurements of the same graph. The historical union-ego maxima (184 nodes / 2,618 facts) and 54.1% zero-fact rate do not describe record-local input graphlets or set this baseline's resource policy.

### 1.3 Important discrepancies to resolve, not silently repair

| Topic | Evidence | Consequence |
| --- | --- | --- |
| KG version | Paper says OREGANO v2.1; official acquisition script requests `Oregano(version="v3")` | Pin the released graphlets first. Do not assume rebuilding from the current script recreates their KG. |
| Hydration dates | Paper says December 2024; official processing README says December 2023 | Record the discrepancy; ask the authors if exact reconstruction is needed. Do not claim freshness. |
| File paths | Description names internal generation paths; Zenodo exposes flat files with different names | Build the download plan from actual release metadata. |
| `graphlet_text` | Description calls it a string; the sample and exporter use a list of strings | Validate its type. Regenerate hard prompts from canonical graph facts, not this display field. |
| Evidence row contents | Narrative suggests enriched QA rows; sampled evidence rows contain IDs and QA-combined query text instead | Join by source `id`; do not assume graph fields are present or split `query_text` to recover question/answer. |
| PubMedQA schema | Generic rephrasing description shows MedQA fields | Use the observed `QUESTION`, `LONG_ANSWER`, `FINAL_ANSWER`, `CONTEXT` schema for that variant. |
| Graph topology | Paper describes undirected motif extraction; exporter restores directed labelled KG edges | Separate structural shape from factual relation direction. |
| Factual grounding | Generation can infer relationships without supplied relation types; filtering checks general LLM knowledge rather than only graph context | Evidence-support review is required before calling targets graph-entailed. |

**Evidence policy:** a paper statement, a repository operation, and an observed payload are different kinds of evidence. Where they disagree, preserve the released records and document uncertainty.

## 2. One task, alternative answer formats

### 2.1 Primary task: graph-conditioned BioGraphletQA

```text
BioGraphletQA question + its own QA record's graphlet
    -> ego candidates inside that graphlet
    -> candidate vectors -> question cosine -> top-k -> disjoint merge
    -> retrieved directed facts/subgraph
    -> CSV or lossless BFS hard prompt + GNN soft prompt
    -> one MCQ option letter (A-E), no generated justification
    -> evaluate on held-out BioGraphletQA IDs
```

Training, validation, and testing all use BioGraphletQA-derived examples. **Do not download or mix original MedQA/PubMedQA QA partitions into training or evaluation.** Their names describe output conventions here, not our benchmark identity.

### 2.2 Answer-format views, not independent research tracks

| BioGraphletQA view | Source | Model-visible fields | Supervised target |
| --- | --- | --- | --- |
| Original open-ended QA | `filtered_ds.jsonl` | Question + retrieved KG context | Original `answer` |
| MedQA-style multiple choice | Released `20_000_qwen3_MedQA_rephrase.jsonl`, joined by original ID | Rephrased question/options + retrieved KG context | Valid `cop` option letter; preserve all supplied options |
| PubMedQA-style decision | Released `20_000_qwen3_PubMedQA_rephrase.jsonl`, joined by original ID | Rephrased `QUESTION` + retrieved KG context | Valid `FINAL_ANSWER`: yes/no/maybe |
| WebQSP-style entity/list answer | No separate BioGraphletQA release of this format was found | Question + retrieved KG context | Only use source-supported, separately validated entity/list targets; never guess them from prose |

The user selected the released MCQ view for the initial pilot, with option-letter-only supervision. Join it to accepted QA and templates by source ID; keep original questions/answers for provenance/support audits, not generator inputs. Released yes/no/maybe remains an alternative, not a simultaneous track or mixed label space. Dataset naming must identify the derivative snapshot, source release and transformation/filter policy; it is not an official BioGraphletQA partition.

Short-output tasks suit the current experiment's optimization/evaluation goals, but GRAG is not architecturally limited to labels. ExplaGraphs outputs support/counter; WebQSP uses supplied answer strings, often entity names, without enforced graph-node extraction. The 512-token text and 32-token answer caps are code defaults. Original QA's alleged dataset-wide 4096-token incompatibility is an observation to test, not a measured conclusion; audit-only reasoning/snippets should not be counted as input.

Question type (for example, mechanism, entity identification, or yes/no decision) is **metadata for stratification and error analysis**, not a separate dataset. Such annotations must be derived/validated; they are not assumed to exist in the release.

The rephrased questions may change wording or required evidence. Audit their support before assuming the original graphlet fully answers them. Do not include generated `CONTEXT`, `LONG_ANSWER`, reasoning, or similar-example fields in the default KG-only input.

The official MCQ and yes/no/maybe generation scripts use snippets and biomedical knowledge, so source-ID joins alone do not certify graph answerability. MCQ options also add input tokens despite reducing output tokens. Validate five distinct nonempty options, one valid `cop` and explicit support status. Filter, do not invent a repair for malformed/multi-answer targets. Deterministic display/label normalization is permitted with provenance, not question rewriting or inferred target conversion.

### 2.3 Record-local retrieval and target exclusion

Normalize every QA/graphlet separately, retaining stable KG IDs, predicates, directions, and provenance. Shared feature storage is permitted; shared entity IDs must **not** connect graphs from different QA records. There is no dataset-wide candidate pool.

Inference receives `(question, graphlet)`. Source IDs identify and load the associated input graphlet; they are not relevance labels or numerical model features. Neither answer, generation/filtering reasoning, target-derived Answer Node annotations, nor answer-selected snippets may affect candidate membership, vectors, scores, roots or selection.

Use `k_hop=2`, `augment="none"` and the baseline encoder. Public WebQSP's executable example uses `topk=20`; the approved graphlet preprocessing setting is `topk_ego=2`. Record train/validation coverage and actual context fit; any later change is a versioned common intervention, not an independent track adjustment. Use `effective_topk=min(topk_ego, candidate_count)` with cosine ordering and stable center-ID ties in fresh and cached paths. The existing fresh path retains original node order when all candidates fit, whereas the cached path calls unclamped `torch.topk`; both need the same declared future selection contract.

Keep the baseline disjoint merge: overlapping egos may repeat the same stable entity/fact in separate tensor occurrences. Do not change dedup/merge code or adopt entity-union merging in this task. A single ego lies within a 3-5-node graphlet, but the concatenated tensor can exceed five nodes; it cannot introduce entities from another record. Measure retained source-fact coverage and occurrence counts rather than assuming small graphs imply useless retrieval or sufficient evidence.

### 2.4 Excluded scope

- Augmenting original MedQA/PubMedQA training sets or reproducing BioLinkBERT augmentation experiments.
- Evaluating on external MedQA/PubMedQA/WebQSP test sets.
- Re-generating QA/options/yes-no targets when a usable released view already exists.
- Building a full PubMed document-RAG system, rebuilding the complete OREGANO KG, or adding unrelated architectures in the first implementation.

Released documents remain useful for factual-support audits, but answer-conditioned snippets are not the default inference context.

## 3. Download inventory and storage plan

### 3.1 Verified Zenodo filenames

Source: [release API](https://zenodo.org/api/records/17381119). Sizes are exact bytes, with rounded GiB for planning. Checksums below are the release's MD5 integrity values, not a substitute for locally recorded SHA-256 provenance.

| File | Bytes | GiB | Priority and use |
| --- | ---: | ---: | --- |
| `filtered_ds.jsonl` | 974,793,273 | 0.908 | **Required** for accepted open-ended QA; sampled rows already include graph structure |
| `data_descriptor.md` | 10,129 | <0.001 | **Required metadata**; already downloaded locally as the dataset README |
| `templates.jsonl` | 200,785,508 | 0.187 | **Already verified**; source graphlet/QA join and provenance audit, not a global retrieval corpus |
| `dataset_with_snippets.jsonl` | 3,065,046,620 | 2.855 | Factual-support audit only; not default model context or a question-only retrieval corpus |
| `20_000_qwen3_MedQA_rephrase.jsonl` | 221,576,076 | 0.206 | Selected and downloaded for the full MCQ schema/join/capacity audit; see the audit report |
| `20_000_qwen3_PubMedQA_rephrase.jsonl` | 268,096,247 | 0.250 | Download only if selecting the BioGraphletQA yes/no/maybe view |
| `hydrate_names.zip` | 267,672,947 | 0.249 | Optional identifier/provenance investigation or KG rebuilding; inspect archive contents before use |
| `cleaned_dataset.jsonl` | 1,314,051,160 | 1.224 | Optional generation/filtering analysis; do not mix unaccepted rows into training |
| `rejected_ds.jsonl` | 1,026,840,862 | 0.956 | Optional quality-audit material; not validated negative answers |
| `bm25_qa_data.jsonl` | 2,613,947,027 | 2.434 | Optional original candidate-document audit; largely redundant if enriched rows are sufficient |

**Recommended first bundle:** accepted QA + templates + descriptor = **1,175,588,910 bytes** before processing.  
**First bundle plus supporting snippets:** **4,240,635,530 bytes**.  
These totals exclude extraction, indexes, embeddings, caches, model weights, checkpoints, and raw OREGANO/PubMed.

Do not download everything by default.

### 3.2 Integrity manifest

Use `https://zenodo.org/records/17381119/files/<filename>?download=1` with the exact names above.

| File | Published MD5 |
| --- | --- |
| `filtered_ds.jsonl` | `8308bbf1f24fae96909a7a63ad7a9158` |
| `data_descriptor.md` | `6dbfb7029af9c52b3a9083e3a223a49a` |
| `templates.jsonl` | `360a97031b24d32c4a325f0114b0387d` |
| `dataset_with_snippets.jsonl` | `449a6ce3b1ce90b9d9b261e96fed7088` |
| `20_000_qwen3_MedQA_rephrase.jsonl` | `ad393a8bffd17160e7358af619c490cb` |
| `20_000_qwen3_PubMedQA_rephrase.jsonl` | `6285ea4586e444162fef871742b60af9` |
| `hydrate_names.zip` | `f7c0aa8ddc54ab0de1c78c3f23443b0d` |
| `cleaned_dataset.jsonl` | `0d51edc62dd1dc03c7bf468e4b673e1f` |
| `rejected_ds.jsonl` | `16470fcdb4c0e3212cd77990405bcdff` |
| `bm25_qa_data.jsonl` | `c4f398c4cf5b9c482851d22b2aad020a` |

Reuse the verified templates, accepted QA and descriptor. A future integrity checker records URL, release DOI/version, exact size, published checksum, local SHA-256 and completion; reacquisition requires a documented integrity reason. Resume only verified partial transfers; never mark an incomplete file ready.

### 3.3 Resources that are not initial requirements

- **Full OREGANO:** not needed for retrieval inside released record-local graphlets. Rebuilding the source KG is outside the initial path; the script's version conflicts with the paper.
- **graph-tool:** necessary for reproducing motif enumeration, not for consuming released templates/QA. Use PyG/NetworkX for adaptation and validation.
- **Full PubMed index:** outside the KG-only experiment. Supporting-document audits do not require building a new document-RAG benchmark.
- **UMLS/SNOMED/DrugBank/etc.:** do not automatically download all hydration sources. Existing released names are the baseline. Additional terminology mapping must respect each resource's actual access and redistribution terms.
- **New generation LLMs:** not required. Re-running generation or rephrasing introduces a new dataset version and a new factual-validation burden.

### 3.4 Licensing

The Zenodo release declares **CC BY 4.0**. The BioGraphletQA code has an **MIT** license. Preserve attribution and keep data licenses distinct from code licenses.

The manuscript and processing README describe licensing checks for hydration, but that is not blanket authorization to redistribute every upstream ontology, synonym table, or PubMed abstract. Review current source terms and permitted uses before acquiring or publishing derivative resources. Publisher full text is not implied by access to PubMed metadata.

## 4. Directed facts versus undirected graphlet shapes

### 4.1 Evidence-based conclusion

The official [graphlet extraction script][S4] performs these separate operations:

1. Creates `KG = nx.DiGraph()` from source/target/type rows.
2. Builds `G = gt.Graph(directed=False)` for motif enumeration.
3. Removes parallel edges in that **undirected structural projection**.
4. Finds undirected graphlet shapes.
5. Uses `KG.subgraph(graphlet_vertex_list)` to export actual `edges` and `edge_labels`.

Therefore:

$$
G_{\mathrm{shape}} = U(G_{\mathrm{facts}})
$$

Here $U$ is a structural undirected projection; it is **not an assertion that every biological relation is symmetric**.

The first inspected released template has:

```text
nodes[0] = EFFECT:46
nodes[1] = COMPOUND:78
nodes[2] = COMPOUND:669
nodes[3] = COMPOUND:8321

2 -> 0 : has_effect
2 -> 1 : increase_efficacy
3 -> 0 : has_effect
3 -> 1 : increase_efficacy
1 -> 0 : increase_effect
1 -> 2 : increase_efficacy
1 -> 3 : increase_efficacy
```

This is a transcription of a release sample, **not a medically verified causal interpretation**. Preserve those predicates; do not paraphrase them into clinical conclusions.

The presence of both `1 -> 2` and `2 -> 1` does not authorize adding reverse edges for every other predicate.

### 4.2 Recommended graph representations

Maintain three explicit layers:

| Layer | Purpose | Direction policy |
| --- | --- | --- |
| Fact graph | Authoritative released triples and provenance | Preserve source orientation and relation labels |
| Traversal graph | BFS, connectivity, motif-shape validation | May use weak/undirected adjacency; never change fact semantics |
| Message-passing graph | Computational GNN edges | Directed baseline; explicit, separately tagged reverse-context edges only in an ablation |

For a **verified symmetric relation**, an undirected fact may be represented by two computational arcs sharing one fact ID:

$$
E_{\mathrm{message}}(u,r,v)=\{(u,r,v),(v,r,u)\}
$$

For a directed predicate, a reverse message arc is **not** a reverse biological fact. If needed computationally, distinguish it:

```text
fact:                u --r--> v
optional message:    v --inverse_message_of(r)--> u
synthetic_reverse:   true
source_fact_id:       unchanged
```

Do not print that synthetic reverse as evidence, and do not let it double the fact count or retrieval pooling weight.

**Decision:** preserve exported directions now. Resolve relation symmetry through documented source semantics, not relation spelling, LLM intuition, or endpoint types alone.

### 4.3 Parallel-edge caution

`nx.DiGraph` cannot hold multiple different edge records for the same ordered endpoint pair; repeated `add_edge` calls can overwrite attributes. Thus the public exporter may already have lost parallel-relation information upstream.

Our adapter must preserve every edge occurrence **that exists in the release**. It cannot recover missing upstream facts by guessing. Recovering them from raw OREGANO is a separately versioned, expanded-KG experiment, not a silent repair of BioGraphletQA v1.

## 5. Canonical data contract

### 5.1 Identity and joins

Use:

```text
sample key = (release DOI/version, variant, original QA id)
entity key = original OREGANO node ID
fact key   = (sample key, source edge position)
```

`graphlet_id` identifies a **shape**, not a unique example. `graphlet_index` is auxiliary extraction metadata. Preserve both but do not substitute either for the QA ID.

Accepted IDs are sparse after filtering: the first accepted sample inspected has `id=2`. If contiguous tensor indices are needed, create an explicit `row_index -> source_id` mapping. Never join files by row position.

### 5.2 Proposed normalized record

This is an illustrative proposed adapter schema, not a transcription of source record 2 or an existing file:

```json
{
  "source_id": 2,
  "variant": "open_qa",
  "release_doi": "10.5281/zenodo.17381119",
  "question": "<unchanged source question>",
  "target": "<unchanged accepted answer>",
  "graphlet_shape_id": "<source graphlet_id>",
  "nodes": [
    {
      "local_id": 0,
      "kg_id": "<original OREGANO id>",
      "display_name": "<source name, case preserved>",
      "entity_type": "<source type or documented ID-prefix mapping>",
      "aliases": [],
      "name_provenance": "BioGraphletQA-v1",
      "name_status": "source_provided"
    },
    {
      "local_id": 1,
      "kg_id": "<second original OREGANO id>",
      "display_name": "<second source name>",
      "entity_type": "<second source type>",
      "aliases": [],
      "name_provenance": "BioGraphletQA-v1",
      "name_status": "source_provided"
    },
    {
      "local_id": 2,
      "kg_id": "<third original OREGANO id>",
      "display_name": "<third source name>",
      "entity_type": "<third source type>",
      "aliases": [],
      "name_provenance": "BioGraphletQA-v1",
      "name_status": "source_provided"
    }
  ],
  "facts": [
    {
      "fact_id": "<sample-scoped source edge position>",
      "src": 0,
      "dst": 1,
      "relation": "<unchanged edge label>",
      "orientation": "source_order_preserved",
      "provenance": "<release file hash plus source record/edge index>"
    },
    {
      "fact_id": "<second sample-scoped source edge position>",
      "src": 1,
      "dst": 2,
      "relation": "<second unchanged edge label>",
      "orientation": "source_order_preserved",
      "provenance": "<release file hash plus second source edge index>"
    }
  ],
  "documents": [],
  "quality_annotations": {},
  "audit_only": {}
}
```

`orientation` records the adapter's treatment, not an independently verified ontology assertion. Store `relation_semantics_status` separately when mappings are verified or unresolved.

### 5.3 Model-visible versus audit-only fields

| Field | Model-input policy |
| --- | --- |
| Original `question` | Allowed |
| Associated input graphlet's names/IDs and source facts | Allowed graph-conditioned input; internal retrieval selects occurrences from this graphlet only; types require source or documented prefix provenance |
| Accepted `answer` | Supervised target only; never retrieval-query input |
| Raw generation `text` | Audit only; may contain the answer and reasoning |
| Target-derived Answer Node annotations | Audit/evaluation only; never retrieval, root or candidate-selection input |
| `filtering_text` | Audit only; contains judge answers and validity reasoning |
| `query_text` | Audit only; combines question and answer |
| Published `relevant` flags and snippets | Factual-support audit only; excluded from default KG-RAG inputs |
| Rephrasing `qa`, `reasoning`, `*_similar` | Audit only; no prompt injection into evaluation |
| MedQA question/options | Selected MCQ task input; preserve all five options; `cop` is target only, reasoning remains audit-only |
| PubMedQA `QUESTION` | Allowed; `FINAL_ANSWER` is target |
| PubMedQA `CONTEXT`, `LONG_ANSWER` | Audit only in the decision-format run; do not supply generated answer-bearing context |

### 5.4 Tensor view for GRAG

The existing sample contract can remain:

```text
sample = {id, question, label, graph, desc}
graph.x             : [N, d_text]
graph.edge_index    : [2, E_message], integer
graph.edge_attr     : [E_message, d_relation]
graph.question_node : [N, d_query_aligned]
graph.question_edge : [E_message, d_query_aligned]
```

Keep provenance outside the GNN tensors but attached to sample/fact IDs. If node, relation, and query encoders use different widths/spaces, align them explicitly; matching array dimensions alone does not make representations comparable.

No `support/counter` conversion is appropriate for open biomedical QA. `label` is only the existing loader's target-field name, not a mandate to change task semantics.

## 6. Biomedical terminology and factual-grounding policy

### 6.1 Identity before string normalization

- Preserve original OREGANO IDs, original names, capitalization, and relation labels.
- Names are attributes, not identity keys. Different genes, proteins, chemical forms, or entity classes may share a display name.
- Keep gene/protein distinction, species, isoforms, chemical stereochemistry, salt forms, charges, negation, units, and dose/context qualifiers when supplied by evidence.
- Do not strip punctuation globally: `IL-6`, charged species, and hyphenated chemical names can change meaning.
- Treat underscore-to-space replacement as a reversible **display alias**, not a change to the original value.
- Use explicit missing-name status and a curated lookup or quarantine. Never ask an LLM to invent an entity name.
- Source-defined prefixes can help label type, but namespaced internal identifiers are not automatically globally resolvable ontology accessions.

### 6.2 Optional entity linking

Start with source IDs; add name-to-concept linking only where needed:

1. Extract/link mentions from the **question only** at inference.
2. Retrieve candidates using approved synonym dictionaries or SapBERT-style representations.
3. Apply type, species, and context constraints where supported.
4. Calibrate an acceptance threshold on development annotations.
5. Retain multiple candidates or NIL when ambiguous; do not silently force the nearest match.

Answer entities may be linked for training annotations or evaluation, but not used to select inference evidence.

### 6.3 Grounding is stronger than graph connectivity

A path through a KG does not by itself entail a clinical mechanism or intervention:

```text
associated_with != causes
has_effect      != treats
co-occurrence   != validated therapeutic recommendation
```

The BioGraphletQA manuscript explicitly says generation omitted relation types and allowed inferred relationships; it also says filtering assessed validity from general LLM knowledge independently of graph context. Consequently, accepted targets can require facts beyond their release graphlet.

For each retained QA pair, assign a review status:

| Status | Meaning | Recommended use |
| --- | --- | --- |
| `graph_supported` | Target claims supported by verified interpretation of supplied facts | Clean graph-grounded subset |
| `document_supported` | Additional target claims supported by checked source spans | Audit bucket: medically supported does not mean answerable from the retrieved KG |
| `partially_supported` | Some target claims lack available support | Audit bucket; not automatically a clean target |
| `contradicted` | Source evidence contradicts a material target claim | Quarantine |
| `unverified` | Support has not been assessed | Explicitly report; do not call expert-verified |

These statuses are proposed review outcomes, not values already present in the dataset.

### 6.4 Document and snippet validation

For each snippet, preserve PMID, source title/abstract, document checksum, source snapshot/date, and exact character offsets. Verify that the snippet is present in its associated source text. A PMID pointing to an article does not prove that a generated snippet or answer is faithful.

Allow only documented formatting normalization for span matching; preserve the original span. If a quote cannot be matched, quarantine that evidence item instead of fuzzy-rewriting it into a plausible quote.

An extractive span check verifies copying, not entailment. Negated findings, species differences, observational designs, and conflicting publications still need semantic review.

LLM/NLI screens can prioritize review but must not be the sole authority for biomedical truth. Do not interpret `relevant=true` or `json_parsed=true` as scientific validation.

### 6.5 Limits of the published expert validation

The paper reports 106 annotated pairs, with one expert and 10 skipped pairs from an initially selected 116. The official overview reports 78 accepted and 28 rejected reviewed pairs.

The total 106 is about **0.0884% of the 119,856 accepted-row count**, but it includes rejected examples and is **not** a clean accepted-set coverage estimate. A sampled expert study does not certify all remaining answers. Report the paper's scope accurately.

For our pilot, sample across shape, entity/relation type, answer length, evidence availability, and high-risk clinical assertions. Use a qualified reviewer, record uncertainty, and seek a second reviewer for material disagreements. The exact review budget is a project decision, not a published requirement.

## 7. Splits and contamination controls

### 7.1 Does BioGraphletQA already provide train/validation/test?

**No complete reusable three-way split was found for the released BioGraphletQA QA views at the inspected version.**

- The Zenodo release lists the QA/template/rephrasing/evidence files, not separate train/validation/test files or ID manifests.
- The official [rephrasing README][S17] says converter notebooks prepare experimental splits, but that does not establish a released BioGraphletQA benchmark partition.
- In `4_pubmedqa_converter.ipynb`, cell 5 reads a converted synthetic file and writes its last 1,000 rows to `eval_synth_1000.json`. Although it sets `random.seed(42)`, that cell does not shuffle before slicing.
- `2_medqa_converter.ipynb`, cell 6 contains a similar PubMedQA-named slice. A generated ID prefixed `dev-` elsewhere in that notebook is not itself a train/validation/test assignment.
- These experiment-specific conversion/augmentation operations are not a complete grouped train/validation/test protocol for our KG-RAG task.

This finding is bounded to the pinned repository and release, not a claim that no other author-provided split exists elsewhere. Do not reuse those last-1,000 slices or external benchmark partitions as our split.

### 7.2 Proposed seeded BioGraphletQA split

**Confirmed protocol:** seed **42**, exactly 3,000 unique schema/join/token-eligible MCQ IDs, 13 motifs with 104 and 16 with 103 examples; train/validation/test targets **2,400/300/300**, each within **60 entries**, total exactly 3,000. All motifs appear in each split and duplicate groups stay intact. This is our derivative protocol, not an official split.

1. Audit successful MCQ variants and accepted/template joins; enforce option/label schema, explicit support policy and conservative paired **8192-token eligibility before final sampling**. Record rejection reasons and motif/option-position distributions. Raw accepted motif capacity is not post-filter MCQ capacity.
2. Build a common source-ID manifest before training any format. Original/rephrased views of the same ID always inherit the same assignment.
3. Consume the explicitly approved reviewed normalized-question grouping policy. Seven pairs are marked keep-together; the eighth remains uncertain and is kept conservatively. Store decisions, approval and remaining paraphrase-risk disclosure, not only a seed. This is not semantic-paraphrase certification and does not alter graph dedup/merge.
4. For graph fingerprints, sort KG node IDs and directed `(source KG ID, predicate, target KG ID)` facts with multiplicity preserved. Include isolated nodes; ignore local node order and display names.
5. Use deterministic seed-42 priorities and joint whole-group quota/split allocation. The 13 remainder motifs are selected by seeded shuffle, not outcomes. Check feasibility; greedy failure alone is not proof of impossibility.
6. Record actual counts, deviations from target ratios, shape/type/label distributions, source hashes, seed, grouping code version, and explicit train/validation/test source IDs.
7. For a rephrased subset, filter the common manifest to valid available IDs; do not resplit it independently. Report the resulting ratios/class balance rather than pretending every view retains exactly 80/10/10.

Whole groups and missing variants can prevent exact ratios. Inspect giant groups and class coverage before freezing the manifest; report or revise the proposal explicitly if unusable. A seed alone does not prevent duplicate leakage or make input-order-dependent splits reproducible.

Preselection token fit uses the exact pinned Llama-3.1 tokenizer/chat template, full rephrased question plus all options and instruction, disjoint selected-ego occurrences in both views, soft-prefix position and output/turn-end reserve. Before embeddings, enumerate possible local top-k/root arrangements or use a proven conservative bound. This is ranking-independent eligibility, not answer-driven retrieval; recheck actual views after cached selection. Never replace final test IDs due to later overflow. The later CPU-SAMPLE-002 implementation has now frozen the final IDs/splits: all 29 motifs per split, no whole-group crossings, exact quotas, and source-order-independent replay. Its paired maximum allowance is 1551 positions, with the agreed 8192 ceiling unchanged.

Validation selects checkpoints, thresholds, and retrieval settings. Test IDs remain held out until final evaluation. One training seed, **3**, is used across all tracks; do not report across-seed variance.

The 29 shape IDs are not duplicate groups. Do not put all examples of one shape in one split by default. Question type, graphlet shape, and target class are distribution/error-analysis metadata; do not stratify every format independently and break shared source-ID membership.

**Scope of the split:** QA-group-disjoint, graph-conditioned input. Shared entities/facts across records may remain; disclose measured overlap without joining graphlets. Do not call it fact-disjoint or question-only retrieval.

### 7.3 Answer-conditioned retrieval leakage

The published retrieval pipeline computes:

$$
q_{\mathrm{published}} = q \mathbin{\Vert} a
$$

The deployable retrieval query must instead be:

$$
q_{\mathrm{inference}} = q
$$

Deleting the `query_text` field **does not remove the selection bias** from documents already chosen using the answer. Annotation/snippet selection also saw the QA pair.

For internal graphlet retrieval, derive query vectors from the question only and candidate vectors from that input graphlet's node/relation text. Do not substitute answer-conditioned documents for these inputs.

Released document evidence is used for target-support audits only, with verified source spans. It is not default generator/retriever context. Removing the concatenated QA field does not undo answer-conditioned document selection.

### 7.4 Rephrased-view contamination

Rephrasing used similar examples from external datasets during the authors' generation process. We are not evaluating those external datasets or augmenting their training partitions. Nevertheless, inspect retained rephrased views for copied exemplars, answer-bearing contexts, and overlap with other BioGraphletQA views; disclose inherited generation/pretraining contamination.

Do not input `medQA_similar`, `pubmedqa_similar`, original QA concatenations, or generated reasoning at evaluation. Keep the rephrased and original views of the same QA in the same split.

Pretraining contamination of the selected LLM/BioLinkBERT/PubMed encoders cannot be ruled out solely by changing the supervised split; disclose available training-corpus/version information.

## 8. Preprocessing workflow

### Stage A: Immutable acquisition and format audit

- Reuse the verified raw bundle; download only an explicitly selected optional resource or replace a file with a documented integrity failure.
- Verify release sizes/checksums and compute SHA-256.
- Keep raw files immutable; write derived artifacts elsewhere.
- Stream JSONL. For rephrased files, detect the observed top-level object and iterate its entries with a streaming JSON parser.
- Never assume `.jsonl` means one object per line.
- Count records, parse failures, source-ID uniqueness, missing fields, and joins.
- Reconcile advertised counts only after a full audit.

The published counts reconcile arithmetically:

$$
119856 + 127416 + 17101 = 264373
$$

The manuscript's initial cleaning counts also reconcile:

$$
269574 - 543 - 4658 = 264373
$$

Arithmetic agreement is not proof of file completeness.

### Stage B: Schema and fact validation

For each graph:

$$
|nodes| = |node\_names| = num\_nodes,\qquad
|edges| = |edge\_labels|
$$

Every endpoint must satisfy:

$$
0 \leq u,v < num\_nodes
$$

Validate integer endpoints, unique KG IDs within a graphlet, nonempty predicate strings, declared 3-5-node range, and weak connectivity. Validate shape on the undirected simple projection, not by counting directed edges alone.

Preserve reciprocal relations and repeated fact occurrences. Report exact duplicates separately; do not change dedup/merge or silently remove multiplicity in either text view.

Do not apply WebQSP's endpoint-pair duplicate-removal routine.

### Stage C: Normalize representation, not knowledge

- Map sparse QA IDs to internal row indices explicitly.
- Preserve original KG IDs as node identity.
- Preserve original name and optional display alias separately.
- Create source-scoped fact IDs and attach relation/provenance metadata.
- Join documents/templates/rephrased variants by ID, validating graph agreement where both carry graph fields.
- Keep unmatched rows in a visible audit report; do not silently drop them.
- Join/filter existing views of the same QA only; no question/options regeneration or cross-record fact combination. Save source hashes, transformation version and rejection ledger.

### Stage D: Budget eligibility, then groups and splits

Perform paired conservative 8192-token eligibility before final seed-42 grouped sampling, using exact Llama-3.1 chat tokenization. Freeze source hashes, eligibility policy, group/split IDs and own-graphlet membership. Grouping verification has its own pending plan. Later actual views must validate the bound; they cannot silently alter held-out membership.

### Stage E: Encode and cache record-local features

- Embed unique entity-text versions and unique relation-text versions once.
- Embed questions separately, without their answers.
- Include model commit, tokenizer, pooling, normalization, text template, and transform version in cache keys.
- Tokenize in batches before GPU execution; do not tokenize the whole collection at once.
- Record input truncation and embedding failures explicitly.
- Cache shared vectors plus graph index arrays rather than repeated feature copies per QA.

### Stage F: Retrieve internally and freeze common selections

Create two-hop ego candidates within each record's graphlet; score baseline candidate means against question features, select cosine top-k, and keep the declared disjoint merge. Cache ordered centers, scores, source-fact and tensor-occurrence maps. Clamp effective top-k identically on cached/fresh paths. Cache identities include graphlet hash, encoder revision, flow, score/tie policy, top-k and multiplicity. There is no cross-record retrieval.

### Stage G: Produce independent BFS/CSV views and integrate lazily

Both view commands consume the same frozen selections and occurrence ledger. No paraphrased claims, inferred predicates, per-view selection or serializer deduplication. Legacy text-only node/edge filtering can disagree with GNN evidence; require a shared correctness gate that serializes all selected occurrences in both views or blocks the comparison, without changing merge.

Load one sample/batch at a time; reconstruct only the selected graph view. Preserve the existing model sample contract while adding provenance/evaluation metadata.

### Stage H: Grounding checks and pilot

Run a stratified pilot before full embedding/training. Verify graph/text round-trip fidelity, target support classifications, span integrity, and native context limits. Unsupported targets remain visible in their audit bucket.

## 9. CSV, BFS, and graph soft prompts

### 9.1 Clean text-view comparison

Use the same node/fact set for both representations:

```text
same internally retrieved fact occurrences
    |-- CSV records --------------------> LLM text-token embeddings
    |-- BFS tree + non-tree facts -------> LLM text-token embeddings
    `-- GNN + pooling + projector ------> graph soft token
```

BFS changes organization, not the truth of predicates. It does not make an answer correct or transform an undirected motif into causal reasoning.

### 9.2 Required BFS behavior

1. Choose a root from selected centers/question-only information, or a deterministic occurrence-ID root. Stable KG IDs do not identify duplicate tensor occurrences uniquely.
2. Traverse weak adjacency to expose incoming and outgoing connectivity.
3. Build a BFS spanning forest where necessary.
4. Serialize the tree in **preorder**, with stable indentation and IDs.
5. Print original fact direction explicitly, including when a tree child is an incoming neighbor.
6. Append every non-tree fact, including cycles, reciprocal/parallel relations, and self-loops.
7. Verify that decoding yields exactly the selected nodes/facts/multiplicity, including separate copies in disjoint egos. Do not collapse them by KG ID.

Do not select the root from the gold answer. For multiple plausible roots, use a declared deterministic policy or a separately tested multi-root view.

Example syntax, using placeholders rather than asserted clinical facts:

```text
[ROOT] n0 "Source entity name"
  [fact-3] --"source_predicate"--> n1 "Source entity name"
  [fact-7] <--"different_source_predicate"-- n2 "Source entity name"

Additional original facts:
[fact-9] n1 --"source_predicate"--> n2
```

The reverse arrow in an incoming branch means `n2 -> n0`; it does not invert the predicate.

### 9.3 Fix rather than directly reuse the current helper

The current [BFS helper](../src/utils/text_graph.py#L36) relabels extracted nodes but initializes traversal with the original `node_id`. It also treats endpoint pairs as unique edge keys and collects only visited outgoing connections within the hop cutoff. Those choices can misidentify roots or lose relations/components.

Do not enable it unchanged for a biomedical preservation contract. Add focused tests for nonzero roots, incoming-only neighborhoods, reciprocal pairs, parallel predicates, cycles, self-loops, disconnected input, and deterministic ordering.

### 9.4 What the soft prompt does not preserve automatically

The current graph representation is mean-pooled into one vector. That is a learned compression, not a reversible encoding of every biomedical fact. Hard prompts and external evidence IDs remain necessary for inspection and citations.

## 10. Embedding, retrieval, and storage equations

The equations in this section are either descriptions of the current approach or **proposed engineering objectives**. They are not claimed published improvements on BioGraphletQA.

### 10.1 Text embeddings and separate roles

The current sentence encoder uses masked mean pooling followed by normalization:

$$
z(t)=\frac{\sum_i m_i h_i(t)}{\sum_i m_i},
\qquad
\hat z(t)=\frac{z(t)}{\lVert z(t)\rVert_2}
$$

Biomedical entity linking and GNN graph/query features need not use the same encoder:

| Role | Initial choice | Candidate improvement | Caveat |
| --- | --- | --- | --- |
| Reproduction-compatible graph features | Existing RoBERTa sentence encoder | Biomedical encoder with validated pooling | Width and semantic-space changes require new caches/training |
| Name/concept linking | IDs and curated aliases | SapBERT | Not a generic long-passage retriever |
| Biomedical graph features | Existing graph-feature baseline | BioLinkBERT-based features with validated pooling | Encoder-only model; new vector space requires compatible caches and training, not external QA augmentation |

Inspect actual `hidden_size` and pooling conventions. A new 768-dimensional model, for example, need not be projected to 1024 merely to preserve a hard-coded constant: configure compatible GNN dimensions and remove fixed reshapes.

### 10.2 Graph retrieval score and counting policy

A simple candidate score for a graphlet is:

$$
s(q,g)=\cos\left(z_q,\frac{\sum_{v\in V_g}z_v+\sum_{f\in F_g}z_f}
{|V_g|+|F_g|}\right)
$$

$F_g$ counts original facts, not synthetic reverse message arcs. Count policy matters: doubling relation rows without changing node counts alters the pooled representation even if each reverse arc repeats the same vector.

Use this score only for ego candidates inside the associated input graphlet. Baseline `get_triplets` averages node features and available relation-feature rows; edge-free egos use their node mean. Keep the counting policy explicit. No lexical/global-corpus fallback is part of the three tracks.

### 10.3 Relation-aware message passing: retained research hypothesis

The current GAT lacks configured relation dimensions. The following is retained research context, not an additional approved track or baseline prerequisite:

$$
a_{uv}=\operatorname{softmax}_{u\in\mathcal N(v)}
\left(\phi(W_h h_u,W_h h_v,W_e e_{uv},r_{uv})\right)
$$

$$
h'_v=\sum_{u\in\mathcal N(v)}
a_{uv}\,\psi(h_u,e_{uv},r_{uv})
$$

$r_{uv}$ distinguishes relation type and, if used, computational inverse-message status. Start with properly configured `GATConv(edge_dim=...)` or a relation-aware convolution rather than designing an unnecessarily complex architecture.

Any future architecture intervention needs separate approval and isolation from the encoder comparisons. A runtime compatibility repair must be disclosed and shared by both baselines. More parameters do not guarantee more factual accuracy.

### 10.4 Native context versus operational budget

For every training or generation input:

$$
L_{\mathrm{special}}+L_q+L_{\mathrm{options}}+
L_{\mathrm{graphtext}}+L_{\mathrm{soft}}+
L_{\mathrm{output\ reserve}}+L_{\mathrm{turn-end}}
\leq B_{\mathrm{run}}\leq C_{\mathrm{native}}
$$

For `meta-llama/Llama-3.1-8B-Instruct`, the model card reports **128k native context**; freeze **8192** as the operational training/inference total cap. Do not automatically use 128k, alter RoPE, or infer GPU fit from model context. Both baselines share the cap, formatting and short-output reserve. Any cap change invalidates token eligibility and requires paired revalidation.

Official tokenizer/config access now succeeds at revision `0e9e39f249a16976918f6564b8830bc894c89659`: the configuration confirms 131,072 native positions, hidden size 4,096 and 8 KV heads. A-E each encode as one token; `<|eot_id|>` adds one token. See the [reference token audit](biographletqa_experiments/mcq_data_verification.md#5-exact-tokenizer-gate-and-complete-budget) for the distinction between measured reference prompts and future production-serializer eligibility.

Record two distinct truncation reports:

1. Sentence-encoder inputs: names, aliases, relation descriptions, questions.
2. LLM inputs and targets: graph text, questions/options, answers.

The source's original explanations are not safely represented by an assumed 32-token target. The selected derivative instead supervises an unchanged MCQ's correct **option letter only**. Measure tokenized letters/assistant end tokens; proposed generation reserve is 8 tokens, subject to exact verification. Do not include `reasoning`, original concatenated QA or snippets in the input/target. Strictly parse one letter; short output does not remove the need to reason internally.

Before final 3,000-ID selection, enforce a conservative bound covering possible local ego selections/root overhead and both serializers. Count exact chat/input tokens (instruction/question/options/graph), graph soft-prefix positions, and complete letter/turn-end or generation reserve separately for train/inference; use the maximum across BFS/CSV. Recheck actual internally retrieved views after selection. No dedup/per-view top-k hack or silent truncation. Overflows reject records before splits or block an invalid later bound; report length-selection bias.

Current GraphLLM hardcodes Llama-2 `<s>[INST]`/`[/INST]`/`</s>` and does not register the new checkpoint. Future shared integration needs pinned Llama-3.1 chat formatting, assistant/end-of-turn and padding handling, an explicit graph-prefix placement/mask test, configured model path and fresh checkpoints. Projector output width follows actual LLM `hidden_size`; a 4096-dimensional layer is not a 4096-token context window.

### 10.5 Lossless shared storage

If $N_{\mathrm{ID}}$ distinct entity-text versions and $N_{\mathrm{rel}}$ relation-text versions are cached at width $d$ with $b$ bytes per value:

$$
M_{\mathrm{features}}\approx
(N_{\mathrm{ID}}+N_{\mathrm{rel}}+N_{\mathrm{QA}})\,d\,b
$$

Store graph membership/edge arrays and provenance separately. Do not count unique display names as unique entity IDs.

For **119,856** question vectors at width **1024** in float32, the question-vector component alone would be **490,930,176 bytes**, conditional on retaining every accepted example. This excludes graph vectors, document vectors, indexes, Python overhead, and training activations.

This is a size calculation, not a measured full-dataset memory requirement.

### 10.6 Feature swap versus retrieval swap

Track 3 has two separately named interventions. A fixed-retrieval feature swap preserves baseline centers and all evidence/multiplicity, rebuilding only downstream graph/query features and compatible GNN/projector, then retraining LoRA. A retrieval-encoder swap rebuilds question/candidate vectors and selections inside each input graphlet; raw IDs/splits and candidate definitions stay fixed. Report changed evidence. BioLinkBERT/SapBERT suitability is a hypothesis, not a guaranteed improvement. Do not combine model changes and attribute the total result to an encoder.

### 10.7 Main retrieval contract

$$
G_{\mathrm{ret}}(q,G_i)=
\operatorname{DisjointMerge}\left(
\operatorname{TopK}_{g\in\mathcal C(G_i)}s(q,g)
\right)
$$

$\mathcal C(G_i)$ contains only two-hop egos from QA record $i$'s input graphlet. Shared cached entity features do not create graph edges or permit selecting another record. Freeze incoming/source-to-target PyG flow explicitly against the pinned version, induced directed facts, center ordering and `augment="none"`. Keep original disjoint merge and occurrence maps; deduplication is outside this task.

Keep complete selected candidates in the pilot when they fit; choose retrieval limits using validation data and context budgets. Count unique source facts separately from repeated message-passing occurrences. Store retrieved candidate/fact IDs so missing-evidence errors can be distinguished from generation errors.

### 10.8 Execution-platform and multi-GPU considerations

If the chosen target remains Kaggle with two T4 GPUs:

- Parse, join, validate, and split on CPU before starting GPU workers.
- Partition unique embedding keys deterministically across the two workers; each loads one encoder on one GPU and writes a separate shard. Validate the merged key coverage and checksums before exposing the cache.
- Keep every QA graph intact; these graphlets do not need intra-graph partitioning.
- Reuse the platform's installed environment where compatible, recording exact versions rather than assuming it matches the authors' stack.
- Two GPU memory pools are not one automatically shared pool. `device_map="auto"` is model dispatch, not proof of distributed training or correct gradient accumulation.
- Measure the selected backbone/quantization, sequence lengths, activations, and optimizer memory in a pilot. Do not promise an 8B training configuration fits without that test.

The current GraphLLM initialization contains fixed four-device memory settings. Replace those assumptions with the measured target configuration before notebook work. Embedding parallelism and multi-GPU LLM training are distinct tasks; the initial pilot can use one GPU if it fits.

The [training configuration register](biographletqa_experiments/training_configuration.md) records the user's previous WebQSP settings (10 epochs, patience 4, 512-token graph cap, 64-token output cap, 1024-position total) separately from the proposed MCQ/QLoRA profile. The reported approximately 6.5/15 GB per GPU is not a verified peak for the new model. Retain the 8192 ceiling without padding short rows to it. Proposed two-worker DDP uses microbatch 1 and accumulation 2 for global effective batch 4; a single-worker diagnostic uses accumulation 4. Each DDP replica must fit its own T4. Record per-device peaks after optimizer-state allocation, validation and generation, with a proposed minimum 2 GiB free headroom; training fit remains unverified.

## 11. Current code limitations and proposed changes

These findings apply to **this main-derived branch**. The recent notebook helpers from the previous branch are absent and should not be presumed available.

| Limitation | Source anchor | Biomedical consequence | Proposed minimal change |
| --- | --- | --- | --- |
| Only two dataset registrations | [dataset registry](../src/dataset/__init__.py#L1) | New schema cannot be loaded directly | Add a dedicated BioGraphletQA loader; do not imitate WebQSP answer semantics |
| Node identity based on lowercased names | [WebQSP preprocessing](../src/dataset/preprocess/webqsp.py#L34), [ExplaGraphs textualization](../src/dataset/preprocess/expla_graphs.py#L19) | Can conflate distinct biomedical entities | Dedicated adapter keys by KG ID and keeps original names/display aliases |
| All repeated endpoint pairs removed | [duplicate-edge filter](../src/dataset/preprocess/webqsp.py#L17) | Different biomedical predicates between the same pair can disappear | Do not reuse this filter in the new adapter; do not edit dedup code in this task |
| Edge matching uses endpoint lookup | [retrieval](../src/utils/graph_retrieval.py#L154) | Parallel relation attributes can be misaligned | Select edges by original edge masks/IDs, not `list.index((src,dst))` |
| General encoder, unpinned revision | [encoder](../src/utils/lm_modeling.py#L10) | Biomedical ambiguity and irreproducible vector cache | Pin model revision; benchmark role-specific biomedical alternatives |
| Broad embedding exception returns an empty `(0,1024)` zero tensor | [embedding function](../src/utils/lm_modeling.py#L115) | Failed medical evidence can be mistaken for an empty feature set | Raise contextual errors and report/quarantine failed rows |
| Embedding tokenizer processes the full list before batching | [embedding function](../src/utils/lm_modeling.py#L115) | Large dataset can consume excessive host memory | Tokenize per batch; bound worker memory |
| Sentence model loaded during module import | [retrieval initialization](../src/utils/graph_retrieval.py#L10) | Importing dataset registry can load weights even before a task is selected | Move model initialization into explicit preprocessing operations |
| Fixed 1024 relation reshapes | [triplet pooling](../src/utils/graph_retrieval.py#L23) | Alternative biomedical encoder widths break retrieval | Derive dimensions; validate compatible encoder spaces |
| Disjoint concatenation of overlapping egos | [merge function](../src/utils/graph_retrieval.py#L110) | Repeated entities/facts can receive multiplicity-biased weighting | Preserve baseline multiplicity and distinguish KG IDs from tensor occurrences; dedup/merge changes are deferred |
| Cached top-k lacks fresh-path cardinality guard | [retrieval](../src/utils/graph_retrieval.py#L238) | `topk` larger than 3-5 candidates can fail on cache replay | Plan identical effective-top-k, ordering and tie rules in both paths |
| Top-k CSV text selection separate from graph features | [text selection](../src/utils/graph_retrieval.py#L184) | LLM text can omit facts present in the soft graph view | Matched full-fact hard prompts and explicit budget policies |
| Hierarchical helper imported but not used in active retrieval | [CSV construction](../src/utils/graph_retrieval.py#L207) | CSV is not the paper's hierarchical textualization | Deterministic tested BFS view with all non-tree facts |
| BFS local/global root mismatch and endpoint-keyed relations | [hard prompt](../src/utils/text_graph.py#L36) | Wrong root, missing predicates, or incorrect hierarchy | Correct local mapping and edge identity; direction-aware forest and round-trip tests |
| GAT constructed without `edge_dim` | [GAT construction](../src/model/gnn.py#L23) | Edge-aware attention is not explicitly configured; runtime handling depends on the PyG version | Validate actual runtime; disclose shared compatibility repairs, defer architectural upgrades |
| In-place feature scaling | [GAT forward](../src/model/gnn.py#L63) | Reused batches can be mutated | Non-mutating transformations or clone at an explicit boundary |
| Named Euclidean distance is elementwise `sqrt((x-y)^2)` | [distance functions](../src/model/gnn.py#L54) | It equals absolute coordinate differences, not a scalar Euclidean norm; the operator comparison can be misleading | Preserve the reproduction baseline but document it; test any corrected distance as a separate change |
| Fixed projector output width 4096 | [projector](../src/model/graph_llm.py#L85) | Other LLM hidden sizes cannot be substituted safely | Derive final dimension from the actual LLM configuration |
| Llama-2-only model mapping and hardcoded chat delimiters | [model registry](../src/model/__init__.py#L12), [prompt tokens](../src/model/graph_llm.py#L14) | Model-name substitution alone does not integrate Llama-3.1 instruct formatting | Plan registration, pinned chat/end-token/padding tests and fresh checkpoints |
| Fixed four-device memory configuration | [LLM initialization](../src/model/graph_llm.py#L30) | Portability and dual-GPU resource fit are not established | Configure actual devices and validate memory/training placement |
| Silent graph/batch-count break | [input loop](../src/model/graph_llm.py#L145) | Samples can be skipped instead of failing an invariant | Require one graph token per sample; explicit error on mismatch |
| Default graph text 512 and answer 32 tokens | [defaults](../src/utils/config.py#L34), [input slicing](../src/model/graph_llm.py#L145) | Long targets and evidence can be cut silently | Separate measured budgets and zero-silent-truncation checks |
| All split samples materialized before loaders | [training setup](../train.py#L34) | Large tensor collections are expanded in RAM | Lazy dataset subsets and bounded batches |
| `grad_steps` is not actual gradient accumulation | [training loop](../train.py#L71) | Effective training batch differs from intended configuration | Zero once per group, scale losses, step once per group; validate remainder behavior |
| Dataset-specific substring metrics | [evaluation](../src/utils/evaluate.py#L47) | Cannot establish biomedical correctness; punctuation stripping loses distinctions | New task-specific entity/claim/evidence evaluation |
| Original checkpoint handling lacks full artifact/source signatures | [checkpoint utilities](../src/utils/ckpt.py#L17) | Wrong data/text view can be resumed without explicit identity | Bind source hashes, split manifests, model revision, graph/text policy, and code |
| Standalone inference does not reload a trained checkpoint | [inference entry point](../inference.py#L35) | Newly initialized graph/projector/LoRA could be scored instead of a trained track | Require explicit signature-checked restore of that track before test |
| Dependency file is installation commands | [requirements](../requirements.txt) | Not a standard reproducible pip manifest; environment portability unclear | Record a tested environment after choosing execution platform; do not blindly run it as pip requirements |

The GAT observation is about its configured architecture, not a claim that relation labels never reach the model: hard-prompt text can still contain them. Test the chosen PyG version explicitly during implementation.

### 11.1 Proposed code boundary

**New files, proposed only:**

- `src/dataset/preprocess/biographletqa.py`: format ingestion, canonicalization, integrity reports, artifacts/splits.
- `src/dataset/biographletqa.py`: lazy sample loading and source IDs/provenance.

**Directly dependent changes:**

- [dataset registry](../src/dataset/__init__.py): register the new loader.
- [retrieval utilities](../src/utils/graph_retrieval.py): lazy encoder creation, width/edge occurrence handling, effective-top-k and record-local caches; preserve merge semantics.
- [text serialization](../src/utils/text_graph.py): lossless biomedical-safe serialization without generated relations.
- [GNN](../src/model/gnn.py): compatible feature dimensions and non-mutating weighting; no unapproved baseline architecture change.
- [GraphLLM](../src/model/graph_llm.py): dynamic projector, explicit context/batch invariants.
- [evaluation](../src/utils/evaluate.py): BioGraphletQA task-specific scorer.
- [training](../train.py): lazy loading and correct accumulation before scaling experiments.
- [inference](../inference.py): explicit restoration of the trained, signature-matched track checkpoint.

Do not port every old notebook helper or perform a wholesale rewrite. Reuse proven mechanisms selectively after checking their dependencies and preserving source attribution. New notebook/deployment work can follow after the artifact and model contracts are verified.

### 11.2 Change data or change code?

| Mismatch | Change representation/data adapter? | Change core code? | Decision |
| --- | --- | --- | --- |
| JSONL/object versus TSV | Yes, parse into a versioned canonical record | Loader registration | Adapt format without altering scientific content |
| Sparse IDs | Explicit index mapping | Loader metadata | Keep source IDs |
| Directed export/undirected shapes | Keep separate graph views | Traversal/message policy | Never erase direction for convenience |
| New embedding width | New vector cache | GNN/retrieval/projector dimensions | Change dimensions, not source terminology |
| Long biomedical targets | Preserve original target | Budget/inference handling | Do not shorten answers to mimic classification |
| Missing provenance | Preserve unknown status | Evidence checks and abstention evaluation | Do not invent citations |
| Answer-conditioned documents | Mark their origin | Exclude from default inference input | Audit support without relabelling them as question-only retrieval |
| Unsupported target assertions | Audit/quarantine, retaining originals | Grounded subset/evaluation | Do not silently edit targets into plausible answers |

## 12. Verified research and adoption decisions

The papers below are retained because they directly inform the scoped KG-RAG implementation, biomedical features/linking, or evaluation. **Venue and track are reported rather than assigning an unverified blanket "A*" ranking.** This is a targeted selection, not an exhaustive survey of all 2026 literature or a plan to implement every architecture.

| Method | Verified publication/status | Relevance | Adoption recommendation and limitation |
| --- | --- | --- | --- |
| BioGraphletQA | ECIR 2026, DOI and author manuscript [S2] | Dataset construction, associated input graphlets, answer-conditioned evidence, expert-study scope | Use released accepted rows; do not equate synthetic filtering with factual certification |
| GRAG | Findings of NAACL 2025 [S8] | Dual hard/soft graph prompting and subgraph retrieval | Target framework; paper, public code, and actual experiment remain distinct |
| G-Retriever | NeurIPS 2024 main proceedings [S9] | Textual-graph QA baseline and graph/text integration | Useful comparative baseline; no established biomedical validity from that publication |
| SapBERT | NAACL 2021 main proceedings [S12] | Biomedical synonym/entity representations using UMLS self-alignment | Strong linking candidate; ambiguous mentions and coverage still need constraints/NIL |
| LinkBERT / BioLinkBERT | ACL 2022 main proceedings [S13] | Document-link-aware pretraining, biomedical understanding | Encoder/reader experiment; not a drop-in generative LLM or trained dense retriever by default |
| ALCE | EMNLP 2023 main proceedings [S15] | Citation correctness/completeness evaluation | Adapt evidence-attribution concepts; generic automatic entailment metrics need biomedical calibration |
| QA test-train overlap study | EACL 2021 proceedings [S16] | Demonstrates importance of duplicate/paraphrase overlap auditing | Supports overlap-aware evaluation, not a biomedical-specific leakage-rate claim |

### 12.1 Priorities

**Adopt first:** immutable provenance, correct IDs/directions, lossless parsing, leak-resistant splits, zero silent failures, task-specific metrics.

**Compare next:** matched CSV/BFS on retrieved facts, relation-aware GAT, general versus biomedical graph embeddings.

**Excluded from this revision:** union-KG construction, whole-dataset graphlet retrieval, dedup/merge changes, learned retrieval objectives, and additional experimental tracks. Retrieval inside each associated graphlet remains a baseline requirement.

Do not start by adding LLM-generated relation descriptions, path augmentation, or synonym edges to the authoritative graph. These are hypothesis/index layers and require separate provenance and validation.

### 12.2 Potential improvements: hypotheses, not established results

1. **ID-aware shared entity caching:** reduces repeated storage without merging medically distinct entities.
2. **Type-aware biomedical linking:** may improve query seeds; evaluate ambiguity and NIL handling.
3. **Relation-aware graph encoding:** may help when predicates distinguish otherwise similar graphlets; validate via edge-label sensitivity.
4. **Question-rooted, lossless BFS hard prompts:** may make connectivity easier to follow; compare with identical CSV facts under matched budgets.
5. **Record-local graph retrieval with traceable fact occurrences:** makes selection, coverage and missing-evidence errors measurable.
6. **Claim-level support review and abstention:** makes errors inspectable; output formatting alone cannot guarantee truth.

A publishable improvement would need a controlled experiment and a failure analysis. None of these is claimed to recover the earlier GRAG score gaps or improve BioGraphletQA by a particular percentage.

## 13. Evaluation and controlled experiments

### 13.1 Main metrics by task

| Task | Primary measurements | Secondary diagnostics |
| --- | --- | --- |
| Open QA | Expert/verified-claim correctness, support coverage, entity-specific correctness | Token F1/ROUGE as descriptive overlap only |
| Selected BioGraphletQA-derived MCQ | Exact option-letter accuracy over all frozen IDs; invalid outputs count incorrect | Option-position/motif distributions, graph-support coverage and blinded audits |
| BioGraphletQA yes/no/maybe view | Exact decision accuracy and macro-F1 | Invalid labels, class coverage, KG-support review |
| Validated entity/list view, if created | ID/approved-alias precision, recall, F1 | Missing/extra entities; no automatic conversion from long answers |
| Graph retrieval | Retained input-graphlet source-fact coverage under local ego selection | Reviewed required-fact recall, entity coverage, redundant occurrences, latency |
| Grounded generation | Claim support, citation correctness/completeness, unsupported material claims | Contradictions, negation/species/dose errors, abstentions |

All answer metrics are computed on BioGraphletQA, not external benchmarks. Input-graphlet coverage is not answer-evidence sufficiency: required-fact recall needs separate reviewed annotations, used only for evaluation, never retrieval. Keep unique source-fact coverage and repeated occurrence counts separate.

For the MCQ pilot, accept only a single A-E letter under declared whitespace/case normalization; do not search explanations for a favorable letter. Entity/alias F1 is not a primary requirement for label-only output. Source-ID/alias linking can diagnose option content, but never replace exact option accuracy or prove biomedical correctness.

### 13.2 Grounding and abstention equations

For generated claims $C(\hat a)$:

$$
\operatorname{SupportPrecision}=
\frac{|\{c\in C(\hat a):c\text{ has verified supporting evidence}\}|}
{|C(\hat a)|}
$$

Citation correctness asks whether cited evidence supports the claim; citation completeness asks whether material claims have adequate citations. Report both and separately assess factual correctness.

For a confidence-based answer/abstain rule:

$$
\operatorname{Coverage}=
\frac{N_{\mathrm{answered}}}{N_{\mathrm{eligible}}},
\qquad
\operatorname{Risk}=
\frac{N_{\mathrm{incorrect\ answered}}}{N_{\mathrm{answered}}}
$$

Report risk versus coverage and the number of unsupported answers. Abstaining on everything must not look like perfect QA performance. Define empty-denominator cases explicitly rather than silently assigning a success score.

### 13.3 Three tracks and controlled interventions

Keep release, grouped split, answer format, Llama revision, seed 3 and training budgets fixed:

| Track | Retrieval/evidence | Hard context | Trainable path |
| --- | --- | --- | --- |
| 1: GRAG BFS | Baseline two-hop egos within own graphlet, cosine top-k, disjoint merge | Lossless BFS forest + all non-tree fact occurrences | Question-conditioned GNN -> mean pool -> projector; LLM LoRA/QLoRA |
| 2: GRAG CSV | Exactly Track 1 centers, order, evidence/multiplicity, tensors/features | Lossless CSV only replaces BFS serialization | Same configuration, fresh independent checkpoint |
| 3: feature swap | Fixed baseline retrieval/evidence | Fixed chosen view, with paired view comparisons when declared | New compatible features/GNN/projector; retrain LoRA |
| 3: retrieval swap | New query/candidate vectors and selection inside the same input graphlet | Rebuilt views from new shared evidence | Keep downstream baseline features/config unless separately declared |

The two Track 3 interventions are not extra task settings or simultaneous changes. Biomedical encoders are candidates for evaluation. No frozen-LLM run replaces a main trainable-LoRA track. Select configurations/checkpoints on validation only; one training seed does not support across-seed robustness claims.

### 13.4 Required invariance tests

- CSV and BFS decode to the identical source fact multiset.
- Reordering source rows does not break ID joins.
- Equal names with distinct KG IDs remain distinct nodes.
- Incoming, reciprocal, parallel, cycle, and self edges are preserved.
- Synthetic reverse message arcs never appear as source facts/citations.
- Mutating the gold answer or judge reasoning does not alter an inference query/index/context selection.
- Graphlet/source-ID loading supplies the legitimate record-local input, but numeric IDs are not model features; retrieval never leaves that graphlet.
- Target-derived Answer Node annotations and answer-selected snippets cannot affect roots, candidate membership or scores.
- Fresh and cached retrieval produce identical ordered selections with effective top-k bounded by actual candidate count.
- Original and rephrased views inherit the same split; invalid/missing variants never trigger a resplit.
- Corrupt/missing files, failed embeddings, invalid shapes, and unresolved critical names fail explicitly.
- Target/context overflow is reported before full training.
- A graph tensor is not mutated by repeated forward passes.
- One graph token corresponds to each batch example.
- Checkpoint restore refuses changed source hashes, split IDs, graph policy, encoder, or hard prompt.

## 14. Phased implementation plan and gates

The 26 November follow-up now authorizes implementation/execution of the CPU MCQ candidate-pool phase, in addition to the earlier audits. Existing raw mutation, final grouping/splits, feature/model weights, embeddings, training, Drive writes, commits and pushes are not part of this phase. The [execution checklist](biographletqa_experiments/plan.md) and YAML mappings are authoritative for completed versus pending task IDs; downstream artifacts below remain planned unless explicitly recorded as generated.

### Phase 0: Freeze the experiment definition

**Actions**

- Freeze BioGraphletQA-derived MCQ with internal retrieval, all options in hard input and letter-only supervision.
- Record release DOI, local base commit, official source commit, model revision, target format, and fact direction policy.
- Record each MCQ's associated graphlet, source/transform identity, seed-42 quotas/split bands, seed-3 training and Llama-3.1-8B-Instruct operational 8192 budget.
- Decide whether the initial evaluation uses all accepted synthetic targets or an independently reviewed grounded subset; report both scopes if available.

**Gate:** no training until task and model-visible fields are explicit.

### Phase 1: Reuse and validate the immutable initial bundle

**Actions**

- Reuse verified accepted rows, descriptor and templates for graphlet joins/provenance. Add only an approved optional answer view.
- Verify byte sizes/checksums; run full parse/schema/count/ID validation.
- Inspect actual hydration archive contents only if additional naming provenance is needed.
- Produce row-level quarantine reasons and aggregate audit results.

**Deliverables:** immutable raw manifest, schema audit, ID/join audit, graph topology audit.

**Gate:** all retained records have valid source identities and aligned endpoints/labels; errors are visible, not converted into zero vectors or dropped without accounting.

### Phase 2: Canonicalize and freeze splits

**Actions**

- Add the versioned adapter and sparse-ID mapping.
- Preserve source names/IDs/types/predicates/direction and audit-only text separately.
- Audit MCQ schema/joins/support status and paired conservative token eligibility first; consume verified duplicate groups, check post-filter quota/split feasibility, then freeze manifests. No graph merge/dedup change.
- Preserve all valid supplied options for the multiple-choice view and validate correct-letter mapping. Do not blindly reuse converters that remove options or lose source IDs.

**Deliverables:** canonical records, source-fact IDs, group/split manifests.

**Gate:** no QA variant or exact graph-fact duplicate crosses the declared grouped split; remaining overlap is quantified.

### Phase 3: Build record-local candidates and features

**Actions**

- Freeze two-hop ego definitions inside each associated graphlet without answer/reasoning/target annotations.
- Cache baseline node/relation/query features and candidate means with pinned revisions and occurrence maps.
- Verify finite vectors, local endpoint/feature alignment, incoming flow and induced directed facts.
- Measure local resources without using historical union-ego statistics.

**Deliverables:** planned per-record candidate manifests and versioned feature caches.

**Gate:** no cross-record candidates or mixed feature spaces; zero silent embedding errors/truncation.

### Phase 4: Freeze retrieval and independent hard views

**Actions**

- Score local candidate means against question features; apply the same effective top-k/order/tie contract on fresh and cached paths.
- Preserve disjoint merge, map every tensor occurrence to source IDs/facts, and cache common selections.
- Build independent BFS/CSV commands, caches and manifests over identical selected occurrences; verify both decoders.
- Gate hard-text versus GNN evidence equality despite original text-only filtering.
- Measure both actual Llama tokenizer budgets, including special tokens, question, soft prefix, complete targets/EOS or generation reserve.

**Deliverables:** planned shared selections, independent text views, coverage/round-trip/token reports.

**Gate:** identical BFS/CSV occurrence signatures and tensors; zero unexplained fact loss/overflow; retrieval remains inside each input graphlet. Resolve overflow via an approved common validation configuration, not deduplication or silent text slicing.

### Phase 5: Run a stratified grounding pilot

**Actions**

- Review representative targets/evidence with a qualified domain reviewer.
- Separate graph-supported, document-supported, unverified, partial, and contradicted cases.
- Validate shared lazy model loading, accumulation, non-mutating tensors, masks and checkpoint signatures.
- Run both main graph-conditioned tracks with internal retrieval and trainable LoRA/GNN/projector.
- Measure actual GPU forward/backward memory and adapter/graph gradients; no implicit QLoRA support is assumed from the current FP16 loader.

**Deliverables:** reviewed pilot, initial metrics, error taxonomy, compute measurements.

**Gate:** unsupported clinical/mechanistic assertions are not disguised as verified targets; pilot errors determine whether to scale, revise, or restrict the task.

### Phase 6: Validate paired tracks and isolated enhancements

**Actions**

- Select candidate counts, context limits, and model checkpoints using the frozen validation split only.
- Measure retrieval reference-fact coverage and answer metrics separately on the selected BioGraphletQA format.
- Compare identical retrieved fact occurrences under CSV/BFS with fresh separate checkpoints.
- If needed, use released supporting documents for factual audits only; do not add them to default model context.
- Check that answer/reasoning/target annotations cannot change inference evidence for fixed question/graphlet input.
- Separate fixed-retrieval feature swaps from local retrieval-encoder swaps, keeping raw/split IDs fixed.

**Deliverables:** planned record-local selections, validation metrics, isolated-intervention ledger and frozen final-run configuration.

**Gate:** legitimate input graphlet is retained; no target-conditioned or cross-record retrieval. Report selection coverage separately from scientific evidence sufficiency.

### Phase 7: Train and test BioGraphletQA

**Actions**

- Train the 3,000-ID pilot only after gates pass; use seed 3, reporting no across-seed variance.
- Evaluate the held-out BioGraphletQA test IDs once configuration is frozen; report the selected answer format and actual retained counts.
- If comparing released format views, use their shared source-ID test intersection for paired comparisons, and report each full-view result separately.
- Preserve a separate artifact/run ID for every source, encoder, direction, text-view, and evidence-policy change.

**Gate:** every MCQ output receives exact scoring or explicit failure status (failures count incorrect); validation-calibrated evidence-bounded support review precedes separate blinded test audit. No test tuning. Drive requires immutable snapshot/read-back and fresh restore. No external dataset augmentation or original MedQA/PubMedQA evaluation.

## 15. Open decisions and limitations

### 15.1 Questions that require a full audit or author clarification

1. Which exact OREGANO release produced the distributed templates: paper v2.1 or the public script's v3?
2. Which hydration snapshots and dates correspond to the release?
3. Are complete original KG edge IDs/provenance available beyond the simplified exported predicates?
4. Normalized-question/paraphrase groups and support gaps remain unverified. Full structural/name/join checks passed; no exact graph duplicates were found under the audited signature.
5. What is the complete join coverage between accepted IDs and evidence IDs, and how are failures represented?
6. Can original source spans validate every purported snippet?
7. Which released answer-format view will be used first, and how many successful, graph-linked examples does it retain?
8. Are the confirmed seed-42 quotas and split bands jointly feasible after the separate grouping verification?
9. Which entities/predicates have documented symmetric semantics?
10. Which exact Llama-3.1/encoder/review revisions, quantization/placement and 8192-token GPU fit pass? MCQ letter-only output and trainable LoRA are chosen, but exact tokenizer eligibility and runtime support remain gates.

### 15.2 What this report does not prove

- It does not independently validate the clinical correctness of the release answers.
- It does not certify the paper's KG freshness or every underlying license.
- It does not establish corpus-wide quality from bounded prefix samples.
- It does not prove that BFS, biomedical embeddings, or graph-aware retrieval improve accuracy.
- It does not guarantee no hallucinations, no pretraining contamination, or clinical safety.
- It does not assume repository code matches either paper's published run.

**Go/no-go recommendation:** the documentation now defines BioGraphletQA-only graph-conditioned QA with internal ego/cosine/top-k retrieval. Future execution depends on grouping, local selection/feature, paired text, LoRA-gradient, context, GPU and evaluation gates. Do not build a union KG, retrieve across QA graphlets or modify dedup/merge. No external QA augmentation, full PubMed index or OREGANO regeneration is required.

## 16. Source register

### Dataset and source graph

[S1]: https://zenodo.org/records/17381119
[S2]: https://arxiv.org/html/2604.26048v1
[S3]: https://github.com/ieeta-pt/BioGraphletQA/tree/b3d3e3d69787a7e639a0b1453efc6f536cfd488d
[S4]: https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/1-kg_processing/graphlet_extraction/graphlet_extraction.py
[S5]: https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/1-kg_processing/readme.md
[S6]: https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/5_retrieval/1_relevant_documents.py
[S7]: https://doi.org/10.1038/s41597-023-02757-0
[S8]: https://aclanthology.org/2025.findings-naacl.232/
[S9]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/efaf1c9726648c8ba363a5c927440529-Abstract-Conference.html
[S12]: https://aclanthology.org/2021.naacl-main.334/
[S13]: https://aclanthology.org/2022.acl-long.551/
[S15]: https://aclanthology.org/2023.emnlp-main.398/
[S16]: https://aclanthology.org/2021.eacl-main.86/
[S17]: https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/6_rephrasing/readme.md

- **[S1]** [BioGraphletQA dataset, Zenodo v1][S1]; [machine-readable release metadata](https://zenodo.org/api/records/17381119). Published 17 October 2025; CC BY 4.0.
- **[S2]** [BioGraphletQA author manuscript][S2], Richard A. A. Jonker, Barbara Maria Ribeiro de Abreu Martins, Sergio Matos; [ECIR 2026 publication DOI](https://doi.org/10.1007/978-3-032-21321-1_62). Venue confirmed by author arXiv metadata and Crossref. The publisher page was inaccessible during this investigation.
- **[S3]** [Official BioGraphletQA code at the inspected commit][S3]; [code license](https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/LICENSE).
- **[S4]** [Directed KG / undirected motif / directed edge export implementation][S4].
- **[S5]** [Hydration, degree reduction, and graphlet processing README][S5]; [acquisition script](https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/0-kg_aquisition/1_kg_download.py).
- **[S6]** [Answer-conditioned evidence annotation implementation][S6]; [rephrasing documentation](https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/6_rephrasing/readme.md).
- **[S7]** [The OREGANO knowledge graph for computational drug repurposing][S7], Scientific Data, 2023. DOI/title verified through Crossref and the BioGraphletQA bibliography; publisher full text was inaccessible. This report does not infer detailed source licenses from that metadata.
- **[S17]** [Official rephrasing/conversion documentation][S17]; [MedQA-style converter source](https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/6_rephrasing/2_medqa_converter.ipynb), cells 0 and 6; [PubMedQA-style converter source](https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/6_rephrasing/4_pubmedqa_converter.ipynb), cell 5. Notebook code inspected without executing it; these operations do not establish an official released three-way partition.

### Methods and evaluation

- **[S8]** [GRAG: Graph Retrieval-Augmented Generation][S8], Findings of NAACL 2025.
- **[S9]** [G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering][S9], NeurIPS 2024 main proceedings.
- **[S12]** [SapBERT: Self-Alignment Pretraining for Biomedical Entity Representations][S12], NAACL 2021; [released model documentation](https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext).
- **[S13]** [LinkBERT: Pretraining Language Models with Document Links][S13], ACL 2022.
- **[S15]** [Enabling Large Language Models to Generate Text with Citations][S15], EMNLP 2023.
- **[S16]** [Question and Answer Test-Train Overlap in Open-Domain Question Answering Datasets][S16], EACL 2021.

Method recommendations are limited to verified purposes rather than unverified benchmark gains. The paper's external-dataset augmentation experiments are historical context, not our implementation or evaluation target.
