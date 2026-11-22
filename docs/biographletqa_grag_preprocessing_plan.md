# BioGraphletQA -> GRAG: Data Acquisition, Preprocessing, and Grounded Evaluation Plan

**Research date:** 21 November 2026  
**Working branch:** `GRAG/BioGraphletQA`  
**Inspected GRAG base:** `539deef6b0b13b14bf944e9aa3ac63971ef905f9`  
**Inspected BioGraphletQA code:** `b3d3e3d69787a7e639a0b1453efc6f536cfd488d`  
**Dataset release:** Zenodo v1, DOI `10.5281/zenodo.17381119`

## Executive recommendation

Adapt GRAG through a new, lossless BioGraphletQA dataset adapter and a small set of explicitly tested model/retrieval changes. **Do not rewrite the biomedical facts to fit the assumptions of the existing WebQSP loader.**

Start with **provided-graphlet, open-ended QA** using the accepted release. Establish question-only, graph-text-only, and graph-plus-text/soft-prompt baselines before attempting global KG retrieval. Keep supplied graphlets, answer-conditioned supporting documents, and deployable question-only retrieval as separate experimental settings.

The most important findings are:

1. **BioGraphletQA is not simply an undirected relation graph.** Its motif enumeration uses an undirected projection, but the inspected exporter obtains labelled edges from a directed `NetworkX DiGraph`. A real release sample contains both directions of some pairs. Preserve the exported directions by default; do not blanket-apply `to_undirected`.
2. **Released supporting documents are answer-conditioned.** BM25 queries concatenate question and answer, and document annotation sees that same QA text. They are useful provenance/audit material and possible explicitly declared oracle context, but not a leakage-free simulation of question-only retrieval.
3. **The answers are synthetic, not universally verified biomedical ground truth.** The paper reports limited expert validation; its generation stage omits relation types and lets the LLM infer relationships. Existing acceptance labels must not be treated as proof that every clinical claim follows from the supplied graph.
4. **Actual release filenames and schemas differ from the downloaded description.** Use the Zenodo manifest and inspected payloads, not illustrative paths or file extensions.
5. **This branch contains the original main-derived pipeline, not the recent Colab/Kaggle helpers.** It has silent embedding-error fallbacks, name-based identity, unsafe parallel-edge handling, incomplete BFS integration, fixed dimensions, short answer limits, and dataset-specific scoring.
6. **No preprocessing strategy can guarantee zero hallucination from a generative model.** The achievable engineering goals are lossless facts, explicit provenance, leak-resistant evaluation, measured unsupported-claim rates, and abstention when evidence is insufficient. This is research infrastructure, not a clinically validated decision system.

---

## Contents

1. [Evidence basis and unresolved discrepancies](#1-evidence-basis-and-unresolved-discrepancies)
2. [Which task should we build first?](#2-which-task-should-we-build-first)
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

No full dataset, full PubMed index, model weights, or OREGANO graph was downloaded. No training or biomedical factual-verification experiment was run. The local dataset description and existing documents were not rewritten.

The bounded inspections yielded:

| Release file | Observed sample | Confirmed characteristics |
| --- | --- | --- |
| `templates.jsonl` | 87 complete rows in the bounded prefix | Graph fields, original entity IDs, `graphlet_index`, and list-valued `graphlet_text` |
| `filtered_ds.jsonl` | 7 complete rows | Graph fields plus `question`, `answer`, `text`, `json_parsed`, and `filtering_text` |
| `dataset_with_snippets.jsonl` | 3 complete rows | `id`, `query_text`, `bm25`, `processed_documents`, and `processing_status`; no graph or separate question/answer in the first row |
| `20_000_qwen3_MedQA_rephrase.jsonl` | First complete object entry | Top-level object keyed by source ID; `status` and nested `medQA_rephrase` |
| `20_000_qwen3_PubMedQA_rephrase.jsonl` | First complete object entry | Top-level object keyed by source ID; nested `pubmedQA_rephrase` |

These are **sample observations**, not full-release audit statistics.

### 1.2 Important discrepancies to resolve, not silently repair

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

## 2. Which task should we build first?

BioGraphletQA's main contribution is a generated QA resource and downstream data augmentation. That is not automatically the same task as GRAG's graph retrieval benchmarks.

| Track | Model-visible information | Purpose | Main caveat |
| --- | --- | --- | --- |
| A. Provided-graphlet open QA | Question and its supplied graphlet | Recommended first adaptation; isolates graph/text modeling | The correct graphlet is provided, not retrieved |
| B. Provided graphlet plus supplied documents | Track A plus released document context | Grounding audit and an explicitly declared oracle/answer-conditioned evidence baseline | Document selection used the gold answer |
| C. Question-only graph retrieval | Question; fixed graph/graphlet corpus; no per-question gold graph lookup | Actual end-to-end graph-RAG evaluation | Requires a distinct retrieval corpus and retrieval evaluation |
| D. Question-only graph + document retrieval | Track C plus an independently defined PubMed corpus | More deployment-like evidence-grounded QA | Highest indexing, provenance, and evaluation burden |
| E. MedQA-style augmentation | Rephrased question/options; target option separately | Compare augmentation of official MedQA training data | Generated options/targets and similar-example contamination require auditing |
| F. PubMedQA-style augmentation | Rephrased question and declared context; yes/no/maybe target | Compare augmentation of official PubMedQA training data | Rephrased context is not automatically a verified source abstract |

**Start with A.** It needs no graph-tool installation or full KG reconstruction and gives a clear baseline for whether GRAG's graph view helps.

Use the complete 3-5-node graphlet initially. Do not copy WebQSP's 20-center, 2-hop retrieval into each tiny supplied graphlet: it can create overlapping copies without demonstrating useful retrieval.

For E/F, retain official benchmark train/dev/test divisions. Synthetic BioGraphletQA examples augment training only; the new synthetic variants are not official MedQA/PubMedQA gold examples.

## 3. Download inventory and storage plan

### 3.1 Verified Zenodo filenames

Source: [release API](https://zenodo.org/api/records/17381119). Sizes are exact bytes, with rounded GiB for planning. Checksums below are the release's MD5 integrity values, not a substitute for locally recorded SHA-256 provenance.

| File | Bytes | GiB | Priority and use |
| --- | ---: | ---: | --- |
| `filtered_ds.jsonl` | 974,793,273 | 0.908 | **Required** for accepted open-ended QA; sampled rows already include graph structure |
| `data_descriptor.md` | 10,129 | <0.001 | **Required metadata**; already downloaded locally as the dataset README |
| `templates.jsonl` | 200,785,508 | 0.187 | **Recommended audit companion**, not strictly needed to train if accepted rows are complete |
| `dataset_with_snippets.jsonl` | 3,065,046,620 | 2.855 | **Recommended next** for provenance/factual auditing; not clean question-only retrieval |
| `20_000_qwen3_MedQA_rephrase.jsonl` | 221,576,076 | 0.206 | Optional Track E only |
| `20_000_qwen3_PubMedQA_rephrase.jsonl` | 268,096,247 | 0.250 | Optional Track F only |
| `hydrate_names.zip` | 267,672,947 | 0.249 | Optional identifier/provenance investigation or KG rebuilding; inspect archive contents before use |
| `cleaned_dataset.jsonl` | 1,314,051,160 | 1.224 | Optional generation/filtering analysis; do not mix unaccepted rows into training |
| `rejected_ds.jsonl` | 1,026,840,862 | 0.956 | Optional quality-audit material; not validated negative answers |
| `bm25_qa_data.jsonl` | 2,613,947,027 | 2.434 | Optional original candidate-document audit; largely redundant if enriched rows are sufficient |

**Recommended first bundle:** accepted QA + templates + descriptor = **1,175,588,910 bytes** before processing.  
**First bundle plus supporting snippets:** **4,240,635,530 bytes**.  
**All ten release files:** **9,952,819,849 bytes**.  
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

The future downloader should record URL, release DOI/version, retrieved timestamp, exact size, published checksum, local SHA-256, and transfer completion. Resume only verified partial transfers; never mark an incomplete file ready.

### 3.3 Resources that are not initial requirements

- **Full OREGANO:** only required to rebuild the source KG, audit upstream parallel relations, or run global-KG retrieval. The official script uses `kgw`, but its requested version conflicts with the paper. Resolve that before downloading a replacement.
- **graph-tool:** necessary for reproducing motif enumeration, not for consuming released templates/QA. Use PyG/NetworkX for adaptation and validation.
- **Full PubMed index:** needed for a strong question-only document-retrieval experiment, not the first supplied-graphlet baseline. Define a fixed, versioned corpus before test queries are run.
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
| Verified graph node names/IDs/types and source facts | Allowed in the declared graph setting |
| Accepted `answer` | Supervised target only; never retrieval-query input |
| Raw generation `text` | Audit only; may contain the answer and reasoning |
| `filtering_text` | Audit only; contains judge answers and validity reasoning |
| `query_text` | Audit only; combines question and answer |
| Published `relevant` flags and snippets | Answer-conditioned context/audit only unless explicitly studying that supplied-context setting |
| Rephrasing `qa`, `reasoning`, `*_similar` | Audit only; no prompt injection into evaluation |
| MedQA options | Allowed for a declared multiple-choice task; `cop` is target only |
| PubMedQA `QUESTION` | Allowed; `FINAL_ANSWER` is target |
| PubMedQA `CONTEXT` | Allowed only under a declared context policy; verify source support before presenting it as an authentic abstract |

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
| `document_supported` | Additional target claims supported by checked source spans | Evidence-augmented subset |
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

### 7.1 Do not reuse ExplaGraphs' random split blindly

No train/dev/test manifest for the full open-QA release was established by this investigation. The current GRAG split seed or the original ExplaGraphs 60/20/20 split is not an official BioGraphletQA protocol.

Create versioned split manifests only after auditing duplicate/group distributions:

1. Group all variants of the same original QA ID together.
2. Group exact canonical graph-fact duplicates, even when their QA IDs differ.
3. Detect question paraphrases using conservative lexical and semantic screens, then review borderline groups.
4. Choose the train/dev/test proportions after inspecting group sizes; record the seed and grouping algorithm.
5. Measure cross-split entity and fact overlap rather than pretending grouping by QA ID removes all overlap.

Canonical grouping must include **KG IDs, directions, and relation labels**, not only node names or undirected shape. A shape ID shared by many examples is not a duplicate key.

### 7.2 Separate generalization settings

| Setting | What is held out | Interpretation |
| --- | --- | --- |
| In-domain, grouped QA | Source QA/duplicate graph groups | Primary practical baseline |
| Entity-disjoint labels | Selected entities absent from training targets/examples | Tests transfer; precisely state what remains visible in the inference graph |
| Relation/composition split | Selected relation combinations | Tests compositional generalization |
| Shape holdout | Some graphlet shapes | Supplementary structural OOD test, not the default split |
| Fact/edge holdout | Target facts removed from the allowed graph/index | Tests inference without directly supplied held-out facts |

Group-by-all-shared-entities can create a giant connected split component and destroy usable coverage. Measure group sizes before adopting it.

For fact/edge holdout, remove both the held-out original edge and its computational reverse copy, plus textual/index copies. Otherwise the test fact can remain accessible under another representation.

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

For a clean retrieval experiment, retrieve and annotate relevance using question-only information over an independently fixed corpus. Do not construct the test corpus solely from test-answer-conditioned document selections and then call it clean question-only retrieval.

The released evidence can still be used as:

- an explicitly labelled oracle/supplied-context baseline;
- audit evidence for target support;
- training-only supervision, with its provenance and possible bias documented.

### 7.4 Rephrased benchmark contamination

Rephrasing uses similar examples from target datasets. Before augmentation, inspect whether those examples come from official training partitions only. Audit collisions with official dev/test questions and answer-bearing contexts.

Do not input `medQA_similar`, `pubmedqa_similar`, original QA concatenations, or generated reasoning at evaluation. Keep the rephrased and original views of the same QA in the same split.

Pretraining contamination of the selected LLM/BioLinkBERT/PubMed encoders cannot be ruled out solely by changing the supervised split; disclose available training-corpus/version information.

## 8. Preprocessing workflow

### Stage A: Immutable acquisition and format audit

- Download only the selected bundle.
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

Preserve reciprocal relations and repeated fact occurrences. Report exact duplicates separately; if a derived view deduplicates them, retain multiplicity/provenance and describe that transformation.

Do not apply WebQSP's endpoint-pair duplicate-removal routine.

### Stage C: Normalize representation, not knowledge

- Map sparse QA IDs to internal row indices explicitly.
- Preserve original KG IDs as node identity.
- Preserve original name and optional display alias separately.
- Create source-scoped fact IDs and attach relation/provenance metadata.
- Join documents/templates/rephrased variants by ID, validating graph agreement where both carry graph fields.
- Keep unmatched rows in a visible audit report; do not silently drop them.

### Stage D: Freeze groups and splits

Apply Section 7 before fitting any retrieval model or tuning linking thresholds. Freeze source hashes, duplicate/group decisions, split IDs, and allowed inference corpus.

### Stage E: Produce deterministic hard prompts

Create CSV and BFS views from the **same canonical facts**. Neither may introduce paraphrased medical claims or inferred relation names.

### Stage F: Encode and cache

- Embed unique entity-text versions and unique relation-text versions once.
- Embed questions separately, without their answers.
- Include model commit, tokenizer, pooling, normalization, text template, and transform version in cache keys.
- Tokenize in batches before GPU execution; do not tokenize the whole collection at once.
- Record input truncation and embedding failures explicitly.
- Cache shared vectors plus graph index arrays rather than repeated feature copies per QA.

### Stage G: Integrate lazily with GRAG

Load one sample/batch at a time; reconstruct only the selected graph view. Preserve the existing model sample contract while adding provenance/evaluation metadata.

### Stage H: Grounding checks and pilot

Run a stratified pilot before full embedding/training. Verify graph/text round-trip fidelity, target support classifications, span integrity, and native context limits. Unsupported targets remain visible in their audit bucket.

## 9. CSV, BFS, and graph soft prompts

### 9.1 Clean text-view comparison

Use the same node/fact set for both representations:

```text
canonical source facts
    |-- CSV records --------------------> LLM text-token embeddings
    |-- BFS tree + non-tree facts -------> LLM text-token embeddings
    `-- GNN + pooling + projector ------> graph soft token
```

BFS changes organization, not the truth of predicates. It does not make an answer correct or transform an undirected motif into causal reasoning.

### 9.2 Required BFS behavior

1. Choose a root from question-linked entities only, or a deterministic ID-based root when linking is unavailable.
2. Traverse weak adjacency to expose incoming and outgoing connectivity.
3. Build a BFS spanning forest where necessary.
4. Serialize the tree in **preorder**, with stable indentation and IDs.
5. Print original fact direction explicitly, including when a tree child is an incoming neighbor.
6. Append every non-tree fact, including cycles, reciprocal/parallel relations, and self-loops.
7. Verify that decoding yields exactly the original nodes/facts/multiplicity.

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

Biomedical entity linking, query-document retrieval, and GNN features need not use the same encoder:

| Role | Initial choice | Candidate improvement | Caveat |
| --- | --- | --- | --- |
| Reproduction-compatible graph features | Existing RoBERTa sentence encoder | Biomedical encoder with validated pooling | Width and semantic-space changes require new caches/training |
| Name/concept linking | IDs and curated aliases | SapBERT | Not a generic long-passage retriever |
| PubMed retrieval | Question-only BM25 baseline | MedCPT query/article encoder pair and reranker | Use the correct asymmetric encoders; assess source/version limitations |
| Biomedical text understanding | Baseline LLM / existing features | BioLinkBERT as an encoder/reader experiment | Encoder-only model; not a drop-in generative LLM or automatically calibrated retriever |

Inspect actual `hidden_size` and pooling conventions. A new 768-dimensional model, for example, need not be projected to 1024 merely to preserve a hard-coded constant: configure compatible GNN dimensions and remove fixed reshapes.

### 10.2 Graph retrieval score and counting policy

A simple candidate score for a graphlet is:

$$
s(q,g)=\cos\left(z_q,\frac{\sum_{v\in V_g}z_v+\sum_{f\in F_g}z_f}
{|V_g|+|F_g|}\right)
$$

$F_g$ counts original facts, not synthetic reverse message arcs. Count policy matters: doubling relation rows without changing node counts alters the pooled representation even if each reverse arc repeats the same vector.

For Track A, no retrieval score is needed to choose the provided graphlet. Use this only for the separately defined retrieval track.

A proposed hybrid rank fusion can combine lexical and dense lists:

$$
s_{\mathrm{hybrid}}(d)=
\frac{1}{k_0+\operatorname{rank}_{\mathrm{BM25}}(d)}
+\frac{1}{k_0+\operatorname{rank}_{\mathrm{dense}}(d)}
$$

Missing-list terms contribute zero. This is a practical rank-fusion design, not a new method. Set $k_0$ and candidate counts on development data, not test answers.

### 10.3 Relation-aware message passing

The current GAT lacks configured relation dimensions. A proposed adaptation is:

$$
a_{uv}=\operatorname{softmax}_{u\in\mathcal N(v)}
\left(\phi(W_h h_u,W_h h_v,W_e e_{uv},r_{uv})\right)
$$

$$
h'_v=\sum_{u\in\mathcal N(v)}
a_{uv}\,\psi(h_u,e_{uv},r_{uv})
$$

$r_{uv}$ distinguishes relation type and, if used, computational inverse-message status. Start with properly configured `GATConv(edge_dim=...)` or a relation-aware convolution rather than designing an unnecessarily complex architecture.

Verify through a controlled relation-swap test that predictions/representations actually depend on edge attributes. More parameters do not guarantee more factual accuracy.

### 10.4 Context budget

For every training or generation input:

$$
L_{\mathrm{special}}+L_q+L_{\mathrm{graphtext}}+
L_{\mathrm{documents}}+L_{\mathrm{soft}}+
L_{\mathrm{answer\ reserve}}+L_{\mathrm{EOS}}
\leq C_{\mathrm{native}}
$$

Never increase configured context beyond the selected model's actual supported window without a separately validated model change.

Record two distinct truncation reports:

1. Sentence-encoder inputs: names, aliases, relation descriptions, queries/passages.
2. LLM inputs and targets: graph text, documents, questions, answers.

The source's long biomedical answers are not compatible with an assumed 32-token classification-style target. Choose answer reserve from tokenizer measurements and the declared task. If a complete graphlet alone cannot fit, stop/quarantine transparently or evaluate an explicitly labelled budgeted setting; do not silently trim biomedical qualifiers.

For document selection under a fixed budget, a proposed objective is:

$$
\max_{S}\ \sum_{d\in S} s(q,d)-\lambda R(S)
\quad\text{subject to}\quad
\sum_{d\in S} L_d\leq B
$$

Here $R(S)$ penalizes redundancy. This is evidence selection, not permission to summarize unsupported claims.

### 10.5 Lossless shared storage

If $N_{\mathrm{ID}}$ distinct entity-text versions and $N_{\mathrm{rel}}$ relation-text versions are cached at width $d$ with $b$ bytes per value:

$$
M_{\mathrm{features}}\approx
(N_{\mathrm{ID}}+N_{\mathrm{rel}}+N_{\mathrm{QA}})\,d\,b
$$

Store graph membership/edge arrays and provenance separately. Do not count unique display names as unique entity IDs.

For **119,856** question vectors at width **1024** in float32, the question-vector component alone would be **490,930,176 bytes**, conditional on retaining every accepted example. This excludes graph vectors, document vectors, indexes, Python overhead, and training activations.

This is a size calculation, not a measured full-dataset memory requirement.

### 10.6 Training-only contrastive retrieval, if justified

An optional retrieval objective is:

$$
\mathcal L_{\mathrm{ret}}=
-\log\frac{\exp(s(q,g^+)/\tau)}
{\sum_{g\in\mathcal C_q}\exp(s(q,g)/\tau)}
$$

Use training-only labelled positives and independently reviewed negatives. Similar biomedical entities are not automatically false alternatives; avoid turning uncertain relations into synthetic negative medical facts. Root selection and candidate generation at test time must remain answer-free.

### 10.7 Traceable multi-hop retrieval

HippoRAG-style personalized propagation is a later global-retrieval option:

$$
p=(1-\alpha)s+\alpha P^\top p
$$

$s$ is seeded from question-only entity/passage matches; $P$ must be built from the declared graph layer. Keep curated facts distinct from synonym-index edges and LLM-extracted index triples. Propagation scores are relevance, not clinical evidence strength.

### 10.8 Execution-platform and multi-GPU considerations

If the chosen target remains Kaggle with two T4 GPUs:

- Parse, join, validate, and split on CPU before starting GPU workers.
- Partition unique embedding keys deterministically across the two workers; each loads one encoder on one GPU and writes a separate shard. Validate the merged key coverage and checksums before exposing the cache.
- Keep every QA graph intact; these graphlets do not need intra-graph partitioning.
- Reuse the platform's installed environment where compatible, recording exact versions rather than assuming it matches the authors' stack.
- Two GPU memory pools are not one automatically shared pool. `device_map="auto"` is model dispatch, not proof of distributed training or correct gradient accumulation.
- Measure the selected backbone/quantization, sequence lengths, activations, and optimizer memory in a pilot. Do not promise a 7B training configuration fits without that test.

The current GraphLLM initialization contains fixed four-device memory settings. Replace those assumptions with the measured target configuration before notebook work. Embedding parallelism and multi-GPU LLM training are distinct tasks; the initial pilot can use one GPU if it fits.

## 11. Current code limitations and proposed changes

These findings apply to **this main-derived branch**. The recent notebook helpers from the previous branch are absent and should not be presumed available.

| Limitation | Source anchor | Biomedical consequence | Proposed minimal change |
| --- | --- | --- | --- |
| Only two dataset registrations | [dataset registry](../src/dataset/__init__.py#L1) | New schema cannot be loaded directly | Add a dedicated BioGraphletQA loader; do not imitate WebQSP answer semantics |
| Node identity based on lowercased names | [WebQSP preprocessing](../src/dataset/preprocess/webqsp.py#L34), [ExplaGraphs textualization](../src/dataset/preprocess/expla_graphs.py#L19) | Can merge distinct entities or lose case/chemical distinctions | Key nodes by source KG IDs; preserve original text and alias fields |
| All repeated endpoint pairs removed | [duplicate-edge filter](../src/dataset/preprocess/webqsp.py#L17) | Different biomedical predicates between the same pair can disappear | Preserve occurrence-level fact IDs; no endpoint-only deletion |
| Edge matching uses endpoint lookup | [retrieval](../src/utils/graph_retrieval.py#L154) | Parallel relation attributes can be misaligned | Select edges by original edge masks/IDs, not `list.index((src,dst))` |
| General encoder, unpinned revision | [encoder](../src/utils/lm_modeling.py#L10) | Biomedical ambiguity and irreproducible vector cache | Pin model revision; benchmark role-specific biomedical alternatives |
| Broad embedding exception returns an empty `(0,1024)` zero tensor | [embedding function](../src/utils/lm_modeling.py#L115) | Failed medical evidence can be mistaken for an empty feature set | Raise contextual errors and report/quarantine failed rows |
| Embedding tokenizer processes the full list before batching | [embedding function](../src/utils/lm_modeling.py#L115) | Large dataset can consume excessive host memory | Tokenize per batch; bound worker memory |
| Sentence model loaded during module import | [retrieval initialization](../src/utils/graph_retrieval.py#L10) | Importing dataset registry can load weights even before a task is selected | Move model initialization into explicit preprocessing operations |
| Fixed 1024 relation reshapes | [triplet pooling](../src/utils/graph_retrieval.py#L23) | Alternative biomedical encoder widths break retrieval | Derive dimensions; validate compatible encoder spaces |
| Disjoint concatenation of overlapping egos | [merge function](../src/utils/graph_retrieval.py#L110) | Repeated entities/facts can receive multiplicity-biased weighting | Full graphlet baseline; later compare ID-union versus declared disjoint copies |
| Top-k CSV text selection separate from graph features | [text selection](../src/utils/graph_retrieval.py#L184) | LLM text can omit facts present in the soft graph view | Matched full-fact hard prompts and explicit budget policies |
| Hierarchical helper imported but not used in active retrieval | [CSV construction](../src/utils/graph_retrieval.py#L207) | CSV is not the paper's hierarchical textualization | Deterministic tested BFS view with all non-tree facts |
| BFS local/global root mismatch and endpoint-keyed relations | [hard prompt](../src/utils/text_graph.py#L36) | Wrong root, missing predicates, or incorrect hierarchy | Correct local mapping and edge identity; direction-aware forest and round-trip tests |
| GAT constructed without `edge_dim` | [GAT construction](../src/model/gnn.py#L23) | Edge-aware attention is not explicitly configured; runtime handling depends on the PyG version | Configure edge-aware/typed message passing and test relation sensitivity |
| In-place feature scaling | [GAT forward](../src/model/gnn.py#L63) | Reused batches can be mutated | Non-mutating transformations or clone at an explicit boundary |
| Named Euclidean distance is elementwise `sqrt((x-y)^2)` | [distance functions](../src/model/gnn.py#L54) | It equals absolute coordinate differences, not a scalar Euclidean norm; the operator comparison can be misleading | Preserve the reproduction baseline but document it; test any corrected distance as a separate change |
| Fixed projector output width 4096 | [projector](../src/model/graph_llm.py#L85) | Other LLM hidden sizes cannot be substituted safely | Derive final dimension from the actual LLM configuration |
| Fixed four-device memory configuration | [LLM initialization](../src/model/graph_llm.py#L30) | Portability and dual-GPU resource fit are not established | Configure actual devices and validate memory/training placement |
| Silent graph/batch-count break | [input loop](../src/model/graph_llm.py#L145) | Samples can be skipped instead of failing an invariant | Require one graph token per sample; explicit error on mismatch |
| Default graph text 512 and answer 32 tokens | [defaults](../src/utils/config.py#L34), [input slicing](../src/model/graph_llm.py#L145) | Long targets and evidence can be cut silently | Separate measured budgets and zero-silent-truncation checks |
| All split samples materialized before loaders | [training setup](../train.py#L34) | Large tensor collections are expanded in RAM | Lazy dataset subsets and bounded batches |
| `grad_steps` is not actual gradient accumulation | [training loop](../train.py#L71) | Effective training batch differs from intended configuration | Zero once per group, scale losses, step once per group; validate remainder behavior |
| Dataset-specific substring metrics | [evaluation](../src/utils/evaluate.py#L47) | Cannot establish biomedical correctness; punctuation stripping loses distinctions | New task-specific entity/claim/evidence evaluation |
| Original checkpoint handling lacks full artifact/source signatures | [checkpoint utilities](../src/utils/ckpt.py#L17) | Wrong data/text view can be resumed without explicit identity | Bind source hashes, split manifests, model revision, graph/text policy, and code |
| Dependency file is installation commands | [requirements](../requirements.txt) | Not a standard reproducible pip manifest; environment portability unclear | Record a tested environment after choosing execution platform; do not blindly run it as pip requirements |

The GAT observation is about its configured architecture, not a claim that relation labels never reach the model: hard-prompt text can still contain them. Test the chosen PyG version explicitly during implementation.

### 11.1 Proposed code boundary

**New files, proposed only:**

- `src/dataset/preprocess/biographletqa.py`: format ingestion, canonicalization, integrity reports, artifacts/splits.
- `src/dataset/biographletqa.py`: lazy sample loading and source IDs/provenance.

**Directly dependent changes:**

- [dataset registry](../src/dataset/__init__.py): register the new loader.
- [retrieval utilities](../src/utils/graph_retrieval.py): lazy encoder creation, width handling, edge IDs, declared direction/merge policy.
- [text serialization](../src/utils/text_graph.py): lossless biomedical-safe serialization without generated relations.
- [GNN](../src/model/gnn.py): relation-aware dimensions and non-mutating weighting.
- [GraphLLM](../src/model/graph_llm.py): dynamic projector, explicit context/batch invariants.
- [evaluation](../src/utils/evaluate.py): BioGraphletQA task-specific scorer.
- [training](../train.py): lazy loading and correct accumulation before scaling experiments.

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
| Answer-conditioned documents | Mark their origin | Separate retrieval track | Do not relabel them as question-only retrieval |
| Unsupported target assertions | Audit/quarantine, retaining originals | Grounded subset/evaluation | Do not silently edit targets into plausible answers |

## 12. Verified research and adoption decisions

The papers below come from actual proceedings/model records. **Venue and track are reported rather than assigning an unverified blanket "A*" ranking.** The newest directly relevant dataset publication verified here is BioGraphletQA at ECIR 2026; a verified recent general graph-retrieval method is HippoRAG 2 at ICML 2025. This is a targeted selection, not an exhaustive survey of all 2026 literature.

| Method | Verified publication/status | Relevance | Adoption recommendation and limitation |
| --- | --- | --- | --- |
| BioGraphletQA | ECIR 2026, DOI and author manuscript [S2] | Dataset construction, oracle graphlets, answer-conditioned evidence, expert-study scope | Use released accepted rows; do not equate synthetic filtering with factual certification |
| GRAG | Findings of NAACL 2025 [S8] | Dual hard/soft graph prompting and subgraph retrieval | Target framework; paper, public code, and actual experiment remain distinct |
| G-Retriever | NeurIPS 2024 main proceedings [S9] | Textual-graph QA baseline and graph/text integration | Useful comparative baseline; no established biomedical validity from that publication |
| HippoRAG | NeurIPS 2024 main proceedings [S10] | Entity-linked graph propagation and passage retrieval | Later global retrieval reference; LLM/OpenIE and synonym edges are index hypotheses, not curated facts |
| HippoRAG 2 | ICML 2025, PMLR 267 [S11] | Integrates phrase/passage nodes, retrieval seeds, recognition filtering and propagation | Candidate context-preserving retrieval extension; keep generated index relations separate from source KG evidence |
| SapBERT | NAACL 2021 main proceedings [S12] | Biomedical synonym/entity representations using UMLS self-alignment | Strong linking candidate; ambiguous mentions and coverage still need constraints/NIL |
| LinkBERT / BioLinkBERT | ACL 2022 main proceedings [S13] | Document-link-aware pretraining, biomedical understanding | Encoder/reader experiment; not a drop-in generative LLM or trained dense retriever by default |
| MedCPT | Bioinformatics 2023 journal/model release [S14] | Biomedical query/article retrieval and reranking | Appropriate domain retrieval candidate despite not being an ACL/NeurIPS conference paper; asymmetric encoders and release differences matter |
| ALCE | EMNLP 2023 main proceedings [S15] | Citation correctness/completeness evaluation | Adapt evidence-attribution concepts; generic automatic entailment metrics need biomedical calibration |
| QA test-train overlap study | EACL 2021 proceedings [S16] | Demonstrates importance of duplicate/paraphrase overlap auditing | Supports overlap-aware evaluation, not a biomedical-specific leakage-rate claim |

### 12.1 Priorities

**Adopt first:** immutable provenance, correct IDs/directions, lossless parsing, leak-resistant splits, zero silent failures, task-specific metrics.

**Compare next:** matched CSV/BFS, relation-aware GAT, general versus biomedical embeddings, question-only lexical/dense retrieval.

**Defer until the baseline is valid:** global graph expansion, learned graphlet retrieval, HippoRAG-style propagation, multiple soft graph tokens, more elaborate graph architectures.

Do not start by adding LLM-generated relation descriptions, path augmentation, or synonym edges to the authoritative graph. These are hypothesis/index layers and require separate provenance and validation.

### 12.2 Potential improvements: hypotheses, not established results

1. **ID-aware shared entity caching:** reduces repeated storage without merging medically distinct entities.
2. **Type-aware biomedical linking:** may improve query seeds; evaluate ambiguity and NIL handling.
3. **Relation-aware graph encoding:** may help when predicates distinguish otherwise similar graphlets; validate via edge-label sensitivity.
4. **Question-rooted, lossless BFS hard prompts:** may make connectivity easier to follow; compare with identical CSV facts under matched budgets.
5. **Hybrid question-only retrieval with verified spans:** may improve evidence access without answer-conditioned selection.
6. **Claim-level output with fact/PMID citations and abstention:** makes errors inspectable; it cannot guarantee truth by formatting alone.

A publishable improvement would need a controlled experiment and a failure analysis. None of these is claimed to recover the earlier GRAG score gaps or improve BioGraphletQA by a particular percentage.

## 13. Evaluation and controlled experiments

### 13.1 Main metrics by task

| Task | Primary measurements | Secondary diagnostics |
| --- | --- | --- |
| Open QA | Expert/verified-claim correctness, support coverage, entity-specific correctness | Token F1/ROUGE as descriptive overlap only |
| MedQA-style | Exact valid option accuracy | Invalid outputs, calibration, per-question category |
| PubMedQA-style | Exact yes/no/maybe accuracy and macro-F1 | Invalid labels, class coverage, context-grounding review |
| Graph retrieval | Gold-graph/fact recall under the declared candidate corpus | Entity recall, irrelevant-fact load, latency |
| Document retrieval | Question-only relevance/coverage on independently annotated judgments | Recall@K, reranker behavior, provenance completeness |
| Grounded generation | Claim support, citation correctness/completeness, unsupported material claims | Contradictions, negation/species/dose errors, abstentions |

The published answer-conditioned annotations are not a complete unbiased relevance gold standard for question-only retrieval.

Use source IDs and verified alias mappings for biomedical entity matching. Do not rely on current WebQSP substring matching or blanket punctuation removal to decide whether a medical answer is correct.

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

### 13.3 Minimal ablation matrix

Keep source release, grouped split, backbone/model revision, optimization budget, and evidence policy fixed:

| Experiment | Hard context | Soft graph view | Purpose |
| --- | --- | --- | --- |
| Q | Question only | None | Measures model prior/possible memorization |
| CSV | Complete supplied facts as CSV | None | Textual graph baseline |
| BFS | Same facts in hierarchy | None | Isolates hard-text organization |
| CSV + G | Same CSV facts | Directed source graph | Tests added graph view |
| BFS + G | Same BFS facts | Same directed graph | Tests combined representation |
| BFS + relational G | Same BFS facts | Relation-aware graph | Isolates edge-feature modeling |
| Evidence oracle | Declared supplied graph/evidence | Optional same graph | Upper-context diagnostic; not deployment retrieval |
| Retrieved evidence | Question-only retrieved context | Declared retrieved graph | End-to-end setting, reported separately |

For encoder comparisons, re-embed and retrain compatible models rather than evaluating old graph weights on a different vector space.

Use several fixed seeds if resources permit, report all runs and uncertainty, and select checkpoints/hyperparameters using development data only. Never choose a direction policy because it happens to maximize held-out test accuracy.

### 13.4 Required invariance tests

- CSV and BFS decode to the identical source fact multiset.
- Reordering source rows does not break ID joins.
- Equal names with distinct KG IDs remain distinct nodes.
- Incoming, reciprocal, parallel, cycle, and self edges are preserved.
- Synthetic reverse message arcs never appear as source facts/citations.
- Mutating the gold answer or judge reasoning does not alter an inference query/index/context selection.
- Corrupt/missing files, failed embeddings, invalid shapes, and unresolved critical names fail explicitly.
- Target/context overflow is reported before full training.
- A graph tensor is not mutated by repeated forward passes.
- One graph token corresponds to each batch example.
- Checkpoint restore refuses changed source hashes, split IDs, graph policy, encoder, or hard prompt.

## 14. Phased implementation plan and gates

This is a plan, not permission to download every optional resource or rewrite unrelated code.

### Phase 0: Freeze the experiment definition

**Actions**

- Choose Track A as the first baseline.
- Record release DOI, local base commit, official source commit, model revision, target format, and fact direction policy.
- Decide whether the initial evaluation uses all accepted synthetic targets or an independently reviewed grounded subset; report both scopes if available.

**Gate:** no training until task and model-visible fields are explicit.

### Phase 1: Acquire and audit the initial bundle

**Actions**

- Download accepted rows and descriptor; add templates for full provenance/consistency audit.
- Verify byte sizes/checksums; run full parse/schema/count/ID validation.
- Inspect actual hydration archive contents only if additional naming provenance is needed.
- Produce row-level quarantine reasons and aggregate audit results.

**Deliverables:** immutable raw manifest, schema audit, ID/join audit, graph topology audit.

**Gate:** all retained records have valid source identities and aligned endpoints/labels; errors are visible, not converted into zero vectors or dropped without accounting.

### Phase 2: Canonicalize and freeze splits

**Actions**

- Add the versioned adapter and sparse-ID mapping.
- Preserve source names/IDs/types/predicates/direction and audit-only text separately.
- Cluster duplicates/variants, audit cross-split overlap, then freeze split manifests.

**Deliverables:** canonical records, source-fact IDs, group/split manifests.

**Gate:** no QA variant or exact graph-fact duplicate crosses the declared grouped split; remaining overlap is quantified.

### Phase 3: Build hard prompts and integrity checks

**Actions**

- Implement complete-fact CSV and BFS serializers.
- Test direction-aware traversal, local/root mapping, non-tree facts, and round-trip fidelity.
- Tokenize graph text/questions/targets with the selected LLM tokenizer before expensive training.

**Deliverables:** text-view manifests, round-trip results, measured token distributions and overflow records.

**Gate:** zero unexplained fact loss; no silently truncated targets or graph facts in the complete-context setting.

### Phase 4: Embed lazily and fix the runtime boundary

**Actions**

- Build shared entity/relation/query caches with pinned encoder configuration.
- Add lazy dataset registration.
- Correct relevant dimensional/batch/context invariants and actual gradient accumulation.
- Establish an original-GAT baseline and then an explicitly separate relation-aware model.

**Deliverables:** embedding manifest, lazy dataset, tested model inputs, reproducible checkpoint signature.

**Gate:** finite validated vectors; correct masks/dimensions; relation and identity preservation; bounded host/GPU memory verified on the intended platform.

### Phase 5: Run a stratified grounding pilot

**Actions**

- Review representative targets/evidence with a qualified domain reviewer.
- Separate graph-supported, document-supported, unverified, partial, and contradicted cases.
- Run Q, CSV, BFS, and graph-view comparisons using the same eligible samples.

**Deliverables:** reviewed pilot, initial metrics, error taxonomy, compute measurements.

**Gate:** unsupported clinical/mechanistic assertions are not disguised as verified targets; pilot errors determine whether to scale, revise, or restrict the task.

### Phase 6: Add evidence and global retrieval only if justified

**Actions**

- Download supporting documents for audit/oracle context.
- If pursuing deployment-like retrieval, define an independent corpus and rebuild question-only retrieval.
- Resolve OREGANO version/provenance before full-KG expansion.
- Compare lexical/dense/hybrid and graph propagation without merging generated facts into curated evidence.

**Deliverables:** evidence store, source-span checks, question-only index, independent retrieval judgments.

**Gate:** no answer-conditioned query/candidate-selection contamination in the claimed clean retrieval setting.

### Phase 7: Scale and optionally evaluate augmentation tracks

**Actions**

- Train full data only after pilot gates pass; report grouped-split and seed variability.
- Add MedQA/PubMedQA variants only after exact schema and official benchmark contamination audits.
- Preserve a separate artifact/run ID for every source, encoder, direction, text-view, and evidence-policy change.

**Gate:** results are reproducible and labelled by task/context setting; no comparison to published BioGraphletQA augmentation scores is presented as a direct GRAG reproduction.

## 15. Open decisions and limitations

### 15.1 Questions that require a full audit or author clarification

1. Which exact OREGANO release produced the distributed templates: paper v2.1 or the public script's v3?
2. Which hydration snapshots and dates correspond to the release?
3. Are complete original KG edge IDs/provenance available beyond the simplified exported predicates?
4. Does the full accepted release contain malformed edges, duplicate QA/graphs, name conflicts, or systematic target-support gaps?
5. What is the complete join coverage between accepted IDs and evidence IDs, and how are failures represented?
6. Can original source spans validate every purported snippet?
7. Which target-benchmark partitions supplied the similar examples used for rephrasing?
8. Are reusable official splits available for the open-QA dataset, or must ours be a separately declared benchmark?
9. Which entities/predicates have documented symmetric semantics?
10. What hardware, review budget, and inference backbone are available for the pilot?

### 15.2 What this report does not prove

- It does not independently validate the clinical correctness of the release answers.
- It does not certify the paper's KG freshness or every underlying license.
- It does not establish corpus-wide quality from bounded prefix samples.
- It does not prove that BFS, biomedical embeddings, or graph-aware retrieval improve accuracy.
- It does not guarantee no hallucinations, no pretraining contamination, or clinical safety.
- It does not assume repository code matches either paper's published run.

**Go/no-go recommendation:** proceed with a lossless, provided-graphlet pilot and explicit grounding audits. Do not yet claim a clinically factual, leakage-free global biomedical RAG benchmark or begin expensive full-KG regeneration.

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
[S10]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/6ddc001d07ca4f319af96a3024f6dbd1-Abstract-Conference.html
[S11]: https://proceedings.mlr.press/v267/gutierrez25a.html
[S12]: https://aclanthology.org/2021.naacl-main.334/
[S13]: https://aclanthology.org/2022.acl-long.551/
[S14]: https://github.com/ncbi/MedCPT
[S15]: https://aclanthology.org/2023.emnlp-main.398/
[S16]: https://aclanthology.org/2021.eacl-main.86/

- **[S1]** [BioGraphletQA dataset, Zenodo v1][S1]; [machine-readable release metadata](https://zenodo.org/api/records/17381119). Published 17 October 2025; CC BY 4.0.
- **[S2]** [BioGraphletQA author manuscript][S2], Richard A. A. Jonker, Barbara Maria Ribeiro de Abreu Martins, Sergio Matos; [ECIR 2026 publication DOI](https://doi.org/10.1007/978-3-032-21321-1_62). Venue confirmed by author arXiv metadata and Crossref. The publisher page was inaccessible during this investigation.
- **[S3]** [Official BioGraphletQA code at the inspected commit][S3]; [code license](https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/LICENSE).
- **[S4]** [Directed KG / undirected motif / directed edge export implementation][S4].
- **[S5]** [Hydration, degree reduction, and graphlet processing README][S5]; [acquisition script](https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/0-kg_aquisition/1_kg_download.py).
- **[S6]** [Answer-conditioned evidence annotation implementation][S6]; [rephrasing documentation](https://github.com/ieeta-pt/BioGraphletQA/blob/b3d3e3d69787a7e639a0b1453efc6f536cfd488d/6_rephrasing/readme.md).
- **[S7]** [The OREGANO knowledge graph for computational drug repurposing][S7], Scientific Data, 2023. DOI/title verified through Crossref and the BioGraphletQA bibliography; publisher full text was inaccessible. This report does not infer detailed source licenses from that metadata.

### Methods and evaluation

- **[S8]** [GRAG: Graph Retrieval-Augmented Generation][S8], Findings of NAACL 2025.
- **[S9]** [G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering][S9], NeurIPS 2024 main proceedings.
- **[S10]** [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models][S10], NeurIPS 2024 main proceedings; [full-text method reference](https://arxiv.org/html/2405.14831).
- **[S11]** [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models][S11], ICML 2025, PMLR 267:21497-21515; [HippoRAG 2 full-text method reference](https://arxiv.org/html/2502.14802).
- **[S12]** [SapBERT: Self-Alignment Pretraining for Biomedical Entity Representations][S12], NAACL 2021; [released model documentation](https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext).
- **[S13]** [LinkBERT: Pretraining Language Models with Document Links][S13], ACL 2022.
- **[S14]** [MedCPT code and release documentation][S14], Bioinformatics 2023; [query encoder documentation](https://huggingface.co/ncbi/MedCPT-Query-Encoder), [article encoder documentation](https://huggingface.co/ncbi/MedCPT-Article-Encoder), [author preprint](https://arxiv.org/abs/2307.00589).
- **[S15]** [Enabling Large Language Models to Generate Text with Citations][S15], EMNLP 2023.
- **[S16]** [Question and Answer Test-Train Overlap in Open-Domain Question Answering Datasets][S16], EACL 2021.

Method details for HippoRAG/2 were checked in author full text and venue metadata in official proceedings; author text was not compared line-by-line with the proceedings PDFs. The other method recommendations are deliberately limited to verified purposes rather than unverified benchmark gains.
