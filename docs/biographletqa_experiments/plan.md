# BioGraphletQA-3000: Record-Local Retrieval and Three GRAG Tracks

**Revision:** 26 November 2026  
**Status:** CPU candidate-pool preprocessing completed and verified; final sampling/splits and training remain gated.

This checklist refines the [research/data plan](../biographletqa_grag_preprocessing_plan.md). The [25 November review request](session_review_prompt.md) is historical: the user subsequently selected released MCQ auditing, option-letter-only output, and `meta-llama/Llama-3.1-8B-Instruct` with an operational 8192-token cap. **Current authorization:** preprocess all 19,958 valid MCQs, retain explicit unreviewed support status, and use approved incoming two-hop/top-2 disjoint evidence with an 8-token generation reserve. The user subsequently approved final 3,000-ID sampling/splits under reviewed normalized-question constraints, keeping the uncertain pair together conservatively and accepting residual semantic-paraphrase risk. CPU-POOL-001 and CPU-SAMPLE-002 perform no raw mutation, graph dedup/merge changes, feature/model-weight downloads, embeddings, training, Drive writes, commit or push.

## 1. Task definition and evidence

```text
Question q + associated graphlet G_i from that QA record
  -> validate/normalize this record independently
  -> two-hop ego candidates inside G_i
  -> baseline candidate vectors -> cosine with q -> top-k
  -> declared baseline disjoint merge
  -> shared immutable selection/occurrence cache
       |-> lossless BFS hard prompt
       `-> lossless CSV hard prompt
  + question-conditioned GNN -> mean pooling -> projector -> soft prefix
  -> Llama-3.1-8B-Instruct trained with LoRA/QLoRA -> one MCQ option letter
```

This is **graph-conditioned QA with retrieval inside the input graph**, not question-only retrieval over a global KG. Associated graphlets are legitimate inputs, not oracle-only diagnostics. No shared entity ID may connect different QA records, and no whole-dataset graphlet pool may replace internal retrieval.

The user also confirmed **join/select/filter existing records and views**, keeping graphlets separate. This permits a versioned BioGraphletQA-derived benchmark, not generated replacement QA. The [full MCQ audit](mcq_data_verification.md) found 19,958 schema-valid joined entries across all 29 motifs. The implemented CPU pipeline now reproduces its exact token statistics with independently decoded BFS/CSV occurrences over every approved local top-2 selection. All fit within 2048 positions (maximum 1635, including soft prefix/output reserve). Actual frozen cosine-selected views/tensors and GPU fit remain separate gates. The complete candidate pool exists; the final 3,000-ID derivative/splits do not.

### Evidence classes, not inherited session conclusions

| Evidence | Verified observation | Boundary |
| --- | --- | --- |
| [Local paper](../../../../Paper/BioGraphletQA.pdf), Sections 3.1-3.4 | Reduced KG: 41,115 nodes/129,992 edges; generation omits edge types; filtering uses general biomedical knowledge independently of graph context; PubMed query combines question/answer | Dataset construction and limited validation do not certify every answer as predicate-entailed |
| [Descriptor](../../dataset/biographletqa/raw/data_descriptor.md) | QA/template joins by source ID; reasoning fields; supporting-document query includes question and answer | Illustrative internal filenames/schema differ from release; consume audited payloads |
| [WebQSP preprocessing](../../src/dataset/preprocess/webqsp.py#L34) and [retrieval loader](../../src/dataset/webqsp.py#L66) | Separate graph from `dataset[i]['graph']` for every QA, then retrieval within that indexed graph | Not one global WebQSP KG |
| [Retrieval](../../src/utils/graph_retrieval.py#L224) | Node-centered k-hop egos; baseline mean node/relation features; question cosine; top-k; [disjoint merge](../../src/utils/graph_retrieval.py#L110) | Text-only node/edge filtering can differ from graph evidence; fresh/cache top-k differs |
| [ExplaGraphs preprocessing](../../src/dataset/preprocess/expla_graphs.py#L47) and [loader](../../src/dataset/expla_graphs.py#L20) | Full per-record graph/CSV; no cosine/top-k call | Question-conditioned GNN is not retrieval |
| [GNN](../../src/model/gnn.py#L63), [GraphLLM](../../src/model/graph_llm.py#L111), [training](../../train.py#L71), [checkpoint](../../src/utils/ckpt.py#L17), [inference](../../inference.py#L35), [evaluation](../../src/utils/evaluate.py#L47) | Question gating, mean pooling/soft token; description/target slicing; in-place features; per-batch optimizer steps; restore uses `strict=False`; standalone inference does not restore a checkpoint; dataset-specific metrics | Require trained signature-matched restore; execution repairs need tests; relation-aware upgrades are not automatically baseline repairs |
| [Raw verification](raw_data_verification.md) and existing local receipts | 269,574 templates; 119,856 accepted QA; all 29 motifs; structural/name/fact/QA joins passed; no exact graph duplicates under audited signature | Question/paraphrase groups and biomedical correctness remain unverified |
| Historical union audit | Released-template union: 23,019 IDs/89,996 facts; incoming union-egos: max 184 nodes/2,618 facts, 54.1% zero-fact | Different object from paper's reduced KG; rejected adaptation, not current input sizes/resource policy |
| Snippet prefix audit | Three rows' queries equal question + space + answer | Sample-only, not full snippet audit |
| Chosen adaptation | Own graphlet input, internal retrieval, paired full-occurrence BFS/CSV, trainable LoRA, MCQ letter-only output | A public-code adaptation, not literal paper reproduction |

The ignored official checkout was inspected without execution: generation supplies names and endpoint pairs, filtering supplies QA without graph context, extraction uses undirected motifs but exports directed labelled facts, and annotation reads QA-combined `query_text`. Paper OREGANO v2.1 versus script v3, and hydration December 2024 versus README December 2023 remain provenance discrepancies, not reasons to rebuild the KG.

**Removed:** union-KG construction/index, all-template candidate pools, fallback retrieval across dataset graphlets, gold-graphlet exclusion/oracle-only gates, union-ego resource rules, and deduplicated/entity-union merge proposals. Retain historical audit evidence only.

## 2. Confirmed decisions and pending execution parameters

| Decision | Contract |
| --- | --- |
| Dataset | BioGraphletQA only; no original MedQA/PubMedQA mixing |
| Sample | Exactly 3,000 unique QA IDs, no replacement; 13 motifs x 104 + 16 x 103 |
| Sampling/split seed | 42; save explicit quotas, groups and source IDs |
| Splits | Targets 2,400/300/300; each may deviate by at most 60 entries; total 3,000; all 29 motifs in every split |
| Grouping | Reviewed original/MCQ normalized-question constraints approved for sampling; uncertain pair kept conservatively; residual paraphrase risk accepted, not semantic separation certified |
| Training seed | 3 only, same across tracks; no across-seed variance claims |
| LLM | `meta-llama/Llama-3.1-8B-Instruct`; [official native context: 128k](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md); operational cap **8192** including output, subject to GPU validation |
| Main trainable path | LoRA/QLoRA adapters plus GNN/projector; frozen quantized base weights are not a frozen-LLM baseline |
| Baseline encoder | `sentence-transformers/all-roberta-large-v1`, masked mean pooling and L2 normalization |
| Candidate definition | One ego per local graphlet node; `k_hop=2`, explicit incoming/source-to-target PyG flow, induced original directed facts, `augment="none"` |
| Top-k | Public WebQSP example: 20; **approved preprocessing setting: `topk_ego=2`**; same for both views; record coverage rather than changing evidence silently |
| Effective top-k | `min(topk_ego, actual_candidate_count)`; descending cosine then stable local center-ID ties, identical fresh/cache behavior |
| Merge | Preserve baseline disjoint concatenation and multiplicity; no entity-union/dedup intervention |
| Text | Both views serialize every selected node/fact occurrence; no independent text-only top-k |
| Initial answer view | Released BioGraphletQA MedQA-style MCQ, joined to accepted QA's own graphlet; output one uppercase option letter A-E, no justification target |
| Quantization/training | Proposed 4-bit NF4, double quantization, FP16 T4 compute; rank 8/alpha 16/dropout 0.05, `q_proj`/`v_proj`; microbatch 1, accumulation to effective batch 4 |
| Support policy | Retain schema-valid records with `support_status=unreviewed`; no predicate-entailment or biomedical-truth claim |
| Pending | Grouping review/joint split feasibility; encoder revisions, training chat/end-token/mask handling, PyG parity, optimization/placement, selected-view/GPU fit, support-review calibration and user-managed Drive storage/read-back |

Do not silently choose another top-k in one view, drop retrieval because graphlets are small, truncate source questions/options or deduplicate merged evidence to force fit. Letter-only MCQ supervision is an explicitly chosen answer-format change, not truncation of the original explanation. An intentional common parameter change must be validation-designed, versioned and frozen before test. Graphlet size does not prove retrieval is useless or preserves required facts.

### Training configuration register

The [configuration tables and dual-T4 memory gate](training_configuration.md) collect the supplied WebQSP reference settings, verified model/tokenizer facts and proposed QLoRA/GNN/projector settings. The previous approximately 6.5/15 GB per GPU observation is not a measured Llama-3.1 peak. Keep the 8192 ceiling but dynamically pad to actual lengths, not to that ceiling. The proposed two-worker DDP profile uses microbatch 1 and accumulation 2 (global effective batch 4); it replicates weights rather than pooling VRAM. A single-worker pilot instead uses accumulation 4. Neither distributed training nor explicit 4-bit loading exists in the current training path.

### Model and answer-format revision

The current code's 32-token answer and 512-token description caps are implementation defaults, not architectural proof that GRAG cannot generate explanations. Original QA's incompatibility with 4096 tokens remains a user-observed concern until complete inputs are measured with the exact tokenizer. Stored reasoning, filtering text and snippets are not part of our generator prompt. WebQSP uses supplied answer strings, often entity names, not enforced node extraction; ExplaGraphs emits support/counter.

MCQ targets reduce generation and explanation-scoring burden, but questions plus all five options can increase input length. Released rephrasing uses supporting snippets and may ask about concepts absent from the original graphlet. **Short labels do not solve evidence sufficiency.** Audit graph-support status and motif capacity after schema, accepted/template joins and token filtering. Do not automatically classify all joined rows as graph-answerable or force 3,000 by admitting invalid rows.

Llama 3.1's 128k native context does not imply that 128k QLoRA fits the target hardware. Use **8192 from the start**, not 4096, subject to an actual GPU forward/backward gate. Do not change RoPE or automatically increase to 128k. Any operational-cap change invalidates eligibility/budget manifests and requires paired revalidation.

Future shared model integration must register the new model, use its pinned tokenizer chat template rather than Llama 2 `<s>[INST]...[/INST]`, validate assistant/turn termination and padding masks, place the graph soft prefix consistently, and derive projector width from `hidden_size` rather than confuse 4096 hidden dimensions with context length. Measure special/template tokens and the soft position exactly once. Fresh checkpoints are required; this task does not implement that integration.

For each ego, stable entities remain within its input graphlet's 3-5 nodes. For the disjoint merged tensor:

$$
N_{\mathrm{tensor}}=\sum_{c\in S_i}|V_c|,
\qquad
|\mathrm{unique\ KG\ IDs}|\leq |V_{G_i}|.
$$

Thus merged tensor entries can exceed five. Repeated centers' neighborhoods may duplicate source entities/facts; stable KG identity is different from tensor node/fact occurrence identity. No graph outside $G_i$ is accessible.

## 3. Requirement register

| ID | Requirement |
| --- | --- |
| REQ-001 | Shared record-local canonical foundation and correctly separated encoder/cache roles |
| REQ-002 | 3,000 schema/join/token-eligible MCQ QA IDs balanced across 29 motifs |
| REQ-003 | Seed-42 grouped disjoint splits, confirmed size bands and all-motif coverage |
| REQ-004 | Local preprocessing and immutable Drive publication after snapshot/read-back verification |
| REQ-005 | Independent BFS baseline with internal graphlet retrieval |
| REQ-006 | Independent CSV baseline differing only in hard serialization |
| REQ-007 | Separate fixed-retrieval feature swap and record-local retrieval-encoder swap |
| REQ-008 | Measurable graphlet-local, multiplicity, cache, paired-view and execution gates |
| REQ-009 | Matched seed-3 Llama-3.1 LoRA training, 8192-token budget/features and independent checkpoints |
| REQ-010 | Exact option accuracy, invalid-output accounting and evidence-bounded support review with blinded test audit |

## 4. Common preprocessing and inference contract

1. **Immutable raw:** reuse templates, accepted QA and descriptor with verified receipts; reacquire only for a documented integrity failure. Check schema/IDs/names/edges and QA-template joins, not row-position joins.
2. **Per-record normalization:** preserve source KG IDs, names, predicates, directions, edge positions and provenance. Shared feature arrays are storage reuse, not a union graph. Preserve original targets; keep reasoning/annotations audit-only.
3. **Eligibility before sampling/grouped splits:** join successful MCQ records to accepted QA/templates, validate all five options and `cop`, audit support status, and preflight the full operational budget with the exact Llama-3.1 tokenizer. Consume reviewed normalized-question constraints under the explicitly approved residual-risk policy, then jointly satisfy quotas/whole-group allocation using seed 42. This is not global semantic-paraphrase certification. Original accepted motif counts do not prove MCQ/post-filter capacity. Save rejection reasons and before/after motif and label distributions. Select 13 remainder motifs by seeded shuffle; stop for infeasibility rather than oversampling or test-dependent seed search.
4. **Feature caches:** encode node/relation text and question only; cache per-record candidate membership/means with explicit local-to-KG maps. Separate baseline retrieval features from downstream GNN/query features.
5. **Local selection:** cosine against local ego candidates; common effective top-k and tie order on cached/fresh paths. Save scores, ordered centers, source-fact mappings and disjoint occurrence ledger. Edge-free local egos remain candidates with node-mean vectors, not silently discarded relational evidence; log their selection/coverage. Invalid vectors or malformed input fail explicitly.
6. **Shared selection cache:** freeze one selection for baseline BFS/CSV and Track 3 fixed-retrieval runs. Do not reconstruct it from a target, change multiplicity or insert missing evidence because reference coverage is low.
7. **Independent text views:** two commands/caches over the same selection and occurrence ledger, then the same tensors/features/model contract. BFS forest traversal may use weak adjacency, but prints original fact arrows and every non-tree/cycle/reciprocal fact. CSV includes occurrence IDs, stable IDs/names, source, predicate and destination with proper escaping.

Model-visible inputs are rephrased question, all five supplied options, a letter-only instruction and selected own-graphlet evidence. Baseline retrieval query uses the rephrased question only; options are hard-prompt input, not candidate-ranking text unless a separately approved common intervention changes that. `cop` is target only; reasoning, original QA-combined text, `filtering_text`, Answer Node annotations and snippets cannot affect candidates, vectors, roots or scores. Numeric IDs are metadata, not features. Support reviews may inspect targets, but cannot supervise test ranking or choose top-k.

### Preselection token eligibility

For each view $v$, count training and generation separately:

$$
L_{\mathrm{train},v}=L_{\mathrm{chat/input},v}+L_{\mathrm{soft}}+
L_{\mathrm{letter}}+L_{\mathrm{turn-end}},
\qquad
L_{\mathrm{infer},v}=L_{\mathrm{chat/prefix},v}+L_{\mathrm{soft}}+R_{\mathrm{output}}.
$$

Require `max(train_BFS, train_CSV, infer_BFS, infer_CSV) <= 8192`. Chat/input includes instruction, rephrased question, all options and graph text. The approved generation reserve is 8 tokens; the pinned tokenizer verifies one token per A-E letter plus one assistant turn-end token. Never reserve the source reasoning length or expose the gold option in the prompt.

Before final sampling, use a declared conservative, ranking-independent bound over possible local top-k ego selections and both serializers, including disjoint copies and BFS root/order overhead. With 3-5 centers, enumerating admissible selections/root policies is feasible without learned embeddings; alternatively use a proven upper bound, recording conservative exclusions. This avoids fitting on sampled IDs then discovering that one serializer cannot fit. The actual frozen selected views must still pass G7 after retrieval. An audit/reference serializer is not certification of future production formatting.

Overflow exclusions happen **before** frozen splits, identically for both tracks, with no target-content/ranking dependence and no silent truncation. If later actual views or a changed retriever exceed the bound, block and investigate; do not replace test IDs post hoc. Any budget-driven sample is length-selected and must disclose distribution shift.

### Planned artifact layout

`ROOT` denotes ignored local `dataset/biographletqa/processed/`. The tree below describes the **future sampled training snapshot**, not the current unsampled candidate-pool bundle:

```text
ROOT/<snapshot-id>/
  manifest.json
  raw-receipts.json
  canonical/qa.jsonl
  canonical/record-graphlets.jsonl
  groups.jsonl
  quotas.json
  splits/{train,validation,test}.jsonl
  candidates/record-egos.jsonl
  features/<encoder-signature>/<role>/
    vectors.npy
    key-index.json
    manifest.json
  retrieval/<retrieval-signature>/
    selections.jsonl
    occurrence-maps.jsonl
    manifest.json
  views/bfs/<view-signature>/{descriptions.jsonl,forest-facts.jsonl,manifest.json}
  views/csv/<view-signature>/{descriptions.jsonl,manifest.json}
  audit/{eligibility,split-feasibility,selection-coverage,token-budget,gates}.json
  audit/support-review.jsonl
  audit/judge-calibration.json
  publish/{file-checksums,drive-receipt}.json
```

Cache identity includes raw hashes, source graphlet hashes/membership, normalization, split/group policy; encoder ID/revision, tokenizer, input text hashes/template, pooling/normalization/dimension/dtype/truncation; candidate centers/flow/hops/induced facts; score/top-k/ties; disjoint occurrence mapping; serializer/root/order/version; Llama tokenizer/model revision and training budget. Same dimensions alone never justify vector reuse. A feature swap invalidates only downstream descendants, not frozen selections/splits. A retrieval swap invalidates query/candidate vectors, selections and views, not raw/splits.

The implemented CPU candidate-pool command is:

```bash
python -m pip install -r requirements-preprocessing.txt
python -m src.utils.preprocess_biographletqa --build
python -m src.utils.preprocess_biographletqa --verify dataset/biographletqa/processed/SNAPSHOT_ID
```

Use an isolated environment, existing checksum-pinned raw files, official motif catalogue and approved official tokenizer access; see the [README instructions](../../README.md#biographletqa-derived-mcq-candidate-pool-preprocessing-cpu). Replace `SNAPSHOT_ID` with the printed directory name. Existing snapshots are never overwritten. The pool is explicitly **not training-ready**, has no selected retrieval cache/splits/features, and uploads nothing.

Remaining planned training-snapshot command shapes (these entry points/flags do not exist yet):

```text
python -m src.dataset.preprocess.biographletqa --stage normalize
python -m src.dataset.preprocess.biographletqa --stage sample-split --seed 42
python -m src.dataset.preprocess.biographletqa --stage features
python -m src.dataset.preprocess.biographletqa --stage retrieve --k-hop 2 --topk-ego 2 --augment none
python -m src.utils.biographletqa_bfs --selection-manifest <shared-manifest>
python -m src.utils.biographletqa_csv --selection-manifest <shared-manifest>
```

Top-k 2 and the incoming two-hop/disjoint policy are now approved for preprocessing; no cosine ranking has run. Planned fresh run roots are `output/biographletqa/<snapshot-id>/track1-bfs/3/`, `track2-csv/3/`, and `track3/<intervention>/<view>/3/`. Reject cross-view or changed-feature checkpoint reuse; include immutable run signatures and restore verification, not only the current filename/`strict=False` behavior.

## 5. Measurable quality gates

Each future gate records PASS/FAIL/BLOCKED/UNVERIFIED, input signatures, exact command/exit code or manual criteria, counts/denominators, failures and evidence. Failed prerequisites block dependents. No fabricated skips, empty-vector success fallbacks or silent row drops.

| Gate | Required verification | Current state |
| --- | --- | --- |
| G0 contract | MCQ/Llama-3.1/8192 chosen; confirm revisions, chat/end tokens, top-k, output reserve, optimizer/quantization, review and access; no dedup/merge redesign | CPU pool sub-contract approved; training/review settings pending |
| G1 raw | Reuse byte/MD5/SHA-256 receipts; full parsing/source/motif/join accounting; no reacquisition without reason | PASS in CPU consumer: all three raw hashes and full counts/topologies verified |
| G2 canonical | Zero retained structural/identity/MCQ schema/join failures; unchanged options and directed facts; letter mapping valid; graph-support status explicit; no cross-record edges | PASS for 19,958 canonical rows; support explicitly unreviewed, not medically certified |
| G3 sample/split | Paired conservative 8192-token eligibility precedes final selection; exactly 3,000 unique MCQ IDs; 13x104+16x103; all motifs/split; no group crossings; confirmed size bands; report exclusions and label/motif capacity | PASS under explicitly approved normalized-question/risk policy; exact 2400/300/300; no semantic-paraphrase certification |
| G4 candidates/features | Every candidate belongs to its own graphlet; one center per node; pinned flow/edge masks; finite nonzero cosine vectors and compatible spaces; no unreported truncation/error; shuffled-key replay | CPU memberships PASS; feature extraction and Torch/PyG parity pending |
| G5 retrieval/cache | Fresh/cache identical scores within recorded tolerance and exact ordered centers/occurrence hashes; `effective_topk <= candidate_count`; ties/edge-free fixtures; mutation of answer/reasoning/Answer Node/snippets cannot change selection | Pending |
| G6 paired evidence | BFS/CSV independently decode exactly the selected node/fact occurrence multiset; tensors/features unchanged; original text-only filtering cannot omit evidence from one hard view or disagree with soft view | All admissible top-2 text round-trips PASS; actual frozen selections/tensors pending |
| G7 context | Recheck actual frozen BFS/CSV merged views with pinned Llama-3.1 chat tokenizer: all input + soft position + complete option-letter/turn-end or generation reserve <=8192; no slicing; validate preselection bound | Preselection maximum 1635; frozen selected-view recheck pending |
| G8 model/training | Llama-3.1 registration/chat/end-token/projector compatibility; one graph token/example; letter-only loss masks; finite adapter/graph gradients and updates; frozen base; non-mutation/true accumulation; actual GPU training fit, per-device peaks/headroom and full-cap stress test from the configuration register | Pending; no dual-T4 memory measurement |
| G9 paired runs | Same QA/splits/labels, centers/evidence/multiplicity, tensors/features, top-k, seed, LLM, optimizer/update/stopping/tuning budgets; only hard serialization differs; separate view caches/commands/checkpoints | Pending |
| G10 intervention | Feature swap holds selections fixed; retrieval swap stays inside each graphlet and logs changes; no unaligned mixed spaces or simultaneous confounded changes | Pending |
| G11 evaluation | Exact valid A-E option accuracy and invalid-output accounting; calibrated evidence-bounded support review, separate blinded test audit; no test tuning | Pending |
| G12 publication | Immutable local snapshot verified before upload; approved Drive folder ID; file size/SHA-256 full read-back, completion receipt and fresh restore; no credentials in artifacts | Intermediate pool sealed/local read-back PASS; no Drive upload/read-back or training-ready publication |

G5 also logs unique source-fact coverage, repeated tensor occurrences, selected edge-free candidates, per-motif coverage and latency. Input-fact coverage is not proof of target entailment. Reviewed required-fact annotations are evaluation-only. Neither graphlet size nor a low/high coverage result justifies silently replacing retrieval.

Shared baseline correctness work may address top-k/cache consistency, feature failures/mutation, edge occurrence alignment, model masks/context, accumulation and checkpoint identity. Preserve [merge_graphs](../../src/utils/graph_retrieval.py#L110) semantics. If exact legacy handling cannot pass paired evidence/multiplicity gates, report and block rather than silently change deduplication. PyG `GATConv` lacks configured `edge_dim` in current code; validate actual runtime and document any required shared compatibility repair. Do not smuggle relation-aware architecture changes into the BFS/CSV comparison.

Poor BFS accuracy is not an engineering gate failure if evidence/context/training are valid. Diagnose on train/validation: wrong local root, incoming-only traversal, tree-only soft graph, lost cycles/reciprocals, different evidence, truncated qualifiers/targets, stale checkpoint, mutated features, masks/accumulation, parser errors and non-tree fact token positions. A tiny train-only overfit attempt is diagnostic, not a promised accuracy threshold.

## 6. Implementation checklist and traceable tasks

Checkboxes mark complete tasks only; unchecked tasks can be partial or blocked, as recorded below and in the implementation checkpoint. The current batch implements CPU pool preprocessing in [biographletqa.py](../../src/utils/biographletqa.py) and [preprocess_biographletqa.py](../../src/utils/preprocess_biographletqa.py), without importing the heavyweight dataset registry. [Focused unittest fixtures](../../tests/test_biographletqa_preprocessing.py) cover the new contracts. Existing training, retrieval and merge implementations remain unchanged. Actual Torch/PyG/model/GPU and Drive checks remain separate gates.

### Current CPU execution record

**Batch CPU-POOL-001:** completed 26 November 2026, initially completing 9/40 tasks. See the [historical pool batch report](cpu-pool-batch-report.yaml). **Latest CPU-SAMPLE-002: 12/40 tasks complete**; partial work is not checked off. See [task-to-implementation checkpoint](checkpoints/tasks-to-impl.yaml) and [current batch report](batch-report.yaml).

Local intermediate snapshot: [mcq-pool-v1-d1b1828c8a22ff75](../../dataset/biographletqa/processed/mcq-pool-v1-d1b1828c8a22ff75). This ignored directory contains **20 files / 70,638,921 bytes (67.37 MiB)**: 18 payload files plus manifest/completion marker. It may be stored as an intermediate artifact, but `training_ready=false` is intentional.

| Completed preprocessing check | Result |
| --- | ---: |
| Full MCQ entries / explicit schema exclusions | 20,000 / 42 |
| Canonical own-graphlet MCQs / unreviewed support rows | 19,958 / 19,958 |
| Motifs / minimum motif capacity after token preflight | 29 / 265 |
| Record-local incoming two-hop candidates | 93,094 |
| Candidate node/fact occurrences | 274,939 / 509,610 |
| Edge-free candidates, retained and reported | 24,923 |
| Ordered top-2 selections / full prompt tokenizations | 347,648 / 1,390,592 |
| Disjoint preselection merge node/fact occurrence ranges | 2-10 / 0-40 |
| Token overflows at 8192 / maximum complete allowance | 0 / 1,635 |
| Provisional normalized-question groups | 19,950 |
| Non-singleton groups / largest group | 8 / 2 |
| Additional word-trigram Jaccard >=0.8 review pairs | 0 |
| Focused unittest results | 10 passed; 0 failed; 0 skipped |
| Independent canonical/raw graph round-trips | 19,958 matched |

An empty lexical queue is **not semantic-paraphrase clearance**. Review the [provisional groups](../../dataset/biographletqa/processed/mcq-pool-v1-d1b1828c8a22ff75/groups/provisional.jsonl) and [review status](../../dataset/biographletqa/processed/mcq-pool-v1-d1b1828c8a22ff75/groups/review-status.json); do not auto-promote them to verified groups. No egos were discarded for being edge-free; future cosine-selection coverage must report their effect rather than inserting gold evidence.

**User review and subsequent sampling approval, 26 November:** [review decisions](grouping_review_decisions.json) preserve seven **keep together** selections and one **uncertain** selection (QA IDs 53047/54094). The user explicitly approved proceeding with these normalized-question constraints, keeping the uncertain pair together conservatively and disclosing remaining paraphrase risk. This unblocks operational sampling without declaring that pair a confirmed duplicate or certifying the rest of the pool. The worksheet was removed after receipt validation. The sealed source pool remains unchanged.

The pool includes canonical QA/graphs, all candidate memberships, per-record token eligibility, rejection ledger, provisional groups/question fingerprints/review queue, pinned tokenizer assets, policies, raw receipts, audit summaries and checksums. It excludes original reasoning/snippets/answers from model inputs, final sampling/splits, feature vectors, learned retrieval selections, selected-view caches and training checkpoints.

### Frozen 3,000-ID sampling execution

**CPU-SAMPLE-002:** [sample manifest](../../dataset/biographletqa/processed/mcq-3000-v1-c21eb0f069206215/manifest.json), [quotas](../../dataset/biographletqa/processed/mcq-3000-v1-c21eb0f069206215/quotas.json), [split manifests](../../dataset/biographletqa/processed/mcq-3000-v1-c21eb0f069206215/splits) and [sampling audit](../../dataset/biographletqa/processed/mcq-3000-v1-c21eb0f069206215/audit/sampling.json). This new portable snapshot has **25 files / 32,316,078 bytes (30.82 MiB)**, with `status=sampled_splits_complete` and `training_ready=false`. Source IDs are not JSONL row numbers.

| Sampling check | Verified result |
| --- | --- |
| Unique unchanged QA/graph/candidate/token rows | 3,000 per artifact |
| Motif quotas | 13x104 + 16x103 = 3,000 |
| Remainder motifs, seeded order | 19, 15, 11, 23, 22, 7, 6, 13, 12, 16, 10, 25, 20 |
| Train / validation / test | 2,400 / 300 / 300; zero deviation from targets |
| Motifs in each split | All 29 |
| Partially selected groups / cross-split groups | 0 / 0 |
| Selected reviewed pair | 29774/48173, both train |
| Other reviewed pairs, including uncertain pair | Both members unselected; no forced inclusion |
| Token-ineligible pool rows / eligible but unsampled | 0 / 16,958 |
| Source schema exclusions, retained ledger | 42 |
| Sample paired allowance min / median / p95 / p99 / max | 295 / 576 / 1319 / 1431 / 1551 |
| Unit tests / reversed and shuffled source-order replay | 16 passed / identical IDs and splits |
| Biomedical support / global semantic separation | Unreviewed / not certified |

[Sampler implementation](../../src/utils/sample_biographletqa.py): first freeze the seed-42 remainder motifs and positive per-split motif cells (10/11 per motif in validation and test, train receives the remainder). Independently shuffle sorted group IDs once with seed 42; jointly select/place entire eligible groups that fit those cells, weighting split choice by remaining capacity. Eligibility of every member is required; no partial groups, label quotas, option shuffling, answer-driven priorities or seed retries. **Completion proof:** eligible singleton capacity for every motif is at least its entire 103/104 quota (minimum capacity 265), so scanning all groups must fill every remaining cell even if no non-singleton fits. Unsupported singleton capacity stops explicitly for joint-solver/policy review; it is not misreported as global infeasibility.

Label counts (A/B/C/D/E): train **879/457/743/175/146**, validation **127/51/92/9/21**, test **108/57/95/20/20**. These are post-selection diagnostics, not selection inputs. The released label imbalance remains, including only nine validation D targets.

The split is **QA-group-disjoint under the approved policy, not KG-entity/fact-disjoint**. Independent stable-ID diagnostics found shared entities/directed-predicate facts: train-validation **517/1119**, train-test **505/1104**, validation-test **272/593**. Identical full graph fingerprints across each split pair: **0**, using sorted stable nodes (including isolates) and directed facts with multiplicity; names/local indices are ignored. These measurements did not change seeds, quotas or IDs.

Fresh-process checksum/semantic verification, independent comparison of every selected payload to its parent, and randomized input-order replay passed. The child binds the parent manifest and review receipt hashes, carries the complete pool group constraints and selected question fingerprints, and includes tokenizer assets for later offline token checks. The parent completion/checksums still pass unchanged. Shared sealing now supports both explicit preprocessing statuses; it does not mark either artifact training-ready.

Build command executed with the isolated CPU audit environment:

```bash
TOKENIZERS_PARALLELISM=false python -m src.utils.preprocess_biographletqa --build
python -m src.utils.preprocess_biographletqa --verify dataset/biographletqa/processed/mcq-pool-v1-d1b1828c8a22ff75
python -m unittest discover -s tests -p 'test_biographletqa_preprocessing.py' -v
```

Verification ran in a separate process using system Python without ML dependencies. All 18 payload hashes plus manifest binding passed; a separate full read-back checked canonical identities, unchanged raw graph fields, all incoming candidate memberships, group partitioning and exact replay of the prior reference token statistics. Existing scientific raw files were read only. The user will perform Drive storage later; this batch made no cloud writes.

### 1.1 Freezing the execution contract

**Requirements:** REQ-001, REQ-008, REQ-009, REQ-010.

- [ ] T001 [Plan:1.1] Record confirmed decisions and approve pending parameters at G0, including graph-conditioned input and target exclusion. **Partial:** CPU pool sub-contract approved; training/review parameters remain open.
- [x] T002 [Plan:1.1] Classify shared runtime repairs versus enhancements using the direct code trace; explicitly exclude dedup/merge changes.
- [ ] T003 [Plan:1.1] Freeze exact MCQ accuracy/invalid parsing, validation-only support-review calibration, Llama-3.1 chat/end-token/8192 budgets, revisions and run signatures before test.

### 1.2 Reusing raw integrity and motif authority

**Requirements:** REQ-001, REQ-002, REQ-008.

- [x] T004 [Plan:1.2] Implement receipt-aware raw reuse/integrity checks; refuse partial or mismatched files and log any justified reacquisition.
- [x] T005 [Plan:1.2] Preserve audited motif authority IDs 1-29 and undirected shapes, excluding ID 0 without changing directed source facts.
- [x] T006 [Plan:1.2] Add bounded streaming/schema/source-ID failure fixtures and complete parse accounting; pass G1.

### 2.1 Normalizing QA and graphlets independently

**Requirements:** REQ-001, REQ-002, REQ-003, REQ-008, REQ-010.

- [x] T007 [Plan:2.1] Build the per-record canonical adapter preserving KG IDs, local endpoints, labels, directions, edge positions, names and provenance.
- [x] T008 [Plan:2.1] Join MCQ/accepted QA/templates, validate options/cop and graph-support status; perform conservative paired exact-tokenizer eligibility before sampling; isolate target/reasoning from retrieval.
- [x] T009 [Plan:2.1] Verify record round-trips, duplicate names with distinct IDs, reciprocal/cycle/parallel fixtures and no cross-record graph connections; pass G2.

### 2.2 Freezing grouped sampling and splits

**Requirements:** REQ-002, REQ-003, REQ-008, REQ-009.

- [x] T010 [Plan:2.2] Consume reviewed normalized-question constraints under explicit residual-risk approval; retain uncertain pair conservatively; report post-filter MCQ motif/label capacity and proven joint feasibility. No global paraphrase-certification or graph dedup/merge claim.
- [x] T011 [Plan:2.2] Jointly allocate seed-42 quotas and whole-group splits; save source IDs, group IDs, 13 remainder motifs and actual counts. **Complete:** new immutable 3,000-row snapshot; exact 2400/300/300.
- [x] T012 [Plan:2.2] Verify 3,000 unique preflight-eligible MCQ IDs, quotas/all motifs, 60-entry bands, no group crossing, rejection accounting and order-independent replay; pass G3. **Complete under approved grouping policy:** independent parent readback and shuffled-input replay pass.

### 3.1 Defining candidates inside each graphlet

**Requirements:** REQ-001, REQ-008, REQ-010.

- [x] T013 [Plan:3.1] Define one `k_hop=2` ego per local input node using pinned explicit flow and original induced directed facts; no union/global pool.
- [ ] T014 [Plan:3.1] Persist record/center/edge occurrence membership and baseline disjoint merge maps; distinguish stable identities from tensor occurrences without deduplication. **Partial:** all candidate memberships persisted; selected merge/tensor maps await cosine retrieval.
- [x] T015 [Plan:3.1] Test local-only membership, incoming/edge-free/cycle/reciprocal fixtures and answer/annotation independence; report actual candidate/merged counts.

### 3.2 Caching baseline graph and query features

**Requirements:** REQ-001, REQ-004, REQ-008, REQ-009.

- [ ] T016 [Plan:3.2] Pin baseline encoder/tokenizer/pooling/normalization/dimensions and batch tokenization; replace silent embedding-error paths in future shared implementation.
- [ ] T017 [Plan:3.2] Cache node/relation/question and candidate-mean vectors with key maps and role signatures; reuse vectors without joining graphs.
- [ ] T018 [Plan:3.2] Verify finite nonzero cosine inputs, compatible dimensions/spaces, no unreported truncation, shuffled-key replay and measured local resources; pass G4.

### 3.3 Freezing common record-local selections

**Requirements:** REQ-001, REQ-005, REQ-006, REQ-008, REQ-009, REQ-010.

- [ ] T019 [Plan:3.3] Apply baseline mean-feature cosine, common effective-top-k and deterministic ties on fresh/cache paths, including fewer candidates than requested top-k.
- [ ] T020 [Plan:3.3] Freeze shared ordered centers/scores and selected source-fact/tensor occurrence maps; preserve disjoint multiplicity.
- [ ] T021 [Plan:3.3] Test replay and answer/reasoning/Answer Node/snippet mutations; report input-fact and reviewed required-fact coverage separately; pass G5.

### 4.1 Building paired text views and verified publication

**Requirements:** REQ-004, REQ-005, REQ-006, REQ-008, REQ-009.

- [ ] T022 [Plan:4.1] Add independent BFS forest/non-tree and escaped CSV commands/caches reading one immutable selection; preserve every occurrence and fact direction. **Partial:** lossless serializer/decoder functions and exhaustive preselection checks exist; independent frozen-selection commands/caches await retrieval.
- [ ] T023 [Plan:4.1] Decode both views and compare hard/soft hashes; recheck actual Llama-3.1 full chat/input/letter/end-token or generation-reserve budgets against 8192 and the preselection bound; pass G6/G7. **Partial:** all possible approved top-2 text combinations pass; actual selected tensors/features remain unbuilt.
- [ ] T024 [Plan:4.1] Verify local snapshot checksums, then publish to approved Drive folder ID with full read-back/completion receipt and fresh-runtime restore; pass G12 before cloud consumers. **Partial:** intermediate pool local checksums/read-back pass; user-managed Drive upload and remote read-back have not run.

### 5.1 Running Track 1: baseline BFS

**Requirements:** REQ-005, REQ-008, REQ-009, REQ-010.

- [ ] T025 [Plan:5.1] Integrate lazy own-graphlet samples and BFS descriptions with question-conditioned GNN/pooling/projector and trainable LoRA/QLoRA; bind BFS signatures.
- [ ] T026 [Plan:5.1] Test Llama-3.1 chat/end-token and projector compatibility, letter-only masks/no gold suffix, adapter/graph updates, non-mutation/accumulation, fresh restore and actual 8192-budget GPU fit; pass G8.
- [ ] T027 [Plan:5.1] Run train-only smoke/overfit diagnosis, seed-3 baseline and validation selection under independent BFS run/checkpoint root; retain all failures.

### 6.1 Running Track 2: baseline CSV

**Requirements:** REQ-006, REQ-008, REQ-009, REQ-010.

- [ ] T028 [Plan:6.1] Load identical IDs/splits/selections/occurrences/tensors/features and shared model fixes; change only hard text to CSV with independent manifests.
- [ ] T029 [Plan:6.1] Verify paired budgets, update/stopping rules, seed and checkpoint rejection across views; pass G8/G9.
- [ ] T030 [Plan:6.1] Train a fresh seed-3 CSV LoRA/GNN/projector run with the same validation protocol and tuning budget; never initialize from BFS checkpoint.

### 7.1 Running Track 3: fixed-retrieval feature swap

**Requirements:** REQ-001, REQ-007, REQ-008, REQ-009, REQ-010.

- [ ] T031 [Plan:7.1] Declare one feature-encoder hypothesis (BioLinkBERT/SapBERT only after objective/pooling suitability checks), immutable revision and compatible downstream dimensions.
- [ ] T032 [Plan:7.1] Rebuild downstream node/relation/aligned-question features for unchanged baseline selected occurrences; retain baseline retrieval vectors, scores and evidence.
- [ ] T033 [Plan:7.1] Retrain compatible GNN/projector and fresh LoRA using same seed/splits/budgets and a declared fixed text view or paired views; pass G10 without attributing combined changes to one encoder.

### 7.2 Running Track 3: retrieval-encoder swap

**Requirements:** REQ-001, REQ-007, REQ-008, REQ-009, REQ-010.

- [ ] T034 [Plan:7.2] Declare a separate retrieval-encoder intervention, holding raw/splits/local ego definitions/hops/top-k/merge and downstream baseline features fixed unless another intervention is explicitly isolated.
- [ ] T035 [Plan:7.2] Recompute query/candidate vectors and cosine selections inside each graphlet; version changed scores/evidence/coverage and regenerate matched views.
- [ ] T036 [Plan:7.2] Train fresh LoRA/GNN/projector on this separately named local-retrieval intervention; pass G10 and do not mix encoder/architecture changes or claim guaranteed gains.

### 8.1 Evaluating and reporting frozen results

**Requirements:** REQ-008, REQ-009, REQ-010.

- [ ] T037 [Plan:8.1] Freeze exact option/invalid-output parsing and calibrate evidence-bounded support review on validation; freeze rubric/thresholds/configurations/checkpoints before test.
- [ ] T038 [Plan:8.1] Score/status-account every frozen test ID and approved track output, preserving generation/judge failures, ambiguity/NIL and insufficient evidence in denominators.
- [ ] T039 [Plan:8.1] Conduct separate blinded stratified test audit; report human agreement, paired group-aware uncertainty, per-motif/coverage/unsupported-claim diagnostics and one-seed limitations without retuning.
- [ ] T040 [Plan:8.1] Verify restored snapshots/views/features/checkpoints and report final reproducibility, rejected adaptations, negative results and unresolved scientific/runtime gates; pass G11.

## 7. MCQ evaluation and claim boundaries

- **Primary MCQ metric:** exact option accuracy over all frozen IDs. Target is one uppercase A-E letter mapped to unchanged supplied options; normalize only declared whitespace/case, reject explanations/multiple letters/invalid outputs rather than extracting a favorable letter. Generation failures and invalid outputs remain incorrect in the denominator. Save raw outputs and option/label distributions. No explanation generation or entity-F1 requirement for primary scoring.
- **Evidence-bounded judge:** pin separate model/revision/temperature/prompt/schema. Every track uses the same per-QA audit evidence packet of provenance-checked facts and actually verified source spans. Reference answers are comparison material, not medical truth. Require supported/partial/contradicted/unsupported/insufficient-evidence labels with validated fact/span citations and omissions. A correct claim absent from retrieved facts is not retrieval success.
- **Audit-only snippets:** answer-conditioned released snippets may support disclosed audits after source/span verification; they never enter generator/retriever selection. Only three snippets rows were checked, not the full file.
- **Validation calibration:** proposed 50-100 stratified validation IDs across motifs, reviewing actual outputs; proposed >=80% label agreement and kappa >=0.60 require approval and uncertainty reporting. Failed calibration blocks treating judge scores as sole primary evidence.
- **Separate blinded test audit:** proposed 50-100 test IDs after all choices freeze; blind track labels/output order. No test-based model/retrieval/judge/threshold tuning. Track repeated outputs and reviewer workload separately from unique QA IDs.
- **Output accounting:** score or explicit failure/unscorable status for every output; actual frozen test size is 240-360, not assumed 300. Test generation errors stay in the denominator. Judge citation/schema/refusal/injection/reordering checks must report failures and retries.
- **Reporting:** exact option accuracy, motif-macro/per-motif and option-position diagnostics, invalid outputs, evidence/support status, source-fact selection coverage, repeated occurrences, budget exclusions and runtime resources. A correct letter is not a medically justified explanation or proof of graph use. Entity/alias diagnostics are optional for option content, not primary answer scoring.

The pilot is motif-balanced, not population-weighted or an official split. One training seed and small motif-specific test counts do not establish robust superiority. BioLinkBERT/SapBERT benefits, complete graphlet evidence sufficiency, all-target biomedical truth, full snippet behavior and GPU fit remain unproven.

## 8. Dependencies and requirement mapping

```text
G0 contract + G1 verified raw reuse
  -> G2 canonical
  -> paired preselection 8192-token eligibility + separate grouping verification -> G3 sample/splits
  -> G4 local candidates/features
  -> G5 common retrieval/cache
       |-> independent BFS view
       `-> independent CSV view
  -> G6 paired evidence + G7 context
  -> G12 verified snapshot/publication/restore for cloud consumers
  -> G8 model/gradient/resource tests
  -> separate Track 1 and Track 2 runs -> G9 paired baseline
  -> separately declared Track 3 feature or retrieval swap -> G10
  -> validation calibration/freeze -> G11 held-out evaluation/audit
```

View generation is independent after G5, but matched training waits for both views' evidence/context checks. Publication follows verified local snapshots; cloud consumers wait for read-back/restore. Track 3 needs baseline diagnoses, not positive BFS results. Runtime validation uses exact covering tests and actual approved hardware; unavailable capabilities leave gates UNVERIFIED, never simulated PASS.

| Requirement | Plan items | Tasks | Planned evidence |
| --- | --- | --- | --- |
| REQ-001 | 1.1,1.2,2.1,3.1,3.2,3.3,7.1,7.2 | T001-T009,T013-T021,T031-T036 | Record-local manifests, features/selection identities, invalidation tests |
| REQ-002 | 1.2,2.1,2.2 | T004-T012 | MCQ authority/joins, paired preselection token eligibility and quotas |
| REQ-003 | 2.1,2.2 | T007-T012 | Group/split IDs, feasibility and disjoint replay |
| REQ-004 | 3.2,4.1 | T016-T018,T022-T024 | Local resources, snapshot/read-back/restore |
| REQ-005 | 3.3,4.1,5.1 | T019-T027 | Local retrieval, independent BFS cache/command/run |
| REQ-006 | 3.3,4.1,6.1 | T019-T024,T028-T030 | Same selection, independent CSV cache/command/run |
| REQ-007 | 7.1,7.2 | T031-T036 | Isolated feature versus local retrieval interventions |
| REQ-008 | 1.1,1.2,2.1,2.2,3.1,3.2,3.3,4.1,5.1,6.1,7.1,7.2,8.1 | T001-T040 | Named gates with measured counts and failures |
| REQ-009 | 1.1,2.2,3.2,3.3,4.1,5.1,6.1,7.1,7.2,8.1 | T001-T003,T010-T012,T016-T040 | Matched LoRA/context/features, seed and checkpoint controls |
| REQ-010 | 1.1,2.1,3.1,3.3,5.1,6.1,7.1,7.2,8.1 | T001-T003,T007-T009,T013-T015,T019-T021,T025-T040 | Exact MCQ scoring/invalid outputs, coverage and calibrated support audits |

The revised checklist has **13 plan items and 40 tasks**, not the obsolete 14-item/53-task corpus plan. [Spec-to-plan](checkpoints/spec-to-plan.yaml) and [plan-to-tasks](checkpoints/plan-to-tasks.yaml) describe mapping coverage, not runtime PASS. Actual completion is recorded in [tasks-to-implementation](checkpoints/tasks-to-impl.yaml): 12 complete, 5 partial, 0 blocked, 23 pending.

**Next gate:** pin/extract baseline features, run local cosine retrieval, freeze shared selections and actual paired views, validate training integration/GPU fit, then train/evaluate under the declared protocol. Neither the full pool nor the frozen 3,000-ID snapshot is yet training-ready or a graph-answerability certificate.
