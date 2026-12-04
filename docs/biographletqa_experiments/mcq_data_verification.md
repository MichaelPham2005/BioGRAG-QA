# BioGraphletQA-Derived MCQ: Release Audit and Llama 3.1 Budget Gate

**Date:** 26 November 2026  
**Verdict:** full release integrity/schema/join/motif audit and pinned official-tokenizer **reference** audit completed. All 19,958 valid MCQs fit within 2,048 positions under the declared reference policy; production serializers, support/grouping eligibility and GPU training fit remain unverified. No final sample/splits or model training.

**Later CPU implementation follow-up:** the [candidate-pool execution](plan.md#current-cpu-execution-record) promoted these serializers into reusable, independently decoded functions and reproduced all token statistics over every approved top-2 combination. The subsequent [grouped sampling execution](plan.md#frozen-3000-id-sampling-execution) froze 3,000 unchanged IDs and exact 2400/300/300 splits after explicit normalized-question/risk approval. The sample's conservative paired maximum is 1551 positions. This report retains its original reference-audit scope; actual cosine-selected views/tensors/features and GPU fit remain pending, support stays unreviewed, and global semantic separation is not certified.

## 1. Selected research adaptation

The user approved:

- `meta-llama/Llama-3.1-8B-Instruct`, with an **8192-token operational total cap** subject to actual GPU validation.
- Audit released MedQA-style MCQs first; supervise one option letter A-E, no explanation generation.
- Join/select/filter existing BioGraphletQA records and views into a versioned research derivative, keeping **each QA's graphlet separate**.
- No new question/option generation, union KG, cross-record retrieval, merge/dedup change or external MedQA/PubMedQA mixing.

Llama 3.1's [official model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md) reports **128k native context**. That is not our training budget or a GPU-fit measurement. The historical [review prompt](session_review_prompt.md) specified Llama 2/4096; this follow-up supersedes those choices without editing the prompt's provenance.

## 2. Release integrity

| Field | Verified value |
| --- | --- |
| Source | [Zenodo release 17381119](https://zenodo.org/records/17381119) |
| File | `20_000_qwen3_MedQA_rephrase.jsonl` |
| Format | One top-level JSON object keyed by source ID, not line-delimited records |
| Bytes | 221,576,076; equals published size |
| MD5 | `ad393a8bffd17160e7358af619c490cb`; equals published checksum |
| SHA-256 | `dd01c571ac6787cbe09ff0a54eb38fb356583abe8ad10de107d535b01f37ae90` |

The file was downloaded to a separate `.part` path, promoted only after size/MD5 verification, and retained in ignored raw storage. Existing templates/accepted QA/descriptor were reused, not redownloaded or modified.

Local [machine-readable audit/receipt](../../dataset/biographletqa/raw/mcq-release-audit.json) and [MCQ raw file](../../dataset/biographletqa/raw/20_000_qwen3_MedQA_rephrase.jsonl) are Git-ignored workspace resources, not promised GitHub-clone links.

## 3. Full-file schema and joins

| Check | Count |
| --- | ---: |
| Top-level MCQ entries | 20,000 |
| Source-key/embedded-ID mismatches | 0 |
| Repeated top-level keys detected | 0 |
| `status=success` | 19,976 |
| `status=failed_after_retries` | 24 |
| Entries joined to accepted QA by source ID | 20,000 |
| Strict schema-valid successful MCQs | **19,958** |
| Schema-valid MCQs without accepted join | 0 |
| Schema-valid accepted graphlets matching templates | 19,958 |
| Schema-valid joined graph mismatches | 0 |
| Rejected by strict schema rules | **42** |

Validation requires source-key/ID alignment, nonempty question, five nonempty options, distinct option text after declared leading-label/case/whitespace comparison, and one valid A-E `cop`. Target casing is normalized to uppercase only after validity checks; raw values remain unchanged. No content or target is generated/repaired.

Rejection reasons overlap:

- 24 failed records have missing question/options/target.
- 33 records have invalid `cop` (including the 24 failures). Examples include `a,d`, `a,b`, `abc` and `opc`; these are rejected, not interpreted as a convenient correct letter.
- 9 records have duplicate option text under the tested normalization, excluding missing-option rows.
- The union is 42 exclusions: 24 failed entries plus 18 nominally successful malformed entries.

Every entry includes `id`, `qa`, `medQA_similar`, `snippets`, `status`, and `medQA_rephrase`. Valid MCQ objects contain question, `opa`-`ope`, reasoning and `cop`. Generator input uses **only question/options plus internally retrieved own-graphlet evidence and task instruction**. `qa`, reasoning, similar examples, snippets and `cop` stay outside retrieval/inference input.

This audit checks file/schema/join structure, not biomedical correctness or whether each option is scientifically distinct.

## 4. Capacity before token/support/grouping filters

| Motif | Schema-valid joined MCQs |
| --- | ---: |
| 1 | 727 |
| 2 | 301 |
| 3 | 656 |
| 4 | 761 |
| 5 | 889 |
| 6 | 758 |
| 7 | 731 |
| 8 | 845 |
| 9 | 567 |
| 10 | 630 |
| 11 | 713 |
| 12 | 684 |
| 13 | 669 |
| 14 | 732 |
| 15 | 611 |
| 16 | 857 |
| 17 | 723 |
| 18 | 446 |
| 19 | 571 |
| 20 | 924 |
| 21 | 575 |
| 22 | 770 |
| 23 | 760 |
| 24 | 727 |
| 25 | 628 |
| 26 | 524 |
| 27 | 265 |
| 28 | 912 |
| 29 | 1,002 |
| **Total** | **19,958** |

All 29 motifs currently exceed the 103/104 quota; the smallest is motif 27 with 265. This proves **schema/join-stage capacity only**, not capacity after token/support/group filters or feasible whole-group splits.

Correct-option counts are A=7,489; B=3,709; C=5,993; D=1,439; E=1,328. Option A represents approximately 37.5% of these schema-valid rows. Preserve and report option-position imbalance; do not silently shuffle options or impose a new label-balance quota. The final motif-balanced sample's label distribution remains unmeasured.

Question plus option-text character lengths: minimum 103, median 431, maximum 1,396. These exclude graph serialization, chat/instruction tokens and output reserve and are **not token counts**.

## 5. Exact tokenizer gate and complete budget

Earlier official loads returned HTTP 401 and the first credential-presence check was false. After the user's subsequent CLI login, `hf auth whoami` and official tokenizer/config access succeeded. This resolves the authentication blocker; no credential value was printed or stored in either report. No mirror was used and no model weights were downloaded.

| Verified item | Value |
| --- | --- |
| Official model/tokenizer | `meta-llama/Llama-3.1-8B-Instruct` |
| Immutable revision | `0e9e39f249a16976918f6564b8830bc894c89659` |
| Native context / hidden size | 131,072 positions / 4,096 dimensions |
| Attention / KV heads / layers | 32 / 8 / 32 |
| Tokenizer implementation | `PreTrainedTokenizerFast` |
| Audit libraries | Transformers 4.57.6; tokenizers 0.22.2; huggingface_hub 0.36.2; Jinja2 3.1.6 |
| Chat-template SHA-256 | `e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65` |
| Standalone A-E token IDs | A=32; B=33; C=34; D=35; E=36; one token each |
| Assistant end token | `<\|eot_id\|>` = 128009; one token |
| Padding token | Not configured by tokenizer; explicit future masks/padding policy required |

### Reference policy and measured scope

The local audit enumerated **347,648 ordered pairs of distinct centers** over all 19,958 schema-valid joined records, with no learned embeddings/ranking. For each center it built an incoming two-hop neighborhood and induced original directed facts. Each pair kept disjoint copies, including repeated entities/facts.

Reference policy `reference-incoming-2hop-top2-weak-bfs-center-first-v1` fixes BFS roots to their ego centers, visits weak-adjacency neighbors in ascending source-local index, and starts disconnected forest components in ascending index. It prints every node and original directed fact occurrence, including non-tree facts; CSV writes separate properly escaped node/fact tables over the same occurrences. This is a declared **reference implementation**, not the existing lossy BFS helper or an implemented production adapter. It does not bound arbitrary alternative roots, serializers, extra fields or a different top-k.

For every ordered selection and both views, the audit tokenized the full official chat template separately for training and inference: **1,390,592 full prompt tokenizations**. The system instruction was:

```text
Answer the multiple-choice question using the supplied graph evidence. Return exactly one uppercase letter A, B, C, D, or E. Do not explain.
```

The user message contains `Graph evidence:`, complete reference graph text, `Question:` with the rephrased question and `Options:` with all five unchanged option texts labelled A-E. Chat date is pinned to `26 Nov 2026`. No snippets, original QA, reasoning or correct-option suffix enter the inference input. Training appends only the valid uppercase target and assistant turn-end.

The audit includes **one soft-prefix position** and **8 generated-token reserve positions** for inference. Every full training encoding was checked to end in exactly the one-letter token plus token 128009. Thus 8 is sufficient to reserve the reference target plus its terminator; it does not guarantee a model follows the requested output format.

The table summarizes each record's **maximum over ordered selections**, not a final retrieved sample's length distribution. Quantiles use sorted nearest-lower indices `floor((n-1)*p)`.

| Positions including complete input and allowances | Minimum | p50 | p95 | p99 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| BFS training, including letter and turn-end | 275 | 560 | 1,362 | 1,433 | 1,629 |
| BFS inference, including 8-token reserve | 281 | 566 | 1,368 | 1,439 | **1,635** |
| CSV training, including letter and turn-end | 241 | 479 | 1,074 | 1,137 | 1,335 |
| CSV inference, including 8-token reserve | 247 | 485 | 1,080 | 1,143 | 1,341 |
| Paired maximum across both modes/views | 281 | 566 | 1,368 | 1,439 | **1,635** |

The maximum record was source ID 36506. Raw records were not truncated or modified.

| Hypothetical total ceiling | Paired reference fit | Reference overflow exclusions |
| --- | ---: | ---: |
| 1,024 | 16,758 | 3,200 |
| 2,048 | **19,958** | **0** |
| 4,096 | **19,958** | **0** |
| 8,192, the agreed operational ceiling | **19,958** | **0** |

At 2,048 and above, the motif/label counts in Section 4 are unchanged; minimum motif capacity remains 265. This establishes reference token capacity only, not graph support or grouped-split feasibility. It also shows why the old 1,024-position configuration should not be copied without checking: about 16.0% fail the conservative paired reference test there.

The ignored [tokenizer receipt](../../dataset/biographletqa/raw/mcq-tokenizer-audit.json) records the source/config/template/script hashes, library versions, instruction, policy, counts, quantiles and per-threshold motif/label distributions. The session-only audit script is retained locally; no production pipeline was added. The original [release receipt](../../dataset/biographletqa/raw/mcq-release-audit.json) now records successful tokenizer access.

### Production budget and remaining gates

Keep the agreed **8192 ceiling**, but **dynamically pad to actual microbatch length**, not to the ceiling. Reference lengths suggest this workload need not routinely allocate an 8192-position training sequence. See the [training configuration tables and VRAM gate](training_configuration.md) for the dual-T4 proposal, analytical memory sizes and required pilot; no new GPU measurement was possible in this CPU tokenizer audit.

Before final 3,000-ID selection, production eligibility must use the pinned tokenizer and a conservative ranking-independent bound covering its declared local ego selections/BFS roots, disjoint multiplicity and both actual serializers. Count:

```text
training:  chat/instruction + question + all options + graph text
           + soft-prefix positions + option-letter target + assistant turn end
inference: chat/instruction + question + all options + graph text
           + soft-prefix positions + declared generation reserve
```

Require the maximum of both modes and both views to be <=8192. The 8-token reserve has passed the reference label/end-token check; production formatting, placement and loss masks still need tests. Reject overflow records before grouped sampling, retaining reasons/motif/label distributions. Recheck actual frozen selected views after retrieval. Never silently truncate options/facts or replace held-out IDs after overflow.

These results do **not** certify both unimplemented production views, compatibility of original open-QA records with 4096 tokens, or QLoRA training fit at 8192 on T4s. Changing the reference assumptions invalidates its bound; do not carry the 1,635 maximum into a different serializer without remeasurement.

## 6. Short-output task versus graph support

The [official MCQ rephrasing script](../../BioGraphletQA/6_rephrasing/1_qa_rephrasing_MedQA.py#L123) asks for snippet-supported MCQs and standalone reasoning using biomedical knowledge. The [yes/no/maybe rephrasing script](../../BioGraphletQA/6_rephrasing/3_qa_rephrasing_PubMedQA.py#L129) likewise targets snippet/context-based decisions. Their joins to graphlets do not prove complete graph answerability.

A bounded check of source ID 2 illustrates both possibilities: its correct option refers to non-ATPase subunit 6 and SEM1, which are named in its four-node graphlet, but the exported predicates are `acts_within`. Name overlap alone does not validate every mechanistic claim or distractor. This is a structural observation, not biomedical adjudication.

GRAG can generate prose; current short text/target caps are implementation defaults. Letter-only supervision is our explicit research-task choice, reducing justification-generation/evaluation burden. It is not proof that reasoning becomes unnecessary or that medical correctness follows from choosing the supplied label.

**Remaining gates:** declared production serializers/conservative bound, graph-support policy, grouping/feasibility, exact label parsing, Llama-3.1 chat/end-token/projector compatibility, fresh LoRA/graph checkpoints, GPU gradient/memory fit and blinded support audits. Official authentication/tokenizer access is no longer blocked. See the [revised experiment plan](plan.md) and [training configuration register](training_configuration.md).
