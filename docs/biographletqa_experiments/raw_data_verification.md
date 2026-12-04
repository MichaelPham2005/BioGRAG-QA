# BioGraphletQA: Verified Raw Release and Corrected Assumptions

## Scope and verdict

**26 November follow-up:** the original templates/accepted-QA audit below is unchanged in scope. A separately authorized full released-MCQ audit and Llama-3.1/8192 operational-budget review are recorded in the [MCQ audit report](mcq_data_verification.md). MCQ schema/join capacity is not tokenizer/support/grouping feasibility.

The complete `templates.jsonl` and accepted-QA `filtered_ds.jsonl` from [Zenodo release 17381119](https://zenodo.org/records/17381119) were downloaded and checked against published byte counts and MD5 checksums. Local SHA-256 hashes were also recorded.

**Raw integrity and the structural checks described below passed. This is not a medical-truth, split-feasibility, tokenizer-budget, or model-training PASS.**

Local machine-readable provenance:

- [Download receipts](../../dataset/biographletqa/raw/download-receipt.json)
- [Full structural audit](../../dataset/biographletqa/raw/full-release-audit.json)
- [Bounded evidence-query audit](../../dataset/biographletqa/raw/evidence-prefix-receipt.json)

These raw/local audit files are Git-ignored; links are for this workspace and are not promised to resolve in a GitHub clone. The findings and checksums below remain available in this tracked report.

## 1. Artifact integrity

| Artifact | Verified bytes | Published MD5 |
|---|---:|---|
| `templates.jsonl` | 200,785,508 | `360a97031b24d32c4a325f0114b0387d` |
| `filtered_ds.jsonl` | 974,793,273 | `8308bbf1f24fae96909a7a63ad7a9158` |
| `data_descriptor.md` | 10,129 | `6dbfb7029af9c52b3a9083e3a223a49a` |

The descriptor was reused from the identical previously downloaded local README and copied into the raw bundle; it was not separately redownloaded.

SHA-256:

```text
templates.jsonl
3a4f5823fb722444e0708f8bc236d1916357c29634e3fc7ac6d43d33612e2573

filtered_ds.jsonl
aa8053ce4070c7c8a92567fbc2e3e09117ea2b88f02797ac0ebd797df222b07b
```

## 2. Full-corpus structural checks

| Check | Templates | Accepted QA |
|---|---:|---:|
| Parsed records | 269,574 | 119,856 |
| Unique source IDs | 269,574 | 119,856 |
| Structural validation failures | 0 | 0 |
| Undirected motif topology mismatches | 0 | 0 |
| Directed edge occurrences | 2,064,244 | 943,165 |
| Rows containing reciprocal endpoints | 109,473 | 47,347 |
| Rows containing repeated ordered endpoints | 0 | 0 |
| Self-loop occurrences | 0 | 0 |
| Exact duplicate graph groups | 0 | 0 |

Checks covered 3-5-node cardinality, local integer edge endpoints, aligned node/name and edge/relation lists, nonempty names/relations, and motif IDs 1-29. Undirected topology was matched against the official catalogue using all vertex permutations, ignoring direction only for this structural comparison.

All 119,856 accepted IDs joined to their template with identical node-ID/name and directed labelled fact signatures. All accepted questions/answers were nonempty strings. `graphlet_text` is a list in every checked row.

**Direction matters:** reciprocal ordered pairs are present in the actual release. Preserve their individual labels and directions; do not collapse them into an undirected relation. Zero repeated endpoints in this release does not prove upstream OREGANO lacked multiple predicates, nor recover anything the source `DiGraph` may have overwritten.

**Duplicate caveat:** an exact graph signature is the order-normalized set/list of stable node IDs, names, and directed labelled facts. Every released graph signature was unique; the proposed risk of large exact-graph duplicate clusters was not observed. Paraphrase/normalized-question grouping and broader overlap leakage still need separate checks.

## 3. Availability of all 29 motifs

| Motif ID | Templates | Accepted QA |
|---|---:|---:|
| 1 | 9954 | 4544 |
| 2 | 3702 | 1744 |
| 3 | 9826 | 4149 |
| 4 | 10108 | 4475 |
| 5 | 10165 | 5325 |
| 6 | 9913 | 4485 |
| 7 | 9939 | 4365 |
| 8 | 10038 | 5212 |
| 9 | 9988 | 3485 |
| 10 | 9952 | 3679 |
| 11 | 10126 | 4390 |
| 12 | 10078 | 4144 |
| 13 | 10100 | 3897 |
| 14 | 9946 | 4275 |
| 15 | 10001 | 3628 |
| 16 | 9946 | 5087 |
| 17 | 10143 | 4459 |
| 18 | 6267 | 2725 |
| 19 | 10088 | 3606 |
| 20 | 9894 | 5496 |
| 21 | 9878 | 3281 |
| 22 | 10013 | 4533 |
| 23 | 10031 | 4629 |
| 24 | 9976 | 4149 |
| 25 | 9989 | 3759 |
| 26 | 5617 | 3036 |
| 27 | 3810 | 1647 |
| 28 | 10067 | 5593 |
| 29 | 10019 | 6059 |

The rarest accepted motif is ID 27 with 1,647 entries, exceeding the proposed 103/104 quota. Raw motif capacity is therefore sufficient; this does **not** prove joint quota/group/split feasibility after other filters.

## 4. Historical released-fact union audit: not the new retrieval input

The union of released directed labelled facts contains **23,019 stable KG IDs and 89,996 unique facts**. The paper's **41,115 nodes / 129,992 edges** describes its KG after reduction, not the union of sampled released templates. The earlier plan incorrectly treated those two objects as interchangeable; this audit does not contradict the paper's reduced-KG measurement.

This is the released-template fact union, not a reconstruction or certification of the complete upstream OREGANO KG. No stable ID had multiple released names in the audited union. Distinct IDs may still share a display name; names are not identity keys or universally validated canonical terminology.

For each of the 23,019 roots, the audit followed incoming predecessors for at most two hops and counted all original directed labelled facts induced by the resulting node set.

| Statistic | Nodes | Induced directed facts |
|---|---:|---:|
| Minimum | 1 | 0 |
| Median | 1 | 0 |
| p90 | 24 | 30 |
| p95 | 45 | 73 |
| p99 | 93 | 688 |
| Maximum | 184 | 2618 |

**12,455/23,019 candidates (54.1%) contain zero facts**; only 10,564 are nonempty. These are measured incoming-traversal results, not outgoing/weak-neighborhood statistics.

**Historical provenance only:** these measurements belong to the rejected union-KG/incoming-ego adaptation. Neither the 184-node/2,618-fact maxima nor the 54.1% zero-fact rate describes the current 3-5-node per-record input graphlets. Do not use them to choose baseline top-k, empty-candidate policy, encoder resources or context budgets. The whole-dataset template-graphlet fallback is also removed.

The revised baseline receives each question's own graphlet and retrieves two-hop egos only inside it. Actual local candidate/selection/coverage and tokenizer distributions remain planned measurements. Disjoint merging can create more than five tensor node entries by duplicating entities/facts from the same input graphlet, never by adding another record's entities. Preserve baseline multiplicity; dedup/merge changes have a separate future scope.

The audit measured **characters, not tokens**: question median/max = 231/395; answer median/max = 508/996. No token conversion or GPU-fit claim is made.

## 5. Answer-conditioned snippets: sampled confirmation only

A 65,536-byte prefix of `dataset_with_snippets.jsonl` contained three complete records, IDs 2, 4, and 7. After joining these IDs to the verified accepted QA file, each `query_text` equalled `question + " " + answer`.

This confirms the source-code observation on those three actual rows. It does **not** establish corpus-wide frequency: the full approximately 3GB snippets file was not downloaded/audited.

Exclude these answer-conditioned snippets from default graph-conditioned generator/retriever inputs. Providing the associated graphlet is legitimate task input; it is not the same as providing answer-selected documents. Optional snippet evaluation/audit use must be disclosed and source/span-checked; relevance is not entailment.

## 6. What remains blocked or unverified

- Biomedical truth, relation interpretation, synthetic-answer correctness, and evidence sufficiency.
- Question/paraphrase grouping and an actual 3,000-entry grouped stratified split.
- Native Llama tokenizer budgets on internally retrieved disjoint-merged occurrences, local selection/coverage, cache replay/effective-top-k, paired hard/soft evidence and QLoRA gradient/GPU fit.
- Judge model/rubric approval, validation calibration, and independent blinded test audit.
- Corpus-wide snippet behavior and the source OREGANO-version/hydration-date discrepancies.
- Google Drive publication and restoration.

No sampling, embedding, production pipeline implementation, model training, commit, or push was performed as part of this raw audit. See the [revised experiment plan](plan.md) for the approval gates.
