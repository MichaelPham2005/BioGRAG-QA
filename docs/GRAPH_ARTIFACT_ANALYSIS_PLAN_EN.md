# Graph Artifact Analysis, Comparison, and Visualization Plan

## Deliverables: Two Separate Outputs

### Output 1 — Preprocessing Data Analysis

Use only `GRAG preprocessing backups/`; do not use downstream predictions.

- Inventory and payload validation.
- ExplaGraphs full versus pruned comparison.
- ExplaGraphs and WebQSP preprocessing/retrieval comparison.
- Structural metrics: nodes, edges, degree, components, duplicates, overlap, compression, and rank margin.
- Before/after graph visualization.
- Do not infer model accuracy or predictions from this output.

### Output 2 — Data Analysis Combined with Downstream Results

Use `GRAG downstream/` after completing Output 1.

- Join predictions by `id/source_index`.
- Compare final predictions across full, retrieval, chat-full-v2, and BFS views.
- Build outcome transitions: both correct, both wrong, full correct/pruned wrong, and full wrong/pruned correct.
- Compare accuracy/F1/hit/coverage by split and structural bucket.
- Relate graph patterns to outcomes; do not turn representative samples into dataset-level conclusions.
- Run this analysis only across evaluations with the same source split and test identities.

Keep separate reports and metric tables for both outputs. Do not mix graph-only findings with downstream accuracy or vice versa.

## 1. Objective

Evaluate the graph representations and retrieval pipeline for ExplaGraphs and WebQSP:

1. Compare full graphs with compact/retrieved graphs.
2. Analyze indexing, ego `k-hop` extraction, `topk` ranking, `topk_entity` pruning, merging, and duplication.
3. Compare preprocessing/retrieval patterns across ExplaGraphs and WebQSP.
4. Derive configuration guidance for BioGraphletQA.
5. Separate structural findings from downstream model accuracy.

## 2. Available Data

| Artifact | Dataset | Samples | Pipeline |
|---|---:|---:|---|
| `expla_graphs-b1ef0daf93bab2ed06b4` | ExplaGraphs | 2766 | Full graph |
| `expla_graphs-0af742e8d573e88c57f5` | ExplaGraphs | 2766 | `k=2`, `topk=20`, `topk_entity=10` |
| `webqsp-6180ec01776d3033cfbd` | WebQSP | 4699 retained / 4700 source | Prepared graph + compact retrieval |

Shared settings:

- Encoder: `sentence-transformers/all-roberta-large-v1`
- Encoder revision: `cf74d8acd4f198de950bf004b262e6accfed5d2c`
- FP32 embeddings, batch size 16
- Expla full/pruned data: identical source SHA and 60/20/20 split:
  train 1659, validation 553, test 554
- WebQSP split: train 2826, validation 245, test 1628
- One WebQSP empty graph was excluded

Expla has one archive part per artifact. WebQSP has 11 parts. Verify every archive against its manifest checksum before extraction.

## 2.1. Merged Downstream Artifacts

`GRAG downstream/` now contains:

| Dataset | Run | Test output |
|---|---|---|
| ExplaGraphs | Full graph | 554 predictions, accuracy 91.5162%, macro-F1 91.2125% |
| ExplaGraphs | Standard retrieval | 554 predictions, accuracy 91.1552%, macro-F1 90.7713% |
| ExplaGraphs | Chat full-v2 | 554 predictions, accuracy 90.0722%, macro-F1 89.7167% |
| ExplaGraphs | BFS complete ego | Text-view artifact only; no predictions/metrics in the current folder |
| WebQSP | Retrieval chat | 1628 predictions, hit 67.1990%, F1 48.1384%, answer coverage 45.8138% |

The chat-full-v2 `evaluation-best/` and `evaluation-best-2ea5a50d94ff/` directories are exact duplicates:

- Metric SHA-256 values are identical.
- Prediction SHA-256 values are identical.
- Only directory/checkpoint hash names differ.

Canonicalize one evaluation directory before cross-run analysis.

### Fair Comparison

- Main graph comparison: ExplaGraphs full graph versus standard retrieval.
- Text-serialization comparison: standard retrieval versus BFS complete ego.
- Not a same-setting comparison: chat-full-v2 uses different sequence, batch, and description limits.
- WebQSP has only retrieval downstream output; do not claim a full-versus-pruned WebQSP result.
- Exclude the WebQSP smoke run from full test metrics.

## 3. Preliminary Payload Findings

### ExplaGraphs

- Full sample 0: 5 nodes and 4 edges.
- Pruned sample 0: 12 retrieved node slots and 7 retrieved edge slots.
- Five centers are selected by top-N ranking.
- The full payload has `centers=[]`, `scores=[]`, and all node/edge data.
- The pruned payload has `node_features=5x1024`, but `node_ids=12`; the edge bank has 4 features and 7 edge IDs.

This is a compact tensor representation with feature banks and index arrays, not necessarily a graph in which overlapping identities have been physically deduplicated.

### WebQSP

Sample 0 contains 1709 raw nodes and 7746 filtered edges, but the compact graph has 59 node slots and 64 edge slots.

- Feature banks: 36 unique nodes and 25 unique edges.
- `node_ids=59`, `edge_ids=64`.
- Twenty centers are ranked.
- Source split: train; `source_id=WebQTrn-0`.

WebQSP is substantially larger and denser than ExplaGraphs.

### Open Questions

- The pruned Expla payload exposes `model_revision=None` although the run config pins the encoder revision.
- Confirm the exact semantics of `source_nodes`, `source_edges`, `node_ids`, and `edge_ids`.
- Determine whether duplicate slots represent true repeated topology or only compact index references.
- The WebQSP backup contains prepared and retrieved graphs, but no explicit full-graph payload.

## 4. Execution Plan

### A. Restore and Validate

1. Restore archives according to the manifest into a stable local `output/` directory.
2. Verify archive SHA-256 values before extraction.
3. Validate `prepared.json`, `records.json`, `config.json`, and payload counts.
4. Confirm exactly one `.pt` payload per sample.
5. Rebuild source mappings using `source_index`, `source_split`, and `source_id`.

Do not overwrite caches after detecting a mismatch. Create a new run/output directory instead.

### B. Structural Metrics

Compute per-sample metrics and aggregate by train/validation/test:

- Nodes and edges before and after retrieval.
- Node/edge compression ratios.
- Ego graph sizes and rank-score distributions.
- Top-N margin and center selection stability.
- Retained node, edge, and ego fractions.
- Connected components before and after merge.
- Largest-component size and isolated nodes.
- Duplicate directed edges by `(src, relation, dst)`.
- Logical duplicate nodes by source ID/text.
- Physical duplicate slots in compact tensors.
- Ego overlap using node and edge Jaccard similarity.
- Pruning retention and removed-text coverage.
- Text description length and number of serialized triples.
- Final outcome per sample: predicted answer, ground-truth answer/label, correct/wrong status, and confidence/natural answer when downstream artifacts exist.
- ExplaGraphs: `support/counter`, predicted label, and final status.
- WebQSP: predicted answer text, exact match/normalized EM, and token-level F1 when candidate answers are available.
- If no model output exists, set `outcome=not_available` instead of inferring accuracy.

Distinguish three concepts:

- **Logical duplicate**: the same source node/edge appears in multiple ego graphs.
- **Physical duplicate**: the same source object occupies multiple slots in the compact tensor.
- **True connection**: separate ego graphs are linked through a shared node or edge in the topology.

### C. Before/After Visualization

Include the following information for every illustrated sample:

- Query.
- Ground-truth answer/label.
- Final prediction and confidence/natural answer when available.
- Correct/wrong status.
- Graph configuration and exact config hash.

Visualization is illustrative only; conclusions must come from the complete dataset.
Select representative samples through stratified sampling:

1. Full/pruned both correct.
2. Full/pruned both incorrect.
3. Full correct, pruned incorrect.
4. Full incorrect, pruned correct.
5. Extreme graph sizes.
6. Dense/sparse graphs.
7. High/low duplicate and disconnected profiles.
8. Distinct train/validation/test splits and labels.

1. Raw/full graph.
2. Individual ego `k-hop` graphs.
3. Ego graphs after top-N ranking.
4. Nodes/edges after entity pruning.
5. Compact merged tensor and source-ID mapping.

Visual conventions:

- Node color: cosine similarity with the query.
- Edge color: cosine similarity with the query/relation embedding.
- Top-N centers: highlighted outline or distinct color.
- Pruned elements: grey or omitted.
- Shared nodes: hatch/outline or unique overlap marker.
- Duplicate/parallel slots: show local offsets and source mappings.

Export both static PNG/SVG and interactive HTML/GraphML.

### D. ExplaGraphs Full vs. Pruned

Compare all 2766 samples:

- Node/edge coverage.
- Component and duplicate profiles.
- Compression distributions.
- Relation-type retention.
- Text-description coverage.
- Downstream accuracy if training artifacts are available.
- Per-sample outcome transitions: `full_correct -> pruned_correct/wrong`, and vice versa.
- Aggregate accuracy, macro precision/recall, confusion matrix, and bootstrap confidence intervals.
- Compare structural metrics by correct and incorrect outcome groups.

Do not tune on test accuracy. Select configurations using train/validation, then evaluate test once.

### E. WebQSP Evaluation

Apply the same metrics to WebQSP, additionally measuring:

- Effect of `drop_all_repeated_endpoint_pairs`.
- Source 4700 -> retained 4699.
- Size distributions per split.
- P95/P99 node and edge counts.
- Ego explosion with `k=2`.
- Repeated endpoint-pair frequency.
- Runtime, memory, and tensor size.
- Answer/entity coverage when candidate answers are present.
- Per-sample exact match, normalized answer match, candidate coverage, and answer retention.
- Aggregate outcomes by train/validation/test and graph-size bucket.

If another full-graph WebQSP artifact exists, add a full-versus-compact comparison. Otherwise, clearly state that this is not a full-versus-pruned study for WebQSP.

### F. Cross-Dataset Pattern Analysis

Compare ExplaGraphs and WebQSP using normalized metrics:

- Median/P90/P95/P99 raw and retrieved sizes.
- Compression ratio.
- Degree distributions.
- Component counts.
- Ego overlap.
- Duplicate ratios.
- Coverage and description length.
- Ranking margins.
- Outcome distribution if downstream outputs exist; compare structural-outcome relationships without mixing metrics across incompatible task types.

Report mean and median, plus P90/P95/P99, histogram/violin distributions, and confidence intervals.
Representative sample visuals explain aggregate distributions; they must not be used as dataset-level conclusions.

ExplaGraphs is small and semantics-focused; WebQSP is large, entity-centric, and dense.

### G. Candidate Grid for BioGraphletQA

Run a small validation grid:

| Parameter | Values |
|---|---|
| `k` | 1, 2, 3 |
| `topk` | 10, 20, 30 |
| `topk_entity` | 5, 10, 15 |

Do not expand the grid until structural baselines are clear. For the new dataset:

- Establish a full-graph baseline.
- Prefer configurations that preserve coverage with less duplication/disconnection.
- Keep encoder revision and prompt fixed.
- Train downstream models only after the retrieval pipeline is stable.

## 5. Required Outputs

- `artifacts/graph_analysis/validation_report.json`
- `node_edge_metrics.csv`
- `ego_overlap_metrics.csv`
- `duplicate_metrics.csv`
- `component_metrics.csv`
- `sample_outcomes.csv`
- `outcome_transition_metrics.csv`
- `explagraph_full_vs_pruned.csv`
- `webqsp_retrieval_metrics.csv`
- `cross_dataset_summary.csv`
- `visualizations/sample_<id>/{raw,khop,ranked,pruned,merged}.{svg,html}`
- `visualizations/aggregate/*.png`
- `visualizations/aggregate/*.svg`

Every sample output must retain the query, split, label/answer, predicted answer, correct/wrong status, exact config hash, and source ID.

## 6. Execution Environment

Local CPU/macOS is sufficient for:

- Archive and payload validation.
- NetworkX/PyG structural metrics.
- Aggregation and plotting.
- Static and interactive graph generation.

Colab or Kaggle GPU is required for:

- Recomputing embeddings.
- Re-running preprocessing/retrieval.
- Large hyperparameter grids.
- Downstream GNN/LLM training.

MCP/Drive integration is not required for the initial analysis. Mount Drive or copy archives locally/into Colab first. Consider MCP only after automation or direct Drive interaction becomes necessary.

## 7. Success Criteria

The plan is complete when:

- Every sample passes validation and has source mapping.
- Expla full/pruned variants are compared under identical splits and encoder settings.
- 20–50 representative Expla and 20–50 QSP samples have before/after figures.
- Duplicate, component, overlap, and coverage metrics are available.
- QSP filtering impact is measured or explicitly marked unknown.
- A BioGraphletQA recommendation grid is derived from structural metrics and validation-only tuning.
