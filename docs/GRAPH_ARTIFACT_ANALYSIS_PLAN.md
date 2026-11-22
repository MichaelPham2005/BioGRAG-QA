# Kế hoạch phân tích, so sánh và trực quan hóa graph artifacts

## Deliverables: hai loại output riêng biệt

### Output 1 — Analysis từ preprocessing graph data

Chỉ dùng backup từ `GRAG preprocessing backups/`, không dùng downstream predictions.

- Inventory và validation payload.
- So sánh full vs pruned ExplaGraphs.
- So sánh preprocessing/retrieval ExplaGraphs và WebQSP.
- Structural metrics: nodes, edges, degree, component, duplicate, overlap, compression, rank margin.
- Before/after graph visualization.
- Không kết luận accuracy hoặc prediction model từ output này.

### Output 2 — Analysis kết hợp graph data với downstream output

Dùng thêm `GRAG downstream/` sau khi hoàn thành Output 1.

- Ghép prediction theo `id/source_index`.
- So sánh final prediction của full, retrieval, chat-full-v2 và BFS view.
- Tạo outcome transition:
  full/pruned both correct; both wrong; full correct/pruned wrong; full wrong/pruned correct.
- So sánh accuracy/F1/hit/coverage theo split và structural bucket.
- Liên kết graph pattern với outcome, không dùng representative sample làm kết luận tổng quát.
- Output này chỉ được chạy trên run/eval có cùng source split và cùng test identity.

Hai loại output phải có report và metric riêng. Không gộp graph-only findings vào downstream accuracy hoặc ngược lại.

## 1. Mục tiêu

Đánh giá hai cách biểu diễn ExplaGraphs và pipeline retrieval của WebQSP:

1. So sánh full graph với compact/retrieved graph.
2. Kiểm tra indexing, ego `k-hop`, ranking `topk`, entity pruning `topk_entity`, merge và duplicate.
3. So sánh pattern preprocessing/retrieval giữa ExplaGraphs và WebQSP.
4. Rút ra hyperparameter và xử lý graph phù hợp cho BioGraphletQA.
5. Tách rõ kết quả structural analysis khỏi downstream model accuracy.

## 2. Dữ liệu đã có

Ba backup hiện tại là:

| Artifact | Dataset | Samples | Pipeline |
|---|---:|---:|---|
| `expla_graphs-b1ef0daf93bab2ed06b4` | ExplaGraphs | 2766 | Full graph |
| `expla_graphs-0af742e8d573e88c57f5` | ExplaGraphs | 2766 | `k=2`, `topk=20`, `topk_entity=10` |
| `webqsp-6180ec01776d3033cfbd` | WebQSP | 4699 retained / 4700 source | Prepared graph + compact retrieval |

Điều kiện dùng chung:

- Encoder: `sentence-transformers/all-roberta-large-v1`.
- Encoder revision: `cf74d8acd4f198de950bf004b262e6accfed5d2c`.
- FP32 và batch size 16.
- Expla full/pruned dùng cùng source SHA và split: train 1659, val 553, test 554.
- WebQSP split: train 2826, val 245, test 1628; loại 1 empty graph.

Thư mục backup chứa tar archives đã tải. Expla có 1 part mỗi folder; WebQSP có 11 parts. Cần kiểm tra lại checksum manifest trước extraction.

## 2.1. Downstream artifact đã gộp

Thư mục `GRAG downstream/` hiện đã chứa:

| Dataset | Run | Test output |
|---|---|---|
| ExplaGraphs | Full graph | 554 predictions, accuracy 91.5162%, macro-F1 91.2125% |
| ExplaGraphs | Standard retrieval | 554 predictions, accuracy 91.1552%, macro-F1 90.7713% |
| ExplaGraphs | Chat full-v2 | 554 predictions, accuracy 90.0722%, macro-F1 89.7167% |
| ExplaGraphs | BFS complete ego | Text view artifact, chưa có prediction/metrics trong folder hiện tại |
| WebQSP | Retrieval chat | 1628 predictions, hit 67.1990%, F1 48.1384%, answer coverage 45.8138% |

Hai thư mục evaluation `evaluation-best/` và `evaluation-best-2ea5a50d94ff/` của `chat-qlora-full-v2` là bản duplicate:

- Metrics SHA-256 giống nhau.
- Predictions SHA-256 giống nhau.
- Chỉ directory name/checkpoint hash khác.

Nên canonicalize thành một evaluation directory trước khi so sánh.

### Fair comparison

- Main graph comparison: Expla full graph vs standard retrieval.
- Text serialization comparison: standard retrieval vs BFS complete ego.
- Not same-setting comparison: chat-full-v2 dùng sequence/batch/description khác.
- WebQSP chỉ có retrieval downstream; không claim full-vs-pruned WebQSP.
- Smoke run WebQSP không dùng trong full test result.

## 3. Kết quả sơ bộ từ payload

### ExplaGraphs

- Sample 0 full graph: 5 nodes, 4 edges.
- Cùng sample sau pruning: 12 retrieved node slots, 7 retrieved edge slots.
- Top-N chọn 5 centers.
- Full payload có `centers=[]`, `scores=[]` và toàn bộ node/edge.
- Pruned payload có `node_features=5 x 1024`, `node_ids=12`; edge bank là 4 features với 7 edge IDs.

Điều này cho thấy graph compact giữ feature bank unique nhưng `node_ids`/`edge_ids` có thể tạo nhiều local slots. Không nên gọi đây là merge identity thật chỉ dựa vào `edge_index`.

### WebQSP

Sample 0 có raw 1709 nodes và 7746 filtered edges nhưng compact graph còn 59 node slots và 64 edge slots.

- Feature banks: 36 unique nodes, 25 unique edges.
- `node_ids=59`, `edge_ids=64`.
- 20 centers được rank.
- Nguồn train, `source_id=WebQTrn-0`.

QSP là đồ thị lớn hơn Expla rất nhiều và là ứng viên tốt để kiểm tra compression/overlap.

### Điểm chưa rõ

- Pruned Expla payload không có `model_revision` trong payload (`None`) dù config có pinned revision.
- Cần xác nhận semantic của `source_nodes`, `source_edges`, `node_ids` và `edge_ids`.
- Cần xác nhận liệu duplicate slot có tạo thêm node/edge giao nhau hay chỉ là reference mapping.
- QSP không có full-graph payload; backup chỉ có prepared graph và retrieval compact.

## 4. Giai đoạn thực thi

### A. Phục hồi và xác thực

1. Restore archive theo manifest vào `output/` local.
2. Verify archive SHA-256 trước khi giải nén.
3. Verify `prepared.json`, `records.json`, `config.json` và số lượng payload.
4. Xác nhận mỗi sample ID có đúng một `.pt`.
5. Rebuild exact source mapping từ `source_index`/`source_split`.

Không đổi cache khi phát hiện mismatch; tạo output mới thay vì ghi đè.

### B. Structural metrics

Tính theo từng sample và aggregate theo train/val/test:

- Nodes/edges trước và sau retrieval.
- Node/edge compression ratio.
- Kích thước ego graphs.
- Rank score distribution và top-N margin.
- Tỷ lệ node/edge/ego được giữ.
- Số connected components trước/sau merge.
- Largest component size và isolated nodes.
- Directed duplicate edges theo `(src, relation, dst)`.
- Logical duplicate nodes theo source ID hoặc text.
- Physical duplicate slots trong compact tensor.
- Ego overlap: Jaccard nodes và edges.
- Top-entity pruning retention.
- Text description length và number of triples.
- Kết quả final của mỗi sample: predicted answer, ground-truth answer/label, correct/wrong và confidence/natural answer nếu artifact downstream có.
- Expla: `support/counter`, predicted label, final status.
- WebQSP: predicted answer text, exact match/normalized EM và token-level F1 nếu có answers.
- Nếu chưa có output model, ghi `outcome=not_available`, không suy đoán accuracy.

Phân biệt ba khái niệm:

- **Logical duplicate**: cùng source node/edge xuất hiện ở nhiều ego.
- **Physical duplicate**: cùng source node/edge được lưu ở nhiều node/edge slot sau compact merge.
- **True connection**: hai ego thực sự được nối bởi common node/edge trong topology.

### C. Before/after visualization

Với mỗi sample, luôn ghi rõ:

- Query.
- Ground-truth answer/label.
- Final prediction và confidence/natural answer nếu có.
- Correct/wrong status.
- Cấu hình graph và exact config hash.

Visualization chỉ là ví dụ minh họa; kết luận cần dựa trên toàn bộ dataset.
Chọn sample đại diện theo stratified analysis, ví dụ:

- Full/pruned cùng đúng.
- Full/pruned cùng sai.
- Full đúng nhưng pruned sai.
- Full sai nhưng pruned đúng.
- Top nhiều ở hai split/label.
- Graph lớn/nhỏ, dense/sparse, nhiều ít duplicate và disconnected.

- Tầng 1: raw/full graph.
- Tầng 2: từng ego `k-hop`.
- Tầng 3: ego sau ranking/top-N.
- Tầng 4: node/edge sau `topk_entity`.
- Tầng 5: compact merged tensor và source mapping.

Thiết kế hình:

- Node màu theo cosine(query, node).
- Edge màu theo cosine(query, relation).
- Top-N centers tô riêng.
- Bị prune tô xám hoặc loại khỏi view.
- Common nodes giữa ego dùng hatch/outline để nhận diện overlap.
- Parallel/offset edges dùng để hiện duplicate slots.

Xuất cả PNG/SVG và interactive HTML/GraphML; không chỉ plot vài graph đẹp.

Với Output 2, visualization có thể thêm hai nhãn:

- Prediction và ground truth.
- Outcome transition giữa các run.
- Coverage answer entity cho WebQSP.

### D. Expla full vs pruned

So sánh:

- 2766 sample đầy đủ.
- Node/edge coverage.
- Component/duplicate profile.
- Compression distribution.
- Relation type retention.
- Text description coverage.
- Accuracy trên downstream run nếu artifact training tồn tại.
- Per-sample outcome transition: `full_correct -> pruned_correct/wrong` và ngược lại.
- Aggregate accuracy, macro recall/precision, confusion matrix và bootstrap confidence interval.
- Tách structural metric theo đúng/sai để xem pattern retrieval liên quan đến outcome.

Không tune bằng test accuracy. Full/pruned chỉ được chốt trên train/val rồi evaluate test một lần.

### E. WebQSP evaluation

WebQSP sẽ được đánh giá cùng metrics nhưng có thêm:

- Tác động lọc `drop_all_repeated_endpoint_pairs`.
- 4700 source -> 4699 retained.
- Size phân tầng theo split.
- P95/P99 node/edge size.
- Ego explosion với `k=2`.
- Repeated endpoint pair frequency.
- Time/memory và tensor size.
- Answer entity coverage nếu candidate answers có trong graph.
- Exact match, normalized answer match, candidate coverage và answer retention theo từng sample.
- Aggregate outcome theo train/val/test và theo graph-size bucket.

Nếu full-graph WebQSP tồn tại ở artifact khác, thêm một visual/table full vs compact. Nếu không, ghi rõ đây không phải full-vs-pruned study cho WebQSP.

### F. Cross-dataset pattern

So sánh Expla và WebQSP bằng normalized metrics:

- Median/P90/P95/P99 raw và retrieved size.
- Compression ratio.
- Degree distribution.
- Component count.
- Ego overlap.
- Duplicate ratio.
- Coverage và description length.
- Ranking margin.
- Outcome distribution nếu cả hai có downstream result; so sánh structural-outcome relationship, không gom accuracy theo thang khác nhau.

Trình bày aggregate bằng mean và median; bắt buộc có P90/P95/P99, histogram/violin và confidence interval.
Phần minh họa sample chỉ dùng để giải thích distribution, không dùng vài sample làm kết luận.

Tập Expla nhỏ và semantic; WebQSP lớn, entity-centric và dense.

### G. Candidate grid cho BioGraphletQA

Chạy grid nhỏ trên validation:

| Grid | Giá trị |
|---|---|
| `k` | 1, 2, 3 |
| `topk` | 10, 20, 30 |
| `topk_entity` | 5, 10, 15 |

Chưa thay đổi grid cho tới khi baseline structural metrics rõ. Với dataset mới:

- So sánh full baseline.
- Chọn tham số ít làm tăng duplicate/component nhưng giữ coverage cao.
- Giữ encoder revision và prompt cố định.
- Chỉ train/evaluate sau khi pruning pipeline ổn định.

## 5. Artifacts cần sinh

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

Mỗi `sample_<id>` phải lưu query, split, label/answer, predicted answer, correct/wrong status, exact config hash và source ID để tái lập.

## 6. Environment

Phân tích và visualization có thể chạy local CPU/macOS:

- Đọc/extract `.pt`, CSV, JSON.
- NetworkX/PyG structural metrics.
- Aggregate bảng và plot.
- Tạo interactive/static graph.

Cần Colab/Kaggle GPU khi:

- Recompute embedding.
- Chạy lại preprocessing/retrieval.
- Benchmark grid lớn.
- Train downstream GNN/LLM.

Không cần MCP Drive cho giai đoạn hiện tại. Cần mount Drive hoặc copy archive xuống local/Colab trước; MCP chỉ nên xem xét sau nếu cần automation.

## 7. Success criteria

Plan hoàn thành khi:

- Tất cả sample đều được validate và có source mapping.
- Expla full/pruned được so sánh trên cùng split và encoder.
- Ít nhất 20–50 representative Expla và 20–50 QSP samples có before/after figure.
- Có bảng duplicate, component, overlap, coverage.
- QSP filtering effect được đo hoặc rõ ràng ghi là unknown.
- Có recommendation grid cho BioGraphletQA dựa trên structural metrics và val-only tuning.
