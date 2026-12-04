# Prompt cho session mới: Review và chốt pipeline BioGraphletQA

Bạn đang làm việc trong repository:

- Workspace: `/Users/I779981/Uni_Projects/Code/GRAG`
- Branch đang làm việc: `GRAG/BioGraphletQA`

## 1. Mục tiêu và yêu cầu review

Hãy đọc lại bài báo, dataset descriptor, code GRAG và các tài liệu hiện có để **review và sửa toàn bộ kế hoạch BioGraphletQA**.

Session trước đã đưa ra một adaptation không cần thiết:

```text
Gộp tất cả templates thành KG chung
→ tạo ego-subgraphs trên KG chung
→ retrieval
```

**Loại bỏ phương án này khỏi pipeline chính.** Không tự thay nó bằng retrieval giữa các graphlets của toàn dataset.

Pipeline cần bám theo:

```text
Question + graphlet đi kèm của chính QA record
→ retrieval nội tại graphlet
→ graph/text được chọn
→ GRAG trả lời
```

Đây là **graph-conditioned QA có retrieval bên trong graph đầu vào**, không phải question-only retrieval trên một KG toàn cục.

## 2. Các nguồn bắt buộc đọc

**Bài báo và descriptor:**

- `/Users/I779981/Uni_Projects/Paper/BioGraphletQA.pdf`
- `dataset/biographletqa/raw/data_descriptor.md`

**Tài liệu cần review và chỉnh sửa nhất quán:**

- `docs/biographletqa_grag_preprocessing_plan.md`
- `docs/biographletqa_experiments/plan.md`
- `docs/biographletqa_experiments/checkpoints/spec-to-plan.yaml`
- `docs/biographletqa_experiments/checkpoints/plan-to-tasks.yaml`
- `docs/biographletqa_experiments/raw_data_verification.md`

Kiểm tra các tài liệu khác trong `docs/` nếu chúng chứa kết luận hoặc pipeline BioGraphletQA bị ảnh hưởng. Không sửa các ví dụ GRAG tổng quát chỉ vì chúng sử dụng graph lớn.

**Code cần trace trực tiếp:**

- `src/dataset/preprocess/webqsp.py`
- `src/dataset/webqsp.py`
- `src/dataset/preprocess/expla_graphs.py`
- `src/dataset/expla_graphs.py`
- `src/utils/graph_retrieval.py`
- `src/utils/text_graph.py`
- `src/utils/lm_modeling.py`
- `src/model/graph_llm.py`
- `src/model/gnn.py`
- `train.py`
- Code checkpoint/evaluation liên quan.

Official BioGraphletQA source đã clone ở `BioGraphletQA/`, được ignore local. Có thể đọc để kiểm chứng generation/filtering/hydration, không track hoặc push clone này.

**Không lấy kết luận của session trước làm bằng chứng.** Phân biệt rõ:

1. Bài báo nói gì.
2. Code thực hiện gì.
3. Dữ liệu đã xác minh gì.
4. Adaptation chúng ta chủ động lựa chọn.

## 3. Những điểm cần xác minh và diễn đạt chính xác

- WebQSP trong code hiện tại xây graph **riêng cho từng QA record** từ RoG-WebQSP, rồi chạy retrieval bên trong graph đó.
- Retrieval GRAG gồm: tạo ego-subgraphs → vector đại diện → cosine với question → top-k → merge.
- ExplaGraphs trong code hiện tại dùng graph đầy đủ; không mặc định khẳng định nó cũng chạy cosine/top-k retrieval.
- Question-conditioned GNN không đồng nghĩa với cosine/top-k retrieval.
- Graph-conditioned QA vẫn có thể có retrieval nội tại.
- Cấp graphlet đi kèm làm đầu vào là hợp lệ với task chúng ta đã chọn; không tự gắn nhãn đó là leakage hoặc chỉ cho phép làm oracle diagnostic.
- Không dùng answer, filtering reasoning, Answer Node annotations suy ra từ target, hoặc snippets được chọn theo answer để quyết định retrieval.
- QA được sinh từ graphlet không chứng minh mọi chi tiết trong answer đều được các predicates của graphlet hỗ trợ đầy đủ. Bài báo §3.2 bỏ edge types khi generation; §3.3 filtering dùng kiến thức y sinh chung độc lập graph context. Giữ limitation này, không suy diễn thành yêu cầu xây KG chung.

## 4. Dữ liệu hiện có và phạm vi xác minh

Đã tải hoàn chỉnh, khớp published size/MD5 và lưu SHA-256:

- `templates.jsonl`: 269.574 templates.
- `filtered_ds.jsonl`: 119.856 accepted QA.
- Descriptor được tái sử dụng từ bản README đã tải, khớp checksum.

Kết quả audit:

- Đủ 29 motif IDs 1–29.
- Không phát hiện lỗi trong các kiểm tra cấu trúc, ID/name alignment, edge/relation alignment và accepted-to-template joins.
- Không thấy graph trùng hoàn toàn theo signature đã kiểm tra.
- Chưa kiểm tra đầy đủ normalized-question/paraphrase grouping hoặc biomedical correctness.

**Hai kích thước không được đánh đồng:**

- Bài báo báo cáo KG sau reduction: 41.115 nodes / 129.992 edges.
- Union từ templates phát hành được audit: 23.019 IDs / 89.996 directed labelled facts.

Số liệu 184 nodes / 2.618 facts và 54,1% zero-fact candidates được tính trên **incoming 2-hop egos của union đó**. Chúng là kết quả audit của phương án nay bị loại, **không phải kích thước graphlet đầu vào pipeline mới**.

Giữ provenance lịch sử nhưng ghi rõ không còn dùng các số này để quyết định resource/candidate policy của baseline mới.

Supporting snippets mới được kiểm tra **3 sampled rows**, đều có query bằng question + answer. Không tuyên bố đã audit toàn bộ snippets.

## 5. Chốt preprocessing dùng chung

Sửa plan theo luồng:

```text
Immutable raw data
→ kiểm tra schema, source IDs, graphlet và QA joins
→ chuẩn hóa từng QA + graphlet riêng biệt
→ sampling/grouped splits
→ cache graph/query features
→ retrieval nội tại từng graphlet
→ cache selection dùng chung
→ tạo hai text views BFS/CSV độc lập
```

Yêu cầu:

- Giữ stable KG IDs làm identity; display names không phải identity.
- Bảo toàn directed facts, predicates và provenance.
- Không nối graphlets từ các QA khác nhau bằng shared entity IDs.
- Không lập candidate pool toàn dataset để thay cho retrieval nội tại.
- Không download lại raw files đã verified nếu không có lý do integrity cụ thể.
- Không tuyên bố graphlet đủ evidence cho mọi answer khi chưa kiểm chứng.
- Các artifacts chưa tạo phải được ghi là planned, không mô tả như đã tồn tại.

## 6. Chốt ba experimental tracks

### Track 1 — GRAG baseline, BFS

```text
Question q + graphlet G của QA record
→ node/relation features bằng baseline encoder
→ ego-subgraphs 2-hop bên trong G
→ candidate vectors theo cơ chế baseline GRAG
→ cosine similarity với q
→ chọn top-k ego-subgraphs
→ merge theo cơ chế baseline được khai báo
→ lossless BFS hard prompt
   + question-conditioned GNN → pooling → projector → soft prompt
→ LLM được huấn luyện bằng LoRA/QLoRA
→ answer
```

- Ghi rõ `k_hop`, `topk_ego` và các tham số liên quan.
- Xử lý `effective_topk ≤ số candidate thực tế` nhất quán giữa cached/fresh paths.
- Không tự đổi top-k giữa các tracks.
- Graphlet nhỏ không có nghĩa retrieval luôn vô ích hoặc luôn giữ đủ evidence; cần đo selection/coverage.
- BFS bảo toàn facts và hướng quan hệ, kể cả reciprocal/non-tree/cycle facts.

### Track 2 — GRAG baseline, CSV

Dùng **cùng QA IDs, splits, candidate definitions, cosine selections, retrieved fact occurrences, graph tensors/features và training configuration** với Track 1.

Chỉ thay hard-prompt serialization:

```text
Retrieved graph giống Track 1
→ CSV hard prompt thay cho BFS
→ cùng GNN/soft-prompt pipeline và LoRA/QLoRA
```

BFS/CSV có commands, view caches và checkpoints riêng. Không dùng checkpoint của track kia.

Nếu code gốc có text-only node/edge filtering khiến hard prompt và GNN nhận evidence khác nhau, phải ghi nhận và lập shared correctness gate; không âm thầm cho BFS/CSV nhận hai tập facts khác nhau.

### Track 3 — Model enhancements

Giữ BioGraphletQA graph-conditioned setting và không quay lại KG chung.

Tách rõ:

1. **Fixed-retrieval feature-encoder swap:** giữ selection/evidence baseline; đổi downstream features, GNN/projector thích ứng và retrain LoRA.
2. **Retrieval-encoder swap:** tính lại query/candidate vectors và selection **bên trong từng graphlet**; giữ raw data/splits cố định và ghi đây là biến số retrieval.

BioLinkBERT/SapBERT là lựa chọn cần đánh giá, không mặc định tuyên bố tốt hơn.

Không trộn đồng thời nhiều thay đổi rồi quy toàn bộ improvement cho encoder.

## 7. Deduplication: giữ ngoài phạm vi thay đổi hiện tại

Tôi đã phát hiện vấn đề deduplication và sẽ có plan kiểm chứng riêng sau.

- **Không sửa dedup/merge code trong task này.**
- Không tự chuyển disjoint merge thành entity-union merge.
- Document rằng baseline merge có thể giữ nhiều bản sao cùng entity/fact.
- Phân biệt stable entity IDs với tensor node occurrences.
- BFS/CSV phải dùng cùng occurrence/multiplicity policy.
- Không tuyên bố graph sau merge chỉ có tối đa 5 tensor nodes: mỗi ego nằm trong graphlet 3–5 nodes, nhưng merge bản sao có thể tạo nhiều tensor entries hơn.
- Không mở rộng sang thực thể ngoài graphlet của record.

## 8. Các quyết định đã xác nhận cần giữ

- BioGraphletQA là dataset chính; không trộn original MedQA/PubMedQA datasets.
- Mục tiêu 3.000 unique QA IDs, cân bằng 29 motifs: 13 × 104 + 16 × 103.
- Sampling/split seed 42.
- Target train/val/test 2.400/300/300, mỗi split được lệch tối đa **60 entries**; tổng vẫn 3.000.
- Giữ duplicate groups cùng split và đủ 29 motifs mỗi split. Feasibility vẫn phải kiểm chứng.
- Một training seed: **3**.
- LLM: `meta-llama/Llama-2-7b-chat-hf`, native context 4096.
- Main runs huấn luyện LoRA/QLoRA; không đổi thành frozen-LLM baseline.
- Exact revision, quantization/training details và GPU fit vẫn cần gate xác minh.
- Đo tokenizer budget trên graph/text thực tế của pipeline đã sửa, không dùng thống kê union-egos bị loại.
- Entity ID/alias scoring + evidence-bounded judge; validation calibration và separate blinded test audit.
- Không dùng test để tune model, retrieval hoặc judge.
- Google Drive publication chỉ sau snapshot/read-back verification.

## 9. Deliverables và giới hạn task

**Chỉ review và chỉnh sửa documentation/plan trong lần này.**

1. Sửa các tài liệu bị ảnh hưởng; loại bỏ KG-union/whole-corpus retrieval khỏi pipeline chính.
2. Xóa hoặc thay thế tasks/artifact paths/gates chỉ phục vụ phương án bị loại.
3. Cập nhật requirement/task traceability YAML cho nhất quán; không giữ task count cũ một cách hình thức.
4. Giữ phần nghiên cứu và provenance đúng, ghi rõ phương án nào đã bị loại.
5. Thêm quality gates phù hợp retrieval nội tại, paired BFS/CSV, feature caches, LoRA gradients, context budget và evaluation.
6. Kiểm tra links, Markdown/math, YAML mappings và `git diff --check`.
7. Báo cáo cuối:
   - Kết luận nào trước đây sai/chưa được chứng minh.
   - Những phần plan đã bỏ/sửa.
   - Pipeline cuối cùng của từng track.
   - Quyết định hoặc gate nào còn pending.

**Không** implement production pipeline, tạo splits, embedding, train, upload Drive, commit hoặc push trong task này. Không sửa raw data hoặc revert worktree changes của người khác.

Không tự tạo thêm experimental tracks hoặc tự bỏ retrieval chỉ vì graphlet nhỏ. Nếu có mâu thuẫn thực sự chưa thể giải quyết từ bài báo/code/data, nêu bằng chứng và hỏi tôi trước khi chốt.
