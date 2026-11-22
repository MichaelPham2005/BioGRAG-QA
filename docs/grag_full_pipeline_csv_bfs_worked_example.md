# GRAG Full-Pipeline Worked Example: CSV versus BFS

**Date:** 22 November 2026  
**Scope:** original GRAG-style graph retrieval, graph soft prompting, textual hard prompting, training, and generation.  
**Code inspected:** current `GRAG/BioGraphletQA` branch, based on `539deef6b0b13b14bf944e9aa3ac63971ef905f9`.

> This is a **numerically checked teaching simulation**, not a real SentenceBERT/GAT/Llama run. The places and facts are fictional. Small vectors, a toy tokenizer, and explicitly chosen model parameters make the intermediate outputs readable. Generated probabilities are stipulated, not measured.
>
> **CSV is the active path in this branch.** The BFS case below is a direction-preserving, complete-fact alternative, not a claim that the existing BFS helper already produces it correctly.

## 1. The whole pipeline at a glance

```text
OFFLINE PREPARATION / RETRIEVAL

Question + source triples
    |
    +--> node/edge tables
    |
    +--> SentenceBERT
    |       question vector q
    |       node vectors X
    |       relation vectors R
    |
    +--> one k-hop ego candidate per center
    |       mean(node vectors + relation vectors)
    |       cosine similarity with q
    |
    +--> select top-k centers and extract/merge their egos
            |
            +--> retrieved graph tensors ---------------------------+
            |                                                       |
            +--> Case A: CSV description                             |
            `--> Case B: BFS description of THE SAME facts           |
                                                                    |
TRAINING / INFERENCE                                                |
                                                                    v
Retrieved graph + repeated question vector --> query gates --> GAT
                                                              |
                                                        mean pooling
                                                              |
                                                           projector
                                                              |
                                                     ONE soft graph token

CSV or BFS text --> Llama tokenizer --> Llama token embedding table
Question text --> Llama tokenizer --> Llama token embedding table
                                                              |
              <s>[INST] + soft token + description + question + [/INST]
                                                              |
                                          +-------------------+----------------+
                                          |                                    |
                                    TRAINING                              INFERENCE
                              append gold answer + EOS              generate answer + EOS
                              masked causal-LM loss                 compare to gold later
                              update trainable weights              compute task metrics
```

**Where the cases differ:** `desc`, its token IDs, and its text embeddings.

**Where they do not differ in this controlled example:** question, source facts, selected graph, SentenceBERT vectors, GAT inputs, and soft graph token.

That last equality assumes the **same model parameters** and fresh identical graph inputs. After separate CSV/BFS training runs, different gradients can also produce different GAT/projector parameters.

## 2. Real dimensions versus teaching dimensions

| Component | Current code/defaults | This simulation |
| --- | --- | --- |
| Sentence encoder | `sentence-transformers/all-roberta-large-v1` | Hand-chosen unit vectors |
| Question/node/relation width | 1024 | 3 |
| GAT | Default 4 layers, 4 heads, hidden width 1024 | One transparent attention layer, output width 2 |
| Query gate | Learned MLP followed by sigmoid | Defined scalar formula below |
| Projector | `1024 -> 2048 -> sigmoid -> 4096` under default GNN width | `2 -> 2 -> sigmoid -> 4` |
| Llama text embedding width | 4096 for the compatible 7B configuration | 4 |
| Graph prefix length | One projected graph vector | One projected graph vector |
| Tokenizer | Actual Llama tokenizer | Whitespace plus explicit newline token |
| Next-token probabilities | Require model execution | Chosen explicitly for illustration |

The 3-D vectors cannot be passed unchanged into the current retrieval implementation: it contains a fixed `.view(-1, 1024)`. We reproduce its **mean and cosine equations**, not execute that unmodified function with the toy width.

Sources: [sentence encoder](../src/utils/lm_modeling.py#L40), [configuration](../src/utils/config.py#L37), [GAT](../src/model/gnn.py#L23), [projector](../src/model/graph_llm.py#L85).

## Phase 0: Raw question, graph, and target

### Input

This is a WebQSP-shaped fictional record, **not an actual WebQSP row**:

```json
{
  "id": "toy-0",
  "question": "Which river flows through arbordale?",
  "answer": ["river azure"],
  "graph": [
    ["arbordale", "located_in", "norland"],
    ["norland", "has_capital", "arbordale"],
    ["river azure", "flows_through", "arbordale"],
    ["river azure", "located_in", "norland"],
    ["pineford", "located_in", "southland"],
    ["river birch", "flows_through", "pineford"],
    ["river birch", "located_in", "southland"]
  ]
}
```

The answer is supported by the third triple:

```text
river azure --flows_through--> arbordale
```

### Simulated output

```text
question_for_retrieval = "Which river flows through arbordale?"
gold_answer           = "river azure"
source_nodes          = 6
source_edges          = 7
```

The gold answer is **not** concatenated into the retrieval question. During inference it is available only for subsequent evaluation.

## Phase 1: Convert triples to node and edge tables

The original WebQSP preprocessor lowercases entity names and assigns node IDs in first-occurrence order. This toy already uses lowercase names.

### Simulated node table

| Node ID | Name |
| ---: | --- |
| 0 | arbordale |
| 1 | norland |
| 2 | river azure |
| 3 | pineford |
| 4 | southland |
| 5 | river birch |

### Simulated edge table

`e0`-`e6` are explanatory edge-occurrence IDs; the current CSV schema itself has only `src`, `edge_attr`, and `dst`.

| Audit ID | src | edge_attr | dst |
| --- | ---: | --- | ---: |
| e0 | 0 | located_in | 1 |
| e1 | 1 | has_capital | 0 |
| e2 | 2 | flows_through | 0 |
| e3 | 2 | located_in | 1 |
| e4 | 3 | located_in | 4 |
| e5 | 5 | flows_through | 3 |
| e6 | 5 | located_in | 4 |

### Simulated tensor structure

```text
edge_index =
[[0, 1, 2, 2, 3, 5, 5],
 [1, 0, 0, 1, 4, 3, 4]]

shape = [2, 7]
```

These are directed facts. `0 -> 1` and `1 -> 0` are different edges with different predicates, not duplicates.

No ordered endpoint pair repeats in this example, so the current duplicate-edge filter leaves it unchanged. Its handling of actual parallel relations is a separate limitation; we do not repair it here.

**CSV/BFS status:** identical input tables.

Source: [WebQSP preprocessing](../src/dataset/preprocess/webqsp.py#L34).

## Phase 2: Embed the question, node names, and relation names

### What the actual sentence encoder does

For each text, it uses masked mean pooling of transformer token states, then L2 normalization:

$$
z(t)=\frac{\sum_j m_j h_j(t)}{\sum_j m_j},
\qquad
\hat z(t)=\frac{z(t)}{\lVert z(t)\rVert_2}
$$

It embeds question text, node-name text, and relation-name text separately.

### Simulated question vector

$$
q=[0.8,\ 0.6,\ 0.0]
$$

Its norm is 1.

### Simulated node vectors

| ID | Text | Toy SentenceBERT vector |
| ---: | --- | --- |
| 0 | arbordale | `[1.0, 0.0, 0.0]` |
| 1 | norland | `[0.6, 0.8, 0.0]` |
| 2 | river azure | `[0.6, 0.0, 0.8]` |
| 3 | pineford | `[0.0, 1.0, 0.0]` |
| 4 | southland | `[0.0, 0.6, 0.8]` |
| 5 | river birch | `[0.0, 0.0, 1.0]` |

### Simulated relation vectors

| Predicate | Toy SentenceBERT vector |
| --- | --- |
| located_in | `[0.8, 0.6, 0.0]` |
| has_capital | `[1.0, 0.0, 0.0]` |
| flows_through | `[0.6, 0.8, 0.0]` |

All listed sentence vectors are unit length. Their coordinates are chosen for arithmetic clarity; they are not genuine learned semantic coordinates.

### Simulated output

```text
X.shape          = [6, 3]
edge_attr.shape  = [7, 3]
q.shape          = [3]

edge_attr rows:
e0 = [0.8, 0.6, 0.0]
e1 = [1.0, 0.0, 0.0]
e2 = [0.6, 0.8, 0.0]
e3 = [0.8, 0.6, 0.0]
e4 = [0.8, 0.6, 0.0]
e5 = [0.6, 0.8, 0.0]
e6 = [0.8, 0.6, 0.0]
```

In the real pipeline these features are prepared before downstream training; CSV/BFS do not re-embed their descriptions with SentenceBERT to create the soft graph token.

## Phase 3: Build ego candidates and rank them

### Settings for this example

```text
k             = 2
topk          = 1
topk_entity   = 10
augment       = "none"
```

`topk=1` is deliberately smaller than the current WebQSP preprocessing entry point's `topk=20`.

### Which direction does ego extraction traverse?

With the current PyG call's default `source_to_target` flow, the neighborhood expands through **incoming predecessors**. After selecting the nodes, it retains induced edges among those nodes.

For center 0:

```text
Start:                {0}
First predecessor hop: {1, 2}
Second hop:            no new nodes

Selected nodes:       {0, 1, 2}
Induced edges:        {e0, e1, e2, e3}
```

Although `k=2`, this example needs only one expansion to find all three nodes. A two-hop limit does not guarantee a depth-two BFS tree.

### Retrieval embedding

For `augment="none"`, the current `get_triplets()` name is slightly misleading: it averages the node vectors and edge-attribute vectors, not a separate head-relation-tail encoding for every triple.

$$
z_g=
\frac{\sum_{v\in V_g}x_v+\sum_{e\in E_g}r_e}
{|V_g|+|E_g|}
$$

For the ego centered at 0:

```text
sum of node vectors = [2.2, 0.8, 0.8]
sum of edge vectors = [3.2, 2.0, 0.0]
total               = [5.4, 2.8, 0.8]
number of vectors   = 3 + 4 = 7

z_ego0 = [0.771429, 0.400000, 0.114286]
```

Then:

$$
s(q,g)=\frac{q^\top z_g}{\lVert q\rVert_2\lVert z_g\rVert_2}
$$

The unrounded values give:

```text
similarity(q, ego0) = 0.977972
```

### Simulated outputs for every center

| Center | Selected nodes | Edge IDs | Mean retrieval vector | Cosine score |
| ---: | --- | --- | --- | ---: |
| 0 | `{0,1,2}` | e0,e1,e2,e3 | `[0.771429,0.400000,0.114286]` | 0.977972 |
| 1 | `{0,1,2}` | e0,e1,e2,e3 | `[0.771429,0.400000,0.114286]` | 0.977972 |
| 2 | `{2}` | none | `[0.600000,0.000000,0.800000]` | 0.480000 |
| 3 | `{3,5}` | e5 | `[0.200000,0.600000,0.333333]` | 0.727354 |
| 4 | `{3,4,5}` | e4,e5,e6 | `[0.366667,0.600000,0.300000]` | 0.854601 |
| 5 | `{5}` | none | `[0.000000,0.000000,1.000000]` | 0.000000 |

Centers 0 and 1 tie because their extracted graphs are identical. For this walkthrough we choose center 0. That is an explicit teaching tie choice, **not a guarantee about `torch.topk` tie ordering**.

### Selection output

```text
selected_center = 0
selected_nodes  = [0, 1, 2]
selected_edges  = [e0, e1, e2, e3]
```

**CSV/BFS status:** same scores and same selected graph. The text view has not changed anything yet.

Sources: [candidate scoring](../src/utils/graph_retrieval.py#L225), [mean pooling](../src/utils/graph_retrieval.py#L23).

## Phase 4: Extract/merge the retrieved graph and cache the sample

Because `topk=1`, there is one retrieved ego. Its global node IDs already match its local IDs:

```text
global-to-local = {0:0, 1:1, 2:2}

retrieved.edge_index =
[[0, 1, 2, 2],
 [1, 0, 0, 1]]

retrieved.X =
[[1.0, 0.0, 0.0],
 [0.6, 0.8, 0.0],
 [0.6, 0.0, 0.8]]

retrieved.edge_attr =
[[0.8, 0.6, 0.0],
 [1.0, 0.0, 0.0],
 [0.6, 0.8, 0.0],
 [0.8, 0.6, 0.0]]

question_node = repeat(q, 3)   # shape [3, 3]
question_edge = repeat(q, 4)   # shape [4, 3]
```

### What if multiple centers were selected?

The current merge concatenates disjoint ego copies with node-index offsets. It does not deduplicate repeated entity IDs.

If centers 0 and 1 were both kept:

```text
merged nodes = 6     # two copies of the same three entities
merged edges = 8    # two copies of the same four facts
```

If the script's `topk=20` were used on this six-node toy, all six centers would be retained, yielding **13 node occurrences and 12 edge occurrences** across their disjoint copies. That is not the simplified `topk=1` run used below.

### Simulated sample returned to the model

The [WebQSP loader](../src/dataset/webqsp.py#L34) wraps the question and lowercases/joins answer strings:

```text
id       = 0                         # illustrative internal row index
question = "Question: Which river flows through arbordale?\nAnswer: "
label    = "river azure"
graph    = retrieved graph above
desc     = CSV string OR BFS string from Phase 5
```

Actual WebQSP preprocessing caches retrieval outputs before training. The downstream model normally loads them; it does not repeat full graph retrieval in every training forward pass.

Sources: [extraction/text selection](../src/utils/graph_retrieval.py#L154), [merge](../src/utils/graph_retrieval.py#L110), [cache construction](../src/dataset/webqsp.py#L65).

## Phase 5A: CSV hard prompt

Here `topk_entity=10` exceeds both the three nodes and four edges, so no facts are removed by the independent top-k text filters.

### Simulated description output

```csv
node_id,node_attr
0,arbordale
1,norland
2,river azure

src,edge_attr,dst
0,located_in,1
1,has_capital,0
2,flows_through,0
2,located_in,1

```

The final blank line is intentional: the active code concatenates CSV output strings and extra newlines.

### How to read it

```text
2,flows_through,0
```

means:

```text
node 2 = river azure
node 0 = arbordale

river azure --flows_through--> arbordale
```

CSV does not erase direction. It makes the LLM resolve node IDs and connectivity across rows.

**Output facts:** e0,e1,e2,e3, exactly once each.

## Phase 5B: BFS hard prompt

This simulated BFS formats the **same selected graph**. It does not re-run retrieval, choose a new evidence set, or replace the GNN graph with only a tree.

### BFS construction trace

Use weak adjacency for visiting nodes, while retaining original fact directions:

```text
Root: 0 = arbordale

queue          visited         action
[0]            {0}             start
[1,2]          {0,1,2}         discover 1 via e0, discover 2 via e2
[2]            {0,1,2}         process 1; no undiscovered neighbors
[]             {0,1,2}         process 2; no undiscovered neighbors

tree-connection facts: e0, e2
additional facts:      e1, e3
preorder:              0, 1, 2
```

The tree links determine placement/indentation. A link can correspond to an incoming original fact:

```text
tree parent = 0
tree child  = 2
original fact = 2 --flows_through--> 0
```

### Simulated description output

```text
[ROOT] n0 arbordale
  [e0] n0 --located_in--> n1 norland
  [e2] n0 <--flows_through-- n2 river azure

Additional original facts:
[e1] n1 norland --has_capital--> n0 arbordale
[e3] n2 river azure --located_in--> n1 norland
```

The incoming arrow says **river azure flows through arbordale**. It does not say arbordale flows through river azure.

### Fact-preservation check

| Original fact | CSV location | BFS location |
| --- | --- | --- |
| e0: `0 located_in 1` | First edge row | First child line |
| e1: `1 has_capital 0` | Second edge row | Additional fact e1 |
| e2: `2 flows_through 0` | Third edge row | Incoming child line |
| e3: `2 located_in 1` | Fourth edge row | Additional fact e3 |

Both views contain three entities and four original facts. BFS exposes a rooted organization, but its underlying graph still has reciprocal/cross edges.

### Why this is not the literal current helper's output

The current [helper](../src/utils/text_graph.py#L36) traverses outgoing neighbors. On this selected graph, starting at node 0 would reach node 1 but not node 2, since node 2 has only outgoing edges toward 0 and 1.

Its outgoing-only traversal can therefore omit the river and its facts in this example. This is a structural consequence of the inspected code, not a live PyG execution claim.

Our teaching BFS instead uses weak adjacency and re-inserts **all** original facts. The existing helper also has a local/global root-index issue for other roots. Simply importing or calling it is not sufficient to obtain this safe alternative.

**Important:** BFS here is the new `desc`; the complete four-edge graph still feeds the soft-prompt branch.

## Phase 6: Query-conditioned graph gates

Both cases now send the same graph tensors and repeated `q` into the graph encoder.

### Current code's operation

Its named Euclidean operation is elementwise:

$$
d_v=\sqrt{(x_v-q)^2}=|x_v-q|
$$

This is a vector of absolute coordinate differences, not a scalar Euclidean norm. Learned MLPs turn node/edge differences into scalar sigmoid gates.

### Explicit toy gate

To compute readable values, replace the learned MLP with:

$$
w_v=\sigma\left(1-\sum_j |x_{vj}-q_j|\right),
\qquad
\tilde x_v=w_v x_v
$$

For node 0:

```text
x0 - q          = [0.2, -0.6, 0.0]
absolute diff   = [0.2,  0.6, 0.0]
sum             = 0.8
sigmoid(1-0.8)  = 0.549834

gated x0 = [0.549834, 0.0, 0.0]
```

### Simulated node outputs

| Node | Gate | Gated vector |
| ---: | ---: | --- |
| 0 | 0.549834 | `[0.549834,0.000000,0.000000]` |
| 1 | 0.645656 | `[0.387394,0.516525,0.000000]` |
| 2 | 0.354344 | `[0.212606,0.000000,0.283475]` |

Apply the same toy formula independently to relation vectors:

| Edge | Gate | Gated edge vector |
| --- | ---: | --- |
| e0 | 0.731059 | `[0.584847,0.438635,0.000000]` |
| e1 | 0.549834 | `[0.549834,0.000000,0.000000]` |
| e2 | 0.645656 | `[0.387394,0.516525,0.000000]` |
| e3 | 0.731059 | `[0.584847,0.438635,0.000000]` |

The gate values above are computed from **chosen toy parameters**, not learned real-world importance scores.

The actual GAT passes edge attributes but is constructed without explicit `edge_dim`; its behavior needs checking against the installed PyG version. We do not pretend this toy resolves that implementation issue.

Source: [query-conditioned GAT](../src/model/gnn.py#L54).

## Phase 7: GAT message passing and graph pooling

### Explicit toy attention layer

We define:

1. Project each gated node from 3-D to 2-D by retaining its first two coordinates.
2. Include a self-loop for every node.
3. Set all attention logits to zero, making attention uniform over incoming neighbors plus self.
4. Use one attention layer, no batch normalization/dropout/bias.
5. Do not use relation features inside this toy attention rule.

This is a simple GAT-style calculation, **not a numerical reproduction of the real four-layer GAT**.

$$
y_v=[\tilde x_{v,0},\tilde x_{v,1}],
\qquad
h'_v=\frac{\sum_{u\in\mathcal N_{\mathrm{in}}(v)\cup\{v\}}y_u}
{|\mathcal N_{\mathrm{in}}(v)\cup\{v\}|}
$$

### Incoming messages

| Destination | Incoming nodes including self | Toy attention weights |
| ---: | --- | --- |
| 0 | 0,1,2 | 1/3,1/3,1/3 |
| 1 | 0,1,2 | 1/3,1/3,1/3 |
| 2 | 2 | 1 |

### Simulated GAT node output

```text
H =
[[0.383278, 0.172175],
 [0.383278, 0.172175],
 [0.212606, 0.000000]]

H.shape = [3, 2]
```

### Mean-pool nodes into the graph vector

$$
g_{\mathrm{GAT}}=\frac{h'_0+h'_1+h'_2}{3}
$$

```text
g_GAT = [0.326387, 0.114783]
```

**This is not the retrieval vector from Phase 3.**

| Vector | Created from | Used for |
| --- | --- | --- |
| `z_ego0 = [0.771429,0.400000,0.114286]` | Mean original sentence features | Ranking ego candidates |
| `g_GAT = [0.326387,0.114783]` | Mean query-gated GAT node outputs | Projecting the soft graph token |

They are two distinct stages of graph representation.

Source: [graph encoding and mean pooling](../src/model/graph_llm.py#L111).

## Phase 8: Project to one soft graph token

The real projector contains linear -> sigmoid -> linear layers. Our toy uses that same arrangement with smaller matrices:

$$
m=\sigma(I_2 g_{\mathrm{GAT}})
$$

$$
W_2=
\begin{bmatrix}
1&0\\
0&1\\
1&-1\\
0.5&0.5
\end{bmatrix},
\qquad
s=W_2m
$$

Both toy biases are zero.

### Simulated outputs

```text
projector middle m = [0.580880, 0.528664]

soft graph token s =
[0.580880, 0.528664, 0.052216, 0.554772]

shape = [4]       # one position, four coordinates
```

In the compatible real 7B setting, this is **one position with 4096 coordinates**, not 4096 tokens.

The graph vector:

- has no discrete vocabulary ID;
- is inserted directly into `inputs_embeds`;
- is not a CSV row, textual graph summary, or generated word;
- need not be unit-normalized after projection.

### Case comparison at this phase

```text
CSV soft token = [0.580880,0.528664,0.052216,0.554772]
BFS soft token = [0.580880,0.528664,0.052216,0.554772]
```

We keep graph inputs and model parameters identical and compute from fresh inputs. The real encoder mutates feature tensors in-place, so reusing a previously modified tensor would invalidate this controlled equality.

## Phase 9: Tokenize and embed CSV/BFS as hard text

**Hard prompt does not mean "unembedded".** Both CSV and BFS are tokenized and mapped through the Llama word-embedding table.

These embeddings are separate from the SentenceBERT vectors used for retrieval/GNN features.

### Explicit toy tokenizer

For reproducibility only:

```python
def toy_tokens(text):
    return text.replace("\n", " <NL> ").split()
```

This intentionally coarse tokenizer treats comma-separated chunks as individual whitespace tokens and discards indentation width. Actual Llama tokenization does neither in this exact way; real token counts and IDs require its tokenizer.

We assign:

```text
<s>      -> 10
[INST]   -> 11
[/INST]  -> 12
</s>     -> 13
```

All other tokens get IDs starting at 100 in lexicographically sorted order across both descriptions, the wrapped question, and target words. This is a fixed teaching vocabulary, not evidence selection or a real learned tokenizer.

### Useful vocabulary entries

| Token | Toy ID |
| --- | ---: |
| `<NL>` | 110 |
| `Question:` | 113 |
| `Which` | 114 |
| `[ROOT]` | 115 |
| `arbordale` | 120 |
| `arbordale?` | 121 |
| `azure` | 122 |
| `flows` | 124 |
| `n0` | 125 |
| `node_id,node_attr` | 128 |
| `river` | 131 |
| `through` | 133 |

### CSV simulated token-ID output

```text
description token IDs =
[128,110,102,110,105,110,108,122,110,110,132,
 110,103,110,104,110,106,110,107,110,110]

description length = 21 toy tokens
```

### BFS simulated token-ID output

```text
description token IDs =
[115,125,120,110,116,125,101,126,129,110,
 118,125,109,127,131,122,110,110,111,130,123,110,
 117,126,129,100,125,120,110,
 119,127,131,122,101,126,129,110]

description length = 37 toy tokens
```

### Shared wrapped-question output

```text
"Question: Which river flows through arbordale?\nAnswer: "

question token IDs =
[113,114,131,124,133,121,110,112]

question length = 8 toy tokens
```

### Example Llama-style token embeddings

Our arbitrary four-coordinate table is:

$$
E(i)=
\left[
\frac{(i\bmod 7)-3}{10},
\frac{(i\bmod 5)-2}{10},
\frac{(i\bmod 3)-1}{10},
0.1
\right]
$$

| Text token | ID | Toy LLM token embedding |
| --- | ---: | --- |
| `<s>` | 10 | `[0.0,-0.2,0.0,0.1]` |
| `[INST]` | 11 | `[0.1,-0.1,0.1,0.1]` |
| `node_id,node_attr` | 128 | `[-0.1,0.1,0.1,0.1]` |
| `[ROOT]` | 115 | `[0.0,-0.2,0.0,0.1]` |
| `arbordale` | 120 | `[-0.2,-0.2,-0.1,0.1]` |
| `river` | 131 | `[0.2,-0.1,0.1,0.1]` |
| `azure` | 122 | `[0.0,0.0,0.1,0.1]` |

This small modular table can have collisions; a real pretrained embedding table is not constructed this way.

Compare the two roles for the entity name:

```text
SentenceBERT("arbordale") = [1.0,0.0,0.0]         # graph/retrieval
Toy LLM E("arbordale")    = [-0.2,-0.2,-0.1,0.1] # text sequence
```

The text view changes which vocabulary embeddings appear, their order, and sequence length. It does not replace the graph token with those text embeddings.

## Phase 10: Assemble the actual-style LLM input sequence

The current model concatenates embeddings in this order:

```text
embedding("<s>[INST]")
+ one projected graph vector
+ embeddings(description)
+ embeddings(wrapped question)
+ embeddings("[/INST]")
```

There is no extra tokenizer pass over the projected vector.

### Case A: CSV inference input

```text
[
  E(10), E(11),
  s,
  E(128), E(110), E(102), ... remaining CSV token embeddings ...,
  E(113), E(114), E(131), E(124), E(133), E(121), E(110), E(112),
  E(12)
]
```

First rows of `inputs_embeds`:

```text
[
 [0.000000,-0.200000,0.000000,0.100000],  # <s>
 [0.100000,-0.100000,0.100000,0.100000],  # [INST]
 [0.580880,0.528664,0.052216,0.554772],   # soft graph token
 [-0.100000,0.100000,0.100000,0.100000],  # CSV header token
 ...
]
```

### Case B: BFS inference input

```text
[
  E(10), E(11),
  s,
  E(115), E(125), E(120), ... remaining BFS token embeddings ...,
  E(113), E(114), E(131), E(124), E(133), E(121), E(110), E(112),
  E(12)
]
```

First rows:

```text
[
 [0.000000,-0.200000,0.000000,0.100000],  # <s>
 [0.100000,-0.100000,0.100000,0.100000],  # [INST]
 [0.580880,0.528664,0.052216,0.554772],   # identical soft graph token
 [0.000000,-0.200000,0.000000,0.100000],  # [ROOT] token
 ...
]
```

### Simulated single-example batch outputs

| Tensor | CSV | BFS |
| --- | --- | --- |
| `inputs_embeds` | `[1,33,4]` | `[1,49,4]` |
| `attention_mask` | 33 ones | 49 ones |
| Prefix calculation | `2+1+21+8+1=33` | `2+1+37+8+1=49` |

No padding is needed for these separate one-example batches. In a batch with different lengths, the current model left-pads embeddings, masks padding with zeros, and uses `-100` for padded training labels.

**These are toy token counts**, not measured Llama context costs. Real runs must check description and answer truncation against their configured limits.

Sources: [special strings](../src/model/graph_llm.py#L14), [training assembly](../src/model/graph_llm.py#L125), [inference assembly](../src/model/graph_llm.py#L189).

## Phase 11: Training branch

This phase is an alternative to inference, not a requirement to train a model again for every incoming query.

### Append the gold target

```text
gold answer = "river azure"
answer IDs  = [131,122]
EOS ID      = 13

supervised suffix = [131,122,13]
```

The current code concatenates answer embeddings after `[/INST]` and masks everything before the answer/EOS from direct loss.

### Simulated training tensors

```text
CSV:
  inputs_embeds.shape = [1,36,4]
  labels = [-100 repeated 33 times, 131,122,13]

BFS:
  inputs_embeds.shape = [1,52,4]
  labels = [-100 repeated 49 times, 131,122,13]
```

The causal LM shifts predictions internally:

| Previous position/context | Supervised next token |
| --- | --- |
| Prompt ending in `[/INST]` | `river` |
| Prompt + `river` | `azure` |
| Prompt + `river azure` | `</s>` |

Prefix tokens are not directly scored as targets, but the answer loss still backpropagates through their influence on the answer predictions, including the soft graph token.

### Stipulated probabilities for both cases

To avoid inventing a BFS performance benefit, choose the same probabilities:

| Gold next token | Chosen probability | Negative log-probability |
| --- | ---: | ---: |
| river | 0.75 | 0.287682 |
| azure | 0.80 | 0.223144 |
| EOS | 0.90 | 0.105361 |

Assume remaining vocabulary probability is distributed among alternatives and each listed token is the largest-probability option.

$$
\mathcal L=
-\frac{\log(0.75)+\log(0.80)+\log(0.90)}{3}
=0.205395
$$

### Simulated training-phase summary

```text
CSV loss = 0.205395
BFS loss = 0.205395

Default llm_frozen=True:
  trainable path: GAT -> projector
  frozen path:   Llama backbone/token embedding table
  sentence features: prepared offline, not trained by this loss

Expected real training actions:
  backward -> clip gradients -> AdamW update
```

The loss arithmetic was computed. No real backward pass, gradient, checkpoint, or optimizer update was executed for this document.

If `llm_frozen=False`, the current model enables LoRA modules. That is not automatically a fully configured 4-bit QLoRA setup.

The inspected [training loop](../train.py#L71) zeros gradients and steps the optimizer every microbatch. Its `grad_steps` affects scheduling/logging rather than implementing true accumulation. This walkthrough does not silently substitute a corrected training loop.

## Phase 12: Inference branch and decoded answer

During inference, the answer suffix from Phase 11 is absent:

```text
CSV prompt length = 33 toy positions
BFS prompt length = 49 toy positions

Neither prompt contains the gold answer as an answer field.
```

The relevant entity name naturally occurs in the graph description. That is supplied evidence, not an appended gold target.

### Simulated generation for both cases

These probabilities are stipulated examples, not outputs from running Llama:

| Generation step | Chosen next token | Toy ID | Probability |
| ---: | --- | ---: | ---: |
| 1 | river | 131 | 0.75 |
| 2 | azure | 122 | 0.80 |
| 3 | EOS | 13 | 0.90 |

```text
CSV generated IDs = [131,122,13]
BFS generated IDs = [131,122,13]

decode(skip_special_tokens=True):
CSV prediction = "river azure"
BFS prediction = "river azure"
```

### Abbreviated model-return structure

```json
{
  "id": [0],
  "pred": ["river azure"],
  "label": ["river azure"],
  "question": ["Question: Which river flows through arbordale?\nAnswer: "],
  "desc": ["<the CSV or BFS string shown in Phase 5>"]
}
```

The placeholder abbreviates `desc` only. The actual function returns the original description string.

`label` is returned for evaluation; the inference input-construction code does not append it to the prompt.

## Phase 13: Evaluate the simulated prediction

For WebQSP-style evaluation:

```text
prediction string = "river azure"
prediction list   = ["river azure"]
gold answer list  = ["river azure"]

matched answers   = 1
precision         = 1/1 = 1
recall            = 1/1 = 1
F1                = 1
answer coverage   = 1
hit               = 1
```

### Simulated final outputs

| Metric for this one toy example | CSV | BFS |
| --- | ---: | ---: |
| Answer | river azure | river azure |
| Hit | 1 | 1 |
| Precision | 1 | 1 |
| Recall | 1 | 1 |
| F1 | 1 | 1 |
| Chosen training loss | 0.205395 | 0.205395 |

The current evaluator prints percentages, so these would display as `100.0000` for this single exact-match illustration. That is **not** a dataset accuracy estimate.

The [WebQSP evaluator](../src/utils/evaluate.py#L47) uses normalized substring matching; its metric named `Hit` is not a strict ranked Hit@1 calculation. This toy exact match passes, but substring matching alone does not establish factuality on difficult questions.

## 3. What did CSV versus BFS actually change?

| Property | CSV | BFS |
| --- | --- | --- |
| Retrieved source graph | Same 3 nodes, 4 facts | Same 3 nodes, 4 facts |
| Relation direction | `src`/`dst` columns | Explicit arrows |
| Organization | Flat node and edge records | Root, indented tree links, additional facts |
| Non-tree facts | Ordinary edge rows | Explicit additional-fact section |
| GNN graph | Complete retrieved graph | Same complete graph, not only the BFS tree |
| Retrieval vector | Same | Same |
| Soft graph token under fixed parameters | Same | Same |
| Hard-prompt IDs/embeddings | CSV sequence | BFS sequence |
| Toy description length | 21 | 37 |
| Simulated answer | river azure | river azure |

### The main takeaway

**CSV and BFS are two organizations of the hard textual view. They are not competing replacements for the graph soft prompt.**

BFS can make local connectivity explicit; CSV can be compact and familiar to the LLM. Neither guarantees a better answer.

A clean comparison must hold evidence constant. If one run uses full BFS egos and another uses top-k-filtered CSV facts, the experiment changes **content as well as formatting**.

Separate training can also change the learned graph encoder/projector through different losses. Our fixed-parameter simulation isolates the immediate text-view difference.

## 4. Small reproducible numerical check

This standard-library script checks the retrieval vector, query gates, toy attention/pooling, projector, and loss. It requires neither Torch nor model downloads.

```python
import math

q = (0.8, 0.6, 0.0)
x = [(1.0, 0.0, 0.0), (0.6, 0.8, 0.0), (0.6, 0.0, 0.8)]
r = [(0.8, 0.6, 0.0), (1.0, 0.0, 0.0),
     (0.6, 0.8, 0.0), (0.8, 0.6, 0.0)]


def mean(rows):
    return tuple(sum(row[j] for row in rows) / len(rows)
                 for j in range(len(rows[0])))


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def cosine(a, b):
    dot = sum(u * v for u, v in zip(a, b))
    norms = math.sqrt(sum(u * u for u in a) * sum(v * v for v in b))
    return dot / norms


z_retrieval = mean(x + r)
score = cosine(q, z_retrieval)
assert round(score, 6) == 0.977972

gates = [sigmoid(1 - sum(abs(a - b) for a, b in zip(v, q)))
         for v in x]
gated = [tuple(a * w for a in v) for v, w in zip(x, gates)]
y = [v[:2] for v in gated]
h = [mean(y), mean(y), y[2]]
g_graph = mean(h)
m = tuple(sigmoid(a) for a in g_graph)
soft = (m[0], m[1], m[0] - m[1], (m[0] + m[1]) / 2)
loss = -sum(math.log(p) for p in (0.75, 0.80, 0.90)) / 3

assert tuple(round(a, 6) for a in soft) == (
    0.580880, 0.528664, 0.052216, 0.554772
)
assert round(loss, 6) == 0.205395

print("retrieval score:", round(score, 6))
print("pooled GAT vector:", tuple(round(a, 6) for a in g_graph))
print("soft graph token:", tuple(round(a, 6) for a in soft))
print("chosen-probability loss:", round(loss, 6))
```

Expected output:

```text
retrieval score: 0.977972
pooled GAT vector: (0.326387, 0.114783)
soft graph token: (0.58088, 0.528664, 0.052216, 0.554772)
chosen-probability loss: 0.205395
```

## 5. Boundaries of this example

- No real checkpoint was loaded and no live model answer was generated.
- No dataset caches were written or overwritten.
- The BFS alternative is documented, not enabled in code.
- Every numerical model choice that replaces learned weights is explicit.
- The real model's tokenizer, attention matrices, vectors, losses, and predictions would differ.
- This is a GRAG explanation, not a biomedical-grounding example. Biomedical-specific safeguards are covered separately in the [BioGraphletQA adaptation plan](./biographletqa_grag_preprocessing_plan.md).
