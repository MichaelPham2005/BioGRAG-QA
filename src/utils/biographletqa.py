"""CPU-only BioGraphletQA record, evidence and provisional-group contracts."""

import collections
import csv
import hashlib
import io
import itertools
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

Record = Dict[str, Any]
GRAPH_FIELDS = ("id", "graphlet_id", "num_nodes", "nodes", "node_names", "edges", "edge_labels")
POLICY_VERSION = "biographletqa-candidate-pool-v1"
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
CHAT_DATE = "26 Nov 2026"
SYSTEM = (
    "Answer the multiple-choice question using the supplied graph evidence. "
    "Return exactly one uppercase letter A, B, C, D, or E. Do not explain."
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def iter_jsonl(path: Path, max_line_bytes: int = 8 * 1024 * 1024) -> Iterator[Tuple[int, Record]]:
    with path.open("rb") as handle:
        line_number = 0
        while True:
            line = handle.readline(max_line_bytes + 1)
            if not line:
                return
            line_number += 1
            if len(line) > max_line_bytes:
                raise ValueError(f"{path}:{line_number}: line exceeds {max_line_bytes} bytes")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield line_number, row


def motif_shapes(catalogue: Mapping[str, List[Record]]) -> Dict[int, set]:
    shapes = {}
    for entries in catalogue.values():
        for entry in entries:
            size = len(entry["nodes"])
            masks = set()
            for permutation in itertools.permutations(range(size)):
                masks.add(tuple(sorted({
                    tuple(sorted((permutation[u], permutation[v])))
                    for u, v in entry["edges"]
                })))
            if entry["id"] in shapes:
                raise ValueError(f"duplicate motif ID {entry['id']}")
            shapes[entry["id"]] = masks
    return shapes


def validate_graph(row: Record, shapes: Mapping[int, set]) -> None:
    source_id = row.get("id")
    if type(source_id) is not int or source_id < 0:
        raise ValueError("invalid graph source ID")
    size = row.get("num_nodes")
    motif = row.get("graphlet_id")
    if type(size) is not int or size not in (3, 4, 5) or type(motif) is not int or motif not in range(1, 30):
        raise ValueError(f"record {source_id}: invalid size/motif")
    nodes, names = row.get("nodes"), row.get("node_names")
    edges, labels = row.get("edges"), row.get("edge_labels")
    if not isinstance(nodes, list) or not isinstance(names, list) or len(nodes) != size or len(names) != size:
        raise ValueError(f"record {source_id}: misaligned nodes/names")
    if not all(isinstance(value, str) and value.strip() for value in nodes + names) or len(set(nodes)) != size:
        raise ValueError(f"record {source_id}: invalid or repeated KG IDs / empty names")
    if not isinstance(edges, list) or not isinstance(labels, list) or len(edges) != len(labels):
        raise ValueError(f"record {source_id}: misaligned edges/labels")
    if not all(isinstance(value, str) and value.strip() for value in labels):
        raise ValueError(f"record {source_id}: invalid predicate")
    for edge in edges:
        if (not isinstance(edge, list) or len(edge) != 2
                or any(type(v) is not int or not 0 <= v < size for v in edge)
                or edge[0] == edge[1]):
            raise ValueError(f"record {source_id}: invalid edge endpoints")
    shape = tuple(sorted({tuple(sorted(edge)) for edge in edges}))
    if {node for edge in edges for node in edge} != set(range(size)) or shape not in shapes.get(motif, set()):
        raise ValueError(f"record {source_id}: motif topology mismatch")


def validate_mcq(key: str, row: Any) -> Tuple[Record, List[str]]:
    if not isinstance(row, dict):
        return {}, ["invalid_record"]
    reasons = []
    if not key.isdecimal() or type(row.get("id")) is not int or int(key) != row["id"]:
        reasons.append("key_id_mismatch")
    if row.get("status") != "success":
        reasons.append("unsuccessful_status")
    qa = row.get("medQA_rephrase")
    if not isinstance(qa, dict):
        return {}, reasons + ["missing_mcq_object"]
    question = qa.get("question")
    options = [qa.get("op" + letter) for letter in "abcde"]
    if not isinstance(question, str) or not question.strip():
        reasons.append("invalid_question")
    if any(not isinstance(option, str) or not option.strip() for option in options):
        reasons.append("missing_option")
    else:
        normalized = [re.sub(r"^\s*[a-eA-E][).:]\s*", "", text).strip().casefold() for text in options]
        if not all(normalized):
            reasons.append("empty_normalized_option")
        if len(set(normalized)) != 5:
            reasons.append("duplicate_options")
    label = qa.get("cop")
    if not isinstance(label, str) or label.strip().upper() not in list("ABCDE"):
        reasons.append("invalid_cop")
    if reasons:
        return {}, reasons
    return {"id": row["id"], "question": question, "options": options, "label": label.strip().upper()}, []


def canonical_pair(qa: Record, accepted: Record, template: Record) -> Tuple[Record, Record]:
    source_id = qa["id"]
    if any(source_id != row["id"] for row in (accepted, template)):
        raise ValueError(f"record {source_id}: source ID join mismatch")
    if any(accepted[field] != template[field] for field in GRAPH_FIELDS):
        raise ValueError(f"record {source_id}: accepted/template graph mismatch")
    graph = {field: accepted[field] for field in GRAPH_FIELDS}
    graph["edge_ids"] = list(range(len(graph["edges"])))
    graph["graph_sha256"] = digest(graph)
    record = {
        **qa, "graphlet_id": graph["graphlet_id"], "graph_sha256": graph["graph_sha256"],
        "support_status": "unreviewed",
        "provenance": {
            "release": "10.5281/zenodo.17381119", "mcq_key": str(source_id),
            "mcq_file": "20_000_qwen3_MedQA_rephrase.jsonl",
            "accepted_file": "filtered_ds.jsonl", "template_file": "templates.jsonl",
            "transform": POLICY_VERSION,
        },
    }
    return record, graph


def build_candidates(graph: Record) -> List[Record]:
    candidates = []
    for center in range(graph["num_nodes"]):
        nodes, frontier = {center}, {center}
        for _ in range(2):
            predecessors = {u for u, v in graph["edges"] if v in frontier}
            frontier = predecessors - nodes
            nodes.update(predecessors)
        candidates.append({
            "center": center, "node_indices": sorted(nodes),
            "edge_indices": [i for i, (u, v) in enumerate(graph["edges"]) if u in nodes and v in nodes],
        })
    return candidates


def disjoint_occurrences(graph: Record, centers: Sequence[int]) -> Record:
    if (not centers or len(set(centers)) != len(centers)
            or any(type(c) is not int or not 0 <= c < graph["num_nodes"] for c in centers)):
        raise ValueError("centers must be distinct valid local node indices")
    candidates = build_candidates(graph)
    nodes, facts = [], []
    for copy, center in enumerate(centers):
        candidate = candidates[center]
        for node in candidate["node_indices"]:
            nodes.append([f"{copy}:{node}", graph["nodes"][node], graph["node_names"][node]])
        for index in candidate["edge_indices"]:
            u, v = graph["edges"][index]
            facts.append([f"{copy}:{index}", f"{copy}:{u}", graph["edge_labels"][index], f"{copy}:{v}"])
    return {"nodes": sorted(nodes), "facts": sorted(facts)}


def serialize_views(graph: Record, centers: Sequence[int]) -> Dict[str, str]:
    disjoint_occurrences(graph, centers)
    candidates = build_candidates(graph)
    bfs = []
    node_buffer, fact_buffer = io.StringIO(newline=""), io.StringIO(newline="")
    node_csv, fact_csv = csv.writer(node_buffer), csv.writer(fact_buffer)
    node_csv.writerow(["occurrence", "kg_id", "name"])
    fact_csv.writerow(["occurrence", "source", "predicate", "destination"])
    for copy, center in enumerate(centers):
        candidate = candidates[center]
        nodes = set(candidate["node_indices"])
        neighbors = {node: set() for node in nodes}
        for index in candidate["edge_indices"]:
            u, v = graph["edges"][index]
            neighbors[u].add(v)
            neighbors[v].add(u)
        order, seen = [], set()
        for root in [center] + sorted(nodes - {center}):
            if root in seen:
                continue
            queue = collections.deque([root])
            seen.add(root)
            while queue:
                node = queue.popleft()
                order.append(node)
                for other in sorted(neighbors[node] - seen):
                    seen.add(other)
                    queue.append(other)
        bfs.append(f"Ego {copy}; root={copy}:{center}")
        for node in order:
            occurrence = f"{copy}:{node}"
            node_csv.writerow([occurrence, graph["nodes"][node], graph["node_names"][node]])
            bfs.append(
                f"Node {occurrence} | {json.dumps(graph['nodes'][node], ensure_ascii=True)}"
                f" | {json.dumps(graph['node_names'][node], ensure_ascii=True)}"
            )
        for node in order:
            for index in candidate["edge_indices"]:
                u, v = graph["edges"][index]
                if u == node:
                    bfs.append(
                        f"Fact {copy}:{index} | {copy}:{u} --"
                        f"{json.dumps(graph['edge_labels'][index], ensure_ascii=True)}--> {copy}:{v}"
                    )
        for index in candidate["edge_indices"]:
            u, v = graph["edges"][index]
            fact_csv.writerow([f"{copy}:{index}", f"{copy}:{u}", graph["edge_labels"][index], f"{copy}:{v}"])
    return {"BFS": "\n".join(bfs),
            "CSV": "Nodes\n" + node_buffer.getvalue() + "Facts\n" + fact_buffer.getvalue()}


def _checked_ledger(nodes: List[list], facts: List[list]) -> Record:
    node_ids = {row[0] for row in nodes}
    if len(node_ids) != len(nodes) or len({row[0] for row in facts}) != len(facts):
        raise ValueError("duplicate serialized occurrence")
    if any(row[1] not in node_ids or row[3] not in node_ids for row in facts):
        raise ValueError("serialized fact has missing endpoint occurrence")
    return {"nodes": sorted(nodes), "facts": sorted(facts)}


def decode_bfs(text: str) -> Record:
    nodes, facts = [], []
    decoder = json.JSONDecoder()
    string_pattern = r'"(?:[^"\\]|\\.)*"'
    fact_pattern = rf"Fact (\d+:\d+) \| (\d+:\d+) --({string_pattern})--> (\d+:\d+)"
    for line in text.splitlines():
        if re.fullmatch(r"Ego \d+; root=\d+:\d+", line):
            continue
        node_match = re.match(r"Node (\d+:\d+) \| ", line)
        if node_match:
            tail = line[node_match.end():]
            kg_id, offset = decoder.raw_decode(tail)
            if not tail[offset:].startswith(" | "):
                raise ValueError("malformed BFS node delimiter")
            name = json.loads(tail[offset + 3:])
            if not isinstance(kg_id, str) or not isinstance(name, str):
                raise ValueError("invalid BFS node fields")
            nodes.append([node_match[1], kg_id, name])
            continue
        fact_match = re.fullmatch(fact_pattern, line)
        if not fact_match:
            raise ValueError("malformed BFS line")
        occurrence, source, predicate, target = fact_match.groups()
        facts.append([occurrence, source, json.loads(predicate), target])
    return _checked_ledger(nodes, facts)


def decode_csv(text: str) -> Record:
    reader = iter(csv.reader(io.StringIO(text, newline=""), strict=True))
    if next(reader, None) != ["Nodes"] or next(reader, None) != ["occurrence", "kg_id", "name"]:
        raise ValueError("invalid CSV node header")
    nodes, facts = [], []
    for row in reader:
        if row == ["Facts"]:
            break
        if len(row) != 3:
            raise ValueError("invalid CSV node row")
        nodes.append(row)
    else:
        raise ValueError("missing CSV facts section")
    if next(reader, None) != ["occurrence", "source", "predicate", "destination"]:
        raise ValueError("invalid CSV fact header")
    for row in reader:
        if len(row) != 4:
            raise ValueError("invalid CSV fact row")
        facts.append(row)
    return _checked_ledger(nodes, facts)


def chat_messages(qa: Record, graph_text: str) -> List[Record]:
    options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCDE", qa["options"]))
    user = f"Graph evidence:\n{graph_text}\n\nQuestion:\n{qa['question']}\n\nOptions:\n{options}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def normalize_question(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def build_groups(records: Iterable[Record], originals: Mapping[int, str]) -> List[Record]:
    records = sorted(records, key=lambda row: row["id"])
    parents = {row["id"]: row["id"] for row in records}

    def root(source_id: int) -> int:
        while parents[source_id] != source_id:
            parents[source_id] = parents[parents[source_id]]
            source_id = parents[source_id]
        return source_id

    seen = {}
    for row in records:
        for question in (row["question"], originals[row["id"]]):
            key = normalize_question(question)
            if not key:
                raise ValueError(f"record {row['id']}: empty grouping question")
            if key in seen:
                a, b = root(row["id"]), root(seen[key])
                parents[max(a, b)] = min(a, b)
            else:
                seen[key] = row["id"]
    groups = collections.defaultdict(list)
    for row in records:
        groups[root(row["id"])].append(row["id"])
    return [
        {"group_id": digest(ids), "qa_ids": ids, "status": "provisional",
         "basis": "NFKC/casefold/whitespace original-or-MCQ question equality; transitive closure"}
        for _, ids in sorted(groups.items())
    ]


def review_pairs(records: Iterable[Record]) -> Iterator[Record]:
    records = sorted(records, key=lambda row: row["id"])
    trigrams, frequency, normalized = {}, collections.Counter(), {}
    for row in records:
        key = normalize_question(row["question"])
        normalized[row["id"]] = key
        words = key.split()
        grams = {tuple(words[i:i + 3]) for i in range(len(words) - 2)}
        trigrams[row["id"]] = grams
        frequency.update(grams)
    index = collections.defaultdict(list)
    for row in records:
        source_id = row["id"]
        grams = trigrams[source_id]
        ordered = sorted(grams, key=lambda gram: (frequency[gram], gram))
        # Prefix filtering prioritizes high-overlap wording without quadratic all-pairs storage.
        prefix = ordered[:len(ordered) - math.ceil(0.8 * len(ordered)) + 1] if ordered else []
        candidates = {other for gram in prefix for other in index[gram]}
        for other in sorted(candidates):
            if normalized[source_id] == normalized[other]:
                continue
            union = grams | trigrams[other]
            similarity = len(grams & trigrams[other]) / len(union)
            if similarity >= 0.8:
                yield {
                    "left_id": other, "right_id": source_id, "similarity": similarity,
                    "basis": "MCQ word-trigram Jaccard >=0.8; lexical screening only",
                    "status": "pending_review",
                }
        for gram in prefix:
            index[gram].append(source_id)
