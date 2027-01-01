from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

CHOICE_LABELS = ("A", "B", "C", "D")
DEFAULT_QUERY_ENCODER = "ncbi/MedCPT-Query-Encoder"
DEFAULT_ARTICLE_ENCODER = "ncbi/MedCPT-Article-Encoder"
DEFAULT_CROSS_ENCODER = "ncbi/MedCPT-Cross-Encoder"


def compute_tier(item: dict) -> str:
    """Classify a MedQA-UMLS record into exact Phase 2 diagnostic tiers (T0-T4c)."""
    gold = str(item["answerKey"]).strip().upper()
    wrongs = [lbl for lbl in CHOICE_LABELS if lbl != gold]
    q_has = len(item.get("q_cuis", [])) > 0
    opt_cuis = item.get("opt_cuis", {})
    o_has = {lbl: len(opt_cuis.get(lbl, [])) > 0 for lbl in CHOICE_LABELS}

    if not any(o_has.values()):
        return "T0"
    if not o_has.get(gold, False):
        return "T1"
    if not q_has:
        return "T1b"

    opt_min_dist = item.get("opt_min_dist", {})
    opt_nh_dist = item.get("opt_non_hub_dist", {})
    d_gold = opt_min_dist.get(gold)
    nh_gold = opt_nh_dist.get(gold)

    if d_gold is None:
        return "T2"
    if nh_gold is None:
        return "T3"

    w_dists = [opt_nh_dist.get(wl) for wl in wrongs if opt_nh_dist.get(wl) is not None]
    if not w_dists or all(nh_gold < wd for wd in w_dists):
        return "T4a"
    if any(nh_gold > wd for wd in w_dists):
        return "T4c"
    return "T4b"


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def build_global_cui_metadata(
    splits_records: dict[str, list[dict]],
    extra_meta: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """Build a label-free CUI -> {name, sty, def} lookup from UMLS graph_nodes."""
    meta: dict[str, dict] = {}
    if extra_meta:
        for cui, entry in extra_meta.items():
            if isinstance(entry, dict) and entry.get("name"):
                meta[cui] = {
                    "cui": cui,
                    "name": str(entry.get("name", "")).strip(),
                    "sty": str(entry.get("sty", "")).strip(),
                    "def": str(entry.get("def", "")).strip(),
                }

    for records in splits_records.values():
        for rec in records:
            for node in rec.get("graph_nodes", []):
                cui = node.get("cui")
                name = str(node.get("name", "")).strip()
                if not cui or not name:
                    continue
                prev = meta.get(cui)
                sty = str(node.get("sty", "")).strip()
                defn = str(node.get("def", "")).strip()
                if prev is None:
                    meta[cui] = {"cui": cui, "name": name, "sty": sty, "def": defn}
                else:
                    if not prev["sty"] and sty:
                        prev["sty"] = sty
                    if not prev["def"] and defn:
                        prev["def"] = defn
    return meta


def restore_unconnected_q_nodes(
    item: dict,
    cui_meta: dict[str, dict],
    max_q_nodes: int = 12,
) -> tuple[list[dict], int]:
    """Restore unconnected clinical q_cuis missing from v1_grag graph_nodes (fixes I8a).

    Preserves original node ordering/IDs so graph_edges indices remain untouched.
    """
    nodes = [
        {
            "node_id": i,
            "cui": n.get("cui", ""),
            "name": n.get("name", ""),
            "sty": n.get("sty", ""),
            "def": n.get("def", ""),
            # Explicitly drop 'bridge' tag due to v1_grag A->D loop asymmetry
            "roles": [r for r in n.get("roles", []) if r in ("Q", "opt_A", "opt_B", "opt_C", "opt_D")],
        }
        for i, n in enumerate(item.get("graph_nodes", []))
    ]
    cui_to_idx: dict[str, int] = {}
    q_count = 0
    for idx, n in enumerate(nodes):
        if n["cui"]:
            cui_to_idx[n["cui"]] = idx
        if "Q" in n["roles"]:
            q_count += 1

    restored = 0
    for cui in item.get("q_cuis", []):
        if cui in cui_to_idx:
            existing = nodes[cui_to_idx[cui]]
            if "Q" not in existing["roles"]:
                existing["roles"].append("Q")
                q_count += 1
            continue
        if q_count >= max_q_nodes:
            break
        info = cui_meta.get(cui)
        if not info or not info.get("name"):
            continue
        new_id = len(nodes)
        nodes.append(
            {
                "node_id": new_id,
                "cui": cui,
                "name": info["name"],
                "sty": info.get("sty", ""),
                "def": info.get("def", ""),
                "roles": ["Q"],
            }
        )
        cui_to_idx[cui] = new_id
        q_count += 1
        restored += 1

    return nodes, restored


def build_name_to_cui_index(cui_meta: dict[str, dict]) -> dict[str, str]:
    """Map normalized concept names (len >= 4 chars) to CUIs for T1 lexicon fallback."""
    index: dict[str, str] = {}
    for cui, info in cui_meta.items():
        norm = _normalize_text(info.get("name", ""))
        if len(norm) >= 4 and norm not in index:
            index[norm] = cui
    return index


def recover_t1_options(
    item: dict,
    nodes: list[dict],
    cui_meta: dict[str, dict],
    name_to_cui: dict[str, str],
    max_cuis_per_opt: int = 2,
) -> tuple[list[dict], dict[str, list[str]], int]:
    """Optional $0 API normalized exact/phrase lexicon fallback for 0-CUI options."""
    opt_cuis = {lbl: list(item.get("opt_cuis", {}).get(lbl, [])) for lbl in CHOICE_LABELS}
    cui_to_idx = {n["cui"]: i for i, n in enumerate(nodes) if n.get("cui")}
    choices_map = {c["label"]: c["text"] for c in item.get("choices", [])}
    recovered_count = 0

    for lbl in CHOICE_LABELS:
        if opt_cuis[lbl]:
            continue
        norm_opt = _normalize_text(choices_map.get(lbl, ""))
        if not norm_opt:
            continue

        matched: list[str] = []
        if norm_opt in name_to_cui:
            matched.append(name_to_cui[norm_opt])
        else:
            words = norm_opt.split()
            for n_gram in range(min(5, len(words)), 1, -1):
                for start in range(len(words) - n_gram + 1):
                    phrase = " ".join(words[start : start + n_gram])
                    cui = name_to_cui.get(phrase)
                    if cui and cui not in matched:
                        matched.append(cui)
                        if len(matched) >= max_cuis_per_opt:
                            break
                if len(matched) >= max_cuis_per_opt:
                    break

        role_tag = f"opt_{lbl}"
        for cui in matched[:max_cuis_per_opt]:
            opt_cuis[lbl].append(cui)
            if cui in cui_to_idx:
                if role_tag not in nodes[cui_to_idx[cui]]["roles"]:
                    nodes[cui_to_idx[cui]]["roles"].append(role_tag)
            else:
                info = cui_meta[cui]
                new_id = len(nodes)
                nodes.append(
                    {
                        "node_id": new_id,
                        "cui": cui,
                        "name": info["name"],
                        "sty": info.get("sty", ""),
                        "def": info.get("def", ""),
                        "roles": [role_tag],
                    }
                )
                cui_to_idx[cui] = new_id
            recovered_count += 1

    return nodes, opt_cuis, recovered_count


def extract_facts_from_view_rel(view_rel: str) -> list[str]:
    """Extract deduplicated facts from view_rel, preserving 0-hop exact matches."""
    if not view_rel or "No direct UMLS" in view_rel:
        return []
    facts: list[str] = []
    seen: set[str] = set()
    for line in str(view_rel).splitlines():
        s = line.strip()
        if not s or s.startswith("[Option "):
            continue
        if s.startswith("- "):
            s = s[2:].strip()
        if s and s not in seen:
            seen.add(s)
            facts.append(s)
    return facts


def _extract_concept_notes_map(view_meta: str, graph_nodes: list[dict]) -> dict[str, str]:
    """Build concept_name_lower -> formatted note from view_meta and graph_nodes."""
    notes_by_name: dict[str, str] = {}
    in_defs = False
    for line in str(view_meta or "").splitlines():
        s = line.strip()
        if s.startswith("Concept Definitions"):
            in_defs = True
            continue
        if s.startswith("Q->A Relation Paths"):
            in_defs = False
            continue
        if in_defs and s.startswith("- "):
            note = s[2:].strip()
            head = note.split(" (", 1)[0].split(":", 1)[0].strip().lower()
            if head and head not in notes_by_name:
                notes_by_name[head] = note

    for node in graph_nodes:
        name = str(node.get("name", "")).strip()
        if not name:
            continue
        key = name.lower()
        if key in notes_by_name:
            continue
        sty = str(node.get("sty", "")).strip()
        defn = str(node.get("def", "")).strip()
        if defn:
            notes_by_name[key] = f"{name} ({sty}): {defn}" if sty else f"{name}: {defn}"
        elif sty:
            notes_by_name[key] = f"{name} ({sty})"
    return notes_by_name


def _shorten_note(note: str, max_def_chars: int = 120) -> str:
    if ":" not in note:
        return note
    head, body = note.split(":", 1)
    body = body.strip()
    if len(body) <= max_def_chars:
        return f"{head}: {body}"
    cut = body[:max_def_chars].rsplit(" ", 1)[0].rstrip(",;.")
    return f"{head}: {cut}..."


def build_reranked_meta_text(
    facts: list[str],
    fact_scores: list[float],
    graph_nodes: list[dict],
    view_meta: str,
    option_concept_notes: list[str] | None = None,
    top_k: int = 8,
    min_facts_for_skip_profiles: int = 4,
    max_def_chars: int = 120,
) -> str:
    """Build debiased top-K reranked facts + synced Concept Notes + conditional T2 profiles.

    Facts are ranked by MedCPT relevance, top-K kept, then sorted A-Z to eliminate order bias.
    Concept Notes are filtered strictly to concepts appearing in the retained top-K facts.
    Symmetric option profiles are appended ONLY when len(retained_facts) < 4.
    """
    if facts and len(fact_scores) == len(facts):
        scored = sorted(zip(fact_scores, facts), key=lambda pair: (-pair[0], pair[1]))
        retained = sorted({f for _, f in scored[:top_k]})
    else:
        retained = sorted(set(facts))[:top_k]

    notes_by_name = _extract_concept_notes_map(view_meta, graph_nodes)
    facts_lower = "\n".join(retained).lower()
    matched_notes: set[str] = set()
    for name_lower, note in notes_by_name.items():
        if not name_lower or not retained:
            continue
        if len(name_lower) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(name_lower)}(?![a-z0-9])", facts_lower):
            matched_notes.add(_shorten_note(note, max_def_chars=max(max_def_chars, 180)))

    blocks: list[str] = []
    if matched_notes:
        blocks.append("Concept Notes:\n" + "\n".join(f"- {n}" for n in sorted(matched_notes)[:12]))
    if retained:
        blocks.append("Related Facts:\n" + "\n".join(f"- {f}" for f in retained))

    if len(retained) < min_facts_for_skip_profiles and option_concept_notes:
        short_profiles = sorted({
            _shorten_note(str(n).strip(), max_def_chars=max_def_chars)
            for n in option_concept_notes
            if str(n).strip()
        })[:4]
        if short_profiles:
            blocks.append("Option Concept Profiles:\n" + "\n".join(f"- {p}" for p in short_profiles))

    return "\n\n".join(blocks)


def build_role_mask(nodes: list[dict]) -> torch.Tensor:
    """Build [N, 5] bool role_mask for [Q, opt_A, opt_B, opt_C, opt_D]."""
    role_to_col = {"Q": 0, "opt_A": 1, "opt_B": 2, "opt_C": 3, "opt_D": 4}
    mask = torch.zeros((len(nodes), 5), dtype=torch.bool)
    for i, node in enumerate(nodes):
        for r in node.get("roles", []):
            col = role_to_col.get(r)
            if col is not None:
                mask[i, col] = True
    return mask


def build_semantic_bridges(
    node_embs: torch.Tensor,
    role_mask: torch.Tensor,
    opt_min_dist: dict[str, int | None],
    tau: float = 0.70,
    max_bridges_per_opt: int = 2,
    return_max_sims: bool = False,
):
    """Build label-free bidirectional virtual bridges for disconnected T2 options.

    Returns (directed_pairs, bridge_counts_per_opt) or, when ``return_max_sims=True``,
    (directed_pairs, bridge_counts_per_opt, per_opt_max_cos_list).
    """
    counts = {lbl: 0 for lbl in CHOICE_LABELS}
    max_sims: list[float] = []
    if node_embs.size(0) == 0 or role_mask.size(0) == 0:
        return ([], counts, max_sims) if return_max_sims else ([], counts)

    q_idxs = torch.nonzero(role_mask[:, 0], as_tuple=False).squeeze(-1)
    if q_idxs.numel() == 0:
        return ([], counts, max_sims) if return_max_sims else ([], counts)

    norm_embs = F.normalize(node_embs.float(), dim=-1)
    q_embs = norm_embs[q_idxs]
    pairs: list[tuple[int, int]] = []
    seen_undirected: set[tuple[int, int]] = set()

    for k, lbl in enumerate(CHOICE_LABELS):
        if opt_min_dist.get(lbl) is not None:
            continue
        opt_idxs = torch.nonzero(role_mask[:, 1 + k], as_tuple=False).squeeze(-1)
        if opt_idxs.numel() == 0:
            continue
        opt_embs = norm_embs[opt_idxs]
        sim = opt_embs @ q_embs.t()  # [n_opt, n_q]
        best_sim = -1.0
        candidates: list[tuple[float, int, int]] = []
        for oi in range(opt_idxs.numel()):
            u = int(opt_idxs[oi].item())
            for qi in range(q_idxs.numel()):
                v = int(q_idxs[qi].item())
                if u == v:
                    continue
                score = float(sim[oi, qi].item())
                if score > best_sim:
                    best_sim = score
                if score >= tau:
                    candidates.append((score, u, v))
        if best_sim > -1.0:
            max_sims.append(best_sim)
        candidates.sort(key=lambda x: -x[0])
        added = 0
        for _, u, v in candidates:
            und = (min(u, v), max(u, v))
            if und in seen_undirected:
                continue
            seen_undirected.add(und)
            pairs.append((u, v))
            pairs.append((v, u))
            added += 1
            if added >= max_bridges_per_opt:
                break
        counts[lbl] = added

    if return_max_sims:
        return pairs, counts, max_sims
    return pairs, counts


def _cosine_percentiles(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    s = sorted(values)
    n = len(s)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return round(float(s[idx]), 4)

    return {
        "count": n,
        "p50": _pct(0.50),
        "p75": _pct(0.75),
        "p90": _pct(0.90),
        "p95": _pct(0.95),
        "max": round(float(s[-1]), 4),
    }


def compute_graph_stats(
    role_mask: torch.Tensor,
    opt_min_dist: dict[str, int | None],
    bridge_counts_per_opt: dict[str, int],
) -> torch.Tensor:
    """Compute [1, 5, 4] fp32 reliability stats safe for PyG Batch.from_data_list.

    Row 0 (Q): [q_has_nodes, any_opt_path, max_inv_dist, any_sem_bridge]
    Rows 1-4 (opt_A..D): [is_linked, has_mrrel_path, inv_min_dist, num_sem_bridges]
    """
    stats = torch.zeros((1, 5, 4), dtype=torch.float32)
    q_has = float(role_mask[:, 0].any().item()) if role_mask.numel() > 0 else 0.0
    any_path = 0.0
    max_inv_dist = 0.0
    any_bridge = 0.0

    for k, lbl in enumerate(CHOICE_LABELS):
        is_linked = float(role_mask[:, 1 + k].any().item()) if role_mask.numel() > 0 else 0.0
        d = opt_min_dist.get(lbl)
        has_path = 1.0 if d is not None else 0.0
        inv_dist = (1.0 / (1.0 + float(d))) if d is not None else 0.0
        n_bridges = float(bridge_counts_per_opt.get(lbl, 0))
        stats[0, 1 + k, 0] = is_linked
        stats[0, 1 + k, 1] = has_path
        stats[0, 1 + k, 2] = inv_dist
        stats[0, 1 + k, 3] = n_bridges
        any_path = max(any_path, has_path)
        max_inv_dist = max(max_inv_dist, inv_dist)
        if n_bridges > 0:
            any_bridge = 1.0

    stats[0, 0, 0] = q_has
    stats[0, 0, 1] = any_path
    stats[0, 0, 2] = max_inv_dist
    stats[0, 0, 3] = any_bridge
    return stats


def format_node_text(node: dict, max_def_chars: int = 160) -> str:
    name = str(node.get("name", "")).strip()
    sty = str(node.get("sty", "")).strip()
    defn = str(node.get("def", "")).strip()[:max_def_chars]
    if sty and defn:
        return f"{name} ({sty}): {defn}"
    if sty:
        return f"{name} ({sty})"
    return name


def _encode_texts(
    model,
    tokenizer,
    texts: list[str],
    device: str,
    batch_size: int = 64,
    max_length: int = 256,
    desc: str = "Encode",
) -> dict[str, torch.Tensor]:
    """Deduplicate and encode texts using MedCPT CLS pooling, returning fp16 CPU dict."""
    unique_texts = sorted({t for t in texts if t})
    cache: dict[str, torch.Tensor] = {}
    if not unique_texts:
        return cache

    model.eval()
    with torch.inference_mode():
        for start in tqdm(range(0, len(unique_texts), batch_size), desc=desc):
            batch_t = unique_texts[start : start + batch_size]
            enc = tokenizer(
                batch_t,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            embs = out.last_hidden_state[:, 0, :]  # MedCPT uses [CLS] pooling
            embs = F.normalize(embs.float(), dim=-1).to(dtype=torch.float16, device="cpu")
            for txt, vec in zip(batch_t, embs):
                cache[txt] = vec
    return cache


def _score_facts_cross_encoder(
    model,
    tokenizer,
    pairs: list[tuple[str, str]],
    device: str,
    batch_size: int = 64,
    max_length: int = 256,
) -> list[float]:
    if not pairs:
        return []
    scores: list[float] = []
    model.eval()
    use_fp16 = str(device).startswith("cuda")
    with torch.inference_mode():
        for start in tqdm(range(0, len(pairs), batch_size), desc="MedCPT Cross-Encoder"):
            chunk = pairs[start : start + batch_size]
            enc = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            if use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**enc).logits.squeeze(-1).float().cpu().tolist()
            else:
                logits = model(**enc).logits.squeeze(-1).float().cpu().tolist()
            if isinstance(logits, float):
                logits = [logits]
            scores.extend(logits)
    return scores


def _load_jsonl_gz(path: Path) -> list[dict]:
    """Load records from either gzip-compressed (.jsonl.gz) or plain (.jsonl) files."""
    rows = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _find_split_file(input_dir: Path, file_pattern: str, split: str) -> Path:
    """Locate a split file supporting both .jsonl.gz and auto-extracted nested .jsonl."""
    primary_name = file_pattern.format(split=split)
    alt_names = [primary_name]
    if primary_name.endswith(".gz"):
        alt_names.append(primary_name[:-3])
    else:
        alt_names.append(primary_name + ".gz")

    for name in alt_names:
        direct = input_dir / name
        if direct.is_file():
            return direct
    for name in alt_names:
        hits = sorted(p for p in input_dir.rglob(name) if p.is_file())
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"Missing input split file for '{split}' under {input_dir} (tried {alt_names}, direct and recursive)."
    )


def main():
    parser = argparse.ArgumentParser(description="Stage 0: MedCPT encoding & Q-node/T1/T2 enrichment for RG-GRAG v2")
    parser.add_argument("--input_dir", type=str, required=True, help="Dir containing v1_grag_{split}.jsonl.gz")
    parser.add_argument("--out_dir", type=str, required=True, help="Output dir for rg_grag_cache")
    parser.add_argument("--file_pattern", type=str, default="medqa_full_umls_2026AB_v1_grag_{split}.jsonl.gz")
    parser.add_argument("--query_encoder", type=str, default=DEFAULT_QUERY_ENCODER)
    parser.add_argument("--article_encoder", type=str, default=DEFAULT_ARTICLE_ENCODER)
    parser.add_argument("--cross_encoder", type=str, default="", help="Optional ncbi/MedCPT-Cross-Encoder")
    parser.add_argument("--extra_cui_meta", type=str, default="", help="Optional JSON/JSON.GZ mapping CUI->{name,sty,def}")
    parser.add_argument("--recover_t1", choices=["True", "False"], default="True")
    parser.add_argument("--max_q_nodes", type=int, default=12)
    parser.add_argument("--tau", type=float, default=0.86, help="Cosine threshold for T2 MedCPT semantic bridges (~p75)")
    parser.add_argument("--max_bridges_per_opt", type=int, default=2)
    parser.add_argument("--top_k_facts", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_records: dict[str, list[dict]] = {}
    for split in ("train", "dev", "test"):
        fp = _find_split_file(input_dir, args.file_pattern, split)
        splits_records[split] = _load_jsonl_gz(fp)
        print(f"Loaded {split}: {len(splits_records[split]):,} records from {fp}")

    extra_meta = None
    if args.extra_cui_meta:
        mp = Path(args.extra_cui_meta)
        opener = gzip.open if mp.suffix == ".gz" else open
        with opener(mp, "rt", encoding="utf-8") as fin:
            extra_meta = json.load(fin)

    cui_meta = build_global_cui_metadata(splits_records, extra_meta=extra_meta)
    name_to_cui = build_name_to_cui_index(cui_meta) if args.recover_t1 == "True" else {}
    print(f"Built global UMLS CUI metadata dictionary: {len(cui_meta):,} CUIs")

    # Enrich nodes (restore Q nodes + optional T1 recovery) & gather unique texts to encode
    enriched_meta: dict[str, list[dict]] = {}
    all_stems: list[str] = []
    all_article_texts: list[str] = []
    total_q_restored = 0
    total_t1_recovered = 0

    for split, records in splits_records.items():
        items = []
        for rec in records:
            orig_tier = compute_tier(rec)
            nodes, q_rest = restore_unconnected_q_nodes(rec, cui_meta, max_q_nodes=args.max_q_nodes)
            total_q_restored += q_rest
            if args.recover_t1 == "True":
                nodes, opt_cuis_new, t1_rec = recover_t1_options(rec, nodes, cui_meta, name_to_cui)
                total_t1_recovered += t1_rec
            else:
                opt_cuis_new = rec.get("opt_cuis", {})

            node_texts = [format_node_text(n) for n in nodes]
            edge_texts = [str(e.get("rela", "")).replace("_", " ").strip() for e in rec.get("graph_edges", [])]
            facts = extract_facts_from_view_rel(rec.get("view_rel", ""))

            all_stems.append(str(rec["stem"]))
            all_article_texts.extend(node_texts)
            all_article_texts.extend(edge_texts)
            all_article_texts.extend(facts)
            all_article_texts.append("clinical semantic bridge")

            enriched_item = dict(rec)
            enriched_item["opt_cuis"] = opt_cuis_new
            items.append({
                "rec": enriched_item,
                "nodes": nodes,
                "node_texts": node_texts,
                "edge_texts": edge_texts,
                "facts": facts,
                "orig_tier": orig_tier,
                "tier": compute_tier(enriched_item),
            })
        enriched_meta[split] = items

    print(f"Restored Q nodes: {total_q_restored:,} | Recovered T1 option links: {total_t1_recovered:,}")

    # Load MedCPT encoders
    print(f"Loading Query Encoder: {args.query_encoder}")
    q_tok = AutoTokenizer.from_pretrained(args.query_encoder)
    q_mod = AutoModel.from_pretrained(args.query_encoder).to(args.device)
    stem_cache = _encode_texts(q_mod, q_tok, all_stems, args.device, args.batch_size, max_length=256, desc="MedCPT-Query")
    del q_mod, q_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Loading Article Encoder: {args.article_encoder}")
    a_tok = AutoTokenizer.from_pretrained(args.article_encoder)
    a_mod = AutoModel.from_pretrained(args.article_encoder).to(args.device)
    art_cache = _encode_texts(a_mod, a_tok, all_article_texts, args.device, args.batch_size, max_length=128, desc="MedCPT-Article")
    del a_mod, a_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Optional Cross-Encoder reranking
    cross_scores_by_split: dict[str, list[list[float]]] = {}
    if args.cross_encoder:
        print(f"Loading Cross-Encoder: {args.cross_encoder}")
        c_tok = AutoTokenizer.from_pretrained(args.cross_encoder)
        c_mod = AutoModelForSequenceClassification.from_pretrained(args.cross_encoder).to(args.device)
        for split in ("train", "dev", "test"):
            pairs = []
            spans = []
            skip_flags = []
            for entry in enriched_meta[split]:
                facts = entry["facts"]
                if len(facts) <= args.top_k_facts:
                    spans.append((0, 0))
                    skip_flags.append(len(facts))
                    continue
                start = len(pairs)
                stem = str(entry["rec"]["stem"])
                for f in facts:
                    pairs.append((stem, f))
                spans.append((start, len(pairs)))
                skip_flags.append(-1)
            print(f"Cross-Encoder {split}: scoring {len(pairs):,} pairs (skipped items with <= {args.top_k_facts} facts)")
            flat = _score_facts_cross_encoder(c_mod, c_tok, pairs, args.device, args.batch_size)
            split_scores = []
            for (s, e), n_skip in zip(spans, skip_flags):
                if n_skip >= 0:
                    split_scores.append([1.0] * n_skip)
                else:
                    split_scores.append(flat[s:e])
            cross_scores_by_split[split] = split_scores
        del c_mod, c_tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    bridge_edge_vec = art_cache["clinical semantic bridge"]
    dim = int(bridge_edge_vec.numel())
    summary = {"config": vars(args), "total_q_restored": total_q_restored, "total_t1_recovered": total_t1_recovered, "splits": {}}

    for split in ("train", "dev", "test"):
        out_records = []
        tier_counts = Counter()
        orig_tier_counts = Counter()
        bridge_total = 0
        t2_max_sims: list[float] = []
        for idx, entry in enumerate(tqdm(enriched_meta[split], desc=f"Pack {split}.pt")):
            rec = entry["rec"]
            nodes = entry["nodes"]
            node_texts = entry["node_texts"]
            edge_texts = entry["edge_texts"]
            facts = entry["facts"]
            q_vec = stem_cache[str(rec["stem"])]

            if nodes:
                x = torch.stack([art_cache[t] if t in art_cache else torch.zeros(dim, dtype=torch.float16) for t in node_texts], dim=0)
            else:
                x = torch.empty((0, dim), dtype=torch.float16)

            role_mask = build_role_mask(nodes)

            # Base MRREL bidirectional edges (edge_kind = 0)
            edge_src: list[int] = []
            edge_dst: list[int] = []
            edge_vecs: list[torch.Tensor] = []
            edge_kinds: list[int] = []
            for e, etxt in zip(rec.get("graph_edges", []), edge_texts):
                u, v = int(e["src"]), int(e["dst"])
                if 0 <= u < x.size(0) and 0 <= v < x.size(0):
                    evec = art_cache[etxt] if etxt in art_cache else torch.zeros(dim, dtype=torch.float16)
                    edge_src.extend([u, v])
                    edge_dst.extend([v, u])
                    edge_vecs.extend([evec, evec])
                    edge_kinds.extend([0, 0])

            # T2 MedCPT clinical semantic bridges (edge_kind = 1)
            bridge_pairs, bridge_counts, max_sims = build_semantic_bridges(
                node_embs=x,
                role_mask=role_mask,
                opt_min_dist=rec.get("opt_min_dist", {}),
                tau=args.tau,
                max_bridges_per_opt=args.max_bridges_per_opt,
                return_max_sims=True,
            )
            t2_max_sims.extend(max_sims)
            for u, v in bridge_pairs:
                edge_src.append(u)
                edge_dst.append(v)
                edge_vecs.append(bridge_edge_vec)
                edge_kinds.append(1)
            bridge_total += sum(bridge_counts.values())

            if edge_src:
                edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
                edge_attr = torch.stack(edge_vecs, dim=0)
                edge_kind = torch.tensor(edge_kinds, dtype=torch.int8)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
                edge_attr = torch.empty((0, dim), dtype=torch.float16)
                edge_kind = torch.empty((0,), dtype=torch.int8)

            graph_stats = compute_graph_stats(role_mask, rec.get("opt_min_dist", {}), bridge_counts)

            if split in cross_scores_by_split:
                f_scores = cross_scores_by_split[split][idx]
            else:
                qv = q_vec.float()
                f_scores = [float(torch.dot(qv, art_cache[f].float()).item()) if f in art_cache else 0.0 for f in facts]

            reranked_meta_text = build_reranked_meta_text(
                facts=facts,
                fact_scores=f_scores,
                graph_nodes=nodes,
                view_meta=rec.get("view_meta", ""),
                option_concept_notes=rec.get("option_concept_notes", []),
                top_k=args.top_k_facts,
            )

            orig_tier = entry["orig_tier"]
            tier = entry["tier"]
            orig_tier_counts[orig_tier] += 1
            tier_counts[tier] += 1
            out_records.append({
                "id": rec.get("id", f"{split}-{idx:05d}"),
                "idx": int(rec.get("idx", idx)),
                "stem": rec["stem"],
                "choices": rec["choices"],
                "answerKey": rec["answerKey"],
                "orig_tier": orig_tier,
                "tier": tier,
                "reranked_meta_text": reranked_meta_text,
                "neutral_meta_text": rec.get("neutral_meta_text", ""),
                "x": x,
                "edge_index": edge_index,
                "edge_attr": edge_attr,
                "edge_kind": edge_kind,
                "role_mask": role_mask,
                "graph_stats": graph_stats,
                "q_emb": q_vec.unsqueeze(0),  # [1, 768] safe for PyG batching
            })

        out_path = out_dir / f"{split}.pt"
        torch.save(out_records, out_path)
        summary["splits"][split] = {
            "count": len(out_records),
            "orig_tiers": dict(sorted(orig_tier_counts.items())),
            "tiers": dict(sorted(tier_counts.items())),
            "total_semantic_bridges": bridge_total,
            "t2_opt_q_max_cos_percentiles": _cosine_percentiles(t2_max_sims),
            "file_mb": round(out_path.stat().st_size / 1e6, 2),
        }
        print(f"Saved {out_path} ({summary['splits'][split]['file_mb']} MB, bridges={bridge_total:,})")

    meta_path = out_dir / "cache_meta.json"
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved cache metadata to {meta_path}")


if __name__ == "__main__":
    main()
