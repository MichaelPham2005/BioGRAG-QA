from __future__ import annotations

import json
import math
import os
import random
import re
import string
from collections import Counter

import pandas as pd

CHOICE_LABELS = ["A", "B", "C", "D"]


def get_accuracy_gqa(eval_output, path):

    # eval_output is a list of dicts
    df = pd.concat([pd.DataFrame(d) for d in eval_output])

    # save to csv
    with open(path, "w") as f:
        for _, row in df.iterrows():
            f.write(json.dumps(dict(row)) + "\n")

    # compute accuracy
    correct = 0
    for pred, label in zip(df["pred"], df["label"]):
        if label in pred:
            correct += 1
    return correct / len(df)


def get_accuracy_expla_graphs(eval_output, path):

    # eval_output is a list of dicts
    df = pd.concat([pd.DataFrame(d) for d in eval_output])
    with open(path, "w") as f:
        for _, row in df.iterrows():
            f.write(json.dumps(dict(row)) + "\n")

    # compute accuracy
    correct = 0
    for pred, label in zip(df["pred"], df["label"]):
        matches = re.findall(r"support|Support|Counter|counter", pred.strip())
        if len(matches) > 0 and matches[0].lower() == label:
            correct += 1

    return correct / len(df)


def normalize(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # remove <pad> token:
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s


def match(s1: str, s2: str) -> bool:
    s1 = normalize(s1)
    s2 = normalize(s2)
    return s2 in s1


def eval_f1(prediction, answer):
    if len(prediction) == 0:
        return 0, 0, 0
    matched = 0
    prediction_str = " ".join(prediction)
    for a in answer:
        if match(prediction_str, a):
            matched += 1
    precision = matched / len(prediction)
    recall = matched / len(answer)
    if precision + recall == 0:
        return 0, precision, recall
    else:
        return 2 * precision * recall / (precision + recall), precision, recall


def eval_acc(prediction, answer):
    matched = 0.0
    for a in answer:
        if match(prediction, a):
            matched += 1
    return matched / len(answer)


def eval_hit(prediction, answer):
    for a in answer:
        if match(prediction, a):
            return 1
    return 0


def get_accuracy_webqsp(eval_output, path):
    df = pd.concat([pd.DataFrame(d) for d in eval_output])
    with open(path, "w") as f:
        for _, row in df.iterrows():
            f.write(json.dumps(dict(row)) + "\n")

    # Load results
    acc_list = []
    hit_list = []
    f1_list = []
    precission_list = []
    recall_list = []

    for prediction, answer in zip(df.pred.tolist(), df.label.tolist()):

        prediction = prediction.replace("|", "\n")
        answer = answer.split("|")

        prediction = prediction.split("\n")
        f1_score, precision_score, recall_score = eval_f1(prediction, answer)
        f1_list.append(f1_score)
        precission_list.append(precision_score)
        recall_list.append(recall_score)
        prediction_str = " ".join(prediction)
        acc = eval_acc(prediction_str, answer)
        hit = eval_hit(prediction_str, answer)
        acc_list.append(acc)
        hit_list.append(hit)

    acc = sum(acc_list) * 100 / len(acc_list)
    hit = sum(hit_list) * 100 / len(hit_list)
    f1 = sum(f1_list) * 100 / len(f1_list)
    pre = sum(precission_list) * 100 / len(precission_list)
    recall = sum(recall_list) * 100 / len(recall_list)

    print(f"Accuracy: {acc:.4f}")
    print(f"Hit: {hit:.4f}")
    print(f"Precision: {pre:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")

    return hit


def _parse_mcq_choice(text: str):
    """Extract the predicted multiple-choice letter (A-D) from short or CoT output."""
    cleaned = str(text).strip()
    if not cleaned:
        return None
    if len(cleaned) <= 3:
        short = re.search(r"\b([A-D])\b", cleaned, flags=re.IGNORECASE)
        if short:
            return short.group(1).upper()
    explicit = re.findall(
        r"(?:final\s+answer|correct\s+answer|answer)\s*(?:is)?\s*[:\-]?\s*\**\(?([A-D])\)?\**\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()
    last_line = cleaned.splitlines()[-1].strip()
    tail = re.findall(r"(?:^|\s)\**\(?([A-D])\)?\**[.!]*$", last_line)
    if tail:
        return tail[-1].upper()
    match_upper = re.search(r"\b([A-D])\b", cleaned)
    if match_upper:
        return match_upper.group(1)
    return None


def _score_mcq_rows(preds: list[str | None], golds: list[str]) -> dict:
    confusion = {gold: {pred: 0 for pred in CHOICE_LABELS + ["invalid"]} for gold in CHOICE_LABELS}
    pred_dist = Counter()
    correct = 0
    invalid = 0

    for pred_raw, gold_raw in zip(preds, golds):
        gold = str(gold_raw).strip().upper()
        pred = _parse_mcq_choice(pred_raw) if pred_raw is not None else None
        if pred is None:
            invalid += 1
            pred_dist["invalid"] += 1
            if gold in confusion:
                confusion[gold]["invalid"] += 1
            continue
        pred_dist[pred] += 1
        if pred == gold:
            correct += 1
        if gold in confusion:
            confusion[gold][pred] += 1

    f1_scores = []
    for cls in CHOICE_LABELS:
        tp = confusion[cls][cls]
        fp = sum(confusion[g][cls] for g in CHOICE_LABELS if g != cls)
        fn = sum(confusion[cls][p] for p in CHOICE_LABELS + ["invalid"] if p != cls)
        denom = 2 * tp + fp + fn
        f1_scores.append((2 * tp / denom) if denom > 0 else 0.0)

    total = len(golds)
    return {
        "count": total,
        "correct": correct,
        "accuracy": (correct / total) if total > 0 else 0.0,
        "macro_f1": sum(f1_scores) / len(CHOICE_LABELS),
        "invalid_outputs": invalid,
        "pred_dist": {k: pred_dist.get(k, 0) for k in CHOICE_LABELS + ["invalid"]},
        "confusion": confusion,
    }


def get_accuracy_medqa(eval_output, path):
    """Evaluate 4-option multiple-choice accuracy and macro-F1 on MedQA-USMLE."""
    df = pd.concat([pd.DataFrame(d) for d in eval_output], ignore_index=True)
    with open(path, "w") as f:
        for _, row in df.iterrows():
            f.write(json.dumps(dict(row)) + "\n")

    stats = _score_mcq_rows(df["pred"].tolist(), df["label"].tolist())
    metrics = {
        "count": stats["count"],
        "correct": stats["correct"],
        "accuracy": stats["accuracy"],
        "macro_f1": stats["macro_f1"],
        "invalid_outputs": stats["invalid_outputs"],
        "confusion": stats["confusion"],
    }
    metrics_path = os.path.splitext(path)[0] + ".metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"MedQA Accuracy: {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['count']}) "
        f"| Macro-F1: {metrics['macro_f1']:.4f} | Invalid: {metrics['invalid_outputs']}"
    )
    return metrics["accuracy"]


def cyclic_calibrate_probs(shift_probs: list[list[list[float]]]) -> tuple[list[list[float]], list[str]]:
    """Average 4 cyclic option-rotation distributions back into canonical A/B/C/D order.

    Matches ``MedQAUMLSDataset`` where ``perm[j] = (j + c) % 4``, so canonical option ``k``
    appears at slot ``(k - c) % 4`` in rotation ``c``.
    """
    if len(shift_probs) != 4:
        raise ValueError(f"Expected 4 cyclic rotations, got {len(shift_probs)}.")
    n = len(shift_probs[0])
    if any(len(sp) != n for sp in shift_probs):
        raise ValueError("All 4 cyclic rotations must have the same number of samples.")

    probs_cyclic: list[list[float]] = []
    pred_cyclic: list[str] = []
    for i in range(n):
        avg = [0.0, 0.0, 0.0, 0.0]
        for c in range(4):
            dist = shift_probs[c][i]
            for k in range(4):
                avg[k] += float(dist[(k - c) % 4])
        avg = [v / 4.0 for v in avg]
        best_k = max(range(4), key=lambda k: avg[k])
        probs_cyclic.append(avg)
        pred_cyclic.append(CHOICE_LABELS[best_k])
    return probs_cyclic, pred_cyclic


def apply_aux_fusion(
    probs_llm: list[list[float]],
    probs_gnn: list[list[float]],
    alpha: float,
    tiers: list[str] | None = None,
    fusion_mode: str = "uniform",
    gamma: float = 0.0,
) -> tuple[list[list[float]], list[str]]:
    """Fuse LLM and GNN probability distributions.

    - ``uniform`` (v2): skips ``tiers[i] == "T0"``, blends all 4 options with flat ``alpha``.
    - ``pcc`` (v3, 100% label-free): Partial-Coverage Conditioned Entropy-Weighted Fusion.
      Only blends linked options (``p_gnn > 1e-6``) when at least 2 options are linked and
      non-uniform, preserving LLM probability mass on unlinked options exactly (zero T1 harm).
    """
    fused_probs: list[list[float]] = []
    fused_preds: list[str] = []
    for i, (pl, pg) in enumerate(zip(probs_llm, probs_gnn)):
        if fusion_mode == "pcc":
            linked = [k for k in range(4) if float(pg[k]) > 1e-6]
            if (
                len(linked) < 2
                or (max(float(pg[k]) for k in linked) - min(float(pg[k]) for k in linked)) < 1e-6
            ):
                p = [float(pl[k]) for k in range(4)]
            else:
                s_sum = sum(float(pg[k]) for k in linked)
                ps = [float(pg[k]) / s_sum for k in linked]
                ent = -sum(v * math.log(max(v, 1e-12)) for v in ps) / math.log(len(linked))
                conf = max(0.0, min(1.0, 1.0 - ent))
                w = float(alpha) * (conf ** float(gamma))
                z_s = sum(float(pl[k]) for k in linked)
                p = [float(pl[k]) for k in range(4)]
                for k in linked:
                    p[k] = (1.0 - w) * float(pl[k]) + w * z_s * (float(pg[k]) / s_sum)
        else:
            if tiers is not None and tiers[i] == "T0":
                w = 0.0
            else:
                w = float(alpha)
            p = [(1.0 - w) * float(pl[k]) + w * float(pg[k]) for k in range(4)]
        best_k = max(range(4), key=lambda k: p[k])
        fused_probs.append(p)
        fused_preds.append(CHOICE_LABELS[best_k])
    return fused_probs, fused_preds


def tune_aux_fusion_alpha(
    probs_llm: list[list[float]],
    probs_gnn: list[list[float]],
    labels: list[str],
    tiers: list[str] | None = None,
    grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3),
) -> float:
    """Select optimal GNN logit fusion weight alpha on the dev split."""
    if not probs_llm or not probs_gnn:
        return 0.0
    best_alpha = 0.0
    best_acc = -1.0
    for alpha in grid:
        _, preds = apply_aux_fusion(probs_llm, probs_gnn, alpha, tiers=tiers)
        acc = sum(p == str(g).strip().upper() for p, g in zip(preds, labels)) / len(labels)
        if acc > best_acc:
            best_acc = acc
            best_alpha = float(alpha)
    return best_alpha


def tune_aux_fusion_params(
    probs_llm: list[list[float]],
    probs_gnn: list[list[float]],
    labels: list[str],
    tiers: list[str] | None = None,
    fusion_mode: str = "uniform",
    alpha_grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4),
    gamma_grid: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0),
) -> tuple[float, float]:
    """Select optimal (alpha, gamma) fusion parameters on the dev split."""
    if not probs_llm or not probs_gnn:
        return 0.0, 0.0
    if fusion_mode != "pcc":
        return tune_aux_fusion_alpha(probs_llm, probs_gnn, labels, tiers=tiers), 0.0
    best_alpha = 0.0
    best_gamma = 0.0
    best_acc = -1.0
    # Iterating alpha ascending, gamma ascending guarantees tie-break favors smaller alpha, gamma
    for alpha in sorted(alpha_grid):
        for gamma in sorted(gamma_grid):
            _, preds = apply_aux_fusion(
                probs_llm, probs_gnn, alpha, tiers=tiers, fusion_mode="pcc", gamma=gamma,
            )
            acc = sum(p == str(g).strip().upper() for p, g in zip(preds, labels)) / len(labels)
            if acc > best_acc:
                best_acc = acc
                best_alpha = float(alpha)
                best_gamma = float(gamma)
    return best_alpha, best_gamma


def _exact_two_sided_binom_p(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(k, n, p=0.5, alternative="two-sided").pvalue)
    except Exception:
        tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) * (0.5 ** n)
        return min(1.0, 2.0 * tail)


def exact_mcnemar_test(correct_a: list[bool], correct_b: list[bool]) -> dict:
    """Compute exact two-sided McNemar test comparing paired binary correctness vectors."""
    if len(correct_a) != len(correct_b):
        raise ValueError("Paired McNemar inputs must have equal length.")
    both_right = sum(1 for a, b in zip(correct_a, correct_b) if a and b)
    only_a = sum(1 for a, b in zip(correct_a, correct_b) if a and not b)
    only_b = sum(1 for a, b in zip(correct_a, correct_b) if not a and b)
    both_wrong = sum(1 for a, b in zip(correct_a, correct_b) if not a and not b)
    p_val = _exact_two_sided_binom_p(only_b, only_a + only_b)
    return {
        "both_right": both_right,
        "only_a": only_a,
        "only_b": only_b,
        "both_wrong": both_wrong,
        "net": only_b - only_a,
        "p_value": p_val,
    }


def bootstrap_accuracy_ci(correct: list[bool], n_resamples: int = 10000, seed: int = 42) -> dict:
    """Compute 95% percentile bootstrap CI for accuracy."""
    n = len(correct)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = random.Random(seed)
    vals = [1 if c else 0 for c in correct]
    samples = []
    for _ in range(n_resamples):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
    samples.sort()
    lo = samples[int(0.025 * (n_resamples - 1))]
    hi = samples[int(0.975 * (n_resamples - 1))]
    return {"mean": sum(vals) / n, "ci_low": lo, "ci_high": hi}


def stratified_tier_metrics(rows: list[dict], pred_key: str, tier_key: str = "tier") -> dict:
    """Compute per-tier accuracy and counts across T0-T4 (including grouped T4)."""
    buckets: dict[str, list[dict]] = {}
    for r in rows:
        t = str(r.get(tier_key, "unknown"))
        buckets.setdefault(t, []).append(r)
        if t.startswith("T4") and t != "T4":
            buckets.setdefault("T4", []).append(r)

    ordered = ["T0", "T1", "T1b", "T2", "T3", "T4", "T4a", "T4b", "T4c"]
    out: dict[str, dict] = {}
    for t in ordered + sorted(k for k in buckets if k not in ordered):
        if t not in buckets:
            continue
        grp = buckets[t]
        correct = sum(
            1 for r in grp
            if r.get(pred_key) is not None and _parse_mcq_choice(r[pred_key]) == str(r["label"]).strip().upper()
        )
        out[t] = {"n": len(grp), "correct": correct, "accuracy": correct / len(grp)}
    return out


def flatten_eval_batches(eval_output: list[dict]) -> list[dict]:
    """Flatten a list of batched inference dicts into per-sample records."""
    rows: list[dict] = []
    for batch in eval_output:
        n = len(batch["id"])
        for i in range(n):
            row = {}
            for k, v in batch.items():
                if v is None:
                    row[k] = None
                elif isinstance(v, list) and len(v) == n:
                    row[k] = v[i]
                else:
                    row[k] = v
            rows.append(row)
    return rows


def get_accuracy_medqa_umls(
    eval_output,
    path,
    cyclic_probs: list[list[float]] | None = None,
    fusion_alpha: float = 0.0,
    fusion_gamma: float = 0.0,
    fusion_mode: str = "uniform",
):
    """Evaluate Phase 3 RG-GRAG predictions and write preds.jsonl + metrics.json."""
    flat = flatten_eval_batches(eval_output)
    pred_cyclic_list: list[str] | None = None
    if cyclic_probs is not None:
        pred_cyclic_list = [CHOICE_LABELS[max(range(4), key=lambda k: p[k])] for p in cyclic_probs]

    has_probs_raw = all(r.get("probs_raw") is not None for r in flat) and bool(flat)
    has_probs_gnn = all(r.get("probs_gnn") is not None for r in flat) and bool(flat)

    base_probs_for_fusion = cyclic_probs if cyclic_probs is not None else ([r["probs_raw"] for r in flat] if has_probs_raw else None)
    fused_probs: list[list[float]] | None = None
    fused_preds: list[str] | None = None
    if base_probs_for_fusion is not None and has_probs_gnn and fusion_alpha > 0.0:
        fused_probs, fused_preds = apply_aux_fusion(
            base_probs_for_fusion,
            [r["probs_gnn"] for r in flat],
            alpha=fusion_alpha,
            tiers=[str(r.get("tier", "unknown")) for r in flat],
            fusion_mode=fusion_mode,
            gamma=fusion_gamma,
        )

    out_rows: list[dict] = []
    for i, r in enumerate(flat):
        pred_gen = r.get("pred")
        pred_logits = r.get("pred_logits")
        probs_raw = r.get("probs_raw")
        if pred_logits is None and probs_raw is not None:
            pred_logits = CHOICE_LABELS[max(range(4), key=lambda k: probs_raw[k])]
        row = {
            "id": r.get("id"),
            "idx": int(r.get("idx", i)) if r.get("idx") is not None else i,
            "label": str(r["label"]).strip().upper(),
            "pred_gen": pred_gen,
            "pred_logits": pred_logits,
            "pred_cyclic": pred_cyclic_list[i] if pred_cyclic_list is not None else None,
            "pred_fused": fused_preds[i] if fused_preds is not None else None,
            "probs_raw": probs_raw,
            "probs_cyclic": cyclic_probs[i] if cyclic_probs is not None else None,
            "probs_gnn": r.get("probs_gnn"),
            "probs_fused": fused_probs[i] if fused_probs is not None else None,
            "tier": str(r.get("tier", "unknown")),
            "orig_tier": str(r.get("orig_tier", r.get("tier", "unknown"))),
            "aux_pred": r.get("aux_pred"),
            "gate_means": r.get("gate_means"),
        }
        out_rows.append(row)

    stem = os.path.splitext(path)[0]
    preds_path = f"{stem}.preds.jsonl"
    with open(preds_path, "w", encoding="utf-8") as fout:
        for row in out_rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    golds = [r["label"] for r in out_rows]
    gen_stats = _score_mcq_rows([r["pred_gen"] for r in out_rows], golds)
    metrics: dict = {
        "count": gen_stats["count"],
        "correct": gen_stats["correct"],
        "accuracy": gen_stats["accuracy"],
        "macro_f1": gen_stats["macro_f1"],
        "invalid_outputs": gen_stats["invalid_outputs"],
        "pred_dist": gen_stats["pred_dist"],
        "confusion": gen_stats["confusion"],
        "by_tier_gen": stratified_tier_metrics(out_rows, "pred_gen"),
        "fusion_alpha": float(fusion_alpha),
        "fusion_gamma": float(fusion_gamma),
        "fusion_mode": str(fusion_mode),
    }

    primary_acc = gen_stats["accuracy"]
    if any(r["pred_logits"] is not None for r in out_rows):
        log_stats = _score_mcq_rows([r["pred_logits"] for r in out_rows], golds)
        metrics["mc_logits"] = log_stats
        metrics["by_tier_logits"] = stratified_tier_metrics(out_rows, "pred_logits")
        metrics["by_orig_tier_logits"] = stratified_tier_metrics(out_rows, "pred_logits", tier_key="orig_tier")
        primary_acc = log_stats["accuracy"]
        metrics["accuracy_primary"] = primary_acc
        metrics["macro_f1_primary"] = log_stats["macro_f1"]
    if pred_cyclic_list is not None:
        cyc_stats = _score_mcq_rows(pred_cyclic_list, golds)
        metrics["cyclic"] = cyc_stats
        metrics["by_tier_cyclic"] = stratified_tier_metrics(out_rows, "pred_cyclic")
        metrics["by_orig_tier_cyclic"] = stratified_tier_metrics(out_rows, "pred_cyclic", tier_key="orig_tier")
        primary_acc = cyc_stats["accuracy"]
        metrics["accuracy_primary"] = primary_acc
        metrics["macro_f1_primary"] = cyc_stats["macro_f1"]
    if fused_preds is not None:
        fus_stats = _score_mcq_rows(fused_preds, golds)
        metrics["fused"] = fus_stats
        metrics["by_tier_fused"] = stratified_tier_metrics(out_rows, "pred_fused")
    if any(r["aux_pred"] is not None for r in out_rows):
        aux_stats = _score_mcq_rows([r["aux_pred"] for r in out_rows], golds)
        metrics["aux_gnn"] = aux_stats
        metrics["by_tier_aux"] = stratified_tier_metrics(out_rows, "aux_pred")

    # Mean gate activation per tier (for T0/T1 safety-valve verification)
    gate_by_tier: dict[str, list[list[float]]] = {}
    for r in out_rows:
        gm = r.get("gate_means")
        if gm is not None:
            t = r["tier"]
            gate_by_tier.setdefault(t, []).append(gm)
            if t.startswith("T4"):
                gate_by_tier.setdefault("T4", []).append(gm)
    if gate_by_tier:
        metrics["gate_means_by_tier"] = {
            t: [round(sum(g[slot] for g in vals) / len(vals), 4) for slot in range(len(vals[0]))]
            for t, vals in sorted(gate_by_tier.items())
        }

    metrics_path = f"{stem}.metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fout:
        json.dump(metrics, fout, indent=2, ensure_ascii=False)

    print(
        f"MedQA-UMLS Primary Acc: {primary_acc:.4f} | Gen Acc: {gen_stats['accuracy']:.4f} "
        f"| Invalid: {gen_stats['invalid_outputs']}"
    )
    return primary_acc


eval_funcs = {
    "expla_graphs": get_accuracy_expla_graphs,
    "scene_graphs": get_accuracy_gqa,
    "scene_graphs_baseline": get_accuracy_gqa,
    "webqsp": get_accuracy_webqsp,
    "webqsp_baseline": get_accuracy_webqsp,
    "medqa_usmle": get_accuracy_medqa,
    "medqa_umls": get_accuracy_medqa_umls,
}
