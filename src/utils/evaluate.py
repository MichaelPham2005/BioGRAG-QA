import json
import os
import pandas as pd
import re
import string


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


def get_accuracy_medqa(eval_output, path):
    """Evaluate 4-option multiple-choice accuracy and macro-F1 on MedQA-USMLE."""
    df = pd.concat([pd.DataFrame(d) for d in eval_output], ignore_index=True)
    with open(path, "w") as f:
        for _, row in df.iterrows():
            f.write(json.dumps(dict(row)) + "\n")

    labels = ["A", "B", "C", "D"]
    confusion = {gold: {pred: 0 for pred in labels + ["invalid"]} for gold in labels}
    correct = 0
    invalid = 0

    for pred_raw, gold_raw in zip(df["pred"], df["label"]):
        gold = str(gold_raw).strip().upper()
        pred = _parse_mcq_choice(pred_raw)
        if pred is None:
            invalid += 1
            if gold in confusion:
                confusion[gold]["invalid"] += 1
            continue
        if pred == gold:
            correct += 1
        if gold in confusion:
            confusion[gold][pred] += 1

    f1_scores = []
    for cls in labels:
        tp = confusion[cls][cls]
        fp = sum(confusion[g][cls] for g in labels if g != cls)
        fn = sum(confusion[cls][p] for p in labels + ["invalid"] if p != cls)
        denom = 2 * tp + fp + fn
        f1_scores.append((2 * tp / denom) if denom > 0 else 0.0)

    total = len(df)
    accuracy = (correct / total) if total > 0 else 0.0
    macro_f1 = sum(f1_scores) / len(labels)

    metrics = {
        "count": total,
        "correct": correct,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "invalid_outputs": invalid,
        "confusion": confusion,
    }
    metrics_path = os.path.splitext(path)[0] + ".metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"MedQA Accuracy: {accuracy:.4f} ({correct}/{total}) | Macro-F1: {macro_f1:.4f} | Invalid: {invalid}")
    return accuracy


eval_funcs = {
    "expla_graphs": get_accuracy_expla_graphs,
    "scene_graphs": get_accuracy_gqa,
    "scene_graphs_baseline": get_accuracy_gqa,
    "webqsp": get_accuracy_webqsp,
    "webqsp_baseline": get_accuracy_webqsp,
    "medqa_usmle": get_accuracy_medqa,
}
