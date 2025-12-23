import json
import time
from pathlib import Path
from statistics import mean

from config import BASE_DIR
from app import build_qa_chain


EVAL_FILE = BASE_DIR / "eval" / "eval_set.jsonl"


def char_f1(gt: str, pred: str) -> float:
    gt_set = set(gt)
    pred_set = set(pred)
    if not gt_set or not pred_set:
        return 0.0

    inter = len(gt_set & pred_set)
    precision = inter / len(pred_set)
    recall = inter / len(gt_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def load_eval_set():
    if not EVAL_FILE.exists():
        raise RuntimeError(f"评估集不存在: {EVAL_FILE}")

    data = []
    with EVAL_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def main():
    qa = build_qa_chain()
    eval_data = load_eval_set()

    f1_list = []
    lat_list = []
    correct_cnt = 0

    for item in eval_data:
        q = item["question"]
        gt = item["answer"]

        t0 = time.perf_counter()
        res = qa({"query": q})
        dt = time.perf_counter() - t0

        pred = res["result"]
        f1 = char_f1(gt, pred)

        f1_list.append(f1)
        lat_list.append(dt)
        if f1 >= 0.5:
            correct_cnt += 1

        print("=" * 60)
        print(f"Q: {q}")
        print(f"GT: {gt}")
        print(f"PRED: {pred}")
        print(f"F1={f1:.3f}, latency={dt:.2f}s")

    print("\n====== 总结 ======")
    print(f"样本数: {len(eval_data)}")
    print(f"平均 F1: {mean(f1_list):.3f}")
    print(f"准确率(F1>=0.5): {correct_cnt / len(eval_data):.3f}")
    print(f"平均响应时间: {mean(lat_list):.2f} s")


if __name__ == "__main__":
    main()