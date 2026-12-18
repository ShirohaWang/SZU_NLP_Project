"""P1: 摸清 QEvasion 的真实字段、标签取值、样本量与泄漏风险。

用途：在写任何建模代码之前，先把"字段到底叫什么、标签取值是什么"确认下来，
      输出保存到 reports/data_card.txt，可直接截图放进实验报告。
运行：.\.venv\Scripts\python.exe scripts\inspect_data.py
"""
import os
import sys
import io
import json
import datetime
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".cache", "hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from datasets import load_dataset  # noqa: E402

DATASET_NAME = "ailsntua/QEvasion"
REPORT_PATH = os.path.join(ROOT, "reports", "data_card.txt")

buf = io.StringIO()


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    buf.write(line + "\n")


def main():
    say("=" * 72)
    say("QEvasion 数据卡片 生成时间:", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    say("HF_ENDPOINT:", os.environ["HF_ENDPOINT"])
    say("HF_HOME:", os.environ["HF_HOME"])
    say("=" * 72)

    ds = load_dataset(DATASET_NAME)
    say("\n[1] 数据集对象")
    say(ds)

    split = list(ds.keys())[0]
    train = ds[split]
    say("\n[2] 字段结构 (features of '%s')" % split)
    for name, feat in train.features.items():
        say("    %-20s %s" % (name, feat))

    say("\n[3] 各划分样本数")
    for s in ds.keys():
        say("    %-10s %d" % (s, len(ds[s])))

    say("\n[4] 标签列取值分布（决定 label_map 怎么写）")
    for col in train.column_names:
        low = col.lower()
        if "label" not in low and "clarity" not in low and "evasion" not in low:
            continue
        for s in ds.keys():
            vals = Counter(ds[s][col])
            say("    [%s] %s  ->  %s" % (s, col, dict(vals)))
            types = {type(v).__name__ for v in vals}
            say("           值类型: %s  唯一值数: %d" % (types, len(vals)))

    say("\n[5] 第一条原始样本")
    ex = ds[split][0]
    for k, v in ex.items():
        sv = str(v)
        say("    %-20s %s" % (k, sv[:300] + (" ...[截断]" if len(sv) > 300 else "")))

    say("\n[6] 文本长度（以空格切词估算，仅用于判断是否需要截断）")
    for s in ds.keys():
        for col in ("question", "interview_answer"):
            if col not in ds[s].column_names:
                continue
            lens = [len(str(t).split()) for t in ds[s][col]]
            lens_sorted = sorted(lens)
            n = len(lens_sorted)
            p50 = lens_sorted[n // 2]
            p95 = lens_sorted[int(n * 0.95)]
            p99 = lens_sorted[int(n * 0.99)]
            say("    [%s] %-16s 平均 %.1f  中位 %d  P95 %d  P99 %d  最大 %d"
                % (s, col, sum(lens) / n, p50, p95, p99, lens_sorted[-1]))

    say("\n[7] 空文本 / 缺失检查（不删数据，只统计）")
    for s in ds.keys():
        d = ds[s]
        n = len(d)
        q_empty = sum(1 for t in d["question"] if not str(t).strip())
        a_empty = sum(1 for t in d["interview_answer"] if not str(t).strip())
        say("    [%s] n=%d  question空=%d  answer空=%d" % (s, n, q_empty, a_empty))

    say("\n[8] 重复样本检查（按 question+interview_answer 完全重复）")
    for s in ds.keys():
        d = ds[s]
        pairs = [(str(q).strip(), str(a).strip()) for q, a in zip(d["question"], d["interview_answer"])]
        dup = len(pairs) - len(set(pairs))
        say("    [%s] 完全重复 %d 条 (%.2f%%)" % (s, dup, 100.0 * dup / len(pairs)))

    say("\n[9] 泄漏风险：同一采访 title / 同一 president 是否跨划分")
    for key in ("title", "president"):
        if key not in train.column_names:
            continue
        per_split = {s: set(ds[s][key]) for s in ds.keys()}
        for s in ds.keys():
            say("    [%s] %-10s 唯一值 %d" % (s, key, len(per_split[s])))
        names = list(per_split.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                inter = per_split[a] & per_split[b]
                say("    %s ∩ %s = %d 个共同 %s" % (a, b, len(inter), key))
                if inter:
                    say("        示例: %s" % list(inter)[:3])

    say("\n[10] 与标签的交叉：每个 clarity 类别下 evasion 的分布")
    lab_cols = [c for c in train.column_names if "label" in c.lower()]
    if len(lab_cols) >= 2:
        c1, c2 = lab_cols[0], lab_cols[1]
        cross = Counter(zip(train[c1], train[c2]))
        for (a, b), cnt in sorted(cross.items(), key=lambda x: -x[1]):
            say("    %-22s | %-22s : %d" % (a, b, cnt))

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    say("\n已保存到: %s" % REPORT_PATH)


if __name__ == "__main__":
    main()
