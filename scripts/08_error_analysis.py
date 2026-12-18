"""步骤 7 补充：第 4 条「模型分析」所需的四问材料（不训练 BERT，纯离线统计）。

1) 哪个类最难 —— 读已有 metrics json 的逐类 P/R/F1 与混淆矩阵
2) TF-IDF 依赖哪些表面词汇 —— 重训一次 TF-IDF+LR（约 4 s）取各类别权重最高的词/二元组
3) 预训练相对传统基线的提升来自哪个类 —— tfidf vs bert 逐类 F1 差分
4) 是否在特定 president / 采访 / 长回答上表现不同 ——
   a. 测试集按回答长度分桶
   b. 测试集按采访（group=url）聚合，看分布与最差场次
   c. president：测试集该字段为空，改在训练集上用 GroupKFold 按 president 分组做 OOF 预测

产物：reports/metrics/error_analysis.json + outputs/figures/ea_length_bins.png、ea_president.png
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold  # noqa: E402

from src.config import DIR_FIG, DIR_REPORTS, LABEL_NAMES, MAX_LEN, SEED, set_seed  # noqa: E402
from src.data import load_qevasion  # noqa: E402

set_seed(SEED)

DIR_METRICS = os.path.join(DIR_REPORTS, "metrics")
DIR_PRED = os.path.join(DIR_REPORTS, "predictions")
OUT_JSON = os.path.join(DIR_METRICS, "error_analysis.json")
FIG_LEN = os.path.join(DIR_FIG, "ea_length_bins.png")
FIG_PRE = os.path.join(DIR_FIG, "ea_president.png")

TF_SEP = " [SEP] "
MIN_DF = 2
C_REG = 4.0
MAX_ITER = 2000
MAX_FEAT = 300_000


def load_json(name: str) -> dict:
    with open(os.path.join(DIR_METRICS, name), encoding="utf-8") as f:
        return json.load(f)


def load_pred(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(DIR_PRED, name))


def macro_f1(y, p, labels=(0, 1, 2)) -> float:
    return float(f1_score(y, p, average="macro", labels=list(labels), zero_division=0))


def build_vec() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=MIN_DF, sublinear_tf=True,
                           lowercase=True, max_features=MAX_FEAT)


def q1_hardest_class() -> dict:
    """类别难度：数量 + 逐类 F1 + 混淆矩阵。改进模型统一取 seed 42 那一次。"""
    out = {}
    for tag, fn in (("tfidf", "tfidf.json"), ("bert_baseline", "bert.json"),
                    ("bert_improved", "improve_aux_noweight.json")):
        d = load_json(fn)
        m = d.get("test_metrics", d)
        if tag == "bert_improved" and d.get("per_seed"):
            m = next(p["test_metrics"] for p in d["per_seed"] if p["seed"] == 42)
        per = m.get("per_class") or {}
        if not per:
            continue
        out[tag] = {
            "n": {k: v["n"] for k, v in per.items()},
            "per_class_f1": {k: v["f1"] for k, v in per.items()},
            "macro_f1": m.get("macro_f1"),
            "confusion": m.get("confusion"),
            "hardest": min(per, key=lambda k: per[k]["f1"]),
        }
    return out


def q2_tfidf_top_terms(train: pd.DataFrame, test: pd.DataFrame, top_k: int = 12) -> dict:
    """重训 TF-IDF（配置同 03 的最佳档）并取各类别权重最高的词/二元组。"""
    def txt(df):
        return (df["text_a"].astype(str) + TF_SEP + df["text_b"].astype(str)).tolist()

    vec = build_vec()
    Xtr = vec.fit_transform(txt(train))
    clf = LogisticRegression(C=C_REG, max_iter=MAX_ITER, class_weight="balanced")
    clf.fit(Xtr, train["label"].to_numpy())
    names = np.array(vec.get_feature_names_out())
    top = {}
    for ci, label in enumerate(LABEL_NAMES):
        w = clf.coef_[ci]
        idx = np.argsort(w)[-top_k:][::-1]
        top[label] = [{"term": str(names[i]), "weight": round(float(w[i]), 4)} for i in idx]
    # 顺带记录：模型对"回答长度"的依赖程度（按预测类别看平均词数）
    pred = clf.predict(vec.transform(txt(test)))
    lens = test["text_b"].astype(str).str.split().str.len().to_numpy()
    length_by_pred = {}
    for ci, label in enumerate(LABEL_NAMES):
        sel = lens[pred == ci]
        if len(sel):
            length_by_pred[label] = {"n": int(len(sel)), "mean_words": round(float(sel.mean()), 1),
                                     "median_words": float(np.median(sel))}
    return {"top_terms": top, "length_by_pred": length_by_pred,
            "train_macro_f1": macro_f1(train["label"].to_numpy(), clf.predict(Xtr))}


def q3_gain_by_class() -> dict:
    tf = load_json("tfidf.json")["test_metrics"]
    bt = load_json("bert.json")["test_metrics"]
    out = {}
    for label in LABEL_NAMES:
        f_tf, f_bt = tf["per_class"][label]["f1"], bt["per_class"][label]["f1"]
        out[label] = {"tfidf_f1": f_tf, "bert_f1": f_bt, "delta": round(f_bt - f_tf, 4)}
    out["_macro"] = {"tfidf": tf["macro_f1"], "bert": bt["macro_f1"],
                     "delta": round(bt["macro_f1"] - tf["macro_f1"], 4)}
    return out


def q4a_length_bins(preds: dict) -> dict:
    """按回答词数分桶看表现。"""
    bins = [0, 100, 300, 10 ** 6]
    names = ["<=100 words", "101-300 words", ">300 words"]
    out = {}
    for tag, df in preds.items():
        df = df.copy()
        df["bin"] = pd.cut(df["answer_words"], bins=bins, labels=names, right=True)
        rows = {}
        for b in names:
            sub = df[df["bin"] == b]
            if not len(sub):
                continue
            rows[b] = {"n": int(len(sub)),
                       "acc": round(float(accuracy_score(sub["gold"], sub["pred"])), 4),
                       "macro_f1": round(macro_f1(sub["gold"], sub["pred"]), 4)}
        rows["_all"] = {"n": int(len(df)),
                        "acc": round(float(accuracy_score(df["gold"], df["pred"])), 4),
                        "macro_f1": round(macro_f1(df["gold"], df["pred"]), 4)}
        out[tag] = rows
    # 画图
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, metric, title in ((axes[0], "acc", "Accuracy"), (axes[1], "macro_f1", "Macro-F1")):
        width = 0.26
        for i, (tag, rows) in enumerate(out.items()):
            vals = [rows[b][metric] for b in names if b in rows]
            ax.bar(np.arange(len(vals)) + i * width, vals, width, label=tag)
        ax.set_xticks(np.arange(len(names)) + width)
        ax.set_xticklabels([f"{b}\n(n={out['bert_baseline'].get(b, {}).get('n', 0)})" for b in names],
                           fontsize=8)
        ax.set_title(f"{title} by answer length (test)")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Figure: performance across answer-length buckets", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_LEN, dpi=180)
    plt.close(fig)
    return out


def q4b_per_interview(df: pd.DataFrame) -> dict:
    """按采访（group=url）聚合：分布 + 最差场次。"""
    g = df.groupby("group").apply(
        lambda s: pd.Series({
            "n": len(s),
            "acc": accuracy_score(s["gold"], s["pred"]),
        }), include_groups=False).reset_index()
    big = g[g["n"] >= 3].sort_values("acc")
    return {
        "n_interviews": int(len(g)),
        "per_interview_acc_median": round(float(g["acc"].median()), 4),
        "per_interview_acc_mean": round(float(g["acc"].mean()), 4),
        "interviews_perfect": int((g["acc"] == 1.0).sum()),
        "interviews_zero": int((g["acc"] == 0.0).sum()),
        "size_vs_acc_corr": round(float(np.corrcoef(g["n"], g["acc"])[0, 1]), 4),
        "worst_ge3": [
            {"group": str(r.group)[-60:], "n": int(r.n), "acc": round(float(r.acc), 4)}
            for r in big.head(5).itertuples()
        ],
        "best_ge3": [
            {"group": str(r.group)[-60:], "n": int(r.n), "acc": round(float(r.acc), 4)}
            for r in big.tail(3).itertuples()
        ],
    }


def q4c_president(train: pd.DataFrame) -> dict:
    """测试集 president 为空 → 训练集上按 president 做 GroupKFold OOF。"""
    pres = train["extra"].map(lambda x: (x or {}).get("president") or "Unknown").to_numpy()
    txt = (train["text_a"].astype(str) + TF_SEP + train["text_b"].astype(str)).to_numpy()
    y = train["label"].to_numpy()
    oof = np.full(len(train), -1)
    gkf = GroupKFold(n_splits=4)
    for tr, va in gkf.split(txt, y, groups=pres):
        vec = build_vec()
        Xtr, Xva = vec.fit_transform(txt[tr]), None
        clf = LogisticRegression(C=C_REG, max_iter=MAX_ITER, class_weight="balanced")
        clf.fit(Xtr, y[tr])
        Xva = vec.transform(txt[va])
        oof[va] = clf.predict(Xva)
    rows = {}
    for p in sorted(set(pres)):
        m = pres == p
        rows[p] = {"n": int(m.sum()),
                   "acc": round(float(accuracy_score(y[m], oof[m])), 4),
                   "macro_f1": round(macro_f1(y[m], oof[m]), 4)}
    overall = {"n": int(len(y)), "acc": round(float(accuracy_score(y, oof)), 4),
               "macro_f1": round(macro_f1(y, oof), 4)}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ps = list(rows)
    ax.bar(np.arange(len(ps)), [rows[p]["macro_f1"] for p in ps], 0.5, color="#4C78A8")
    ax.axhline(overall["macro_f1"], ls="--", c="#E45756", lw=1)
    ax.set_xticks(np.arange(len(ps)), [f"{p}\n(n={rows[p]['n']})" for p in ps], fontsize=8)
    ax.set_ylabel("Macro-F1 (OOF)")
    ax.set_title("Macro-F1 by president (TF-IDF OOF on train, dashed = overall)", fontsize=9)
    ax.set_ylim(0, 0.8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_PRE, dpi=180)
    plt.close(fig)
    return {"by_president": rows, "overall_oof": overall, "n_splits": 4}


def main() -> None:
    print("=" * 72)
    print("第 4 条「模型分析」材料：类别难度 / TF-IDF 表面词 / 提升来源 / 分组差异")
    print("=" * 72)

    d = load_qevasion()
    train, test = d["train"], d["test"]
    print(f"[data] train={len(train)} test={len(test)}")

    preds = {
        "bert_baseline": load_pred("bert_test.csv"),
        "bert_improved": load_pred("improve_aux_noweight_test.csv"),
        "tfidf": load_pred("tfidf_test.csv"),
    }

    print("\n-- Q1 类别难度 --")
    q1 = q1_hardest_class()
    for tag, v in q1.items():
        print(f"  {tag:14s} macro-F1={v['macro_f1']:.4f} 最难={v['hardest']}  "
              f"F1={v['per_class_f1']}")

    print("\n-- Q2 TF-IDF 表面词汇 --")
    q2 = q2_tfidf_top_terms(train, test)
    for label, terms in q2["top_terms"].items():
        print(f"  {label}: " + ", ".join(f"{t['term']}({t['weight']})" for t in terms[:8]))
    print(f"  按预测类别的回答平均词数：{q2['length_by_pred']}")

    print("\n-- Q3 提升来源 --")
    q3 = q3_gain_by_class()
    for k in LABEL_NAMES:
        print(f"  {k:20s} tfidf={q3[k]['tfidf_f1']:.4f} → bert={q3[k]['bert_f1']:.4f} "
              f"(Δ {q3[k]['delta']:+.4f})")

    print("\n-- Q4a 长度分桶 --")
    q4a = q4a_length_bins(preds)
    for tag, rows in q4a.items():
        print(f"  {tag}: " + " | ".join(f"{b}: n={r['n']} acc={r['acc']} f1={r['macro_f1']}"
                                        for b, r in rows.items() if b != "_all"))

    print("\n-- Q4b 采访层面 --")
    q4b = q4b_per_interview(preds["bert_baseline"])
    print(f"  采访数={q4b['n_interviews']} 中位 acc={q4b['per_interview_acc_median']} "
          f"全对场次={q4b['interviews_perfect']} 全错场次={q4b['interviews_zero']} "
          f"size-acc 相关={q4b['size_vs_acc_corr']}")
    print(f"  最差（≥3 条）：{q4b['worst_ge3'][:3]}")

    print("\n-- Q4c president（训练集 OOF）--")
    q4c = q4c_president(train)
    print(f"  overall OOF: acc={q4c['overall_oof']['acc']} macro-F1={q4c['overall_oof']['macro_f1']}")
    for p, r in q4c["by_president"].items():
        print(f"  {p:16s} n={r['n']:4d} acc={r['acc']:.4f} macro-F1={r['macro_f1']:.4f}")

    out = {
        "description": "第 4 条模型分析的补充材料（离线统计，无需重训 BERT）",
        "q1_hardest_class": q1,
        "q2_tfidf_top_terms": q2,
        "q3_gain_by_class": q3,
        "q4a_length_bins": q4a,
        "q4b_per_interview": q4b,
        "q4c_president_oof": q4c,
        "figures": {"length_bins": FIG_LEN, "president": FIG_PRE},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n[save] {OUT_JSON}")


if __name__ == "__main__":
    main()
