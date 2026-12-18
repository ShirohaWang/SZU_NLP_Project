"""步骤 5-补：标签层级一致性分析（大作业扩展 A）。

背景
----
QEvasion 的 `evasion_label`(9 类) 是 `clarity_label`(3 类) 的严格细分，训练集实测
无一条越级（见 reports/report_map 与 EDA），对应关系为：

    CR  ← Explicit
    AMB ← Dodging, Implicit, Deflection, General, Partial/half-answer
    CNR ← Declining to answer, Claims ignorance, Clarification

步骤 5 的改进模型是「3 类主头 + 9 类辅助头」双头结构。此前辅助头的输出算完即丢，
因此无法回答一个决定性的问题：**9 类监督到底携带了多少 3 类边界之外的信息？**

本脚本把它变成可测的：
  1. 投影一致率：把 9 类预测按上表投影回 3 类，与人工 3 类标签比对；
  2. 两头互补性：同一模型里「主头错、投影头对」的样本有多少；
  3. 预测构成：对每个 gold 3 类，辅助头把答案判成了哪些细类（定位边界冲突）。

已知限制
--------
QEvasion 测试集没有 evasion_label（9 类标签只存在于训练集），所以
- 9 类自身的 Macro-F1 在测试集上**不可测**；
- 9×9 混淆矩阵**无法**在测试集上画；
- 本分析只用 pred9 的结构，不依赖 gold9，结论对上述缺失不敏感。

用法
----
    python scripts/09_hierarchy_analysis.py
    python scripts/09_hierarchy_analysis.py --tag improve_aux_hier_noweight
"""
from __future__ import annotations

import argparse
import json
import os
import sys

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, BASE)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(BASE, ".cache", "mpl"))

from src.config import DIR_FIG, DIR_REPORTS, LABEL_NAMES  # noqa: E402
from src.evaluate import metrics_block, plot_confusion  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.bert_utils import EVASION_NAMES  # noqa: E402

# 细类 → 粗类（0=CR, 1=AMB, 2=CNR），顺序与 EVASION_NAMES 一致
EVASION2CLARITY = {
    "Explicit": 0,
    "Implicit": 1, "Dodging": 1, "General": 1, "Deflection": 1, "Partial/half-answer": 1,
    "Declining to answer": 2, "Claims ignorance": 2, "Clarification": 2,
}
PROJ = np.array([EVASION2CLARITY[n] for n in EVASION_NAMES])

LINE = "=" * 68


def head(t: str) -> None:
    print()
    print(LINE)
    print(t)
    print(LINE)


def main() -> None:
    ap = argparse.ArgumentParser(description="标签层级一致性分析")
    ap.add_argument("--tag", default="improve_aux_hier_noweight",
                    help="步骤5 产物的文件名前缀")
    args = ap.parse_args()

    csv_path = os.path.join(DIR_REPORTS, "predictions", f"{args.tag}_test.csv")
    json_path = os.path.join(DIR_REPORTS, "metrics", f"{args.tag}.json")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"缺少预测表：{csv_path}（先跑 05_improve.py --loss aux）")

    df = pd.read_csv(csv_path)
    for c in ("gold", "pred", "pred9"):
        if c not in df.columns:
            raise ValueError(f"预测表缺少 {c} 列，请用改版后的 05_improve.py 重跑")

    gold = df["gold"].to_numpy(int)
    pred3 = df["pred"].to_numpy(int)
    pred9 = df["pred9"].to_numpy(int)
    proj3 = PROJ[pred9]                      # 9 类预测 → 投影回 3 类

    head("1. 投影一致率（核心指标）")
    m_head = metrics_block(gold, pred3, (0, 1, 2))
    m_proj = metrics_block(gold, proj3, (0, 1, 2))
    agree_gold = float((proj3 == gold).mean())
    agree_head = float((proj3 == pred3).mean())
    print(f"  3 类主头     : Acc {m_head['accuracy']:.4f} | Macro-F1 {m_head['macro_f1']:.4f}")
    print(f"  9 类投影头   : Acc {m_proj['accuracy']:.4f} | Macro-F1 {m_proj['macro_f1']:.4f}")
    print(f"  投影 vs 人工 : {agree_gold * 100:.1f}%  ← 细类预测复现粗类判断的比例")
    print(f"  投影 vs 主头 : {agree_head * 100:.1f}%  ← 同一模型两个头的自洽程度")

    head("2. 两个头谁对谁错（互补性）")
    ok_head = pred3 == gold
    ok_proj = proj3 == gold
    n_both = int((ok_head & ok_proj).sum())
    n_only_head = int((ok_head & ~ok_proj).sum())
    n_only_proj = int((~ok_head & ok_proj).sum())
    n_none = int((~ok_head & ~ok_proj).sum())
    print(f"  都对      : {n_both:4d}")
    print(f"  仅主头对  : {n_only_head:4d}")
    print(f"  仅投影对  : {n_only_proj:4d}   ← 非零即说明细类信息补上了主头的失误")
    print(f"  都错      : {n_none:4d}")
    if n_only_proj:
        ex = df[~ok_head & ok_proj].head(5)[["uid", "gold_label", "pred_label"]].copy()
        ex["pred9_label"] = df.loc[ex.index, "pred9_label"]
        print("\n  仅投影对的前 5 例：")
        print(ex.to_string(index=False))

    head("3. 辅助头的 9 类预测构成（按人工 3 类分组）")
    comp = pd.crosstab(df["gold_label"], df["pred9_label"])
    comp = comp.reindex(columns=EVASION_NAMES, fill_value=0)
    comp_pct = comp.div(comp.sum(axis=1), axis=0) * 100
    for lbl in LABEL_NAMES:
        if lbl not in comp_pct.index:
            continue
        row = comp_pct.loc[lbl].sort_values(ascending=False)
        top = ", ".join(f"{k} {v:.0f}%" for k, v in row.head(4).items())
        cross = int(comp.loc[lbl, [c for c in EVASION_NAMES
                                   if EVASION2CLARITY[c] != LABEL_NAMES.index(lbl)]].sum())
        print(f"  {lbl:<20s} n={int(comp.loc[lbl].sum()):3d} | 跨粗类误判 {cross:3d} 条 | {top}")

    head("4. 落盘")
    out = {
        "tag": args.tag,
        "n_test": int(len(df)),
        "note": "测试集无 evasion_label，故不含 9 类 F1 与 9x9 混淆矩阵",
        "head_3class": {k: m_head[k] for k in ("accuracy", "macro_p", "macro_r", "macro_f1")},
        "projected_3class": {k: m_proj[k] for k in ("accuracy", "macro_p", "macro_r", "macro_f1")},
        "projected_per_class": m_proj["per_class"],
        "agreement_with_gold": round(agree_gold, 4),
        "agreement_with_head": round(agree_head, 4),
        "overlap": {
            "both_correct": n_both,
            "head_only": n_only_head,
            "proj_only": n_only_proj,
            "both_wrong": n_none,
        },
        "pred9_composition_pct": {
            lbl: {k: round(v, 1) for k, v in comp_pct.loc[lbl].items()}
            for lbl in comp_pct.index
        },
        "projection_rule": {name: LABEL_NAMES[PROJ[i]]
                            for i, name in enumerate(EVASION_NAMES)},
    }
    os.makedirs(os.path.join(DIR_REPORTS, "metrics"), exist_ok=True)
    out_path = os.path.join(DIR_REPORTS, "metrics", "hierarchy_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"  已保存: reports/metrics/hierarchy_analysis.json")

    plot_confusion(m_proj["confusion"],
                   os.path.join(DIR_FIG, "cm_proj3.png"),
                   f"Projected 9-class head → 3 classes [{args.tag}]")
    print(f"  已保存: outputs/figures/cm_proj3.png")

    # 预测构成图：每个 gold 3 类一根堆叠柱，看辅助头把答案分到哪些细类
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5.4))
    bottom = np.zeros(len(comp.index))
    order = [c for c in EVASION_NAMES]
    colors = plt.cm.tab10(np.linspace(0, 1, len(order)))
    for c, col in zip(order, colors):
        vals = comp[c].to_numpy(float)
        ax.bar(comp.index, vals, bottom=bottom, label=c, color=col)
        bottom += vals
    ax.set_ylabel("#samples")
    ax.set_title("9-class auxiliary head predictions, grouped by gold clarity label")
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_FIG, "aux9_composition.png"), dpi=150)
    plt.close(fig)
    print(f"  已保存: outputs/figures/aux9_composition.png")


if __name__ == "__main__":
    main()
