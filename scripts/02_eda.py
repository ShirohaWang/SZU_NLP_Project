"""步骤 2：数据读取 + 探索性数据分析（EDA）

一次运行同时完成报告里的四处内容：
    【实验过程记录 第1条】数据读取与标签映射 → 终端输出，截图即可
    【表1】数据统计                          → 终端输出 + reports/eda_stats.json
    【（二）泄漏检查】                        → 终端输出 + eda_stats.json
    【图1】【图2】标签分布 / 长度分布          → outputs/figures/

运行：
    .\\.venv\\Scripts\\python.exe scripts\\02_eda.py
"""
import json
import os
import sys
import warnings

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, BASE)
# matplotlib 字体缓存放进项目内，否则沙箱下会报 PermissionError 刷屏（截图不干净）
os.environ.setdefault("MPLCONFIGDIR", os.path.join(BASE, ".cache", "mpl"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src.config import (  # noqa: E402
    CLARITY_DISPLAY,
    DIR_FIG,
    DIR_REPORTS,
    EVASION2CLARITY,
    ID2LABEL,
    LABEL2ID,
    LABEL_NAMES,
    set_seed,
)
from src.data import load_qevasion  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"

ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]


def word_len(s: pd.Series) -> pd.Series:
    return s.astype(str).str.split().str.len()


def main():
    set_seed()
    data = load_qevasion()
    train, test = data["train"], data["test"]
    stats = {}

    # ------------------------------------------------ 实验过程记录 第1条：数据读取与标签映射
    print("\n=========== ① 数据读取与标签映射 ===========")
    print("  字段 :", list(train.columns))
    print(f"  形状 : train={train.shape}  test={test.shape}")
    for raw, idx in LABEL2ID.items():
        print(f"  {raw:<18} -> {idx}  ({CLARITY_DISPLAY[raw]})")
    print("  label 与 label_str 映射一致 :",
          bool((train["label"] == train["label_str"].map(LABEL2ID)).all()))
    print("  question / answer 空文本条数 :",
          int((train["text_a"].str.strip() == "").sum()),
          "/", int((train["text_b"].str.strip() == "").sum()))
    ev_all = train["extra"].map(lambda d: d.get("evasion", "") if isinstance(d, dict) else "")
    ev_mask = ev_all.str.len() > 0
    print("  9 类 evasion 完全嵌套于 3 类 :",
          bool((ev_all[ev_mask].map(EVASION2CLARITY) == train["label_str"][ev_mask]).all()))

    # ------------------------------------------------ 表1
    print("\n=========== 表1 数据统计（词数按空格切分）===========")
    for split, df in data.items():
        q_len, a_len = word_len(df["text_a"]), word_len(df["text_b"])
        stats[split] = {
            "n_used": int(len(df)),
            "missing": int(df[["text_a", "text_b"]].isna().any(axis=1).sum()),
            "q_mean": round(float(q_len.mean()), 1),
            "a_mean": round(float(a_len.mean()), 1),
            "a_median": int(a_len.median()),
            "a_p95": int(a_len.quantile(0.95)),
            "a_max": int(a_len.max()),
            "dup_removed": int(df.attrs.get("n_dupe", 0)),
            "label_counts": {ID2LABEL[k]: int(v) for k, v in df["label"].value_counts().items()},
        }
        s = stats[split]
        print(f"  {split:6s} n={s['n_used']:5d} 缺失={s['missing']} 平均问题长度={s['q_mean']:.1f} "
              f"平均回答长度={s['a_mean']:.1f} (中位{s['a_median']} P95={s['a_p95']} max={s['a_max']})")

    print("\n  clarity 分布：")
    for split, df in data.items():
        for lid in range(3):
            c = int((df["label"] == lid).sum())
            print(f"    {split:6s} {LABEL_NAMES[lid]:18s} {c:5d}  {100*c/len(df):5.1f}%")

    # ------------------------------------------------ 图1 标签分布
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"wspace": 0.45})
    clarity_counts = train["label"].map(ID2LABEL).value_counts().reindex(ORDER)
    sns.barplot(x=clarity_counts.index, y=clarity_counts.values, hue=clarity_counts.index,
                palette="Blues_d", legend=False, ax=axes[0])
    axes[0].set_title(f"clarity_label (train, n={len(train)})")
    axes[0].set_ylabel("count")
    axes[0].set_xlabel("")
    axes[0].set_ylim(0, clarity_counts.max() * 1.22)
    for i, v in enumerate(clarity_counts.values):
        axes[0].text(i, v + clarity_counts.max() * 0.03, f"{v}\n{100*v/len(train):.1f}%",
                     ha="center", fontsize=11)
    axes[0].tick_params(axis="x", rotation=12)

    ev = train["extra"].map(lambda d: d.get("evasion", "") if isinstance(d, dict) else "")
    ev = ev[ev.str.len() > 0].value_counts()
    sns.barplot(x=ev.values, y=ev.index, hue=ev.index, palette="Reds_d", legend=False, ax=axes[1])
    axes[1].set_title("evasion_label (train, 9 classes)")
    axes[1].set_xlabel("count")
    axes[1].set_ylabel("")
    axes[1].set_xlim(0, ev.max() * 1.15)
    for i, v in enumerate(ev.values):
        axes[1].text(v + ev.max() * 0.012, i, str(v), va="center", fontsize=10.5)
    fig.suptitle("Figure 1  Label distribution", y=1.02, fontsize=18)
    fig.savefig(os.path.join(DIR_FIG, "fig1_label_dist.png"))
    plt.close(fig)

    # ------------------------------------------------ 图2 长度分布（问题 + 回答，各含按类别比较）
    q_len_all = word_len(train["text_a"])
    a_len = word_len(train["text_b"])
    clarity_ser = train["label"].map(ID2LABEL)
    length_df = pd.DataFrame({"answer": a_len, "question": q_len_all, "clarity": clarity_ser})

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), gridspec_kw={"hspace": 0.35})

    axes[0][0].hist(q_len_all, bins=50, color="#55A868")
    axes[0][0].set_title(f"question length (median={q_len_all.median():.0f}, P95={q_len_all.quantile(0.95):.0f})")
    axes[0][0].set_xlabel("words")
    axes[0][0].set_ylabel("#samples")

    axes[0][1].hist(a_len, bins=60, color="#4C72B0")
    axes[0][1].axvline(a_len.median(), color="red", ls="--", label=f"median={a_len.median():.0f}")
    axes[0][1].axvline(a_len.quantile(0.95), color="orange", ls="--", label=f"P95={a_len.quantile(0.95):.0f}")
    axes[0][1].set_title("answer length (words)")
    axes[0][1].set_xlabel("words")
    axes[0][1].set_ylabel("#samples")
    axes[0][1].legend()

    sns.boxplot(data=length_df, x="clarity", y="question", order=ORDER, hue="clarity",
                palette="Set2", legend=False, showfliers=False, ax=axes[1][0])
    for i, lab in enumerate(ORDER):
        med = length_df[length_df["clarity"] == lab]["question"].median()
        axes[1][0].text(i, med + 1.2, f"med={med:.0f}", ha="center", fontsize=11)
    axes[1][0].set_title("question length by clarity")
    axes[1][0].set_xlabel("")
    axes[1][0].tick_params(axis="x", rotation=10)

    sns.boxplot(data=length_df, x="clarity", y="answer", order=ORDER, hue="clarity",
                palette="Set2", legend=False, showfliers=False, ax=axes[1][1])
    for i, lab in enumerate(ORDER):
        med = length_df[length_df["clarity"] == lab]["answer"].median()
        axes[1][1].text(i, med + 20, f"med={med:.0f}", ha="center", fontsize=11)
    axes[1][1].set_title("answer length by clarity")
    axes[1][1].set_xlabel("")
    axes[1][1].tick_params(axis="x", rotation=10)

    fig.suptitle("Figure 2  Text length distribution (question vs answer)", y=0.98, fontsize=18)
    fig.savefig(os.path.join(DIR_FIG, "fig2_length_dist.png"))
    plt.close(fig)

    stats["length_by_clarity"] = {
        lab: {"question_median": int(length_df[length_df["clarity"] == lab]["question"].median()),
              "answer_mean": round(float(length_df[length_df["clarity"] == lab]["answer"].mean()), 1),
              "answer_median": int(length_df[length_df["clarity"] == lab]["answer"].median())}
        for lab in ORDER
    }
    print("\n  按类别的长度：")
    for lab, v in stats["length_by_clarity"].items():
        print(f"    {lab:18s} question中位={v['question_median']:4d}  "
              f"answer均值={v['answer_mean']:7.1f}  answer中位={v['answer_median']}")

    # ------------------------------------------------ 图3 分组分布
    pres = train["extra"].map(lambda d: d.get("president", "?") if isinstance(d, dict) else "?")
    pres_df = pd.DataFrame({"president": pres, "clarity": train["label"].map(ID2LABEL)})
    ct = pd.crosstab(pres_df["president"], pres_df["clarity"]).reindex(columns=ORDER, fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    ct.plot(kind="barh", stacked=True, figsize=(11, 6), colormap="Set2")
    plt.title("Aux figure  Samples by president and clarity (train)")
    plt.xlabel("count")
    plt.ylabel("")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    plt.xlim(0, ct.sum(axis=1).max() * 1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "fig_president_dist.png"))
    plt.close()

    # ------------------------------------------------ 泄漏检查（关键发现）
    # group 字段 = url（唯一贯穿两个划分的采访标识）
    tr_g, te_g = set(train["group"]), set(test["group"])
    tr_pres = set(train["extra"].map(lambda d: d.get("president")))
    stats["leakage"] = {
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "train_interviews": len(tr_g), "test_interviews": len(te_g),
        "interview_overlap": len(tr_g & te_g),
        "train_presidents": sorted(str(p) for p in tr_pres),
        "test_metadata_missing": True,
    }
    print("\n=========== 泄漏检查 ===========")
    print(f"  train 采访(url)={len(tr_g)}  test 采访(url)={len(te_g)}  **重叠={len(tr_g & te_g)}**")
    print(f"  test 的 title/date/president 全部为 None（仅 url 可用）")
    print(f"  train 总统={sorted(str(p) for p in tr_pres)}")
    print("  结论：官方划分按【问答行】拆分，同一场采访会同时出现在 train/test → 存在采访级泄漏。")
    print("        对策：主评估仍报官方 test（与参考论文可比），另加 GroupKFold(url) 交叉验证给出无泄漏的诚实估计。")

    with open(os.path.join(DIR_REPORTS, "eda_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("\n已保存: reports/eda_stats.json")
    print("图已保存到: outputs/figures/")


if __name__ == "__main__":
    main()
