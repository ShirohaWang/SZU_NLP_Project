"""步骤 3：多数类基线 + TF-IDF + Logistic Regression（模板"基线A，必做"）

一次运行产出报告里的：
    【表2 第一行】TF-IDF + LR 的向量长度 / 最大长度 / C / 轮数 / 种子
    【表3 前两行】多数类基线、TF-IDF + LR 的 Accuracy 与 Macro-P/R/F1
    【表4】TF-IDF + LR 的类别级 P/R/F1
    【实验过程记录 第3条】运行环境、耗时、关键日志、最佳配置
    【实验过程记录 第4条】reports/metrics/tfidf.json、reports/predictions/tfidf_test.csv
    【（一）分析素材】outputs/figures/cm_tfidf.png 混淆矩阵

运行：
    .\\.venv\\Scripts\\python.exe scripts\\03_tfidf.py
"""
import json
import os
import platform
import sys
import time
import warnings

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, BASE)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(BASE, ".cache", "mpl"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold  # noqa: E402

from src.config import DIR_FIG, DIR_REPORTS, LABEL_NAMES, SEED, TFIDF_SEP, set_seed  # noqa: E402
from src.data import apply_word_truncation, build_input_text, load_qevasion  # noqa: E402
from src.evaluate import metrics_block, plot_confusion  # noqa: E402

warnings.filterwarnings("ignore")

DIR_METRICS = os.path.join(DIR_REPORTS, "metrics")
DIR_PRED = os.path.join(DIR_REPORTS, "predictions")
for _d in (DIR_METRICS, DIR_PRED):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------- 待比较的配置
# 模板要求：比较 unigram 与 unigram+bigram，并记录是否使用 class_weight
MIN_DF = 2
C_REG = 4.0
MAX_ITER = 2000
TRUNC_WORDS = 512  # 与 BERT 的 max_len=512 对齐
CONFIGS = [
    {"name": "unigram", "ngram": (1, 1), "class_weight": None},
    {"name": "unigram+bigram", "ngram": (1, 2), "class_weight": None},
    {"name": "unigram + class_weight", "ngram": (1, 1), "class_weight": "balanced"},
    {"name": "unigram+bigram + class_weight", "ngram": (1, 2), "class_weight": "balanced"},
]
LINE = "=" * 66


def head(title):
    print()
    print(LINE)
    print(title)
    print(LINE)


def fit_predict(cfg, x_tr, y_tr, x_te):
    vec = TfidfVectorizer(ngram_range=cfg["ngram"], min_df=MIN_DF, sublinear_tf=True,
                          lowercase=True, strip_accents="unicode")
    xtr = vec.fit_transform(x_tr)
    clf = LogisticRegression(C=C_REG, max_iter=MAX_ITER, class_weight=cfg["class_weight"],
                             random_state=SEED)
    clf.fit(xtr, y_tr)
    return clf.predict(vec.transform(x_te)), vec, clf


def cv_macro_f1(cfg, xs, y, folds):
    """在给定折上跑 5 折，返回 Macro-F1 的均值与标准差。"""
    scores = []
    for tr_idx, va_idx in folds:
        pred, _, _ = fit_predict(cfg, [xs[i] for i in tr_idx], y[tr_idx], [xs[i] for i in va_idx])
        scores.append(float(precision_recall_fscore_support(
            y[va_idx], pred, labels=[0, 1, 2], average="macro", zero_division=0)[2]))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    set_seed()
    t_all = time.time()

    head("运行环境")
    print(f"  Python  {platform.python_version()}   ({platform.system()} {platform.machine()})")
    print(f"  依赖    scikit-learn {sklearn.__version__}  pandas {pd.__version__}  numpy {np.__version__}")
    print(f"  随机种子 {SEED}   文本拼接分隔符 '{TFIDF_SEP}'   截断 回答至 {TRUNC_WORDS} 词")

    data = load_qevasion()
    train, test = data["train"], data["test"]
    x_train = train.apply(lambda r: build_input_text(r, TFIDF_SEP), axis=1).tolist()
    x_test = test.apply(lambda r: build_input_text(r, TFIDF_SEP), axis=1).tolist()
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()
    groups = train["group"].to_numpy()

    # -------------------------------------------------- 训练集内分组交叉验证选配置
    head("① 配置搜索：训练集内按采访 url 分组 5 折交叉验证（防同源泄漏）")
    folds = list(GroupKFold(n_splits=5).split(x_train, y_train, groups))
    cv_rows = []
    for cfg in CONFIGS:
        m, s = cv_macro_f1(cfg, x_train, y_train, folds)
        cv_rows.append({**cfg, "cv_macro_f1_mean": round(m, 4), "cv_macro_f1_std": round(s, 4)})
        print(f"  {cfg['name']:<28s} Macro-F1(5折) = {m:.4f} ± {s:.4f}")

    best = max(cv_rows, key=lambda r: r["cv_macro_f1_mean"])
    print(f"  → 最佳配置: {best['name']}  (ngram={best['ngram']}, class_weight={best['class_weight']})")

    # -------------------------------------------------- 截断长度对照（回答是否用全文）
    head("② 截断长度对照：回答保留多少词（同一最佳配置、同一 5 折）")
    trunc_rows = []
    for max_words in (None, 512, 256):
        if max_words is None:
            xs, tag = x_train, "全文（最长 2117 词）"
        else:
            xs = apply_word_truncation(train, max_words).apply(
                lambda r: build_input_text(r, TFIDF_SEP), axis=1).tolist()
            tag = f"回答截断至 {max_words} 词（头3/4+尾1/4）"
        m, s = cv_macro_f1(best, xs, y_train, folds)
        trunc_rows.append({"max_words": max_words, "cv_macro_f1_mean": round(m, 4),
                           "cv_macro_f1_std": round(s, 4)})
        print(f"  {tag:<36s} Macro-F1(5折) = {m:.4f} ± {s:.4f}")

    # 统一长度口径：TF-IDF 用 512 词、BERT 用 512 token，便于表7 横向对比
    trunc_choice = TRUNC_WORDS
    x_train_final = apply_word_truncation(train, trunc_choice).apply(
        lambda r: build_input_text(r, TFIDF_SEP), axis=1).tolist()
    x_test = apply_word_truncation(test, trunc_choice).apply(
        lambda r: build_input_text(r, TFIDF_SEP), axis=1).tolist()
    trunc_desc = f"回答截断至 {trunc_choice} 词（头3/4+尾1/4）"
    print(f"  ↑ 对照仅用于说明截断影响；最终与 BERT 统一口径，固定采用 {trunc_choice} 词截断")

    # -------------------------------------------------- 多数类基线
    majority = int(np.bincount(y_train).argmax())
    head("③ 测试集结果")
    res_major = metrics_block(y_test, np.full_like(y_test, majority))
    print(f"  多数类基线（全预测 {LABEL_NAMES[majority]}）  "
          f"Acc={res_major['accuracy']:.4f}  Macro-F1={res_major['macro_f1']:.4f}")

    # -------------------------------------------------- TF-IDF + LR 最终模型
    t0 = time.time()
    pred_test, vec, clf = fit_predict(best, x_train_final, y_train, x_test)
    fit_sec = time.time() - t0
    proba = clf.predict_proba(vec.transform(x_test))
    res_tf = metrics_block(y_test, pred_test)
    print(f"  TF-IDF + LR（{best['name']}）              "
          f"Acc={res_tf['accuracy']:.4f}  Macro-P={res_tf['macro_p']:.4f}  "
          f"Macro-R={res_tf['macro_r']:.4f}  Macro-F1={res_tf['macro_f1']:.4f}")
    print(f"  词表大小 {len(vec.vocabulary_):,} 维   训练+预测耗时 {fit_sec:.1f}s")

    # -------------------------------------------------- 表4 类别级
    head("④ 表4 类别级结果（TF-IDF + LR）")
    print(f"  {'类别':<18}{'样本数':>6}{'Precision':>11}{'Recall':>9}{'F1':>8}")
    for name, m in res_tf["per_class"].items():
        print(f"  {name:<18}{m['n']:>6}{m['p']:>11.4f}{m['r']:>9.4f}{m['f1']:>8.4f}")
    print(f"  {'Macro Average':<18}{len(y_test):>6}{res_tf['macro_p']:>11.4f}"
          f"{res_tf['macro_r']:>9.4f}{res_tf['macro_f1']:>8.4f}")

    # -------------------------------------------------- 表2 记录
    head("⑤ 表2 记录：TF-IDF + LR")
    print(f"  文本表示向量长度（词表大小） : {len(vec.vocabulary_):,}")
    print(f"  文字最大长度                 : {trunc_desc}")
    print(f"  学习率（正则强度 C）         : {C_REG}")
    print(f"  训练轮数（max_iter）         : {MAX_ITER}（实际收敛于 {clf.n_iter_[0]} 轮）")
    print(f"  随机种子                     : {SEED}")

    # -------------------------------------------------- 混淆矩阵
    plot_confusion(res_tf["confusion"], os.path.join(DIR_FIG, "cm_tfidf.png"),
                   "Confusion matrix: TF-IDF + LR (test)")

    # -------------------------------------------------- 落盘
    out = {
        "model": "TF-IDF + LogisticRegression",
        "env": {"python": platform.python_version(), "platform": platform.platform(),
                "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "config": {**{k: list(v) if isinstance(v, tuple) else v for k, v in best.items()},
                   "min_df": MIN_DF, "sublinear_tf": True, "lowercase": True,
                   "C": C_REG, "max_iter": MAX_ITER, "seed": SEED,
                   "truncation": trunc_choice, "truncation_desc": trunc_desc},
        "vocab_size": len(vec.vocabulary_),
        "n_iter": int(clf.n_iter_[0]),
        "train_seconds": round(fit_sec, 2),
        "cv_results": cv_rows,
        "truncation_results": trunc_rows,
        "majority_baseline": res_major,
        "test_metrics": res_tf,
    }
    with open(os.path.join(DIR_METRICS, "tfidf.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    pred_df = pd.DataFrame({
        "uid": test["uid"],
        "group": test["group"],
        "gold": y_test,
        "gold_label": [LABEL_NAMES[i] for i in y_test],
        "pred": pred_test,
        "pred_label": [LABEL_NAMES[i] for i in pred_test],
        "p_clear_reply": proba[:, 0].round(4),
        "p_ambivalent": proba[:, 1].round(4),
        "p_clear_non_reply": proba[:, 2].round(4),
        "answer_words": test["text_b"].astype(str).str.split().str.len(),
    })
    pred_df.to_csv(os.path.join(DIR_PRED, "tfidf_test.csv"), index=False, encoding="utf-8-sig")

    print()
    print(f"已保存: reports/metrics/tfidf.json")
    print(f"已保存: reports/predictions/tfidf_test.csv  ({len(pred_df)} 行)")
    print(f"已保存: outputs/figures/cm_tfidf.png")
    print(f"总耗时: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
