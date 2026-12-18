"""评估工具：统一的指标计算与混淆矩阵绘制（步骤 3/4/5/6 共用）。

所有模型必须走同一套指标口径：主指标 Macro-F1，辅助 Accuracy 与类别级 P/R/F1。
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import LABEL_NAMES  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def metrics_block(y_true, y_pred, labels=(0, 1, 2), names=None) -> dict:
    """返回可 JSON 序列化的指标字典（总体 + 逐类 + 混淆矩阵）。

    names 用于 9 类细粒度标签等非默认类别名；默认按 3 类主线标签取。
    """
    names = list(names) if names is not None else [LABEL_NAMES[i] for i in labels]
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_p": round(float(p.mean()), 4),
        "macro_r": round(float(r.mean()), 4),
        "macro_f1": round(float(f.mean()), 4),
        "per_class": {
            names[i]: {
                "n": int(s[i]),
                "p": round(float(p[i]), 4),
                "r": round(float(r[i]), 4),
                "f1": round(float(f[i]), 4),
            }
            for i in range(len(labels))
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=list(labels)).tolist(),
    }


def plot_confusion(cm, path: str, title: str, names=None) -> None:
    """画混淆矩阵并存到 path；names 支持 9 类细粒度标签。"""
    import numpy as np

    names = list(names) if names is not None else LABEL_NAMES
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(7.6 if len(names) <= 3 else 9.6, 6.4 if len(names) <= 3 else 8.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(cm)), names, rotation=15, fontsize=11 if len(names) > 3 else 13)
    ax.set_yticks(range(len(cm)), names, fontsize=11 if len(names) > 3 else 13)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    if not os.path.exists(path):
        raise FileNotFoundError(f"混淆矩阵未写出: {path}")
