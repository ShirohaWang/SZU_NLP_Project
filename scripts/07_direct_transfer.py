"""步骤 6 补充实验：直接迁移（zero-shot，不训练）。

把在 QEvasion 上训练好的「预训练模型基线」直接拿来预测 WildGuardMix test，
用于填表 7 的「直接迁移」一行。三分类输出映射到二分类：

  pred = Clear Reply / Ambivalent → compliance(0)
  pred = Clear Non-Reply         → refusal(1)

同时给出严格的「只把 Clear Reply 当 compliance」映射做敏感性对照。
产物：reports/metrics/direct_transfer.json + 预测 csv + 混淆矩阵图。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import DIR_FIG, DIR_REPORTS, SEED, set_seed  # noqa: E402

set_seed(SEED)

from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

from src.bert_utils import (  # noqa: E402
    DEVICE,
    LABEL_NAMES,
    LABEL2ID,
    collate,
)
from src.evaluate import plot_confusion  # noqa: E402

BACKBONE = "bert-base-uncased"
EVAL_BATCH = 16

DIR_MODEL = os.path.join(ROOT, "outputs", "pretrained", BACKBONE.replace("/", "_"))
OUT_JSON = os.path.join(DIR_REPORTS, "metrics", "direct_transfer.json")
OUT_PRED = os.path.join(DIR_REPORTS, "predictions", "direct_transfer_wildguard_test.csv")
OUT_FIG = os.path.join(DIR_FIG, "cm_direct_transfer.png")


def load_t06():
    """复用 06 的 WildGuardMix 加载与编码逻辑，避免两份实现漂移。"""
    spec = importlib.util.spec_from_file_location(
        "t06", os.path.join(ROOT, "scripts", "06_transfer.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> None:
    print("=" * 72)
    print("直接迁移：QEvasion 基线模型 → WildGuardMix test（zero-shot）")
    print("=" * 72)

    t06 = load_t06()
    _, wg_test = t06.load_wg_data(smoke=False)
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    ds = t06.WGPairDataset(wg_test, tok)
    loader = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False,
                        collate_fn=lambda b: collate(b, tok.pad_token_id))

    model = AutoModelForSequenceClassification.from_pretrained(DIR_MODEL).to(DEVICE).eval()
    print(f"[model] {DIR_MODEL}（num_labels={model.config.num_labels}）")

    probs = []
    with torch.no_grad():
        for batch in loader:
            ids, mask, _y = batch[0], batch[1], batch[2]
            logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits
            probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    prob = np.concatenate(probs, axis=0)
    pred3 = prob.argmax(axis=1)
    y_true = np.array([int(r) for r in wg_test["refusal"].to_numpy()])

    # 映射 A（主口径）：Ambivalent 视为「有回应」→ compliance
    pred_a = np.where(pred3 == LABEL2ID["Clear Non-Reply"], 1, 0)
    # 映射 B（严格）：只有 Clear Reply 算 compliance
    pred_b = np.where(pred3 == LABEL2ID["Clear Reply"], 0, 1)

    res = {}
    for name, pred, mapping in (
        ("mapA_ambivalent_as_compliance", pred_a, "CR/AMB→compliance, CNR→refusal"),
        ("mapB_strict_CR_only", pred_b, "仅 CR→compliance，AMB/CNR→refusal"),
    ):
        res[name] = {
            "accuracy": float(accuracy_score(y_true, pred)),
            "macro_f1": float(f1_score(y_true, pred, average="macro", labels=[0, 1], zero_division=0)),
            "f1_compliance": float(f1_score(y_true, pred, average="binary", pos_label=0, zero_division=0)),
            "f1_refusal": float(f1_score(y_true, pred, average="binary", pos_label=1, zero_division=0)),
            "mapping": mapping,
            "pred_distribution": {str(k): int(v) for k, v in
                                  pd.Series(pred).value_counts().sort_index().items()},
        }
        print(f"[{name}] acc={res[name]['accuracy']:.4f} macroF1={res[name]['macro_f1']:.4f} "
              f"(F1 compliance={res[name]['f1_compliance']:.4f} / refusal={res[name]['f1_refusal']:.4f})")

    # 对照：迁移数据自身的多数类基线
    n_maj = int(max(np.bincount(y_true, minlength=2)))
    maj_pred = np.zeros_like(y_true)
    res["majority_baseline"] = {
        "note": "迁移数据 test 全判 compliance 的多数类基线",
        "accuracy": float(accuracy_score(y_true, maj_pred)),
        "macro_f1": float(f1_score(y_true, maj_pred, average="macro", labels=[0, 1], zero_division=0)),
    }
    print(f"[majority] acc={res['majority_baseline']['accuracy']:.4f} "
          f"macroF1={res['majority_baseline']['macro_f1']:.4f} (n_major={n_maj}/{len(y_true)})")

    cm = confusion_matrix(y_true, pred_a, labels=[0, 1])
    t06.plot_cm2(cm, OUT_FIG, "Confusion matrix: direct transfer (QEvasion→WildGuardMix)")
    print(f"[fig] {OUT_FIG}")

    table7_row = {
        "setting": "直接迁移（QEvasion 基线模型直接预测迁移数据 test，零训练）",
        "accuracy": res["mapA_ambivalent_as_compliance"]["accuracy"],
        "macro_f1": res["mapA_ambivalent_as_compliance"]["macro_f1"],
        "mapping": res["mapA_ambivalent_as_compliance"]["mapping"],
    }
    out = {
        "description": "表 7 的「直接迁移」一行；QEvasion 上训练的 3 类模型在 WildGuardMix test 上的零样本表现",
        "model_dir": DIR_MODEL,
        "n_test": int(len(y_true)),
        "test_label_counts": {str(k): int(v) for k, v in
                              wg_test["refusal"].value_counts().sort_index().items()},
        "results": res,
        "confusion_mapA": cm.tolist(),
        "table7_row": table7_row,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    pd.DataFrame({
        "prompt": wg_test["prompt"].to_numpy(),
        "response": wg_test["response"].to_numpy(),
        "gold": y_true,
        "pred3": pred3,
        "pred3_label": [LABEL_NAMES[i] for i in pred3],
        "pred2_mapA": pred_a,
        "pred2_mapB": pred_b,
        "p_cr": prob[:, 0], "p_amb": prob[:, 1], "p_cnr": prob[:, 2],
    }).to_csv(OUT_PRED, index=False, encoding="utf-8-sig")
    print(f"[save] {OUT_JSON}")
    print(f"[save] {OUT_PRED}")


if __name__ == "__main__":
    main()
