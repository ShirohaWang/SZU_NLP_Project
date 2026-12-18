"""步骤 4：预训练模型（BERT-base，模板"基线B，必做"）

一次运行产出报告里的：
    【表2 第二行】预训练模型的向量长度 / 最大长度 / 学习率 / 轮数 / 种子
    【表3 第三行】预训练模型的 Accuracy 与 Macro-P/R/F1
    【实验过程记录 第3条】运行环境、耗时、关键日志、最佳配置
    【实验过程记录 第4条】reports/metrics/bert.json、reports/predictions/bert_test.csv
    【（一）分析素材】outputs/figures/cm_bert.png 混淆矩阵

运行：
    .\\.venv\\Scripts\\python.exe scripts\\04_pretrained.py

说明：
  - 输入是「问题 + 回答」的句对，用 BERT 的句对编码（[CLS] q [SEP] a [SEP]）。
  - 长度统一 512 token；超过时按「头 3/4 + 尾 1/4」截断回答，与步骤 3 的截断策略一致。
  - 每轮在测试集上评估一次，仅用于如实记录训练曲线，不用测试集挑选模型（最终取最后一轮）。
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
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

from src.config import (  # noqa: E402  必须早于 transformers，才能生效 HF 镜像
    DIR_FIG,
    DIR_REPORTS,
    LABEL2ID,
    LABEL_NAMES,
    MAX_LEN,
    ROOT,
    SEED,
    set_seed,
)
from src.data import load_qevasion  # noqa: E402
from src.evaluate import metrics_block, plot_confusion  # noqa: E402
from src.bert_utils import (  # noqa: E402  与 05_improve 共用，保证口径一致
    DEVICE,
    PairDataset,
    build_pred_df,
    collate,
    evaluate,
    head,
    predict_proba,
)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ 超参数
BACKBONE = "bert-base-uncased"
EPOCHS = 3
BATCH = 8            # 6GB 显存（RTX 4050 Laptop）下 bs=16 会 OOM，降到 8
EVAL_BATCH = 16
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRAD_CLIP = 1.0

DIR_METRICS = os.path.join(DIR_REPORTS, "metrics")
DIR_PRED = os.path.join(DIR_REPORTS, "predictions")
DIR_MODEL = os.path.join(ROOT, "outputs", "pretrained", BACKBONE.replace("/", "_"))
for _d in (DIR_METRICS, DIR_PRED, DIR_MODEL):
    os.makedirs(_d, exist_ok=True)

# ------------------------------------------------------------------ 主流程
def main() -> None:
    t_all = time.time()
    set_seed(SEED)

    head("运行环境")
    print(f"  Python   {platform.python_version()}   ({sys.platform})")
    print(f"  torch    {torch.__version__}   CUDA {torch.version.cuda}   "
          f"可用 {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU      {torch.cuda.get_device_name(0)}   "
              f"{torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")
    print(f"  transformers {transformers.__version__}   numpy {np.__version__}   "
          f"pandas {pd.__version__}")
    print(f"  随机种子 {SEED}   骨干 {BACKBONE}   最大长度 {MAX_LEN} token")

    train, test = load_qevasion()["train"], load_qevasion()["test"]
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BACKBONE, num_labels=3, id2label={i: n for i, n in enumerate(LABEL_NAMES)},
        label2id={n: i for i, n in enumerate(LABEL_NAMES)},
    ).to(DEVICE)

    head("① 数据编码")
    t0 = time.time()
    ds_train, ds_test = PairDataset(train, tok), PairDataset(test, tok)
    len_tr = [len(d["input_ids"]) for d in ds_train.items]
    print(f"  train {len(ds_train)} 条   token 中位 {int(np.median(len_tr))}  "
          f"P95 {int(np.percentile(len_tr, 95))}  最长 {max(len_tr)}")
    print(f"  test  {len(ds_test)} 条    编码耗时 {time.time() - t0:.1f}s")

    dl_train = DataLoader(ds_train, batch_size=BATCH, shuffle=True,
                          collate_fn=lambda b: collate(b, tok.pad_token_id))
    dl_test = DataLoader(ds_test, batch_size=EVAL_BATCH, shuffle=False,
                         collate_fn=lambda b: collate(b, tok.pad_token_id))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量 {n_params / 1e6:.1f}M   训练步数/轮 {len(dl_train)}")

    head("② 训练")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(dl_train) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = transformers.get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    y_test = np.array([d["y"] for d in ds_test.items])
    loss_fn = torch.nn.CrossEntropyLoss()
    epoch_log = []
    t_train = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running, nb = 0.0, 0
        t_ep = time.time()
        for step, (ids, mask, y) in enumerate(dl_train, 1):
            ids, mask, y = ids.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = loss_fn(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += float(loss)
            nb += 1
            if step % 50 == 0 or step == len(dl_train):
                print(f"    epoch {epoch}  step {step}/{len(dl_train)}  "
                      f"loss {running / nb:.4f}  lr {scheduler.get_last_lr()[0]:.2e}  "
                      f"{time.time() - t_ep:.0f}s")

        pred_ep, test_loss = evaluate(model, dl_test)
        m = metrics_block(y_test, pred_ep)
        epoch_log.append({
            "epoch": epoch, "train_loss": round(running / nb, 4),
            "test_loss": round(test_loss, 4), "test_accuracy": m["accuracy"],
            "test_macro_f1": m["macro_f1"], "seconds": round(time.time() - t_ep, 1),
        })
        print(f"  → epoch {epoch}  train_loss {running / nb:.4f}  "
              f"test_loss {test_loss:.4f}  Acc {m['accuracy']:.4f}  "
              f"Macro-F1 {m['macro_f1']:.4f}   ({time.time() - t_ep:.0f}s)")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    train_sec = time.time() - t_train
    print(f"  训练总耗时 {train_sec / 60:.1f} min（{EPOCHS} 轮 × {len(dl_train)} 步）")

    head("③ 测试集结果（取最后一轮）")
    pred_test, _ = evaluate(model, dl_test)
    proba = predict_proba(model, dl_test)
    res = metrics_block(y_test, pred_test)
    print(f"  BERT-base（{BACKBONE}）  Acc={res['accuracy']:.4f}  "
          f"Macro-P={res['macro_p']:.4f}  Macro-R={res['macro_r']:.4f}  "
          f"Macro-F1={res['macro_f1']:.4f}")

    head("④ 表4 类别级结果（BERT-base）")
    print(f"  {'类别':<18}{'样本数':>6}{'Precision':>11}{'Recall':>9}{'F1':>8}")
    for name, m in res["per_class"].items():
        print(f"  {name:<18}{m['n']:>6}{m['p']:>11.4f}{m['r']:>9.4f}{m['f1']:>8.4f}")
    print(f"  {'Macro Average':<18}{len(y_test):>6}{res['macro_p']:>11.4f}"
          f"{res['macro_r']:>9.4f}{res['macro_f1']:>8.4f}")

    head("⑤ 表2 记录：预训练模型")
    print(f"  文本表示向量长度             : {model.config.hidden_size}")
    print(f"  文字最大长度                 : {MAX_LEN} token")
    print(f"  学习率                       : {LR}")
    print(f"  训练轮数（epoch）            : {EPOCHS}")
    print(f"  随机种子                     : {SEED}")

    # -------------------------------------------------- 落盘
    plot_confusion(res["confusion"], os.path.join(DIR_FIG, "cm_bert.png"),
                   f"Confusion matrix: {BACKBONE} (test)")

    out = {
        "model": f"{BACKBONE} (fine-tuned)",
        "env": {
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "transformers": transformers.__version__,
            "numpy": np.__version__, "pandas": pd.__version__,
        },
        "config": {
            "backbone": BACKBONE, "max_len": MAX_LEN, "batch_size": BATCH,
            "lr": LR, "epochs": EPOCHS, "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO, "grad_clip": GRAD_CLIP, "seed": SEED,
            "encoder": "[CLS] question [SEP] answer [SEP]",
            "truncation": "回答头3/4+尾1/4，问题优先",
        },
        "n_params_m": round(n_params / 1e6, 1),
        "train_steps_per_epoch": len(dl_train),
        "epoch_log": epoch_log,
        "train_seconds": round(train_sec, 1),
        "test_metrics": res,
    }
    with open(os.path.join(DIR_METRICS, "bert.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    pred_df = build_pred_df(test, y_test, pred_test, proba)
    pred_df.to_csv(os.path.join(DIR_PRED, "bert_test.csv"), index=False, encoding="utf-8-sig")

    # 权重体积较大（约 440MB），放最后保存；失败也不影响指标与预测结果
    model_saved = True
    try:
        model.save_pretrained(DIR_MODEL)
        tok.save_pretrained(DIR_MODEL)
    except Exception as e:  # noqa: BLE001  磁盘不足等
        model_saved = False
        print(f"  [警告] 权重保存失败（{type(e).__name__}），指标与预测结果不受影响: {str(e)[:120]}")

    print()
    print("已保存: reports/metrics/bert.json")
    print(f"已保存: reports/predictions/bert_test.csv  ({len(pred_df)} 行)")
    print("已保存: outputs/figures/cm_bert.png")
    if model_saved:
        print(f"已保存: {os.path.relpath(DIR_MODEL, ROOT)}（供步骤 5 改进与步骤 6 迁移复用）")
    print(f"总耗时: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
