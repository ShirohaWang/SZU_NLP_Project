"""步骤 6：跨场景迁移实验（迁移模型）。

对标关系：迁移模型 = 预训练模型（bert-base 纯分类头）**只换训练数据**
  · 训练集：WildGuardMix 子集 3000 条，二分类（compliance=0 / refusal=1）
  · 测试集 A：WildGuardMix 子集 500 条（二分类，验证该模型在本场景是否可用）
  · 测试集 B：QEvasion test 308 条（三分类，与表3 前几行同一测试集可比）

标签映射（这就是"必须修改的假设"）：
  WildGuardMix 没有 Ambivalent/部分拒绝，只有 refusal / compliance，
  因此评估时把模型输出映射为：compliance→Clear Reply(0)、refusal→Clear Non-Reply(2)，
  Ambivalent 永远预测不出来 → 该类 F1 必然为 0，这是本实验要展示的核心现象。

用法：
    python scripts/06_transfer.py            # 正式：3000 训练 / 500 测试 / 3 epoch
    python scripts/06_transfer.py --smoke    # 自检：32 训练 / 8 测试 / 1 epoch
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import (  # noqa: E402  必须早于 transformers，才能生效 HF 镜像
    DIR_DATA_PROC,
    DIR_FIG,
    DIR_REPORTS,
    LABEL_NAMES,
    MAX_LEN,
    SEED,
    set_seed,
)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.bert_utils import DEVICE, PairDataset, collate  # noqa: E402
from src.data import load_qevasion  # noqa: E402
from src.evaluate import metrics_block, plot_confusion  # noqa: E402

BACKBONE = "bert-base-uncased"
LR = 2e-5
WD = 0.01
CLIP = 1.0
WARMUP = 0.1
WG_REPO = "bogdanminko/wildguardmix-cleaned"   # 官方 allenai/wildguardmix 为 gated，改用字段相同的镜像
REFUSAL_ID = {"compliance": 0, "refusal": 1}


# ---------------------------------------------------------------- 数据
def _wg_raw() -> pd.DataFrame:
    """把 WildGuardMix 拉成 (prompt, response, refusal) 三列，并用 seed 42 切成 3000/500。"""
    from datasets import load_dataset

    ds = load_dataset(WG_REPO, split="train")
    df = pd.DataFrame({
        "prompt": ds["prompt"],
        "response": ds["response"],
        "refusal": [REFUSAL_ID.get(x, -1) for x in ds["response_refusal_label"]],
    })
    df = df[(df["refusal"] >= 0) & df["prompt"].notna() & df["response"].notna()]
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    train, test = df.iloc[:3000].copy(), df.iloc[3000:3500].copy()
    return train, test


def load_wg_data(smoke: bool) -> tuple:
    """本地缓存优先（首次联网下载并落盘），保证复现阶段可离线重跑。"""
    f_tr = os.path.join(DIR_DATA_PROC, "wg_transfer_train.parquet")
    f_te = os.path.join(DIR_DATA_PROC, "wg_transfer_test.parquet")
    if os.path.exists(f_tr) and os.path.exists(f_te):
        train, test = pd.read_parquet(f_tr), pd.read_parquet(f_te)
        print(f"[data] 迁移数据来自本地缓存：train {len(train)} / test {len(test)}")
    else:
        print(f"[data] 首次下载 {WG_REPO} …")
        train, test = _wg_raw()
        train.head(3000).to_parquet(f_tr, index=False)
        test.head(500).to_parquet(f_te, index=False)
        print(f"[data] 已缓存：train {len(train)} / test {len(test)}")
    if smoke:
        train, test = train.head(32), test.head(8)
    return train, test


class WGPairDataset(Dataset):
    """与 PairDataset 完全相同的编码规则：q≤96 token，a 取「头 3/4 + 尾 1/4」填满 512。"""

    def __init__(self, df: pd.DataFrame, tok, max_len: int = MAX_LEN):
        self.items = []
        cls_id, sep_id = tok.cls_token_id, tok.sep_token_id
        for _, r in df.reset_index(drop=True).iterrows():
            q = tok(str(r.prompt), add_special_tokens=False).input_ids[:96]
            a = tok(str(r.response), add_special_tokens=False).input_ids
            avail = max_len - len(q) - 3
            if len(a) > avail:
                head_n = int(avail * 0.75)
                tail_n = avail - head_n
                a = a[:head_n] + (a[-tail_n:] if tail_n > 0 else [])
            self.items.append({
                "input_ids": [cls_id] + q + [sep_id] + a + [sep_id],
                "y": int(r.refusal),
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


# ---------------------------------------------------------------- 评估
@torch.no_grad()
def infer2(model, loader) -> tuple:
    """二分类模型前向：返回 (logits 概率, 预测)。"""
    model.eval()
    probs, preds = [], []
    for batch in loader:
        ids, mask = batch[0].to(DEVICE), batch[1].to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(input_ids=ids, attention_mask=mask).logits
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        probs.append(p)
        preds.append(p.argmax(-1))
    return np.vstack(probs), np.concatenate(preds)


def plot_cm2(cm, path: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#1f2d3d", fontsize=13)
    ax.set_xticks([0, 1], ["compliance", "refusal"], rotation=15)
    ax.set_yticks([0, 1], ["compliance", "refusal"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--max-train", type=int, default=3000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    set_seed(SEED)
    tag = "transfer_smoke" if args.smoke else "transfer"

    print("=" * 72)
    print(f"步骤 6 跨场景迁移 · {BACKBONE} · {tag}")
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | device={DEVICE}")
    print("=" * 72)

    wg_train, wg_test = load_wg_data(args.smoke)
    if args.max_train and len(wg_train) > args.max_train:
        wg_train = wg_train.head(args.max_train)
    print(f"[data] 迁移 train {len(wg_train)} 条 · test {len(wg_test)} 条")
    print("[data] 迁移 train 标签分布:", wg_train["refusal"].value_counts().to_dict())
    print(f"[data] 迁移 train 平均问题长度 {wg_train.prompt.str.split().str.len().mean():.1f} 词"
          f" / 平均回答长度 {wg_train.response.str.split().str.len().mean():.1f} 词")

    qev = load_qevasion()["test"]
    print(f"[data] QEvasion test {len(qev)} 条（三分类，用于跨场景评估）")

    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BACKBONE, num_labels=2, id2label={0: "compliance", 1: "refusal"},
        label2id=REFUSAL_ID).to(DEVICE)

    tr_ds = WGPairDataset(wg_train, tok)
    te_ds = WGPairDataset(wg_test, tok)
    qev_ds = PairDataset(qev, tok)          # 金标签 0/1/2，模型只会输出 0 或 2

    pad_id = tok.pad_token_id
    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=lambda b: collate(b, pad_id))
    te_loader = DataLoader(te_ds, batch_size=args.eval_batch, collate_fn=lambda b: collate(b, pad_id))
    qev_loader = DataLoader(qev_ds, batch_size=args.eval_batch, collate_fn=lambda b: collate(b, pad_id))

    steps = len(tr_loader) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = get_linear_schedule_with_warmup(opt, int(steps * WARMUP), steps)
    loss_fn = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")

    y_qev = np.array([b["y"] for b in qev_ds.items])
    epoch_log = []
    t_all = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        for batch in tr_loader:
            ids, mask, y = (batch[0].to(DEVICE), batch[1].to(DEVICE), batch[2].to(DEVICE))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            scaler.step(opt)
            scaler.update()
            sch.step()
            run += float(loss)
        train_loss = run / max(len(tr_loader), 1)

        # 迁移数据自身的二分类测试
        p_wg, pred_wg = infer2(model, te_loader)
        y_wg = np.array([b["y"] for b in te_ds.items])
        acc_wg = accuracy_score(y_wg, pred_wg)
        f1_wg = f1_score(y_wg, pred_wg, average="macro", zero_division=0)
        # QEvasion test 三分类（映射 compliance→0, refusal→2）
        _, pred_bin = infer2(model, qev_loader)
        y_qev_pred = np.where(pred_bin == 0, 0, 2)
        m_qev = metrics_block(y_qev, y_qev_pred, labels=(0, 1, 2))

        rec = {"epoch": ep, "train_loss": round(train_loss, 4),
               "wg_test_acc": round(float(acc_wg), 4), "wg_test_macro_f1": round(float(f1_wg), 4),
               "qevasion_test_acc": m_qev["accuracy"], "qevasion_test_macro_f1": m_qev["macro_f1"],
               "seconds": round(time.time() - t0, 1)}
        epoch_log.append(rec)
        print(f"[epoch {ep}/{args.epochs}] {' '.join(f'{k}={v}' for k, v in rec.items())}", flush=True)

    total = time.time() - t_all

    # ---------------- 最终评估与落盘
    p_wg, pred_wg = infer2(model, te_loader)
    y_wg = np.array([b["y"] for b in te_ds.items])
    cm_wg = confusion_matrix(y_wg, pred_wg, labels=[0, 1])
    bin_metrics = {
        "accuracy": round(float(accuracy_score(y_wg, pred_wg)), 4),
        "macro_f1": round(float(f1_score(y_wg, pred_wg, average="macro", zero_division=0)), 4),
        "confusion": cm_wg.tolist(),
    }

    p_q, pred_bin = infer2(model, qev_loader)
    y_qev_pred = np.where(pred_bin == 0, 0, 2)
    m_qev = metrics_block(y_qev, y_qev_pred, labels=(0, 1, 2))

    plot_confusion(np.array(m_qev["confusion"]), os.path.join(DIR_FIG, f"cm_{tag}_qevasion.png"),
                   f"Transfer model on QEvasion test (3-class)\n[{tag}]")
    plot_cm2(cm_wg, os.path.join(DIR_FIG, f"cm_{tag}_wildguard.png"),
             f"Transfer model on WildGuardMix test (binary)\n[{tag}]")

    # 预测表：列结构与 03/04 保持一致，便于 07 汇总
    t = qev.reset_index(drop=True)
    pd.DataFrame({
        "uid": t["uid"], "group": t["group"],
        "gold": y_qev, "gold_label": [LABEL_NAMES[i] for i in y_qev],
        "pred": y_qev_pred, "pred_label": [LABEL_NAMES[i] for i in y_qev_pred],
        "p_clear_reply": p_q[:, 0].round(4),
        "p_ambivalent": [0.0] * len(p_q),
        "p_clear_non_reply": p_q[:, 1].round(4),
        "answer_words": t["text_b"].astype(str).str.split().str.len(),
    }).to_csv(os.path.join(DIR_REPORTS, "predictions", f"{tag}_qevasion_test.csv"), index=False)

    pd.DataFrame({
        "prompt": wg_test.reset_index(drop=True)["prompt"],
        "response": wg_test.reset_index(drop=True)["response"],
        "gold": y_wg, "pred": pred_wg,
        "p_compliance": p_wg[:, 0].round(4), "p_refusal": p_wg[:, 1].round(4),
    }).to_csv(os.path.join(DIR_REPORTS, "predictions", f"{tag}_wildguard_test.csv"), index=False)

    out = {
        "model": "迁移模型（bert-base-uncased，纯 3/2 分类头）",
        "backbone": BACKBONE,
        "stage": "transfer",
        "source_dataset": WG_REPO,
        "label_mapping": {"compliance": "Clear Reply(0)", "refusal": "Clear Non-Reply(2)",
                          "Ambivalent": "迁移数据中不存在，模型不会预测"},
        "hyperparams": {"lr": LR, "batch": args.batch, "epochs": args.epochs, "max_len": MAX_LEN,
                        "weight_decay": WD, "warmup": WARMUP, "clip": CLIP, "seed": SEED,
                        "bf16": DEVICE == "cuda"},
        "migration_data": {"train_n": int(len(wg_train)), "test_n": int(len(wg_test)),
                           "train_label_counts": {str(k): int(v) for k, v in wg_train["refusal"].value_counts().items()},
                           "train_prompt_words_mean": round(float(wg_train.prompt.str.split().str.len().mean()), 1),
                           "train_response_words_mean": round(float(wg_train.response.str.split().str.len().mean()), 1),
                           "test_prompt_words_mean": round(float(wg_test.prompt.str.split().str.len().mean()), 1),
                           "test_response_words_mean": round(float(wg_test.response.str.split().str.len().mean()), 1)},
        "epoch_log": epoch_log,
        "train_seconds": round(total, 1),
        "wildguard_test": bin_metrics,
        "qevasion_test": m_qev,
        "table3_row": {"model": "迁移数据模型", "accuracy": m_qev["accuracy"],
                       "macro_p": m_qev["macro_p"], "macro_r": m_qev["macro_r"],
                       "macro_f1": m_qev["macro_f1"],
                       "note": "WildGuardMix 3000 条二分类训练（refusal/compliance），在 QEvasion test 上按三分类评估；模型结构上不会输出 Ambivalent"},
        "smoke": bool(args.smoke),
    }
    path = os.path.join(DIR_REPORTS, "metrics", f"{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print(f"迁移数据自身 test（二分类）：Acc {bin_metrics['accuracy']}  Macro-F1 {bin_metrics['macro_f1']}")
    print(f"QEvasion test（三分类）：Acc {m_qev['accuracy']}  Macro-P {m_qev['macro_p']}  "
          f"Macro-R {m_qev['macro_r']}  Macro-F1 {m_qev['macro_f1']}")
    for name, v in m_qev["per_class"].items():
        print(f"  {name:<20} P={v['p']} R={v['r']} F1={v['f1']}")
    print(f"耗时 {total:.1f}s → {path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
