"""预训练模型的共用组件：数据编码、批处理、评估、预测表构造。

设计目的：`04_pretrained.py`（基线 B）与 `05_improve.py`（改进模型）必须共用
同一套编码与评估口径。否则"改进提升了多少"里会混进编码差异，提升就不可信。

这里只放与模型无关的确定性逻辑，超参与训练循环留在各自脚本里。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import LABEL2ID, LABEL_NAMES, MAX_LEN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LINE = "=" * 66

# 9 类细粒度标签（按模板任务定义的顺序），供多任务辅助损失使用
EVASION_NAMES = [
    "Explicit", "Implicit", "Dodging", "General", "Deflection",
    "Partial/half-answer", "Declining to answer", "Claims ignorance", "Clarification",
]
EVASION2ID = {n: i for i, n in enumerate(EVASION_NAMES)}
EVASION_NAMES_ZH = {
    "Explicit": "显性", "Implicit": "隐性", "Dodging": "回避", "General": "一般性",
    "Deflection": "偏向性", "Partial/half-answer": "部分/半回答",
    "Declining to answer": "拒绝回答", "Claims ignorance": "声称无知",
    "Clarification": "澄清",
}


def head(title: str) -> None:
    print()
    print(LINE)
    print(title)
    print(LINE)


class PairDataset(Dataset):
    """把 (问题, 回答) 编码成 `[CLS] q [SEP] a [SEP]`，一次编码、多轮复用。

    截断策略：问题侧上限 96 token；回答侧按「头 3/4 + 尾 1/4」截断——政治问答的
    结论常出现在开头，结尾又常带转折/收束，两端各留一段比只留开头信息量大。
    """

    def __init__(self, df: pd.DataFrame, tok, max_len: int = MAX_LEN,
                 with_aux: bool = False):
        self.items = []
        cls_id, sep_id = tok.cls_token_id, tok.sep_token_id
        for _, r in df.reset_index(drop=True).iterrows():
            q = tok(str(r.text_a), add_special_tokens=False).input_ids[:96]
            a = tok(str(r.text_b), add_special_tokens=False).input_ids
            avail = max_len - len(q) - 3          # 给 [CLS] 与两个 [SEP] 留位
            if len(a) > avail:
                head_n = int(avail * 0.75)        # 头 3/4 看结论，尾 1/4 看收束
                tail_n = avail - head_n
                a = a[:head_n] + (a[-tail_n:] if tail_n > 0 else [])
            item = {
                "input_ids": [cls_id] + q + [sep_id] + a + [sep_id],
                "y": int(LABEL2ID[r.label_str]),
            }
            if with_aux:
                evasion = str(r.extra["evasion"])
                item["y9"] = EVASION2ID.get(evasion, -100)   # 未见标签设 -100 以便忽略
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def collate(batch: list, pad_id: int, with_aux: bool = False):
    """动态 padding：只补到本 batch 的最长序列，省一半算力。

    with_aux=True 时额外返回 9 类标签张量（-100 表示忽略）。
    """
    max_len = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        mask[i, :n] = 1
    y = torch.tensor([b["y"] for b in batch], dtype=torch.long)
    if with_aux:
        y9 = torch.tensor([b.get("y9", -100) for b in batch], dtype=torch.long)
        return ids, mask, y, y9
    return ids, mask, y


@torch.no_grad()
def evaluate(model, loader, loss_fn=None) -> tuple:
    """返回 (预测数组, 平均损失)。

    只做前向，不更新参数；损失用于画训练曲线，不参与模型选择（测试集不参与调参）。
    """
    model.eval()
    preds, losses = [], []
    loss_fn = loss_fn or torch.nn.CrossEntropyLoss()
    for batch in loader:
        ids, mask, y = batch[0], batch[1], batch[2]
        ids, mask, y = ids.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(input_ids=ids, attention_mask=mask).logits
            losses.append(float(loss_fn(logits.float(), y)))
        preds.append(logits.argmax(-1).cpu())
    return torch.cat(preds).numpy(), float(np.mean(losses))


@torch.no_grad()
def predict_proba(model, loader) -> np.ndarray:
    """返回 softmax 概率矩阵（写进 predictions.csv，便于事后做错误分析）。"""
    model.eval()
    out = []
    for batch in loader:
        ids, mask = batch[0], batch[1]
        ids, mask = ids.to(DEVICE), mask.to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(input_ids=ids, attention_mask=mask).logits
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.vstack(out)


@torch.no_grad()
def predict_heads(model, aux_head, loader) -> tuple:
    """多头推理：一次前向同时取回 3 类主头与 9 类辅助头的概率。

    用于层级一致性分析：辅助头的 9 类预测此前算完即丢，无法事后补算，
    所以必须在评估阶段一并落盘。aux_head 为 None 时只返回主头。
    """
    model.eval()
    out3, out9 = [], []
    for batch in loader:
        ids, mask = batch[0].to(DEVICE), batch[1].to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            pooled = model.bert(input_ids=ids, attention_mask=mask).pooler_output
            logits3 = model.classifier(model.dropout(pooled))
            logits9 = aux_head(pooled) if aux_head is not None else None
        out3.append(torch.softmax(logits3.float(), dim=-1).cpu().numpy())
        if logits9 is not None:
            out9.append(torch.softmax(logits9.float(), dim=-1).cpu().numpy())
    return np.vstack(out3), (np.vstack(out9) if out9 else None)


def build_pred_df(test: pd.DataFrame, y_true: np.ndarray,
                  y_pred: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    """预测表：与 03/04 完全相同的列结构，方便 06/07 汇总与错误分析。

    先 reset_index 再取列——编码阶段 PairDataset 也是按 reset_index 后的顺序
    取样本的，两边顺序必须一致，否则金标签与预测会错位。
    """
    t = test.reset_index(drop=True)
    return pd.DataFrame({
        "uid": t["uid"],
        "group": t["group"],
        "gold": y_true,
        "gold_label": [LABEL_NAMES[i] for i in y_true],
        "pred": y_pred,
        "pred_label": [LABEL_NAMES[i] for i in y_pred],
        "p_clear_reply": proba[:, 0].round(4),
        "p_ambivalent": proba[:, 1].round(4),
        "p_clear_non_reply": proba[:, 2].round(4),
        "answer_words": t["text_b"].astype(str).str.split().str.len(),
    })


def class_weights(y_train: np.ndarray, mode: str = "balanced") -> np.ndarray:
    """按训练集标签频次算损失权重。

    balanced: w_i = N / (K·n_i)，把每类总贡献拉平；
    sqrt    : 取平方根，力度温和一半，用于"balanced 把多数类压太狠"时回退。
    权重只依赖训练集分布，不含测试信息，因此不构成调参泄漏。
    """
    cnt = np.bincount(y_train, minlength=3).astype(float)
    w = len(y_train) / (len(cnt) * cnt)
    return np.sqrt(w) if mode == "sqrt" else w
