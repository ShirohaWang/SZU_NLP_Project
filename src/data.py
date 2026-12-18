"""统一字段适配器：把任意"文本对分类"数据映射成 text_a / text_b / label / group。

迁移实验复用本文件，只需再实现一个 adapter（见文件末尾的 load_qnli 示例）。
默认不截断：截断只在模型输入前做（apply_word_truncation），
这样 EDA 看到的长度分布才是真实的，不会被截断上限污染。
"""
import os
from typing import Dict, List, Optional

import pandas as pd

from .config import DATASET_NAME, DIR_DATA_PROC, EVASION2CLARITY, LABEL2ID

COLS_OUT = ["uid", "text_a", "text_b", "label", "label_str", "group", "extra"]

# 截断策略：头 3/4 + 尾 1/4，保留"开场定调"和"结尾收束"两处信号
HEAD_RATIO = 0.75


def truncate_words(text: str, max_words: int, head_ratio: float = HEAD_RATIO) -> str:
    words = str(text).split()
    if len(words) <= max_words:
        return str(text)
    n_head = int(max_words * head_ratio)
    n_tail = max_words - n_head
    return " ".join(words[:n_head]) + " ... " + " ".join(words[-n_tail:])


def apply_word_truncation(df: pd.DataFrame, max_words: Optional[int]) -> pd.DataFrame:
    """在送入模型前截断回答。max_words=None 表示不截断。"""
    if not max_words:
        return df
    out = df.copy()
    out["text_b"] = out["text_b"].map(lambda t: truncate_words(t, max_words))
    return out


def _to_frame(ds, split: str, drop_dupes: bool) -> pd.DataFrame:
    df = pd.DataFrame({
        "title": ds["title"],
        "url": ds["url"],
        "president": ds["president"],
        "date": ds["date"],
        "question": ds["question"],
        "answer": ds["interview_answer"],
        "clarity_label": ds["clarity_label"],
        "evasion_label": ds["evasion_label"],
        "index": ds["index"],
    })
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()

    # 1) 空文本（本数据集实测为 0，保留检查以防迁移数据有）
    df = df[(df["question"] != "") & (df["answer"] != "")]

    # 2) 完全重复：同一问答被重复标注，保留一条
    n_before = len(df)
    if drop_dupes:
        df = df.drop_duplicates(subset=["question", "answer"], keep="first")
    n_dupe = n_before - len(df)

    # 3) 未知标签直接报错，禁止静默丢弃
    unknown = set(df["clarity_label"]) - set(LABEL2ID)
    if unknown:
        raise ValueError(f"出现未登记标签: {unknown}")

    # 4) 细粒度标签自检：clarity 必须与 evasion 的映射一致
    has_ev = df["evasion_label"].astype(str).str.len() > 0
    if has_ev.any():
        bad = df[has_ev & (df["evasion_label"].map(EVASION2CLARITY) != df["clarity_label"])]
        if len(bad):
            raise ValueError(f"{len(bad)} 条样本的 evasion_label 与 clarity_label 不一致")

    # 分组标识统一用 url：它是两个划分里都完整存在的"采访"标识，
    # 用于 GroupKFold 防采访级泄漏（title 在 test 中全为 None，不能用）。
    out = pd.DataFrame({
        "uid": df["index"].astype(str),
        "text_a": df["question"],
        "text_b": df["answer"],
        "label_str": df["clarity_label"],
        "label": df["clarity_label"].map(LABEL2ID).astype(int),
        "group": df["url"].fillna("UNKNOWN"),
    })
    out["extra"] = df.apply(
        lambda r: {"president": r["president"], "evasion": r["evasion_label"],
                   "date": r["date"], "title": r["title"]},
        axis=1,
    )
    out.attrs["n_raw"] = int(len(ds))
    out.attrs["n_dupe"] = int(n_dupe)
    out.attrs["split"] = split
    return out.reset_index(drop=True)


def load_qevasion(drop_dupes: bool = True, cache: bool = True) -> Dict[str, pd.DataFrame]:
    """读取 QEvasion（原始长度，不截断）并存成 parquet。

    返回 {'train': DataFrame, 'test': DataFrame}，列固定为 COLS_OUT。
    """
    from datasets import load_dataset

    tag = f"qevasion{'_dedup' if drop_dupes else '_raw'}"
    paths = {s: os.path.join(DIR_DATA_PROC, f"{tag}_{s}.parquet") for s in ("train", "test")}
    if cache and all(os.path.exists(p) for p in paths.values()):
        out = {s: pd.read_parquet(p) for s, p in paths.items()}
        for df in out.values():
            df["extra"] = df["extra"].map(lambda d: dict(d))
        return out

    ds = load_dataset(DATASET_NAME)
    out = {}
    for split, path in paths.items():
        df = _to_frame(ds[split], split, drop_dupes)
        df.to_parquet(path, index=False)
        out[split] = df
        print(f"[data] {split}: {len(df)} 条（原始 {df.attrs['n_raw']}，去重 {df.attrs['n_dupe']}）")
    return out


def build_input_text(row, sep: str = " [SEP] ") -> str:
    """TF-IDF 用：question 与 answer 用显式分隔符拼接。"""
    return f"{row['text_a']}{sep}{row['text_b']}"


def to_tokenizer_pairs(df: pd.DataFrame) -> List[tuple]:
    """句对模型用：(question, answer) 元组列表。"""
    return list(zip(df["text_a"].tolist(), df["text_b"].tolist()))


def label_counts(df: pd.DataFrame) -> Dict[str, int]:
    from .config import ID2LABEL

    return {ID2LABEL[k]: int(v) for k, v in df["label"].value_counts().items()}
