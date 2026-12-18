"""全局配置：路径、镜像、标签体系、随机种子。

所有脚本统一从这里取配置，保证"同一数据划分、同一标签映射、同一主指标"。
"""
import os
import random

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# ---------------------------------------------------------------- 镜像与缓存
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".cache", "hf"))
# Windows 未开启开发者模式时 os.symlink 会抛 PermissionError，hub 的符号链接探测会失败
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---------------------------------------------------------------- 目录
DIR_CONFIGS = os.path.join(ROOT, "configs")
DIR_DATA_RAW = os.path.join(ROOT, "data", "raw")
DIR_DATA_PROC = os.path.join(ROOT, "data", "processed")
DIR_OUT = os.path.join(ROOT, "outputs")
DIR_FIG = os.path.join(DIR_OUT, "figures")
DIR_REPORTS = os.path.join(ROOT, "reports")

for _d in (DIR_DATA_RAW, DIR_DATA_PROC, DIR_OUT, DIR_FIG, DIR_REPORTS,
           os.path.join(DIR_OUT, "tfidf"), os.path.join(DIR_OUT, "pretrained"),
           os.path.join(DIR_OUT, "transfer")):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------- 数据集
DATASET_NAME = "ailsntua/QEvasion"

# 数据集里的原始取值（坑：是 "Ambivalent"，不是模板表4写的 "Ambivalent Reply"）
CLARITY_ORIG = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]

# 报告中统一使用的展示名（与实验报告表4的措辞对齐）
CLARITY_DISPLAY = {
    "Clear Reply": "Clear Reply",
    "Ambivalent": "Ambivalent Reply",
    "Clear Non-Reply": "Clear Non-Reply",
}

# 模型用的整数标签，顺序固定，禁止在任何脚本里重排
LABEL2ID = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_NAMES = [CLARITY_DISPLAY[ID2LABEL[i]] for i in range(3)]

# 细粒度标签 -> 粗粒度标签（数据集自身就是这个映射关系）
EVASION2CLARITY = {
    "Explicit": "Clear Reply",
    "Dodging": "Ambivalent",
    "Implicit": "Ambivalent",
    "General": "Ambivalent",
    "Deflection": "Ambivalent",
    "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply",
    "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}

# ---------------------------------------------------------------- 文本处理
SEED = 42
# 回答中位 207 词、P95 889 词，256 token 会截掉大量信息。
# 句对模型统一 512 token；TF-IDF 不限长。截断方式：头 + 尾拼接（先看结论、再看收尾）。
MAX_LEN = 512
TFIDF_SEP = " [SEP] "


def set_seed(seed: int = SEED) -> None:
    """固定 Python / NumPy / PyTorch 的随机种子，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
