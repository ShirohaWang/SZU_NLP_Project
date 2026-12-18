# 对话问答回避检测与跨场景迁移

自然语言处理课程期末大作业代码。任务是在政治访谈语料 QEvasion 上判断回答者是否正面回答了问题（三分类：Clear Reply / Ambivalent Reply / Clear Non-Reply），并迁移到安全对话的拒答子任务 WildGuardMix，检验流程的可复用边界。

## 方法概览

- 基线一：TF-IDF（一元加二元语法）+ 逻辑回归，问题与回答以 `[SEP]` 拼接，全文不截断
- 基线二：BERT 句对微调（`bert-base-uncased`，输入 `[CLS] 问 [SEP] 答 [SEP]`，最大长度 512）
- 扩展：在三分类主任务之外增加九分类辅助任务（evasion_label），共享编码器，损失 `CE3 + 0.5·CE9`，推理只用主头
- 迁移：WildGuardMix 拒答二分类，比较直接复用源任务权重与在目标数据上重新训练

## 目录结构

```
src/
  config.py        路径、镜像、标签映射、随机种子
  data.py          数据加载、去重、字段适配
  bert_utils.py    BERT 句对编码与预测
  evaluate.py      统一指标计算与混淆矩阵
scripts/
  01_inspect_data.py      数据检查、字段缺失与泄漏核对
  02_eda.py               统计与分布图
  03_tfidf.py             TF-IDF 加逻辑回归基线
  04_pretrained.py        BERT 句对微调基线
  05_improve.py           三分类主任务 + 九分类辅助任务
  06_transfer.py          WildGuardMix 迁移（重新训练）
  07_direct_transfer.py   直接复用源任务权重
  08_error_analysis.py    分类别、分桶误差分析
  09_hierarchy_analysis.py 辅助头九类预测与三类投影分析
  10_reproduce_all.py     按顺序重跑全部步骤
```

## 环境

Python 3.12，关键依赖见 `requirements.txt`。训练环境为 NVIDIA RTX 4050（6 GB），Windows 11。

`src/config.py` 默认设置 `HF_ENDPOINT=https://hf-mirror.com`（国内镜像）；如在其他网络环境下运行可自行去掉。

数据与预训练模型从 HuggingFace 下载：

- 主数据：`ailsntua/QEvasion`
- 迁移数据：`bogdanminko/wildguardmix-cleaned`（取拒答子任务）
- 预训练模型：`bert-base-uncased`

## 运行

```bash
python scripts/01_inspect_data.py
python scripts/02_eda.py
python scripts/03_tfidf.py
python scripts/04_pretrained.py
python scripts/05_improve.py --loss aux --no-class-weight --seeds 42
python scripts/06_transfer.py
python scripts/07_direct_transfer.py
python scripts/08_error_analysis.py
python scripts/09_hierarchy_analysis.py
```

## 结果（测试集，种子 42）

| 模型 | 准确率 | Macro-F1 |
|---|---|---|
| 多数类基线 | 0.6688 | 0.2672 |
| TF-IDF 加逻辑回归 | 0.5682 | 0.4221 |
| BERT 句对微调 | 0.6981 | 0.5680 |
| BERT 加辅助头 | 0.7240 | 0.6133 |

迁移数据（WildGuardMix 拒答子任务，二分类）：

| 设置 | 准确率 | Macro-F1 |
|---|---|---|
| 全部判为合规 | 0.5020 | 0.3342 |
| 直接复用 QEvasion 模型 | 0.5380 | 0.4126 |
| 在目标数据上重新训练 | 0.9560 | 0.9560 |

辅助头九类预测投影回三类后的 Macro-F1 为 0.4641，明显低于三分类主头，说明细类信息的价值在训练期而非推理期。

## 说明

- 所有模型共用同一数据划分（训练 3372 条、测试 308 条，采访 URL 无交集）、同一标签映射（0/1/2）与同一评估函数
- 随机种子固定为 42，写入 `src/config.py`
- 详细实验过程、表格与图表见课程报告
