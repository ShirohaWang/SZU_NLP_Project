"""步骤 5：改进模型 —— 主攻「少数类被吞进 Ambivalent」这个病灶。

诊断见 outputs/predictions/bert_test.csv 的错误分析（数据驱动的结论，非拍脑袋）：
  · Clear Reply 错 49 条，其中 96% 被判成 Ambivalent，错例 p(Amb) 均值 0.709；
  · Clear Non-Reply 错 14 条，100% 被判成 Ambivalent，p(Amb) 均值 0.665；
  · 63/93 错例属于「少数类被多数类吞并」，而且置信度普遍很高。
决定性对照：CR→AMB 错例的 p(Amb) 中位数 0.741 > AMB 判对时的 0.719，
分布完全重叠 ⇒ **事后阈值不可行**（实测 0.40~0.60 扫描最好也只 +0.014）。

因此本脚本只做「训练期」的两档改动，二者都共享 04 的编码与评估口径：
  A weighted（默认）：类别加权交叉熵，让少数类错误代价更高；
  B aux           ：多任务 —— 3 类主线 + 9 类细粒度辅助（extra.evasion 本就标注完整，
                    相当于给编码器加了一项"这个回答是显性/隐性/回避/..."的监督信号）。

刻意不做的事（都有依据，见报告"改进方案"）：
  · 不做切窗池化：错例反而更短（246 词 vs 正确例 361 词），长的不是问题；
  · 不做过采样：Batch 量小时与加权作用高度重叠；
  · 不做早停：验证曲线在 epoch 3 仍在变好，没有过拟合证据。

用法：
  python scripts/05_improve.py                          # 加权 CE(balanced)，seed 42/43/44
  python scripts/05_improve.py --weights sqrt           # 温和一档的权重
  python scripts/05_improve.py --loss aux --aux-lambda 0.5
  python scripts/05_improve.py --smoke                  # 12 步小样本自检，不产出正式结果
"""
from __future__ import annotations

import argparse
import json
import os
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
    LABEL_NAMES,
    MAX_LEN,
    set_seed,
)
from src.data import load_qevasion  # noqa: E402
from src.evaluate import metrics_block, plot_confusion  # noqa: E402
from src.bert_utils import (  # noqa: E402
    DEVICE,
    EVASION2ID,
    EVASION_NAMES,
    PairDataset,
    build_pred_df,
    class_weights,
    collate,
    evaluate,
    head,
    predict_heads,
)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import transformers  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ 超参数
BACKBONE = "bert-base-uncased"
EPOCHS = 3
BATCH = 8              # 与 04 一致：6GB 显存下 bs=16 会 OOM
EVAL_BATCH = 16
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRAD_CLIP = 1.0
SEEDS = [42, 43, 44]   # 3 个种子报均值±标准差，避免"单次运气"冒充提升
AUX_LAMBDA = 0.5

DIR_METRICS = os.path.join(DIR_REPORTS, "metrics")
DIR_PRED = os.path.join(DIR_REPORTS, "predictions")
BASELINE_JSON = os.path.join(DIR_METRICS, "bert.json")

# 两次同配置训练 BERT 的 Macro-F1 差 0.5852 vs 0.5680（bf16 归约顺序非确定，±0.017）。
# 因此提升必须跨过这个噪声带才算数 —— 这条纪律要写进报告。
DETECTABLE_DELTA = 0.017


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="步骤 5：改进模型（类别加权 / 多任务辅助）")
    p.add_argument("--loss", choices=["weighted", "aux"], default="weighted",
                   help="weighted=类别加权CE；aux=3类主线+9类细粒度辅助")
    p.add_argument("--weights", choices=["balanced", "sqrt"], default="balanced",
                   help="加权强度：balanced 全额平衡；sqrt 取平方根，温和一半")
    p.add_argument("--aux-lambda", type=float, default=AUX_LAMBDA, help="辅助损失权重")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--max-len", type=int, default=MAX_LEN)
    p.add_argument("--smoke", action="store_true", help="小样本自检：不产出正式结果")
    p.add_argument("--no-class-weight", action="store_true",
                   help="关闭类别加权，用于隔离多任务辅助信号本身的作用")
    p.add_argument("--tag", default=None,
                   help="产物文件名前缀，默认 weighted→improve、aux→improve_aux，避免两支互相覆盖")
    return p.parse_args()


def build_model(args: argparse.Namespace):
    """返回 (model, aux_head, params, with_aux)。

    多任务版刻意不用两个分类头并联：主线仍走 `bert → dropout → classifier`，
    辅助头挂在 pooler 输出上，这样 3 类主线的结构与 04 完全同构，提升才可归因。
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        BACKBONE, num_labels=3
    ).to(DEVICE)
    if args.loss != "aux":
        return model, None, list(model.parameters()), False
    aux_head = torch.nn.Linear(model.config.hidden_size, len(EVASION_NAMES)).to(DEVICE)
    params = list(model.parameters()) + list(aux_head.parameters())
    return model, aux_head, params, True


def forward_batch(model, aux_head, ids, mask, with_aux):
    """前向一次，返回 (3 类 logits, 9 类 logits 或 None)。"""
    if not with_aux:
        return model(input_ids=ids, attention_mask=mask).logits, None
    out = model.bert(input_ids=ids, attention_mask=mask)
    pooled = out.pooler_output
    logits3 = model.classifier(model.dropout(pooled))
    return logits3, aux_head(pooled)


def run_one_seed(args: argparse.Namespace, train, test, tok, cls_w: torch.Tensor,
                 seed: int) -> dict:
    """单个种子：编码 → 训练 → 评估，返回该种子的全部记录。"""
    set_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    ds_train = PairDataset(train, tok, args.max_len, with_aux=(args.loss == "aux"))
    ds_test = PairDataset(test, tok, args.max_len)
    dl_train = DataLoader(ds_train, batch_size=args.batch, shuffle=True, generator=gen,
                          collate_fn=lambda b: collate(b, tok.pad_token_id,
                                                        with_aux=(args.loss == "aux")))
    dl_test = DataLoader(ds_test, batch_size=EVAL_BATCH, shuffle=False,
                         collate_fn=lambda b: collate(b, tok.pad_token_id))

    y_test = np.array([d["y"] for d in ds_test.items])
    model, aux_head, params, with_aux = build_model(args)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=WEIGHT_DECAY)
    total = len(dl_train) * args.epochs
    warmup = int(total * WARMUP_RATIO)
    sched = transformers.get_linear_schedule_with_warmup(opt, warmup, total)

    loss_fn = F.cross_entropy
    epoch_log, t0 = [], time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for step, batch in enumerate(dl_train):
            if args.smoke and step >= 12:      # 自检模式提前收工
                break
            ids, mask = batch[0].to(DEVICE), batch[1].to(DEVICE)
            y = batch[2].to(DEVICE)
            y9 = batch[3].to(DEVICE) if with_aux else None
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                logits3, logits9 = forward_batch(model, aux_head, ids, mask, with_aux)
                loss = loss_fn(logits3.float(), y, weight=cls_w)
                if with_aux:
                    # ignore_index=-100：极少数未在 9 类表里出现的标签直接跳过
                    loss = loss + args.aux_lambda * loss_fn(logits9.float(), y9,
                                                            ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            opt.step()
            sched.step()
            tot += float(loss.item())
            n += 1
        pred, test_loss = evaluate(model, dl_test)
        m = metrics_block(y_test, pred, (0, 1, 2))
        epoch_log.append({
            "epoch": ep,
            "train_loss": round(tot / max(n, 1), 4),
            "test_loss": round(test_loss, 4),
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "seconds": round(time.time() - t0, 1),
        })
        print(f"    epoch {ep}/{args.epochs} | train {tot / max(n, 1):.4f} | "
              f"test {test_loss:.4f} | Acc {m['accuracy']:.4f} | F1 {m['macro_f1']:.4f} "
              f"({time.time() - t0:.0f}s)")

    pred, _ = evaluate(model, dl_test)
    proba3, proba9 = predict_heads(model, aux_head, dl_test)
    proba = proba3
    res = metrics_block(y_test, pred, (0, 1, 2))

    # 层级一致性分析所需：辅助头的 9 类预测（此前算完即丢，必须随评估一并落盘）
    # 注意：QEvasion 的测试集没有 evasion_label（9 类标签只存在于训练集），
    # 所以 9 类指标只能"有标签才算"，无标签时留空，由 09 脚本做预测构成分析。
    aux9, pred9, y9 = None, None, None
    if with_aux:
        y9 = np.array([EVASION2ID.get(str(e), -100)
                       for e in test["extra"].map(lambda x: x["evasion"])])
        pred9 = proba9.argmax(-1)
        known = y9[y9 >= 0]
        if len(known) > 0 and len(set(known.tolist())) > 1:
            aux9 = metrics_block(y9, pred9, tuple(range(len(EVASION_NAMES))),
                                 names=EVASION_NAMES)
            print(f"    9类辅助头 | Acc {aux9['accuracy']:.4f} | "
                  f"Macro-F1 {aux9['macro_f1']:.4f}")
        else:
            print(f"    9类辅助头 | 测试集无 evasion 标签，跳过 9 类指标（仅保留预测）")

    return {
        "seed": seed,
        "epoch_log": epoch_log,
        "train_seconds": round(time.time() - t0, 1),
        "test_metrics": res,
        "aux9": aux9,
        "pred": pred,
        "pred9": pred9,
        "y_test": y_test,
        "y9": y9,
        "proba": proba,
    }


def main() -> None:
    args = parse_args()
    t_all = time.time()
    head(f"步骤5 改进模型 | loss={args.loss} | weights={args.weights} | "
         f"aux_lambda={args.aux_lambda if args.loss == 'aux' else '-'} | seeds={args.seeds}")
    print(f"  torch {torch.__version__} | transformers {transformers.__version__} | "
          f"device {DEVICE}")
    print(f"  超参: epoch={args.epochs} batch={args.batch} lr={args.lr} "
          f"max_len={args.max_len}")

    data = load_qevasion()
    train, test = data["train"], data["test"]
    if args.smoke:
        train = train.head(96).reset_index(drop=True)
        test = test.head(48).reset_index(drop=True)
        print("  [自检] 仅用 96/48 条、12 步/轮，不产出正式结果")

    y_train = np.array([int(l) for l in train["label"]])
    cnt = np.bincount(y_train, minlength=3)
    w = class_weights(y_train, args.weights)
    if args.no_class_weight:
        print(f"  训练分布 {dict(zip(LABEL_NAMES, cnt.tolist()))} → 类别权重已关闭")
        cls_w = None
    else:
        print(f"  训练分布 {dict(zip(LABEL_NAMES, cnt.tolist()))} → 权重 "
              f"{dict(zip(LABEL_NAMES, [round(float(x), 3) for x in w]))}")
        cls_w = torch.tensor(w, dtype=torch.float32).to(DEVICE)

    tok = AutoTokenizer.from_pretrained(BACKBONE)
    print(f"  tokenizer 就绪, vocab={tok.vocab_size}")

    per_seed = []
    for seed in args.seeds:
        print(f"\n  ---- seed {seed} ----")
        per_seed.append(run_one_seed(args, train, test, tok, cls_w, seed))

    f1s = [s["test_metrics"]["macro_f1"] for s in per_seed]
    accs = [s["test_metrics"]["accuracy"] for s in per_seed]
    summary = {
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "macro_f1_std": round(float(np.std(f1s)), 4),
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs)), 4),
    }

    # 用最接近均值的那个种子出预测表与混淆矩阵，代表"典型"表现
    rep = min(per_seed, key=lambda s: abs(s["test_metrics"]["macro_f1"]
                                         - summary["macro_f1_mean"]))
    pred_df = build_pred_df(test, rep["y_test"], rep["pred"], rep["proba"])
    if rep.get("pred9") is not None:
        pred_df["gold9"] = rep["y9"]
        pred_df["pred9"] = rep["pred9"]
        pred_df["gold9_label"] = [EVASION_NAMES[i] if 0 <= i < len(EVASION_NAMES) else ""
                                  for i in rep["y9"]]
        pred_df["pred9_label"] = [EVASION_NAMES[i] for i in rep["pred9"]]
    macro_p = float(np.mean([s["test_metrics"]["macro_p"] for s in per_seed]))
    macro_r = float(np.mean([s["test_metrics"]["macro_r"] for s in per_seed]))

    # 与基线对比：跨噪声带才算改进
    baseline = None
    if os.path.exists(BASELINE_JSON):
        with open(BASELINE_JSON, "r", encoding="utf-8") as f:
            baseline = json.load(f)["test_metrics"]
    delta = None
    verdict = "无基线可对比"
    if baseline:
        delta = round(summary["macro_f1_mean"] - baseline["macro_f1"], 4)
        if delta >= DETECTABLE_DELTA:
            verdict = "提升超过噪声带，可作为最终模型"
        elif delta > 0:
            verdict = "小幅提升但未过噪声带，需在报告中如实说明"
        else:
            verdict = "未见提升，应回退到基线或换方向"

    tag = "smoke" if args.smoke else (
        args.tag or ("improve" if args.loss == "weighted" else f"improve_{args.loss}"))
    if args.no_class_weight and not args.smoke:
        tag = f"{tag}_noweight"
    out = {
        "model": BACKBONE,
        "stage": "pretrained+improve",
        "loss_mode": args.loss,
        "weights_mode": args.weights,
        "aux_lambda": args.aux_lambda if args.loss == "aux" else None,
        "hyperparams": {
            "num_labels": 3,
            "max_length": args.max_len,
            "learning_rate": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
        },
        "class_counts": dict(zip(LABEL_NAMES, cnt.tolist())),
        "class_weights": None if args.no_class_weight else [round(float(x), 4) for x in w],
        "seeds": args.seeds,
        "per_seed": [{k: v for k, v in s.items()
                      if k not in ("pred", "proba", "y_test", "pred9", "y9")}
                     for s in per_seed],
        "summary": summary,
        # 表3 第4行要填的就是这一行：3 个种子的均值/标准差
        "table3_row": {
            "accuracy": summary["accuracy_mean"],
            "macro_p": round(macro_p, 4),
            "macro_r": round(macro_r, 4),
            "macro_f1": summary["macro_f1_mean"],
            "macro_f1_std": summary["macro_f1_std"],
        },
        "representative_seed": rep["seed"],
        "test_metrics": rep["test_metrics"],
        "aux9": rep.get("aux9"),
        "baseline": baseline,
        "delta_macro_f1": delta,
        "detectable_delta": DETECTABLE_DELTA,
        "verdict": verdict,
        "smoke": args.smoke,
    }
    os.makedirs(DIR_METRICS, exist_ok=True)
    os.makedirs(DIR_PRED, exist_ok=True)
    with open(os.path.join(DIR_METRICS, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    pred_df.to_csv(os.path.join(DIR_PRED, f"{tag}_test.csv"), index=False,
                   encoding="utf-8-sig")
    plot_confusion(rep["test_metrics"]["confusion"],
                   os.path.join(DIR_FIG, f"cm_{tag}.png"),
                   f"Confusion matrix: improved ({args.loss}) [seed {rep['seed']}]")
    if rep.get("aux9"):
        plot_confusion(rep["aux9"]["confusion"],
                       os.path.join(DIR_FIG, f"cm_{tag}_aux9.png"),
                       f"9-class auxiliary head confusion [seed {rep['seed']}]",
                       names=EVASION_NAMES)

    head("表3 第4行（预训练模型+改进）")
    print(f"  准确率 {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f} | "
          f"Macro-P {macro_p:.4f} | Macro-R {macro_r:.4f} | "
          f"**Macro-F1 {summary['macro_f1_mean']:.4f} ± "
          f"{summary['macro_f1_std']:.4f}**")
    for s in per_seed:
        print(f"    seed {s['seed']}: Acc {s['test_metrics']['accuracy']:.4f} | "
              f"F1 {s['test_metrics']['macro_f1']:.4f}")
    if rep.get("aux9"):
        a = rep["aux9"]
        print(f"  9类辅助头 seed {rep['seed']}: Acc {a['accuracy']:.4f} | "
              f"Macro-F1 {a['macro_f1']:.4f}")
    if baseline:
        print(f"\n  基线 BERT 表3 第3行: Acc {baseline['accuracy']:.4f} | "
              f"Macro-F1 {baseline['macro_f1']:.4f}")
        print(f"  差值 Δ = {delta:+.4f}（噪声带 ±{DETECTABLE_DELTA}）→ {verdict}")
    print(f"\n已保存: reports/metrics/{tag}.json")
    print(f"已保存: reports/predictions/{tag}_test.csv  ({len(pred_df)} 行)")
    print(f"已保存: outputs/figures/cm_{tag}.png")
    print(f"总耗时: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
