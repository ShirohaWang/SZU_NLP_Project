# -*- coding: utf-8 -*-
"""步骤 5 复现验证：按 02 -> 08 顺序完整重跑一次，记录耗时并与备份结果逐项对比。

产物：
  reports/repro/repro_<时间戳>/backup/        重跑前的指标、预测、图备份
  reports/repro/repro_<时间戳>/logs/*.log     每一步的完整输出
  reports/repro/repro_<时间戳>/repro.json     耗时 + 新旧指标对比
"""
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
DIR_METRICS = os.path.join(ROOT, "reports", "metrics")
DIR_PRED = os.path.join(ROOT, "reports", "predictions")
DIR_FIG = os.path.join(ROOT, "outputs", "figures")

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = os.path.join(ROOT, "reports", "repro", "repro_" + STAMP)
BACKUP = os.path.join(OUT, "backup")
DIR_LOGS = os.path.join(OUT, "logs")

# 顺序即依赖顺序；05 用与报告一致的配置（aux 辅助头 + 不加类权重，seed 42）
STEPS = [
    ("02_eda", ["scripts/02_eda.py"], 600),
    ("03_tfidf", ["scripts/03_tfidf.py"], 1200),
    ("04_pretrained", ["scripts/04_pretrained.py"], 7200),
    ("05_improve", ["scripts/05_improve.py", "--loss", "aux",
                    "--no-class-weight", "--seeds", "42",
                    "--tag", "improve_aux_noweight"], 7200),
    ("06_transfer", ["scripts/06_transfer.py"], 7200),
    ("07_direct_transfer", ["scripts/07_direct_transfer.py"], 3600),
    ("08_error_analysis", ["scripts/08_error_analysis.py"], 1800),
]

# 对比项：文件名 -> 取 test_metrics 的路径
COMPARE = [
    ("tfidf", "tfidf.json", None),
    ("bert_baseline", "bert.json", None),
    ("bert_improved", "improve_aux_noweight.json", 42),
    ("transfer", "transfer.json", None),
    ("direct_transfer", "direct_transfer.json", None),
]
KEYS = ["accuracy", "macro_p", "macro_r", "macro_f1"]


def log(msg: str) -> None:
    print(msg, flush=True)


def backup() -> None:
    for src in (DIR_METRICS, DIR_PRED, DIR_FIG):
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(BACKUP, os.path.basename(src)),
                            dirs_exist_ok=True)


def read_metrics(metrics_dir: str, name: str, seed):
    path = os.path.join(metrics_dir, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if seed is not None:
        d = next((p for p in d.get("per_seed", []) if p["seed"] == seed), None)
        if d is None:
            return None
    m = d.get("test_metrics", d)
    return {k: m.get(k) for k in KEYS}


def main() -> None:
    os.makedirs(DIR_LOGS, exist_ok=True)
    log("[repro] 输出目录 %s" % OUT)
    log("[repro] 备份现有指标/预测/图 ...")
    backup()

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    # transformers 5.x 默认尝试从 kernels-community 拉远端 kernel，离线或
    # 未通过 publisher 校验时会直接报错；本项目不需要该加速，显式关闭。
    env["USE_HUB_KERNELS"] = "0"

    start_at = None
    if "--from" in sys.argv:
        start_at = sys.argv[sys.argv.index("--from") + 1]

    timings, failed = {}, None
    skipped = False
    for name, argv, limit in STEPS:
        if start_at and not skipped:
            if name != start_at:
                log("[repro] 跳过 %s（--from %s）" % (name, start_at))
                continue
            skipped = True
        log_path = os.path.join(DIR_LOGS, name + ".log")
        t0 = time.time()
        log("[repro] >>> %s 开始" % name)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("$ %s %s\n\n" % (os.path.basename(PY), " ".join(argv)))
            f.flush()
            try:
                rc = subprocess.run([PY] + argv, cwd=ROOT, env=env,
                                    stdout=f, stderr=subprocess.STDOUT,
                                    timeout=limit).returncode
            except subprocess.TimeoutExpired:
                rc = -1
                f.write("\n[TIMEOUT] 超过 %d 秒被终止\n" % limit)
        dt = round(time.time() - t0, 1)
        timings[name] = dt
        status = "成功" if rc == 0 else "失败(rc=%d)" % rc
        log("[repro] <<< %s %s，耗时 %.1f 秒" % (name, status, dt))
        if rc != 0:
            failed = name
            break

    new = {tag: read_metrics(DIR_METRICS, fn, seed) for tag, fn, seed in COMPARE}
    old = {tag: read_metrics(os.path.join(BACKUP, "metrics"), fn, seed)
           for tag, fn, seed in COMPARE}

    rows = []
    log("")
    log("============ 复现结果对比（旧 = 本次重跑前；新 = 本次重跑） ============")
    for tag, _fn, _seed in COMPARE:
        o, n = old.get(tag), new.get(tag)
        if not o or not n:
            log("  %-14s 数据不全（step 未跑完），跳过" % tag)
            continue
        vals = [o[k] for k in KEYS] + [n[k] for k in KEYS]
        if any(v is None for v in vals):
            log("  %-14s 指标字段缺失，跳过" % tag)
            continue
        row = {"tag": tag, "old": o, "new": n}
        log("  %-14s Acc %.4f -> %.4f | Macro-F1 %.4f -> %.4f | ΔF1 %+.4f"
            % (tag, o["accuracy"], n["accuracy"], o["macro_f1"],
               n["macro_f1"], n["macro_f1"] - o["macro_f1"]))
        rows.append(row)

    total = round(sum(timings.values()), 1)
    log("")
    log("  各步耗时（秒）：" + "，".join("%s=%.1f" % kv for kv in timings.items()))
    log("  合计 %.1f 秒（%.1f 分钟）" % (total, total / 60))
    if failed:
        log("  !! 中断于 %s" % failed)

    out = {"stamp": STAMP, "timings": timings, "total_seconds": total,
           "failed_step": failed, "compare": rows}
    with open(os.path.join(OUT, "repro.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log("[repro] 已保存 %s" % os.path.join(OUT, "repro.json"))


if __name__ == "__main__":
    main()
