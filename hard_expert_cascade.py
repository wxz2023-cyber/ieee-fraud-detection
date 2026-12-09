import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gnn_mlp_baseline import find_thresholds
from hard_expert_freeze import (
    budget_threshold,
    classification_metrics
)

BASE = Path(__file__).resolve().parent

MAX_FPR = 0.01

# 第一阶段误报率候选值
STAGE1_RATES = [
    0.005, 0.006, 0.007,
    0.008, 0.009, 0.0095
]

# 第二阶段候选模型
EXPERTS = {
    "RANDOM_FREEZE": "RANDOM_FREEZE",
    "HARD_FREEZE": "HARD_FREEZE",
    "HARD_WEIGHT_FREEZE": "HARD_WEIGHT_FREEZE",
    "RANDOM_LORA": "RANDOM_LORA",
    "HARD_LORA": "HARD_LORA",
    "RANDOM_FT": "RANDOM_FT",
    "HARD_FT": "HARD_FT",
    "RANDOM_LGB": "RANDOM_LGB",
    "HARD_LGB": "HARD_LGB",
    "HARD_WEIGHT_LGB": "HARD_WEIGHT_LGB",
    "SOFT_RESCAN": "SOFT_BEST",
    "GNN_RESCAN": "HET_T3_WINDOW",
    "GEN_FT_RESCAN": "GEN_FT"
}


# 1. 加载已保存的预测结果

def load_data():
    df = pd.read_parquet(
        BASE / "hard_expert_lightgbm_val_scores.parquet"
    )

    assert len(df) == 118108
    assert df.index.is_unique

    y = df["isFraud"].to_numpy(dtype=np.int64)
    amount = df["TransactionAmt"].to_numpy(dtype=np.float64)

    dev = (df["fusion_split"] == "development").to_numpy()
    check = (df["fusion_split"] == "check").to_numpy()

    assert np.all(dev ^ check)
    assert dev.sum() == check.sum() == 59054
    assert y[dev].sum() == 2550
    assert y[check].sum() == 2061

    times = df["TransactionDT"].to_numpy()
    assert times[dev].max() < times[check].min()

    for source in set(EXPERTS.values()):
        assert np.isfinite(df[source].to_numpy()).all()

    # 与前面专家实验保持相同的困难样本定义
    hard_models = [
        "LGB", "CAT_D", "HET_T3_WINDOW", "TR_E1"
    ]

    alerts = []

    for name in hard_models:
        score = df[name].to_numpy(dtype=np.float64)

        threshold = find_thresholds(
            y[dev], score[dev]
        )["fpr1"]

        alerts.append(score >= threshold)

    hard4 = (y == 1) & ~np.column_stack(alerts).any(axis=1)

    print("验证集加载完成")
    print("开发集：", dev.sum())
    print("后半段验证集：", check.sum())
    print("专家候选数量：", len(EXPERTS))
    print("时间隔离检查：通过")

    return df, y, amount, dev, check, hard4


# 2. 根据两个阈值生成级联预测

def cascade_predict(df, config):
    base_score = df["SOFT_BEST"].to_numpy(dtype=np.float64)

    base_alert = base_score >= config["base_threshold"]

    if config["source"] is None:
        extra_alert = np.zeros(len(df), dtype=bool)
    else:
        expert_score = df[config["source"]].to_numpy(
            dtype=np.float64
        )

        extra_alert = (
            ~base_alert
            & (expert_score >= config["expert_threshold"])
        )

    final_alert = base_alert | extra_alert

    assert not (base_alert & extra_alert).any()

    return final_alert, base_alert, extra_alert


# 3. 评价单个级联方案

def evaluate_config(df, y, amount, mask, hard4, config):
    final, base, extra = cascade_predict(df, config)

    result = classification_metrics(
        y[mask], final[mask], amount[mask]
    )

    residual_fraud = mask & (y == 1) & ~base
    residual_hard = mask & hard4 & ~base

    extra_tp = int((mask & (y == 1) & extra).sum())
    extra_fp = int((mask & (y == 0) & extra).sum())
    recovered = int((residual_hard & extra).sum())

    result.update({
        **config,
        "extra_tp": extra_tp,
        "extra_fp": extra_fp,
        "stage1_tp": int((mask & (y == 1) & base).sum()),
        "stage1_fp": int((mask & (y == 0) & base).sum()),
        "recovery_rate": (
            extra_tp / max(residual_fraud.sum(), 1)
        ),
        "hard4_count": int(residual_hard.sum()),
        "hard4_recovered": recovered,
        "hard4_recovery_rate": (
            recovered / max(residual_hard.sum(), 1)
        ),
        "within_fpr_limit": result["fpr"] <= MAX_FPR
    })

    return result


# 4. 仅使用开发集搜索最优预算

def search_configs(df, y, amount, dev, hard4):
    base_scores = df["SOFT_BEST"].to_numpy(dtype=np.float64)

    normal_count = int((dev & (y == 0)).sum())

    total_budget = int(np.floor(normal_count * MAX_FPR))

    configs = []

    # 原始SOFT_BEST：无专家的基准方案
    baseline = {
        "model": "SOFT_BEST_ORIGINAL",
        "source": None,
        "stage1_target_fpr": MAX_FPR,
        "base_threshold": float(
            find_thresholds(
                y[dev], base_scores[dev]
            )["fpr1"]
        ),
        "expert_threshold": None
    }

    configs.append(baseline)

    for rate in STAGE1_RATES:
        stage1_budget = int(np.floor(normal_count * rate))

        base_threshold = budget_threshold(
            y[dev],
            base_scores[dev],
            stage1_budget
        )

        base_alert = base_scores >= base_threshold

        used_budget = int(
            (dev & (y == 0) & base_alert).sum()
        )

        remaining_budget = total_budget - used_budget

        residual_dev = dev & ~base_alert

        for name, source in EXPERTS.items():
            score = df[source].to_numpy(dtype=np.float64)

            expert_threshold = budget_threshold(
                y[residual_dev],
                score[residual_dev],
                remaining_budget
            )

            configs.append({
                "model": name,
                "source": source,
                "stage1_target_fpr": rate,
                "base_threshold": float(base_threshold),
                "expert_threshold": float(expert_threshold)
            })

    rows = []

    for config in configs:
        result = evaluate_config(
            df, y, amount, dev, hard4, config
        )

        assert result["fp"] <= total_budget

        rows.append(result)

    report = pd.DataFrame(rows)

    # 保存开发集全部搜索结果
    report = report.sort_values(
        ["recall", "fpr", "amount_recall"],
        ascending=[False, True, False]
    )

    report.to_csv(
        BASE / "cascade_dev_grid_search.csv",
        index=False
    )

    print("\n开发集总误报预算：", total_budget)
    print("候选方案数量：", len(configs))

    return configs, rows, report


# 5. 仅根据开发集选择方案

def ranking_key(result):
    return (
        result["recall"],
        -result["fpr"],
        result["amount_recall"]
    )


def select_configs(configs, rows):
    # 每个专家选择自己的最优预算
    selected = []

    for name in ["SOFT_BEST_ORIGINAL", *EXPERTS]:
        candidates = [
            i for i, row in enumerate(rows)
            if row["model"] == name
        ]

        best_index = max(
            candidates,
            key=lambda i: ranking_key(rows[i])
        )

        selected.append(best_index)

    best_index = max(
        selected,
        key=lambda i: ranking_key(rows[i])
    )

    baseline_index = 0

    # 保守选择：没有增加开发集正确识别数就保留原模型
    if rows[best_index]["tp"] <= rows[baseline_index]["tp"]:
        best_index = baseline_index

    best_config = configs[best_index]

    with open(
        BASE / "cascade_selected_config.json",
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            best_config, f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    print("\n开发集最终选择：")
    print(best_config)

    return selected, best_index


# 6. 在后半段验证集进行固定阈值评价

def evaluate_selected(
    df, y, amount, dev, check,
    hard4, configs, selected, best_index
):
    reports = []

    for index in selected:
        config = configs[index]

        for split, mask in [
            ("dev", dev),
            ("check", check)
        ]:
            result = evaluate_config(
                df, y, amount, mask, hard4, config
            )

            result["split"] = split
            result["selected_on_dev"] = index == best_index

            reports.append(result)

    report = pd.DataFrame(reports)

    report.to_csv(
        BASE / "cascade_selected_comparison.csv",
        index=False
    )

    columns = [
        "model", "stage1_target_fpr",
        "recall", "precision", "fpr", "f1",
        "amount_recall", "tp", "fp",
        "extra_tp", "extra_fp",
        "hard4_recovered", "selected_on_dev"
    ]

    for split in ["dev", "check"]:
        print("\n" + "=" * 110)
        print("各专家开发集最优预算方案：", split)

        part = report[report["split"] == split]

        print(
            part[columns].round(6).to_string(index=False)
        )

    return report


# 7. 主程序

def main():
    start = time.time()

    df, y, amount, dev, check, hard4 = load_data()

    configs, rows, dev_report = search_configs(
        df, y, amount, dev, hard4
    )

    print("\n开发集排名前15的预算方案：")
    print(
        dev_report[[
            "model",
            "stage1_target_fpr",
            "recall",
            "precision",
            "fpr",
            "amount_recall",
            "extra_tp",
            "extra_fp"
        ]].head(15).round(6).to_string(index=False)
    )

    selected, best_index = select_configs(
        configs, rows
    )

    report = evaluate_selected(
        df, y, amount, dev, check,
        hard4, configs, selected, best_index
    )

    baseline = report[
        (report["split"] == "check")
        & (report["model"] == "SOFT_BEST_ORIGINAL")
    ].iloc[0]

    best = report[
        (report["split"] == "check")
        & report["selected_on_dev"]
    ].iloc[0]

    print("\n" + "=" * 70)
    print("最终级联方案增量价值分析")
    print("开发集选定模型：", best["model"])
    print("后半段召回率变化：", best["recall"] - baseline["recall"])
    print("后半段误报率变化：", best["fpr"] - baseline["fpr"])
    print("新增正确识别净数量：", best["tp"] - baseline["tp"])
    print("新增误报净数量：", best["fp"] - baseline["fp"])
    print("困难欺诈恢复数量：", best["hard4_recovered"])
    print("金额召回率变化：",
          best["amount_recall"] - baseline["amount_recall"])
    print("是否满足1%误报约束：", best["within_fpr_limit"])

    print("\n本次没有重新训练模型")
    print("仅使用开发集搜索预算和阈值")
    print("后半段验证集仅用于固定方案评价")
    print("独立测试集未参与实验")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("两阶段级联优化全部完成")


if __name__ == "__main__":
    main()