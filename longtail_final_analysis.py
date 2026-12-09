import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from gnn_mlp_baseline import find_thresholds
from hard_expert_freeze import (
    budget_threshold, classification_metrics
)

BASE = Path(__file__).resolve().parent
MAX_FPR = 0.01

# 基础分类模型
BASE_MODELS = {
    "传统机器学习": [
        "LGB", "CAT_D", "SOFT_BEST"
    ],
    "图神经网络": [
        "MLP_B", "SAGE_E1", "HET_MEAN",
        "HET_T3_WINDOW", "HET_T5_WEIGHT"
    ],
    "生成式Transformer": [
        "TR_SELF", "TR_E1", "GEN_FREEZE",
        "GEN_FT", "GEN_FT_W3",
        "MULTI_MEAN", "MULTI_GATE"
    ],
    "深度特征增强": [
        "DEEP_RAW", "DEEP_CURRENT",
        "DEEP_HISTORY", "DEEP_COMBINED"
    ],
    "CARE-GNN": [
        "CARE_ALL", "CARE_RECENT", "CARE_SIM"
    ],
    "PC-GNN": [
        "PC_PICK", "PC_RECENT", "PC_SIM", "PC_CHOOSE"
    ]
}

# 专项专家模型
EXPERT_MODELS = {
    "困难样本专家": [
        "RANDOM_FREEZE", "HARD_FREEZE",
        "HARD_WEIGHT_FREEZE", "RANDOM_LORA",
        "HARD_LORA", "RANDOM_FT", "HARD_FT",
        "RANDOM_LGB", "HARD_LGB", "HARD_WEIGHT_LGB"
    ],
    "聚类与Focal Loss": [
        "HARD_BCE", "CLUSTER_BCE",
        "HARD_FOCAL", "CLUSTER_FOCAL"
    ],
    "监督对比学习": [
        "CL_BCE_CONTROL", "CL_SUPCON", "CL_MODE_SUPCON"
    ],
    "小样本深度增强": [
        "SMALL_RAW", "SMALL_DEEP"
    ]
}

FUSION_MODELS = [
    "FUSE_GNN", "FUSE_CONTROL", "ADAPT_SELECTED"
]


# 1. 合并所有历史预测结果
def load_scores():
    files = [
        "longtail_pc_val_scores.parquet",
        "hard_expert_lightgbm_val_scores.parquet",
        "hard_expert_adaptive_val_scores.parquet"
    ]

    df = pd.read_parquet(BASE / files[0])
    assert df.index.is_unique

    metadata = [
        "isFraud", "TransactionDT",
        "TransactionAmt", "fusion_split"
    ]

    for filename in files[1:]:
        other = pd.read_parquet(BASE / filename)

        assert other.index.is_unique
        assert len(other) == len(df)
        assert other.index.difference(df.index).empty

        other = other.loc[df.index]

        pd.testing.assert_frame_equal(
            df[metadata], other[metadata],
            check_dtype=False
        )

        new_cols = other.columns.difference(df.columns)
        df = pd.concat([df, other[new_cols]], axis=1)

    assert len(df) == 118108
    assert df["isFraud"].sum() == 4611

    print("历史预测结果合并完成")
    return df


# 2. 确定统一评价区间和基准阈值
def prepare(df):
    y = df["isFraud"].to_numpy()
    amount = df["TransactionAmt"].to_numpy()

    dev = (df["fusion_split"] == "development").to_numpy()
    check = (df["fusion_split"] == "check").to_numpy()

    assert np.all(dev ^ check)
    assert dev.sum() == check.sum() == 59054
    assert y[dev].sum() == 2550
    assert y[check].sum() == 2061
    assert df.loc[dev, "TransactionDT"].max() < \
           df.loc[check, "TransactionDT"].min()

    score = df["SOFT_BEST"].to_numpy(dtype=float)

    # 验证原始集成评分
    reconstructed = (
        0.6 * df["LGB"].to_numpy(dtype=float)
        + 0.4 * df["CAT_D"].to_numpy(dtype=float)
    )

    assert np.allclose(score, reconstructed, atol=1e-8, rtol=1e-6)

    original_threshold = float(
        find_thresholds(y[dev], score[dev])["fpr1"]
    )

    assert np.isclose(
        original_threshold,
        0.1434815000723551,
        atol=1e-10,
        rtol=0
    )

    original_alert = score >= original_threshold

    normal_count = int((dev & (y == 0)).sum())
    total_budget = int(np.floor(normal_count * MAX_FPR))

    base_threshold = budget_threshold(
        y[dev], score[dev],
        int(np.floor(normal_count * 0.008))
    )

    base_alert = score >= base_threshold

    remaining = total_budget - int(
        (dev & (y == 0) & base_alert).sum()
    )

    alerts = []
    for name in ["LGB", "CAT_D", "HET_T3_WINDOW", "TR_E1"]:
        s = df[name].to_numpy(dtype=float)
        t = find_thresholds(y[dev], s[dev])["fpr1"]
        alerts.append(s >= t)

    hard4 = (y == 1) & ~np.column_stack(alerts).any(axis=1)

    print("基准阈值：", original_threshold)
    print("开发集误报预算：", total_budget)
    print("专家剩余误报预算：", remaining)

    return {
        "y": y, "amount": amount,
        "dev": dev, "check": check,
        "original_alert": original_alert,
        "original_threshold": original_threshold,
        "base_alert": base_alert,
        "base_threshold": base_threshold,
        "remaining": remaining, "hard4": hard4
    }


# 3. 统一评价全部模型
def evaluate_all(df, data):
    y = data["y"]
    dev = data["dev"]
    base = data["base_alert"]
    original = data["original_alert"]

    residual_dev = dev & ~base
    reports = []

    def evaluate_model(name, family, decisions):
        score = df[name].to_numpy(dtype=float)
        assert np.isfinite(score).all()

        for decision in decisions:
            if decision == "standalone":
                threshold = find_thresholds(
                    y[dev], score[dev]
                )["fpr1"]
                pred = score >= threshold
            else:
                threshold = budget_threshold(
                    y[residual_dev], score[residual_dev],
                    data["remaining"]
                )
                pred = base | ((~base) & (score >= threshold))

            for split in ["dev", "check"]:
                mask = data[split]
                residual = mask & ~base

                result = classification_metrics(
                    y[mask], pred[mask], data["amount"][mask]
                )

                new = mask & pred & ~original
                lost = mask & ~pred & original

                result.update({
                    "model": name,
                    "family": family,
                    "decision": decision,
                    "split": split,
                    "threshold": float(threshold),
                    "score_ap": average_precision_score(
                        y[mask], score[mask]
                    ),
                    "score_auc": roc_auc_score(y[mask], score[mask]),
                    "residual_ap": average_precision_score(
                        y[residual], score[residual]
                    ),
                    "new_tp": int((new & (y == 1)).sum()),
                    "lost_tp": int((lost & (y == 1)).sum()),
                    "new_fp": int((new & (y == 0)).sum()),
                    "removed_fp": int((lost & (y == 0)).sum()),
                    "hard4_detected": int(
                        (mask & data["hard4"] & pred).sum()
                    ),
                    "within_fpr_limit": result["fpr"] <= MAX_FPR
                })

                result["net_tp"] = result["new_tp"] - result["lost_tp"]
                result["net_fp"] = result["new_fp"] - result["removed_fp"]

                if split == "dev":
                    assert result["fpr"] <= MAX_FPR + 1e-12

                reports.append(result)

    for family, models in BASE_MODELS.items():
        for name in models:
            evaluate_model(name, family, ["standalone", "cascade"])

    for family, models in EXPERT_MODELS.items():
        for name in models:
            evaluate_model(name, family, ["cascade"])

    for name in FUSION_MODELS:
        evaluate_model(name, "模型融合", ["standalone"])

    report = pd.DataFrame(reports)

    report.to_csv(BASE / "final_all_model_comparison.csv", index=False)
    print("评价方案数量：", len(report) // 2)

    return report


# 4. 汇总各研究路线最优候选
def summarize(report):
    dev = report[report["split"] == "dev"]

    selected = dev.sort_values(
        ["tp", "fp", "amount_recall"],
        ascending=[False, True, False]
    ).groupby(["family", "decision"]).head(1)

    keys = selected[["model", "family", "decision"]]

    comparison = report.merge(
        keys, on=["model", "family", "decision"]
    )

    comparison.to_csv(
        BASE / "final_family_comparison.csv", index=False
    )

    columns = [
        "family", "model", "decision",
        "score_ap", "recall", "precision", "fpr",
        "tp", "fp", "net_tp", "net_fp",
        "hard4_detected"
    ]

    for split in ["dev", "check"]:
        part = comparison[comparison["split"] == split]
        print("\n各研究路线代表模型：", split)
        print(part[columns].round(6).to_string(index=False))

    # 检查是否存在两个区间均改善的候选
    paired = report.pivot(
        index=["model", "decision"],
        columns="split",
        values=["net_tp", "net_fp", "fpr"]
    )

    eligible = paired[
        (paired[("net_tp", "dev")] > 0)
        & (paired[("net_tp", "check")] > 0)
        & (paired[("net_fp", "dev")] <= 0)
        & (paired[("net_fp", "check")] <= 0)
        & (paired[("fpr", "check")] <= MAX_FPR)
    ]

    eligible.to_csv(BASE / "final_robust_candidates.csv")

    print("\n两个验证区间均增加TP且不增加FP的方案：")
    print(eligible if len(eligible) else "没有符合条件的方案")

    # 后半段只作为开发期诊断，不再自动调整模型
    return eligible


# 5. 汇总第五阶段历史消融实验
def collect_ablations():
    files = {
        "抽样与焦点损失": "longtail_focal_ablation.csv",
        "监督对比学习": "longtail_contrastive_ablation.csv",
        "深度特征增强": "longtail_deep_ablation.csv",
        "CARE-GNN": "longtail_care_ablation.csv",
        "PC-GNN": "longtail_pc_ablation.csv"
    }

    parts = []

    for stage, filename in files.items():
        part = pd.read_csv(BASE / filename)
        part.insert(0, "stage", stage)
        parts.append(part)

    output = pd.concat(parts, ignore_index=True)

    output.to_csv(
        BASE / "final_longtail_ablation_summary.csv",
        index=False
    )

    print("\n第五阶段历史消融实验汇总完成")


# 6. 冻结最终候选模型
def freeze_candidate(df, data, report, eligible):
    selected = report[
        (report["model"] == "SOFT_BEST")
        & (report["decision"] == "standalone")
    ]

    print("\n最终拟冻结候选：SOFT_BEST")
    print(selected[[
        "split", "score_ap", "score_auc",
        "recall", "precision", "fpr", "f1",
        "tp", "fp", "fn", "tn", "amount_recall"
    ]].round(6).to_string(index=False))

    # 如果存在值得复核的候选，不自动更换模型
    if len(eligible):
        print("注意：存在其他稳健候选，需要冻结前复核")

    config = {
        "candidate": "SOFT_BEST",
        "decision": "standalone",
        "components": {"LGB": 0.6, "CAT_D": 0.4},
        "threshold": data["original_threshold"],
        "target_fpr": MAX_FPR,
        "threshold_source": "development",
        "selection_policy": "conservative_baseline",
        "check_used_for_diagnostics": True,
        "test_used": False,
        "status": (
            "candidate_review_required" if len(eligible)
            else "candidate_frozen"
        )
    }

    with open(
        BASE / "final_candidate_config.json",
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            config, f, indent=2,
            ensure_ascii=False, allow_nan=False
        )

    output = df[[
        "TransactionDT", "TransactionAmt",
        "isFraud", "fusion_split",
        "LGB", "CAT_D", "SOFT_BEST"
    ]].copy()

    output["final_alert"] = data["original_alert"]

    output.to_parquet(
        BASE / "final_candidate_val_scores.parquet"
    )


def main():
    start = time.time()

    df = load_scores()
    data = prepare(df)

    report = evaluate_all(df, data)
    eligible = summarize(report)

    collect_ablations()
    freeze_candidate(df, data, report, eligible)

    print("\n" + "=" * 70)
    print("第五阶段综合评价完成")
    print("未重新训练任何模型")
    print("未读取独立测试集")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()