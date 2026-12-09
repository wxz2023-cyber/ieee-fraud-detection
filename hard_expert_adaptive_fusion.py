import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from gnn_mlp_baseline import find_thresholds
from hard_expert_freeze import classification_metrics

BASE = Path(__file__).resolve().parent

MAIN = "SOFT_BEST"

EXPERTS = [
    "HET_T3_WINDOW",
    "GEN_FT",
    "HARD_LGB"
]

GROUPS = [
    "cold_start",
    "long_tail",
    "medium",
    "head",
    "missing"
]

WEIGHTS = [0.025, 0.05, 0.10, 0.20]
MAX_FPR = 0.01


# 1. 加载数据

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

    for name in [MAIN, *EXPERTS]:
        scores = df[name].to_numpy(dtype=np.float64)
        assert np.isfinite(scores).all()
        assert ((scores >= 0) & (scores <= 1)).all()

    print("验证集数据加载完成")
    print("时间隔离检查：通过")

    return df, y, amount, dev, check


# 2. 根据可观测特征划分群体

def build_groups(df):
    assert df["E6_valid"].isin([True, False]).all()

    valid = df["E6_valid"].to_numpy(dtype=bool)
    support = df["E6_train_support"].to_numpy(dtype=np.float64)

    assert np.isfinite(support[valid]).all()
    assert (support[valid] >= 0).all()

    groups = np.full(len(df), "missing", dtype=object)

    groups[valid & (support == 0)] = "cold_start"
    groups[valid & (support >= 1) & (support < 5)] = "long_tail"
    groups[valid & (support >= 5) & (support < 20)] = "medium"
    groups[valid & (support >= 20)] = "head"

    assert np.isin(groups, GROUPS).all()

    report = pd.DataFrame({
        "group": groups,
        "split": df["fusion_split"].to_numpy(),
        "isFraud": df["isFraud"].to_numpy()
    }).groupby(["split", "group"]).agg(
        transaction_count=("isFraud", "size"),
        fraud_count=("isFraud", "sum")
    ).reset_index()

    report.to_csv(
        BASE / "adaptive_group_distribution.csv",
        index=False
    )

    print("\n群体分布：")
    print(report.to_string(index=False))

    return groups


# 3. 使用开发集进行排名归一化

def normalize_scores(df, dev):
    normalized = {}
    references = {}

    for name in [MAIN, *EXPERTS]:
        scores = df[name].to_numpy(dtype=np.float64)
        reference = np.sort(scores[dev])

        values, first, counts = np.unique(
            reference,
            return_index=True,
            return_counts=True
        )

        # 并列评分使用平均排名
        ranks = (
            first + (counts - 1) / 2
        ) / (len(reference) - 1)

        normalized[name] = np.interp(
            scores, values, ranks
        )

        references[f"{name}_values"] = values
        references[f"{name}_ranks"] = ranks

    np.savez(
        BASE / "adaptive_rank_reference.npz",
        **references
    )

    print("开发集排名归一化完成")

    return normalized


# 4. 定义静态与自适应融合候选

def build_configs():
    configs = [{
        "name": "SOFT_BEST_ORIGINAL",
        "family": "baseline",
        "weights": {}
    }]

    gates = {
        "all": GROUPS,
        "cold_start": ["cold_start"],
        "long_tail": ["long_tail"],
        "medium": ["medium"],
        "head": ["head"],
        "missing": ["missing"],
        "cold_long": ["cold_start", "long_tail"]
    }

    # 单专家静态融合和分群融合
    for expert in EXPERTS:
        for weight in WEIGHTS:
            for gate, active_groups in gates.items():

                configs.append({
                    "name": f"{expert}_{gate}_{weight}",
                    "family": (
                        "static" if gate == "all"
                        else "adaptive"
                    ),
                    "weights": {
                        g: {expert: weight}
                        for g in active_groups
                    }
                })

    # 三个专家的静态平均辅助融合
    for weight in WEIGHTS:
        configs.append({
            "name": f"STATIC_MULTI_{weight}",
            "family": "static",
            "weights": {
                g: {
                    name: weight / len(EXPERTS)
                    for name in EXPERTS
                }
                for g in GROUPS
            }
        })

    # 两种预先定义的多专家路由方式
    for weight in WEIGHTS:
        configs.append({
            "name": f"ROUTE_A_{weight}",
            "family": "adaptive",
            "weights": {
                "cold_start": {"GEN_FT": weight},
                "long_tail": {"HET_T3_WINDOW": weight},
                "head": {"HARD_LGB": weight}
            }
        })

        configs.append({
            "name": f"ROUTE_B_{weight}",
            "family": "adaptive",
            "weights": {
                "cold_start": {"HET_T3_WINDOW": weight},
                "long_tail": {"GEN_FT": weight},
                "head": {"HARD_LGB": weight}
            }
        })

    return configs


# 5. 根据群体动态生成融合评分

def fusion_score(df, normalized, groups, config):

    if config["family"] == "baseline":
        return df[MAIN].to_numpy(dtype=np.float64)

    score = normalized[MAIN].copy()

    for group, weights in config["weights"].items():
        mask = groups == group

        total = sum(weights.values())
        assert 0 <= total <= 1

        score[mask] = (
            (1 - total) * normalized[MAIN][mask]
        )

        for expert, weight in weights.items():
            score[mask] += (
                weight * normalized[expert][mask]
            )

    assert np.isfinite(score).all()

    return score


# 6. 定义四模型共同漏报欺诈

def build_hard4(df, y, dev):
    models = [
        "LGB", "CAT_D",
        "HET_T3_WINDOW", "TR_E1"
    ]

    alerts = []

    for name in models:
        scores = df[name].to_numpy(dtype=np.float64)

        threshold = find_thresholds(
            y[dev], scores[dev]
        )["fpr1"]

        alerts.append(scores >= threshold)

    return (y == 1) & ~np.column_stack(alerts).any(axis=1)


# 7. 统一评价指标

def evaluate(y, amount, mask, score, threshold,
             baseline_alert, hard4):

    pred = score >= threshold

    result = classification_metrics(
        y[mask], pred[mask], amount[mask]
    )

    new_alert = mask & pred & ~baseline_alert
    lost_alert = mask & ~pred & baseline_alert

    result.update({
        "ap": average_precision_score(y[mask], score[mask]),
        "new_tp": int((new_alert & (y == 1)).sum()),
        "lost_tp": int((lost_alert & (y == 1)).sum()),
        "new_fp": int((new_alert & (y == 0)).sum()),
        "removed_fp": int((lost_alert & (y == 0)).sum()),
        "hard4_new": int((hard4 & new_alert).sum()),
        "hard4_lost": int((hard4 & lost_alert).sum()),
        "within_fpr_limit": result["fpr"] <= MAX_FPR
    })

    return result


def ranking_key(row):
    return (
        row["tp"],
        -row["fp"],
        row["amount_recall"],
        row["ap"]
    )


# 8. 仅在开发集搜索最优融合方案

def search(df, y, amount, dev, groups,
           normalized, hard4, configs):

    baseline_score = df[MAIN].to_numpy(dtype=np.float64)

    baseline_threshold = find_thresholds(
        y[dev], baseline_score[dev]
    )["fpr1"]

    baseline_alert = baseline_score >= baseline_threshold

    results = []

    for config in configs:
        score = fusion_score(
            df, normalized, groups, config
        )

        threshold = float(find_thresholds(
            y[dev], score[dev]
        )["fpr1"])

        assert np.isfinite(threshold)

        result = evaluate(
            y, amount, dev, score,
            threshold, baseline_alert, hard4
        )

        assert result["fpr"] <= MAX_FPR + 1e-12

        result.update({
            "name": config["name"],
            "family": config["family"],
            "threshold": threshold
        })

        results.append(result)

    report = pd.DataFrame(results).sort_values(
        ["tp", "fp", "amount_recall", "ap"],
        ascending=[False, True, False, False]
    )

    report.to_csv(
        BASE / "adaptive_dev_grid_search.csv",
        index=False
    )

    print("\n开发集候选方案数量：", len(configs))
    print("\n开发集排名前15的方案：")

    print(report[[
        "name", "family", "recall",
        "precision", "fpr", "ap",
        "tp", "fp", "new_tp",
        "lost_tp", "hard4_new"
    ]].head(15).round(6).to_string(index=False))

    # 分别选出最优静态和自适应融合
    best_static = max(
        [r for r in results if r["family"] == "static"],
        key=ranking_key
    )

    best_adaptive = max(
        [r for r in results if r["family"] == "adaptive"],
        key=ranking_key
    )

    baseline = results[0]

    best = max(
        [baseline, best_static, best_adaptive],
        key=ranking_key
    )

    # 未增加开发集正确识别数量则保留原模型
    if best["tp"] <= baseline["tp"]:
        best = baseline

    return {
        "baseline": baseline,
        "best_static": best_static,
        "best_adaptive": best_adaptive,
        "selected": best
    }, baseline_alert


# 9. 在后半段验证集评价已选定方案

def evaluate_selected(df, y, amount, dev, check,
                      groups, normalized, hard4,
                      configs, selected, baseline_alert):

    config_map = {
        c["name"]: c for c in configs
    }

    reports = []
    group_reports = []
    saved_configs = {}
    output = df.copy()

    for role, item in selected.items():
        config = config_map[item["name"]]
        threshold = item["threshold"]

        score = fusion_score(
            df, normalized, groups, config
        )

        output[f"ADAPT_{role.upper()}"] = score

        saved_configs[role] = {
            **config,
            "threshold": threshold
        }

        for split, mask in [
            ("dev", dev),
            ("check", check)
        ]:
            result = evaluate(
                y, amount, mask, score,
                threshold, baseline_alert, hard4
            )

            result.update({
                "role": role,
                "model": item["name"],
                "split": split
            })

            reports.append(result)

            # 分群诊断，不用于重新选择权重
            for group in GROUPS:
                group_mask = mask & (groups == group)

                assert y[group_mask].sum() > 0
                assert (y[group_mask] == 0).sum() > 0

                result = evaluate(
                    y, amount, group_mask, score,
                    threshold, baseline_alert, hard4
                )

                result.update({
                    "role": role,
                    "model": item["name"],
                    "split": split,
                    "group": group
                })

                group_reports.append(result)

    report = pd.DataFrame(reports)

    report.to_csv(
        BASE / "adaptive_selected_comparison.csv",
        index=False
    )

    pd.DataFrame(group_reports).to_csv(
        BASE / "adaptive_group_comparison.csv",
        index=False
    )

    output.to_parquet(
        BASE / "hard_expert_adaptive_val_scores.parquet"
    )

    with open(
        BASE / "adaptive_selected_config.json",
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            saved_configs, f,
            indent=2, ensure_ascii=False,
            allow_nan=False
        )

    columns = [
        "role", "model", "ap",
        "recall", "precision", "fpr", "f1",
        "amount_recall", "tp", "fp",
        "new_tp", "lost_tp",
        "hard4_new", "hard4_lost"
    ]

    for split in ["dev", "check"]:
        print("\n" + "=" * 110)
        print("评价区间：", split)

        print(
            report.loc[report["split"] == split, columns]
            .round(6).to_string(index=False)
        )

    return report


# 10. 主程序

def main():
    start = time.time()

    df, y, amount, dev, check = load_data()

    groups = build_groups(df)
    normalized = normalize_scores(df, dev)
    hard4 = build_hard4(df, y, dev)

    configs = build_configs()

    selected, baseline_alert = search(
        df, y, amount, dev, groups,
        normalized, hard4, configs
    )

    report = evaluate_selected(
        df, y, amount, dev, check,
        groups, normalized, hard4,
        configs, selected, baseline_alert
    )

    base = report[
        (report["split"] == "check")
        & (report["role"] == "baseline")
    ].iloc[0]

    best = report[
        (report["split"] == "check")
        & (report["role"] == "selected")
    ].iloc[0]

    print("\n" + "=" * 75)
    print("自适应融合最终结果")

    print("最优静态融合：", selected["best_static"]["name"])
    print("最优自适应融合：", selected["best_adaptive"]["name"])
    print("开发集最终选定：", selected["selected"]["name"])

    print("召回率变化：", best["recall"] - base["recall"])
    print("AP变化：", best["ap"] - base["ap"])
    print("误报率变化：", best["fpr"] - base["fpr"])
    print("正确识别净变化：", best["tp"] - base["tp"])
    print("误报数量净变化：", best["fp"] - base["fp"])
    print("新增困难欺诈识别：", best["hard4_new"])
    print("金额召回率变化：",
          best["amount_recall"] - base["amount_recall"])

    print("\n仅使用开发集确定归一化参数及融合权重")
    print("后半段验证集仅用于固定方案评价")
    print("本次没有重新训练模型")
    print("独立测试集未参与实验")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("自适应融合实验全部完成")


if __name__ == "__main__":
    main()