import json
from pathlib import Path

import numpy as np
import pandas as pd

from gnn_mlp_baseline import find_thresholds
from hard_expert_adaptive_fusion import (
    load_data, build_groups, build_hard4,
    fusion_score, evaluate
)

BASE = Path(__file__).resolve().parent


# 1. 专家训练策略消融实验

def expert_ablation():
    report = pd.read_csv(
        BASE / "hard_expert_lightgbm_comparison.csv"
    )

    pairs = [
        ("困难抽样_FREEZE", "RANDOM_FREEZE", "HARD_FREEZE"),
        ("困难抽样_LORA", "RANDOM_LORA", "HARD_LORA"),
        ("困难抽样_FT", "RANDOM_FT", "HARD_FT"),
        ("困难抽样_LGB", "RANDOM_LGB", "HARD_LGB"),
        ("困难加权_FREEZE", "HARD_FREEZE", "HARD_WEIGHT_FREEZE"),
        ("困难加权_LGB", "HARD_LGB", "HARD_WEIGHT_LGB"),
        ("LoRA微调", "HARD_FREEZE", "HARD_LORA"),
        ("全参数微调", "HARD_FREEZE", "HARD_FT"),
        ("专家架构", "HARD_FT", "HARD_LGB")
    ]

    results = []

    for split in ["dev", "check"]:
        part = report[report["split"] == split].set_index("model")

        for experiment, control, treatment in pairs:
            a = part.loc[control]
            b = part.loc[treatment]

            results.append({
                "experiment": experiment,
                "split": split,
                "control": control,
                "treatment": treatment,
                "delta_residual_ap": b["residual_ap"] - a["residual_ap"],
                "delta_tp": b["tp"] - a["tp"],
                "delta_fp": b["fp"] - a["fp"],
                "delta_recall": b["recall"] - a["recall"],
                "delta_fpr": b["fpr"] - a["fpr"],
                "delta_hard4": (
                    b["hard4_recovered"] - a["hard4_recovered"]
                ),
                "delta_amount_recall": (
                    b["amount_recall"] - a["amount_recall"]
                )
            })

    result = pd.DataFrame(results)

    result.to_csv(
        BASE / "ablation_expert_training.csv", index=False
    )

    print("\n专家训练策略消融实验：")
    print(result.round(6).to_string(index=False))


# 2. 复用已保存的排名归一化参考分布

def load_normalized(df):
    normalized = {}

    with np.load(BASE / "adaptive_rank_reference.npz") as ref:
        for name in [
            "SOFT_BEST",
            "HET_T3_WINDOW",
            "GEN_FT",
            "HARD_LGB"
        ]:
            normalized[name] = np.interp(
                df[name].to_numpy(dtype=np.float64),
                ref[f"{name}_values"],
                ref[f"{name}_ranks"]
            )

    return normalized


# 3. 构建匹配权重的消融方案

def build_ablation_configs(groups, selected):
    all_groups = sorted(set(groups))

    configs = [
        {
            "name": "BASELINE",
            "family": "baseline",
            "weights": {}
        },
        {
            "name": "RANK_ONLY",
            "family": "static",
            "weights": {}
        }
    ]

    # 原来选定的自适应融合配置
    assert selected["weights"] == {
        "cold_start": {"GEN_FT": 0.2}
    }

    configs.append({
        **selected,
        "name": "SELECTED_ADAPTIVE"
    })

    # 保持专家、权重一致，只移除门控
    configs.append({
        "name": "REMOVE_GATE",
        "family": "static",
        "weights": {
            g: {"GEN_FT": 0.2} for g in all_groups
        }
    })

    # 保持门控和权重一致，只替换专家
    for expert in ["HET_T3_WINDOW", "HARD_LGB"]:
        configs.append({
            "name": f"REPLACE_{expert}",
            "family": "adaptive",
            "weights": {
                "cold_start": {expert: 0.2}
            }
        })

    return configs


# 4. 融合组件消融实验

def fusion_ablation():
    df, y, amount, dev, check = load_data()

    groups = build_groups(df)
    hard4 = build_hard4(df, y, dev)
    normalized = load_normalized(df)

    saved = json.loads(
        (BASE / "adaptive_selected_config.json").read_text()
    )

    selected = saved["selected"]

    configs = build_ablation_configs(groups, selected)

    base_score = df["SOFT_BEST"].to_numpy(dtype=np.float64)

    base_threshold = find_thresholds(
        y[dev], base_score[dev]
    )["fpr1"]

    baseline_alert = base_score >= base_threshold

    previous = pd.read_parquet(
        BASE / "hard_expert_adaptive_val_scores.parquet"
    )

    assert previous.index.is_unique
    assert len(previous) == len(df)
    assert previous.index.difference(df.index).empty

    previous = previous.loc[df.index]

    reports = []
    group_reports = []

    for config in configs:
        name = config["name"]

        score = fusion_score(
            df, normalized, groups, config
        )

        # 阈值仍然只由开发集确定
        threshold = float(find_thresholds(
            y[dev], score[dev]
        )["fpr1"])

        # 验证上一节选定方案能否准确复现
        if name == "SELECTED_ADAPTIVE":
            assert np.allclose(
                score,
                previous["ADAPT_SELECTED"].to_numpy(),
                atol=1e-12,
                rtol=0
            )

            assert threshold == selected["threshold"]

        for split, mask in [
            ("dev", dev), ("check", check)
        ]:
            result = evaluate(
                y, amount, mask, score,
                threshold, baseline_alert, hard4
            )

            if split == "dev":
                assert result["fpr"] <= 0.01 + 1e-12

            result.update({
                "model": name,
                "split": split,
                "threshold": threshold,
                "net_tp": result["new_tp"] - result["lost_tp"],
                "net_fp": result["new_fp"] - result["removed_fp"]
            })

            reports.append(result)

            # 分群评价继续使用整体阈值
            for group in sorted(set(groups)):
                group_mask = mask & (groups == group)

                result = evaluate(
                    y, amount, group_mask, score,
                    threshold, baseline_alert, hard4
                )

                result.update({
                    "model": name,
                    "split": split,
                    "group": group,
                    "net_tp": result["new_tp"] - result["lost_tp"]
                })

                group_reports.append(result)

    report = pd.DataFrame(reports)
    group_report = pd.DataFrame(group_reports)

    report.to_csv(
        BASE / "ablation_fusion_components.csv", index=False
    )

    group_report.to_csv(
        BASE / "ablation_fusion_groups.csv", index=False
    )

    columns = [
        "model", "ap", "recall", "fpr",
        "tp", "fp", "new_tp", "lost_tp",
        "net_tp", "net_fp", "hard4_new"
    ]

    for split in ["dev", "check"]:
        print("\n融合组件消融实验：", split)
        print(
            report.loc[report["split"] == split, columns]
            .round(6).to_string(index=False)
        )

    print("\n自适应融合分群净增量：")

    part = group_report[
        group_report["model"] == "SELECTED_ADAPTIVE"
    ]

    print(part[[
        "split", "group", "recall", "fpr",
        "new_tp", "lost_tp", "net_tp"
    ]].round(6).to_string(index=False))


# 5. 汇总第四阶段主要实验

def summarize_stage():
    sources = [
        (
            "冻结专家",
            "hard_expert_freeze_comparison.csv",
            "model", "RANDOM_FREEZE"
        ),
        (
            "LoRA与全参数微调",
            "hard_expert_lora_comparison.csv",
            "model", "RANDOM_FT"
        ),
        (
            "LightGBM专家",
            "hard_expert_lightgbm_comparison.csv",
            "model", "HARD_LGB"
        ),
        (
            "级联优化",
            "cascade_selected_comparison.csv",
            "selected_on_dev", True
        ),
        (
            "自适应融合",
            "adaptive_selected_comparison.csv",
            "role", "selected"
        )
    ]

    results = []

    for stage, filename, key, value in sources:
        df = pd.read_csv(BASE / filename)

        if stage == "级联优化":
            mask = df[key].astype(str).str.lower() == "true"
        else:
            mask = df[key] == value

        selected = df[mask].copy()

        assert len(selected) == 2

        selected["stage"] = stage
        results.append(selected)

    output = pd.concat(results, ignore_index=True)

    output.to_csv(
        BASE / "hard_expert_stage_summary.csv", index=False
    )

    print("\n第四阶段代表性模型汇总：")

    print(output[[
        "stage", "model", "split",
        "recall", "precision", "fpr",
        "f1", "tp", "fp", "amount_recall"
    ]].round(6).to_string(index=False))


def main():
    expert_ablation()
    fusion_ablation()
    summarize_stage()

    print("\n" + "=" * 75)
    print("第四阶段消融实验完成")
    print("未训练任何新模型")
    print("所有阈值仅由开发集确定")
    print("独立测试集未参与实验")
    print("全部结果已保存")


if __name__ == "__main__":
    main()