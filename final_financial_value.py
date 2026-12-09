import json
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from final_history_replay import sha256_file

BASE = Path(__file__).resolve().parent
MODELS = ["LGB", "CAT_D", "SOFT_BEST"]

# 假设参数，金额单位与原始数据一致
RECOVERY_RATES = [0.25, 0.50, 0.75]
REVIEW_COSTS = [1, 5, 10]
FALSE_ALERT_COSTS = [0, 10, 20]


# 1. 加载并核对已冻结的测试结果
def load_data():
    manifest = json.loads(
        (BASE / "final_test_evaluation_manifest.json").read_text()
    )

    assert manifest["evaluation_completed"]
    assert manifest["model_retrained"] is False
    assert manifest["threshold_adjusted_on_test"] is False

    for name, expected in manifest["assets"].items():
        assert sha256_file(BASE / name) == expected, name

    df = pd.read_parquet(
        BASE / "final_test_evaluated_predictions.parquet"
    )

    assert len(df) == 118108
    assert df.index.is_unique
    assert df["isFraud"].sum() == 4064

    amount = df["TransactionAmt"].to_numpy(dtype=float)
    assert np.isfinite(amount).all()
    assert (amount >= 0).all()

    for name in MODELS:
        assert np.array_equal(
            df[name] >= manifest["thresholds"][name],
            df[f"{name}_alert"]
        )

    print("冻结预测资产检查：通过")

    return df


# 2. 统计各模型的交易金额覆盖能力
def amount_analysis(df):
    y = df["isFraud"].to_numpy()
    amount = df["TransactionAmt"].to_numpy(dtype=float)

    fraud_amount = amount[y == 1].sum()
    normal_amount = amount[y == 0].sum()

    assert fraud_amount > 0

    reports = []

    for name in MODELS:
        alert = df[f"{name}_alert"].to_numpy(dtype=bool)

        tp = alert & (y == 1)
        fp = alert & (y == 0)
        fn = ~alert & (y == 1)

        reports.append({
            "model": name,
            "tp": int(tp.sum()),
            "fp": int(fp.sum()),
            "fn": int(fn.sum()),
            "alert_count": int(alert.sum()),
            "total_fraud_amount": fraud_amount,
            "total_normal_amount": normal_amount,
            "detected_fraud_amount": amount[tp].sum(),
            "missed_fraud_amount": amount[fn].sum(),
            "false_alert_amount": amount[fp].sum(),
            "amount_recall": amount[tp].sum() / fraud_amount,
            "mean_detected_fraud_amount": amount[tp].mean(),
            "mean_missed_fraud_amount": amount[fn].mean()
        })

    report = pd.DataFrame(reports)

    report.to_csv(
        BASE / "final_financial_amount_report.csv",
        index=False
    )

    print("\n交易金额价值分析：")
    print(report.round(4).to_string(index=False))

    return report


# 3. 成本收益情景分析
def scenario_analysis(report):
    results = []

    scenarios = product(
        RECOVERY_RATES,
        REVIEW_COSTS,
        FALSE_ALERT_COSTS
    )

    for recovery, review_cost, false_cost in scenarios:
        for row in report.itertuples(index=False):

            avoided_loss = recovery * row.detected_fraud_amount
            review_total = review_cost * row.alert_count
            false_total = false_cost * row.fp
            total_cost = review_total + false_total

            net_value = avoided_loss - total_cost

            break_even = (
                total_cost / row.detected_fraud_amount
            )

            results.append({
                "model": row.model,
                "recovery_rate": recovery,
                "review_cost": review_cost,
                "false_alert_cost": false_cost,
                "avoided_loss": avoided_loss,
                "review_total": review_total,
                "false_alert_total": false_total,
                "total_cost": total_cost,
                "net_value": net_value,
                "break_even_recovery": break_even,
                "profitable": net_value > 0
            })

    result = pd.DataFrame(results)

    result.to_csv(
        BASE / "final_financial_scenarios.csv",
        index=False
    )

    # 基准假设情景
    central = result[
        (result["recovery_rate"] == 0.50)
        & (result["review_cost"] == 5)
        & (result["false_alert_cost"] == 10)
    ]

    print("\n基准假设情景：")
    print(central.round(4).to_string(index=False))

    return result


# 4. 集成模型的增量经济价值
def compare_ensemble(scenarios):
    keys = [
        "recovery_rate",
        "review_cost",
        "false_alert_cost"
    ]

    values = scenarios.pivot(
        index=keys,
        columns="model",
        values="net_value"
    ).reset_index()

    values["delta_vs_LGB"] = (
        values["SOFT_BEST"] - values["LGB"]
    )
    values["delta_vs_CAT_D"] = (
        values["SOFT_BEST"] - values["CAT_D"]
    )

    values["better_than_both"] = (
        (values["delta_vs_LGB"] > 0)
        & (values["delta_vs_CAT_D"] > 0)
    )

    values.to_csv(
        BASE / "final_financial_increment.csv",
        index=False
    )

    print("\n集成模型增量经济价值：")
    print(values.round(4).to_string(index=False))

    print("\n情景数量：", len(values))
    print("SOFT_BEST优于LightGBM的情景：",
          (values["delta_vs_LGB"] > 0).sum())
    print("SOFT_BEST优于CatBoost的情景：",
          (values["delta_vs_CAT_D"] > 0).sum())
    print("同时优于两个模型的情景：",
          values["better_than_both"].sum())


# 5. 主程序
def main():
    df = load_data()
    report = amount_analysis(df)
    scenarios = scenario_analysis(report)
    compare_ensemble(scenarios)

    print("\n" + "=" * 65)
    print("金融业务价值分析完成")
    print("成本收益分析属于假设情景模拟")
    print("没有修改模型权重")
    print("没有修改预测阈值")
    print("没有重新训练任何模型")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()