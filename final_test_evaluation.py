import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

from final_history_replay import sha256_file
from hard_expert_freeze import classification_metrics

BASE = Path(__file__).resolve().parent
MODELS = ["LGB", "CAT_D", "SOFT_BEST"]


# 1. 检查冻结预测资产
def load_predictions():
    manifest = json.loads(
        (BASE / "final_test_prediction_manifest.json").read_text()
    )

    assert manifest["status"] == "test_predictions_frozen"
    assert manifest["prediction_completed"]
    assert manifest["test_labels_accessed"] is False
    assert manifest["model_retrained"] is False
    assert manifest["threshold_adjusted_on_test"] is False

    for name, expected in manifest["assets"].items():
        assert sha256_file(BASE / name) == expected, name

    pred = pd.read_parquet(
        BASE / "final_test_predictions.parquet"
    )

    assert len(pred) == 118108
    assert pred.index.is_unique
    assert "isFraud" not in pred.columns

    thresholds = manifest["thresholds"]

    assert thresholds["SOFT_BEST"] == 0.1434815000723551

    assert np.allclose(
        pred["SOFT_BEST"],
        0.6 * pred["LGB"] + 0.4 * pred["CAT_D"],
        atol=1e-12, rtol=0
    )

    for name in MODELS:
        assert np.isfinite(pred[name]).all()
        assert np.array_equal(
            pred[name] >= thresholds[name],
            pred[f"{name}_alert"]
        )

    assert np.array_equal(
        pred["SOFT_BEST_alert"], pred["final_alert"]
    )

    assert pred["final_alert"].sum() == 3258

    print("冻结预测资产检查：通过")
    print("融合权重及分类阈值检查：通过")
    print("历史预测结果未发生改变：通过")

    return pred, manifest


# 2. 正式读取独立测试集真实标签
def load_test_labels(pred):
    raw = pd.read_parquet(
        BASE / "test_split.parquet",
        columns=[
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "isFraud"
        ]
    ).set_index("TransactionID")

    assert raw.index.is_unique
    assert len(raw) == len(pred)
    assert raw.index.difference(pred.index).empty
    assert pred.index.difference(raw.index).empty

    raw = raw.loc[pred.index]

    for col in ["TransactionDT", "TransactionAmt"]:
        assert np.array_equal(raw[col], pred[col])

    assert raw["isFraud"].isin([0, 1]).all()
    assert raw["isFraud"].nunique() == 2

    output = pred.copy()
    output["isFraud"] = raw["isFraud"]

    print("\n独立测试集真实标签读取完成")
    print("测试交易数量：", len(output))
    print("真实欺诈数量：", output["isFraud"].sum())
    print("正常交易数量：", (output["isFraud"] == 0).sum())
    print("真实欺诈比例：", output["isFraud"].mean())
    print("交易ID及标签对齐：通过")

    return output


# 3. 统一评价函数
def evaluate(df, name, threshold, split):
    y = df["isFraud"].to_numpy()
    amount = df["TransactionAmt"].to_numpy()
    score = df[name].to_numpy()

    alert = score >= threshold

    result = classification_metrics(y, alert, amount)

    result.update({
        "model": name,
        "split": split,
        "threshold": threshold,
        "count": len(df),
        "fraud_count": int(y.sum()),
        "ap": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
        "accuracy": float((alert == y).mean()),
        "alert_count": int(alert.sum()),
        "alert_rate": float(alert.mean()),
        "within_fpr_limit": result["fpr"] <= 0.01
    })

    assert (
        result["tp"] + result["fp"]
        + result["tn"] + result["fn"]
    ) == len(df)

    return result


# 4. 开发集、验证集和测试集统一评价
def evaluate_all(test, thresholds):
    reference = pd.read_parquet(
        BASE / "final_candidate_val_scores.parquet"
    )

    splits = {
        "development": reference[
            reference["fusion_split"] == "development"
        ],
        "check": reference[
            reference["fusion_split"] == "check"
        ],
        "test": test
    }

    reports = []

    for split, df in splits.items():
        for name in MODELS:
            reports.append(
                evaluate(df, name, thresholds[name], split)
            )

    report = pd.DataFrame(reports)

    report.to_csv(
        BASE / "final_test_model_comparison.csv",
        index=False
    )

    columns = [
        "model", "ap", "roc_auc", "accuracy",
        "precision", "recall", "f1", "fpr",
        "tp", "fp", "fn", "tn",
        "amount_recall", "within_fpr_limit"
    ]

    print("\n" + "=" * 100)
    print("独立测试集最终成绩")
    print(
        report.loc[report["split"] == "test", columns]
        .round(6).to_string(index=False)
    )

    print("\nSOFT_BEST三阶段性能对比：")

    print(
        report.loc[
            report["model"] == "SOFT_BEST",
            ["split"] + columns[1:]
        ].round(6).to_string(index=False)
    )

    return report


# 5. 集成模型增量价值分析
def ensemble_analysis(test, report):
    y = test["isFraud"].to_numpy()
    soft = test["SOFT_BEST_alert"].to_numpy()

    metrics = report[
        report["split"] == "test"
    ].set_index("model")

    rows = []

    for name in ["LGB", "CAT_D"]:
        control = test[f"{name}_alert"].to_numpy()

        new = soft & ~control
        lost = control & ~soft

        a = metrics.loc[name]
        b = metrics.loc["SOFT_BEST"]

        rows.append({
            "control": name,
            "treatment": "SOFT_BEST",
            "delta_ap": b["ap"] - a["ap"],
            "delta_auc": b["roc_auc"] - a["roc_auc"],
            "delta_recall": b["recall"] - a["recall"],
            "delta_fpr": b["fpr"] - a["fpr"],
            "delta_f1": b["f1"] - a["f1"],
            "new_tp": int((new & (y == 1)).sum()),
            "lost_tp": int((lost & (y == 1)).sum()),
            "new_fp": int((new & (y == 0)).sum()),
            "removed_fp": int((lost & (y == 0)).sum()),
            "net_tp": int(b["tp"] - a["tp"]),
            "net_fp": int(b["fp"] - a["fp"]),
            "delta_amount_recall": (
                b["amount_recall"] - a["amount_recall"]
            )
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        BASE / "final_test_ensemble_analysis.csv",
        index=False
    )

    print("\n集成模型增量价值：")
    print(result.round(6).to_string(index=False))


# 6. 保存最终评价结果
def main():
    start = time.time()

    pred, manifest = load_predictions()
    test = load_test_labels(pred)

    report = evaluate_all(
        test, manifest["thresholds"]
    )

    ensemble_analysis(test, report)

    # 保存带真实标签的评价文件
    test.to_parquet(
        BASE / "final_test_evaluated_predictions.parquet"
    )

    final = report[
        (report["model"] == "SOFT_BEST")
        & (report["split"] == "test")
    ].iloc[0]

    assets = [
        "final_test_prediction_manifest.json",
        "final_test_predictions.parquet",
        "final_test_evaluated_predictions.parquet",
        "final_test_model_comparison.csv",
        "final_test_ensemble_analysis.csv",
        "final_test_evaluation.py"
    ]

    evaluation_manifest = {
        "candidate": "SOFT_BEST",
        "thresholds": manifest["thresholds"],
        "weights": manifest["weights"],
        "test_count": len(test),
        "test_labels_accessed": True,
        "evaluation_completed": True,
        "model_retrained": False,
        "threshold_adjusted_on_test": False,
        "test_metrics": json.loads(final.to_json()),
        "assets": {
            name: sha256_file(BASE / name)
            for name in assets
        }
    }

    (BASE / "final_test_evaluation_manifest.json").write_text(
        json.dumps(
            evaluation_manifest,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("独立测试集最终性能评价完成")
    print("最终模型：SOFT_BEST")
    print("AP：", round(final["ap"], 6))
    print("ROC-AUC：", round(final["roc_auc"], 6))
    print("Precision：", round(final["precision"], 6))
    print("Recall：", round(final["recall"], 6))
    print("F1：", round(final["f1"], 6))
    print("FPR：", round(final["fpr"], 6))
    print("金额召回率：", round(final["amount_recall"], 6))

    print("正确识别欺诈：", final["tp"])
    print("欺诈漏报：", final["fn"])
    print("正常交易误报：", final["fp"])
    print("正确识别正常：", final["tn"])

    print("满足1%误报率约束：", final["within_fpr_limit"])

    print("未重新训练任何模型")
    print("未根据测试结果修改阈值")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()