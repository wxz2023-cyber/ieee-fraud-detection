import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from final_history_replay import sha256_file
from final_test_feature_builder import verify_assets
from final_model_replay import (
    load_models, prepare_lgb, prepare_cat
)
from gnn_mlp_baseline import find_thresholds

BASE = Path(__file__).resolve().parent


# 1. 检查所有冻结资产
def verify_test_features():
    verify_assets()

    manifest = json.loads(
        (BASE / "final_test_feature_manifest.json").read_text()
    )

    assert manifest["feature_construction_completed"]
    assert manifest["history_verified"]
    assert manifest["test_labels_accessed"] is False
    assert manifest["test_count"] == 118108
    assert manifest["feature_count"] == 446

    for name, expected in manifest["assets"].items():
        assert sha256_file(BASE / name) == expected, name

    print("测试集特征资产指纹检查：通过")

    return manifest


# 2. 加载已经构建好的测试特征
def load_features(features):
    x_lgb = pd.read_parquet(
        BASE / "final_test_lgb_features.parquet"
    )

    x_cat = pd.read_parquet(
        BASE / "final_test_cat_features.parquet"
    )

    for x in [x_lgb, x_cat]:
        assert x.shape == (118108, 446)
        assert x.index.is_unique
        assert list(x.columns) == features
        assert "isFraud" not in x.columns

    assert x_lgb.index.equals(x_cat.index)

    for col in ["TransactionDT", "TransactionAmt"]:
        assert np.array_equal(
            x_lgb[col], x_cat[col]
        )

    print("LightGBM输入维度：", x_lgb.shape)
    print("CatBoost输入维度：", x_cat.shape)
    print("测试交易ID及特征顺序检查：通过")

    return x_lgb, x_cat


# 3. 冻结单模型对照阈值
def load_thresholds():
    config = json.loads(
        (BASE / "final_candidate_config.json").read_text()
    )

    assert config["status"] == "candidate_frozen"
    assert config["components"] == {"LGB": 0.6, "CAT_D": 0.4}
    assert config["test_used"] is False

    reference = pd.read_parquet(
        BASE / "final_candidate_val_scores.parquet"
    )

    dev = reference[
        reference["fusion_split"] == "development"
    ]

    assert len(dev) == 59054
    assert dev["isFraud"].sum() == 2550

    y = dev["isFraud"].to_numpy()

    thresholds = {
        name: float(find_thresholds(
            y, dev[name].to_numpy()
        )["fpr1"])
        for name in ["LGB", "CAT_D"]
    }

    thresholds["SOFT_BEST"] = float(config["threshold"])

    print("\n冻结分类阈值：")

    for name, threshold in thresholds.items():
        print(name, ":", threshold)

    return thresholds


# 4. 执行真实模型预测
def predict_test(lgb_model, cat_model, x_lgb, x_cat):
    cat_columns = [
        x_cat.columns[i]
        for i in cat_model.get_cat_feature_indices()
    ]

    # 复用已经通过验证集复现的预处理函数
    x_lgb = prepare_lgb(
        x_lgb, lgb_model, cat_columns
    )

    x_cat = prepare_cat(x_cat, cat_model)

    print("\n开始LightGBM独立测试集预测")
    start = time.time()

    lgb_score = lgb_model.predict(
        x_lgb, num_threads=10
    )

    print("LightGBM预测耗时：",
          round(time.time() - start, 3), "秒")

    print("\n开始CatBoost独立测试集预测")
    start = time.time()

    cat_score = cat_model.predict_proba(
        x_cat, thread_count=10
    )[:, 1]

    print("CatBoost预测耗时：",
          round(time.time() - start, 3), "秒")

    soft_score = 0.6 * lgb_score + 0.4 * cat_score

    scores = {
        "LGB": lgb_score,
        "CAT_D": cat_score,
        "SOFT_BEST": soft_score
    }

    for name, score in scores.items():
        assert score.shape == (118108,)
        assert np.isfinite(score).all()
        assert ((score >= 0) & (score <= 1)).all(), name

    print("全部模型评分有效性检查：通过")

    return scores


# 5. 保存预测结果
def save_predictions(metadata, scores, thresholds):
    output = metadata.copy()
    summary = []

    for name, score in scores.items():
        threshold = thresholds[name]
        alert = score >= threshold

        output[name] = score
        output[f"{name}_alert"] = alert

        summary.append({
            "model": name,
            "threshold": threshold,
            "transaction_count": len(score),
            "alert_count": int(alert.sum()),
            "non_alert_count": int((~alert).sum()),
            "alert_rate": float(alert.mean()),
            "score_min": float(score.min()),
            "score_max": float(score.max()),
            "score_mean": float(score.mean())
        })

    output["final_alert"] = output["SOFT_BEST_alert"]

    assert output.index.is_unique
    assert "isFraud" not in output.columns

    path = BASE / "final_test_predictions.parquet"
    output.to_parquet(path)

    restored = pd.read_parquet(path)

    pd.testing.assert_frame_equal(
        output, restored, check_exact=True
    )

    report = pd.DataFrame(summary)

    report.to_csv(
        BASE / "final_test_prediction_summary.csv",
        index=False
    )

    print("\n独立测试集预测汇总：")
    print(report.round(6).to_string(index=False))

    print("\nSOFT_BEST前10笔预测记录：")

    print(output[[
        "LGB", "CAT_D", "SOFT_BEST", "final_alert"
    ]].head(10).round(6).to_string())

    print("预测保存与重新加载检查：通过")

    return output


# 6. 冻结独立测试预测结果
def freeze_predictions(output, thresholds):
    assets = [
        "lightgbm_V10_V9A_T2_model.txt",
        "CAT_D_model.cbm",
        "final_candidate_config.json",
        "final_candidate_val_scores.parquet",
        "final_model_replay_manifest.json",
        "final_test_feature_manifest.json",
        "final_test_lgb_features.parquet",
        "final_test_cat_features.parquet",
        "final_test_predictions.parquet",
        "final_test_prediction_summary.csv",
        "final_test_prediction.py"
    ]

    manifest = {
        "candidate": "SOFT_BEST",
        "weights": {"LGB": 0.6, "CAT_D": 0.4},
        "thresholds": thresholds,
        "threshold_source": "development",
        "test_count": len(output),
        "alert_count": int(output["final_alert"].sum()),
        "prediction_completed": True,
        "test_labels_accessed": False,
        "model_retrained": False,
        "threshold_adjusted_on_test": False,
        "status": "test_predictions_frozen",
        "assets": {
            name: sha256_file(BASE / name)
            for name in assets
        }
    }

    (BASE / "final_test_prediction_manifest.json").write_text(
        json.dumps(
            manifest, indent=2,
            ensure_ascii=False, allow_nan=False
        ),
        encoding="utf-8"
    )

    print("独立测试预测结果已记录并冻结")


# 7. 主程序
def main():
    start = time.time()

    manifest = verify_test_features()

    lgb_model, cat_model, features = load_models()

    assert features == manifest["features"]

    thresholds = load_thresholds()

    x_lgb, x_cat = load_features(features)

    metadata = x_lgb[[
        "TransactionDT", "TransactionAmt"
    ]].copy()

    scores = predict_test(
        lgb_model, cat_model, x_lgb, x_cat
    )

    output = save_predictions(
        metadata, scores, thresholds
    )

    freeze_predictions(output, thresholds)

    print("\n" + "=" * 70)
    print("独立测试集预测完成")
    print("测试交易数量：", len(output))
    print("风险预警数量：", output["final_alert"].sum())
    print("未触发预警数量：", (~output["final_alert"]).sum())
    print("未读取测试集欺诈标签")
    print("未重新训练任何模型")
    print("未根据测试集调整阈值")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()