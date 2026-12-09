import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import Pool

from final_history_replay import sha256_file
from final_test_feature_builder import verify_assets
from final_model_replay import (
    load_models, prepare_lgb, prepare_cat,
    AMOUNT_COLUMNS, HISTORY_COLUMNS
)

BASE = Path(__file__).resolve().parent
SEED = 42
SAMPLE_PER_GROUP = 256


# 1. 加载并验证冻结的测试结果
def load_data():
    verify_assets()

    for filename in [
        "final_test_prediction_manifest.json",
        "final_test_evaluation_manifest.json"
    ]:
        manifest = json.loads(
            (BASE / filename).read_text()
        )
        for name, expected in manifest["assets"].items():
            assert sha256_file(BASE / name) == expected, name

    df = pd.read_parquet(
        BASE / "final_test_evaluated_predictions.parquet"
    )

    assert len(df) == 118108
    assert df.index.is_unique
    assert df["isFraud"].sum() == 4064

    y = df["isFraud"].to_numpy()
    alert = df["final_alert"].to_numpy(dtype=bool)

    df["group"] = np.select(
        [
            (y == 1) & alert,
            (y == 1) & ~alert,
            (y == 0) & alert
        ],
        ["TP", "FN", "FP"],
        default="TN"
    )

    print("冻结资产检查：通过")
    return df


# 2. 分层抽样
def sample_transactions(df):
    rng = np.random.default_rng(SEED)
    parts = []

    for group, part in df.groupby("group"):
        n = min(SAMPLE_PER_GROUP, len(part))

        ids = rng.choice(
            part.index.to_numpy(),
            size=n, replace=False
        )

        sampled = part.loc[ids].copy()
        sampled["population_weight"] = len(part) / n

        parts.append(sampled)

        print(
            group,
            "| 总体数量:", len(part),
            "| 抽样数量:", n
        )

    sample = pd.concat(parts).sort_index()

    assert sample.index.is_unique
    assert np.isclose(
        sample["population_weight"].sum(), len(df)
    )

    sample.to_parquet(
        BASE / "final_shap_sample.parquet"
    )

    return sample


# 3. 加载两个模型的输入特征
def load_features(sample, features):
    result = {}

    for name in ["lgb", "cat"]:
        x = pd.read_parquet(
            BASE / f"final_test_{name}_features.parquet"
        )

        assert x.index.is_unique
        assert list(x.columns) == features
        assert "isFraud" not in x.columns

        x = x.loc[sample.index].copy()

        for col in ["TransactionDT", "TransactionAmt"]:
            assert np.array_equal(x[col], sample[col])

        result[name] = x

    return result["lgb"], result["cat"]


# 4. 计算SHAP值并验证加性性质
def calculate_shap(lgb_model, cat_model, x_lgb, x_cat, sample):
    cat_columns = [
        x_cat.columns[i]
        for i in cat_model.get_cat_feature_indices()
    ]

    lgb_input = prepare_lgb(
        x_lgb, lgb_model, cat_columns
    )
    cat_input = prepare_cat(x_cat, cat_model)

    pool = Pool(
        cat_input,
        cat_features=cat_columns
    )

    print("\n开始计算LightGBM SHAP")
    lgb_values = lgb_model.predict(
        lgb_input,
        pred_contrib=True,
        num_threads=10
    )

    lgb_raw = lgb_model.predict(
        lgb_input, raw_score=True, num_threads=10
    )

    print("\n开始计算CatBoost SHAP")
    cat_values = cat_model.get_feature_importance(
        data=pool,
        type="ShapValues",
        thread_count=10
    )

    cat_raw = cat_model.predict(
        pool,
        prediction_type="RawFormulaVal",
        thread_count=10
    )

    probabilities = {
        "LGB": lgb_model.predict(
            lgb_input, num_threads=10
        ),
        "CAT_D": cat_model.predict_proba(
            pool, thread_count=10
        )[:, 1]
    }

    # 确认解释的确实是此前冻结的模型评分
    for name, score in probabilities.items():
        np.testing.assert_allclose(
            score, sample[name].to_numpy(),
            atol=1e-7, rtol=0
        )

    np.testing.assert_allclose(
        0.6 * probabilities["LGB"]
        + 0.4 * probabilities["CAT_D"],
        sample["SOFT_BEST"],
        atol=1e-7, rtol=0
    )

    result = {
        "LGB": (np.asarray(lgb_values), lgb_raw),
        "CAT_D": (np.asarray(cat_values), cat_raw)
    }

    for name, (values, raw) in result.items():
        assert values.shape == (len(sample), 447)
        assert np.isfinite(values).all()

        gap = np.abs(
            values.sum(axis=1)
            - np.asarray(raw).reshape(-1)
        ).max()

        assert gap < 1e-6, (name, gap)

        print(
            name,
            "| SHAP维度:", values.shape,
            "| 最大加性误差:", gap
        )

    print("原始预测评分复现：通过")
    print("SHAP加性性质检查：通过")

    return result


# 5. 特征所属类别
def feature_type(name):
    if name in AMOUNT_COLUMNS:
        return "金额衍生特征"
    if name in HISTORY_COLUMNS:
        return "E1历史特征"
    return "原始交易特征"


# 6. 全局特征重要性与分群分析
def analyze_importance(name, values, sample, features):
    phi = values[:, :-1]
    weights = sample["population_weight"].to_numpy()

    importance = np.average(
        np.abs(phi), axis=0, weights=weights
    )

    report = pd.DataFrame({
        "model": name,
        "feature": features,
        "feature_type": [feature_type(c) for c in features],
        "mean_abs_shap": importance
    })

    for group in ["TP", "FN", "FP", "TN"]:
        mask = (sample["group"] == group).to_numpy()

        report[f"{group}_mean_abs_shap"] = (
            np.abs(phi[mask]).mean(axis=0)
        )
        report[f"{group}_mean_signed_shap"] = (
            phi[mask].mean(axis=0)
        )

    report = report.sort_values(
        "mean_abs_shap", ascending=False
    )

    report["rank"] = np.arange(1, len(report) + 1)

    report.to_csv(
        BASE / f"final_shap_{name}_importance.csv",
        index=False
    )

    print(f"\n{name} 全局SHAP Top20：")
    print(
        report[[
            "rank", "feature",
            "feature_type", "mean_abs_shap"
        ]].head(20).round(6).to_string(index=False)
    )

    group_report = report.groupby("feature_type").agg(
        feature_count=("feature", "size"),
        total_abs_shap=("mean_abs_shap", "sum"),
        per_feature_abs_shap=("mean_abs_shap", "mean")
    )

    group_report["contribution_share"] = (
        group_report["total_abs_shap"]
        / group_report["total_abs_shap"].sum()
    )

    group_report["model"] = name

    print(f"\n{name} 特征类别贡献：")
    print(group_report.round(6).to_string())

    print(f"\n{name} 14维自主构建特征：")
    print(
        report[
            report["feature_type"] != "原始交易特征"
        ][[
            "rank", "feature", "mean_abs_shap",
            "TP_mean_signed_shap",
            "FN_mean_signed_shap",
            "FP_mean_signed_shap"
        ]].round(6).to_string(index=False)
    )

    return group_report.reset_index()


# 7. 单笔交易案例解释
def explain_cases(name, values, sample, features, raw):
    rows = []

    for group in ["TP", "FN", "FP", "TN"]:
        part = sample[sample["group"] == group]

        # 选择组内评分接近中位数的交易
        median = part["SOFT_BEST"].median()

        transaction_id = (
            part["SOFT_BEST"] - median
        ).abs().idxmin()

        index = sample.index.get_loc(transaction_id)
        phi = values[index, :-1]

        top = np.argsort(-np.abs(phi))[:10]

        for j in top:
            rows.append({
                "model": name,
                "group": group,
                "TransactionID": transaction_id,
                "isFraud": sample.loc[transaction_id, "isFraud"],
                "soft_score": sample.loc[transaction_id, "SOFT_BEST"],
                "component_score": sample.loc[transaction_id, name],
                "feature": features[j],
                "feature_value": str(
                    raw.loc[transaction_id, features[j]]
                ),
                "shap_value": phi[j],
                "base_value": values[index, -1],
                "other_features_shap": phi.sum() - phi[top].sum(),
                "raw_score": values[index].sum()
            })

    report = pd.DataFrame(rows)

    report.to_csv(
        BASE / f"final_shap_{name}_cases.csv",
        index=False
    )

    print(f"\n{name} 典型交易案例：")
    print(
        report[[
            "group", "TransactionID",
            "soft_score", "feature",
            "feature_value", "shap_value"
        ]].round(6).to_string(index=False)
    )


# 8. 主程序
def main():
    start = time.time()

    df = load_data()
    sample = sample_transactions(df)

    lgb_model, cat_model, features = load_models()
    x_lgb, x_cat = load_features(sample, features)

    results = calculate_shap(
        lgb_model, cat_model,
        x_lgb, x_cat, sample
    )

    summaries = []

    for name, (values, _) in results.items():
        summary = analyze_importance(
            name, values, sample, features
        )
        summaries.append(summary)

        raw = x_lgb if name == "LGB" else x_cat

        explain_cases(
            name, values, sample, features, raw
        )

        # 保存完整SHAP矩阵
        output = pd.DataFrame(
            values[:, :-1],
            index=sample.index,
            columns=features
        )
        output["base_value"] = values[:, -1]

        output.to_parquet(
            BASE / f"final_shap_{name}_values.parquet"
        )

    summary = pd.concat(summaries, ignore_index=True)

    summary.to_csv(
        BASE / "final_shap_feature_group_report.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("SHAP模型可解释性分析完成")
    print("解释交易数量：", len(sample))
    print("每个模型解释特征数量：", len(features))
    print("分层总体加权：通过")
    print("SHAP加性检查：通过")
    print("未重新训练任何模型")
    print("未修改模型阈值")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()