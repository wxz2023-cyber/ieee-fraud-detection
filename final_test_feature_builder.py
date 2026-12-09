import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from final_history_replay import (
    sha256_file,
    load_history_functions,
    generate_history,
    compare_features,
    load_raw,
    load_saved_history
)

from final_model_replay import (
    load_models,
    load_source_function,
    build_features,
    AMOUNT_COLUMNS,
    HISTORY_COLUMNS
)

BASE = Path(__file__).resolve().parent


# 1. 检查已经冻结的模型与历史特征资产
def verify_assets():
    manifests = [
        "final_model_replay_manifest.json",
        "final_history_manifest.json"
    ]

    for filename in manifests:
        manifest = json.loads(
            (BASE / filename).read_text()
        )

        assert manifest["test_used"] is False

        for name, expected in manifest["assets"].items():
            assert sha256_file(BASE / name) == expected, name

    print("全部冻结资产SHA256检查：通过")


# 2. 加载测试集输入，不读取欺诈标签
def load_test(features):
    derived = set(AMOUNT_COLUMNS + HISTORY_COLUMNS)
    raw_columns = [c for c in features if c not in derived]

    assert len(raw_columns) == 432
    assert "isFraud" not in raw_columns
    assert "TransactionID" not in raw_columns

    test = pd.read_parquet(
        BASE / "test_split.parquet",
        columns=["TransactionID"] + raw_columns
    )

    assert len(test) == 118108
    assert test["TransactionID"].is_unique
    assert test["TransactionDT"].notna().all()
    assert "isFraud" not in test.columns

    print("独立测试集输入数量：", len(test))
    print("原始输入特征数量：", len(raw_columns))
    print("测试集欺诈标签未读取：通过")

    return test


# 3. 构建完整时间序列历史特征
def build_test_history(test):
    train = load_raw("train_split.parquet")
    val = load_raw("val_split.parquet")

    test_raw = test[[
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        "card1"
    ]].copy()

    assert len(train) == 354324
    assert len(val) == 118108
    assert len(test_raw) == 118108

    assert (
        train["TransactionDT"].max()
        < val["TransactionDT"].min()
    )

    assert (
        val["TransactionDT"].max()
        < test_raw["TransactionDT"].min()
    )

    print("\n训练集时间范围：",
          train["TransactionDT"].min(),
          train["TransactionDT"].max())

    print("验证集时间范围：",
          val["TransactionDT"].min(),
          val["TransactionDT"].max())

    print("测试集时间范围：",
          test_raw["TransactionDT"].min(),
          test_raw["TransactionDT"].max())

    combined = pd.concat(
        [train, val, test_raw],
        ignore_index=True
    )

    assert len(combined) == 590540
    assert combined["TransactionID"].is_unique
    assert "isFraud" not in combined.columns

    print("完整历史交易数量：", len(combined))
    print("三个数据集严格时间隔离：通过")

    build_entity, build_history = load_history_functions()

    history = generate_history(
        combined, build_entity, build_history
    )

    # 检查加入测试集之后，过去的特征是否改变
    reports = []

    for name, raw, filename in [
        ("训练集前缀检查", train,
         "final_replayed_train_history.parquet"),

        ("验证集前缀检查", val,
         "final_replayed_val_history.parquet")
    ]:
        report = compare_features(
            name,
            history.loc[raw["TransactionID"]],
            load_saved_history(filename)
        )

        assert report["exact_mismatch_count"].sum() == 0
        reports.append(report)

    # 进一步检查测试集内部的时间隔离
    sorted_times = np.sort(test_raw["TransactionDT"].to_numpy())
    cutoff = sorted_times[len(sorted_times) // 2]

    early_test = test_raw[
        test_raw["TransactionDT"] < cutoff
    ]

    assert 0 < len(early_test) < len(test_raw)

    prefix = pd.concat(
        [train, val, early_test],
        ignore_index=True
    )

    prefix_history = generate_history(
        prefix, build_entity, build_history
    )

    report = compare_features(
        "测试集内部前缀不变性",
        prefix_history.loc[early_test["TransactionID"]],
        history.loc[early_test["TransactionID"]]
    )

    assert report["exact_mismatch_count"].sum() == 0
    reports.append(report)

    pd.concat(reports, ignore_index=True).to_csv(
        BASE / "final_test_history_check.csv",
        index=False
    )

    result = history.loc[test["TransactionID"]].copy()

    assert result.shape == (118108, 8)

    result.to_parquet(
        BASE / "final_test_history_features.parquet"
    )

    print("\n测试集历史特征构建完成")
    print("历史特征维度：", result.shape)
    print("加入测试集后过去特征保持不变：通过")
    print("测试集内部前缀不变性：通过")

    return result


# 4. 构建两个模型的446维特征
def build_model_features(test, history, features):
    raw = test.set_index("TransactionID")

    for name, source in [
        ("lgb", "lightgbm_baseline_v10.py"),
        ("cat", "catboost_baseline.py")
    ]:
        amount_function = load_source_function(
            source, "build_amount_features"
        )

        x = build_features(
            raw, history, features, amount_function
        )

        assert x.shape == (118108, 446)
        assert list(x.columns) == features
        assert x.index.equals(raw.index)
        assert "isFraud" not in x.columns

        filename = f"final_test_{name}_features.parquet"

        x.to_parquet(BASE / filename)

        # 检查保存后的特征维度、顺序与内容
        restored = pd.read_parquet(BASE / filename)

        pd.testing.assert_frame_equal(
            x, restored,
            check_dtype=False,
            check_exact=True
        )

        print("\n模型：", name)
        print("特征矩阵维度：", x.shape)
        print("特征顺序检查：通过")
        print("保存及重新加载检查：通过")
        print("文件：", filename)


# 5. 主程序
def main():
    start = time.time()

    verify_assets()

    lgb_model, cat_model, features = load_models()

    assert len(features) == 446

    test = load_test(features)

    history = build_test_history(test)

    build_model_features(test, history, features)

    assets = [
        "final_test_history_features.parquet",
        "final_test_lgb_features.parquet",
        "final_test_cat_features.parquet",
        "final_test_history_check.csv",
        "final_test_feature_builder.py",
        "final_model_replay_manifest.json",
        "final_history_manifest.json"
    ]

    manifest = {
        "candidate": "SOFT_BEST",
        "test_count": len(test),
        "feature_count": len(features),
        "features": features,
        "test_time_min": int(test["TransactionDT"].min()),
        "test_time_max": int(test["TransactionDT"].max()),
        "history_verified": True,
        "feature_construction_completed": True,
        "categorical_encoding_completed": False,
        "test_features_accessed": True,
        "test_labels_accessed": False,
        "test_predictions_completed": False,
        "model_retrained": False,
        "assets": {
            name: sha256_file(BASE / name)
            for name in assets
        }
    }

    (BASE / "final_test_feature_manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("独立测试集特征构建完成")
    print("测试集样本数量：", len(test))
    print("LightGBM特征数量：446")
    print("CatBoost特征数量：446")
    print("历史特征时间隔离：通过")
    print("过去交易特征不变性：通过")
    print("未读取测试集欺诈标签")
    print("未进行测试集预测")
    print("未重新训练任何模型")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()