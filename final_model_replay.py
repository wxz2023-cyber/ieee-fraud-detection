import ast
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import catboost
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from hard_expert_freeze import classification_metrics

BASE = Path(__file__).resolve().parent
LGB_FILE = "lightgbm_V10_V9A_T2_model.txt"
CAT_FILE = "CAT_D_model.cbm"
SCORE_TOLERANCE = 1e-7

AMOUNT_COLUMNS = [
    "amt_log", "amt_bin", "amt_fraction",
    "amt_has_subcent", "amt_mod10", "amt_mod100"
]

HISTORY_COLUMNS = [
    "E1_entity_valid", "E1_hist_count",
    "E1_last_gap", "E1_count_1h",
    "E1_count_24h", "E1_amt_mean",
    "E1_amt_std", "E1_amt_ratio"
]


# 1. 文件指纹检查
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# 2. 从旧源码单独提取特征工程函数
def load_source_function(filename, function_name):
    path = BASE / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))

    namespace = {
        "np": np,
        "pd": pd,
        "numpy": np,
        "pandas": pd,
        "Path": Path
    }

    # 加载能够安全解析的常量
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue

            for target in node.targets:
                if isinstance(target, ast.Name):
                    namespace[target.id] = value

    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == function_name
    ]

    assert len(functions) == 1, function_name

    module = ast.Module(
        body=functions, type_ignores=[]
    )

    exec(
        compile(module, str(path), "exec"),
        namespace
    )

    return namespace[function_name]


# 3. 加载已经审计的模型
def load_models():
    manifest = json.loads(
        (BASE / "final_model_asset_manifest.json").read_text()
    )

    lgb_info = manifest["lightgbm"]

    cat_info = next(
        item for item in manifest["catboost_candidates"]
        if item["filename"] == CAT_FILE
    )

    assert sha256_file(BASE / LGB_FILE) == lgb_info["sha256"]
    assert sha256_file(BASE / CAT_FILE) == cat_info["sha256"]

    lightgbm_model = lgb.Booster(
        model_file=str(BASE / LGB_FILE)
    )

    catboost_model = CatBoostClassifier()
    catboost_model.load_model(str(BASE / CAT_FILE))

    features = lightgbm_model.feature_name()

    assert features == list(catboost_model.feature_names_)
    assert len(features) == 446
    assert lightgbm_model.num_trees() == 1500
    assert catboost_model.tree_count_ == 1500

    print("最终模型文件指纹：通过")
    print("模型特征顺序：通过")

    return lightgbm_model, catboost_model, features


# 4. 加载数据并统一交易ID索引
def read_indexed(filename):
    df = pd.read_parquet(BASE / filename)

    if "TransactionID" in df.columns:
        df = df.set_index("TransactionID")

    assert df.index.is_unique
    return df


# 5. 构建原始验证集特征
def build_features(raw, history, features, amount_function):
    work = raw.drop(columns=["isFraud"], errors="ignore").copy()

    # 直接复用原训练脚本的金额特征函数
    result = amount_function(work)

    if result is None:
        result = work

    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(raw)
    assert result.index.equals(raw.index)

    for col in AMOUNT_COLUMNS:
        assert col in result.columns, col
        work[col] = result[col]

    # 根据交易ID对齐历史行为特征
    assert raw.index.difference(history.index).empty
    history = history.loc[raw.index]

    for col in HISTORY_COLUMNS:
        work[col] = history[col]

    missing = set(features) - set(work.columns)
    assert not missing, missing

    work = work[features].copy()

    assert work.shape == (118108, 446)

    return work


# 6. LightGBM类别处理
def prepare_lgb(x, model, cat_columns):
    x = x.copy()

    # LightGBM模型保存了训练时的Pandas类别词表
    vocabularies = model.pandas_categorical

    assert vocabularies is not None

    # 按原始特征顺序排列类别字段
    cat_columns = [
        col for col in x.columns if col in cat_columns
    ]

    print("LightGBM保存的类别词表数量：", len(vocabularies))
    print("候选类别特征数量：", len(cat_columns))

    assert len(vocabularies) == len(cat_columns), (
        "LightGBM与CatBoost类别字段数量不同，"
        "需要进一步核对原始训练源码"
    )

    for col, vocab in zip(cat_columns, vocabularies):
        x[col] = pd.Categorical(x[col], categories=vocab)

        print(
            f"LGB类别字段 {col}: "
            f"词表大小={len(vocab)}, "
            f"缺失或未知={x[col].isna().sum()}"
        )

    return x


# 7. CatBoost类别处理
def prepare_cat(x, model):
    x = x.copy()

    encode_category = load_source_function(
        "catboost_baseline.py", "encode_category"
    )

    for index in model.get_cat_feature_indices():
        col = x.columns[index]

        x[col] = encode_category(x[col])

        assert x[col].notna().all(), col

    return x


# 8. 比较历史预测与真实模型推理
def compare_scores(name, actual, expected, threshold=None):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)

    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()

    gap = np.abs(actual - expected)

    result = {
        "model": name,
        "max_gap": float(gap.max()),
        "mean_gap": float(gap.mean()),
        "mismatch_count": int((gap > SCORE_TOLERANCE).sum())
    }

    if threshold is not None:
        result["alert_mismatch_count"] = int(
            ((actual >= threshold)
             != (expected >= threshold)).sum()
        )

    print("\n预测复现检查：", name)
    print(result)

    return result


# 9. 主程序
def main():
    start = time.time()

    config = json.loads(
        (BASE / "final_candidate_config.json").read_text()
    )

    assert config["candidate"] == "SOFT_BEST"
    assert config["status"] == "candidate_frozen"
    assert config["test_used"] is False

    threshold = float(config["threshold"])

    lgb_model, cat_model, features = load_models()

    reference = read_indexed(
        "final_candidate_val_scores.parquet"
    )

    raw = read_indexed("val_split.parquet")
    history = read_indexed("v9_val_history_features.parquet")

    assert raw.index.difference(reference.index).empty
    assert reference.index.difference(raw.index).empty

    raw = raw.loc[reference.index]

    for col in ["isFraud", "TransactionDT", "TransactionAmt"]:
        assert np.array_equal(raw[col], reference[col])

    # 分别复用两个模型原本的金额特征函数
    lgb_amount = load_source_function(
        "lightgbm_baseline_v10.py", "build_amount_features"
    )

    cat_amount = load_source_function(
        "catboost_baseline.py", "build_amount_features"
    )

    x_lgb = build_features(
        raw, history, features, lgb_amount
    )
    x_cat = build_features(
        raw, history, features, cat_amount
    )

    cat_columns = [
        features[i] for i in cat_model.get_cat_feature_indices()
    ]

    x_lgb = prepare_lgb(x_lgb, lgb_model, cat_columns)
    x_cat = prepare_cat(x_cat, cat_model)

    print("\nLightGBM输入维度：", x_lgb.shape)
    print("CatBoost输入维度：", x_cat.shape)

    # 真实模型推理
    lgb_score = lgb_model.predict(x_lgb, num_threads=10)

    cat_score = cat_model.predict_proba(
        x_cat, thread_count=10
    )[:, 1]

    soft_score = 0.6 * lgb_score + 0.4 * cat_score

    results = [
        compare_scores("LGB", lgb_score, reference["LGB"]),
        compare_scores("CAT_D", cat_score, reference["CAT_D"]),
        compare_scores(
            "SOFT_BEST", soft_score,
            reference["SOFT_BEST"], threshold
        )
    ]

    pd.DataFrame(results).to_csv(
        BASE / "final_replay_score_check.csv", index=False
    )

    # 所有检查通过后才允许继续
    assert all(r["mismatch_count"] == 0 for r in results), (
        "评分尚未完全复现，请检查原始特征预处理"
    )

    assert results[-1]["alert_mismatch_count"] == 0, (
        "固定阈值下存在分类差异"
    )

    prediction = soft_score >= threshold

    assert np.array_equal(
        prediction, reference["final_alert"].to_numpy()
    )

    y = reference["isFraud"].to_numpy()
    amount = reference["TransactionAmt"].to_numpy()

    reports = []

    for split in ["development", "check"]:
        mask = (reference["fusion_split"] == split).to_numpy()

        result = classification_metrics(
            y[mask], prediction[mask], amount[mask]
        )

        result.update({
            "split": split,
            "ap": average_precision_score(
                y[mask], soft_score[mask]
            ),
            "roc_auc": roc_auc_score(
                y[mask], soft_score[mask]
            )
        })

        reports.append(result)

    report = pd.DataFrame(reports)

    report.to_csv(
        BASE / "final_replay_metrics.csv", index=False
    )

    print("\n真实推理复现成绩：")
    print(report.round(6).to_string(index=False))

    output = reference[
        ["isFraud", "TransactionDT",
         "TransactionAmt", "fusion_split"]
    ].copy()

    output["LGB"] = lgb_score
    output["CAT_D"] = cat_score
    output["SOFT_BEST"] = soft_score
    output["final_alert"] = prediction

    output.to_parquet(
        BASE / "final_replayed_val_scores.parquet"
    )

    # 冻结已验证的推理资产
    assets = [
        LGB_FILE, CAT_FILE,
        "lightgbm_baseline_v10.py",
        "catboost_baseline.py",
        "final_model_replay.py",
        "final_candidate_config.json",
        "v9_train_history_features.parquet",
        "v9_val_history_features.parquet"
    ]

    manifest = {
        "candidate": "SOFT_BEST",
        "weights": {"LGB": 0.6, "CAT_D": 0.4},
        "threshold": threshold,
        "features": features,
        "feature_count": 446,
        "lgb_categorical_features": [
            c for c in features if c in cat_columns
        ],
        "catboost_categorical_features": cat_columns,
        "assets": {
            name: sha256_file(BASE / name) for name in assets
        },
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "lightgbm": lgb.__version__,
            "catboost": catboost.__version__
        },
        "score_checks": results,
        "validation_inference_replayed": True,
        "test_history_builder_verified": False,
        "test_used": False
    }

    (BASE / "final_model_replay_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("最终模型真实推理复现完成")
    print("全部交易分类结果一致：通过")
    print("模型文件及推理配置已记录")
    print("未重新训练任何模型")
    print("未读取独立测试集")
    print("总耗时：", round(time.time() - start, 2), "秒")


if __name__ == "__main__":
    main()