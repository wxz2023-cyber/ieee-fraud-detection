import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from catboost import CatBoostClassifier
from gnn_mlp_baseline import evaluate, find_thresholds

BASE_DIR = Path(__file__).resolve().parent
SEED = 42
THREADS = 10
MAX_FPR = 0.01

# 原始数据中的类别特征
KNOWN_CATS = [
    "ProductCD", "card1", "card2", "card3",
    "card4", "card5", "card6", "addr1", "addr2",
    "P_emaildomain", "R_emaildomain",
    "DeviceType", "DeviceInfo",
    *[f"M{i}" for i in range(1, 10)],
    *[f"id_{i}" for i in [
        12, 15, 16, 23, 27, 28, 29, 30,
        31, 33, 34, 35, 36, 37, 38
    ]]
]


# ==================================================
# 1. 只加载原始训练集
# ==================================================

def load_data():
    df = pd.read_parquet(BASE_DIR / "train_split.parquet")

    df = df.sort_values(
        ["TransactionDT", "TransactionID"]
    ).reset_index(drop=True)

    assert len(df) == 354324
    assert df["TransactionID"].is_unique
    assert df["isFraud"].sum() == 11988
    assert df["isFraud"].isin([0, 1]).all()
    assert df["TransactionDT"].is_monotonic_increasing

    features = [
        c for c in df.columns
        if c not in ["TransactionID", "isFraud"]
    ]

    assert len(features) == 432

    cat_cols = [
        c for c in features
        if c in KNOWN_CATS
        or not pd.api.types.is_numeric_dtype(df[c])
    ]

    num_cols = [c for c in features if c not in cat_cols]

    # 以下只是逐行转换，不计算全局统计量
    numeric = df[num_cols].astype(np.float32)
    numeric = numeric.replace([np.inf, -np.inf], np.nan)

    categorical = pd.DataFrame({
        c: ("v:" + df[c].astype("string"))
        .fillna("__MISSING__")
        .astype(object)
        for c in cat_cols
    })

    print("训练集数量：", len(df))
    print("欺诈样本数量：", df["isFraud"].sum())
    print("原始特征数量：", len(features))
    print("数值特征数量：", len(num_cols))
    print("类别特征数量：", len(cat_cols))
    print("未读取验证集及测试集")

    return df, numeric, categorical, cat_cols


# ==================================================
# 2. 建立三个严格时间折
# ==================================================

def build_folds(df):
    times = df["TransactionDT"].to_numpy()
    n = len(df)

    def boundary(ratio):
        if ratio >= 1:
            return n

        position = int(n * ratio)

        return int(np.searchsorted(
            times, times[position], side="left"
        ))

    folds = []

    for fold, ratios in enumerate([
        (0.30, 0.40, 0.60),
        (0.50, 0.60, 0.80),
        (0.70, 0.80, 1.00)
    ], start=1):

        a, b, c = map(boundary, ratios)

        assert 0 < a < b < c <= n
        assert times[a - 1] < times[a]
        assert times[b - 1] < times[b]

        folds.append({
            "fold": fold,
            "fit_start": 0,
            "fit_end": a,
            "cal_start": a,
            "cal_end": b,
            "oof_start": b,
            "oof_end": c,
            "fit_count": a,
            "cal_count": b - a,
            "oof_count": c - b,
            "fit_fraud": int(df.iloc[:a]["isFraud"].sum()),
            "cal_fraud": int(df.iloc[a:b]["isFraud"].sum()),
            "oof_fraud": int(df.iloc[b:c]["isFraud"].sum()),
            "fit_time_max": int(times[a - 1]),
            "cal_time_min": int(times[a]),
            "cal_time_max": int(times[b - 1]),
            "oof_time_min": int(times[b]),
            "oof_time_max": int(times[c - 1])
        })

    assert folds[0]["oof_end"] == folds[1]["oof_start"]
    assert folds[1]["oof_end"] == folds[2]["oof_start"]

    report = pd.DataFrame(folds)
    report.to_csv(BASE_DIR / "hard_oof_fold_plan.csv", index=False)

    with open(BASE_DIR / "hard_oof_fold_plan.json", "w") as f:
        json.dump(folds, f, indent=2)

    # 保存每笔交易的折外归属
    assignment = df[
        ["TransactionID", "TransactionDT"]
    ].copy()

    assignment["oof_fold"] = -1

    for fold in folds:
        assignment.loc[
            fold["oof_start"]:fold["oof_end"] - 1,
            "oof_fold"
        ] = fold["fold"]

    assignment.to_parquet(
        BASE_DIR / "hard_oof_assignment.parquet",
        index=False
    )

    print("\n时序折划分：")
    print(report.to_string(index=False))
    print("严格时间隔离检查：通过")

    return folds


# ==================================================
# 3. 每一折独立构建输入特征
# ==================================================

def build_features(numeric, categorical, fold, model_type):
    a = fold["fit_end"]
    b = fold["cal_end"]
    c = fold["oof_end"]

    slices = [slice(0, a), slice(a, b), slice(b, c)]
    outputs = []

    if model_type == "LGB":
        # 类别词表只允许从本折训练区间构建
        vocabularies = {
            col: pd.unique(categorical[col].iloc[:a])
            for col in categorical.columns
        }

    for part in slices:
        num = numeric.iloc[part]

        if model_type == "LGB":
            cat = pd.DataFrame({
                col: pd.Categorical(
                    categorical[col].iloc[part],
                    categories=vocabularies[col]
                )
                for col in categorical.columns
            }, index=num.index)

        else:
            # CatBoost内部处理类别特征
            cat = categorical.iloc[part]

        outputs.append(pd.concat([num, cat], axis=1))

    return outputs


# ==================================================
# 4. 定义两个折外预测模型
# ==================================================

def build_model(name, cat_device):
    if name == "LGB":
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=800,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=SEED,
            n_jobs=THREADS,
            verbosity=-1
        )

    return CatBoostClassifier(
        iterations=800,
        learning_rate=0.05,
        depth=7,
        l2_leaf_reg=5,
        loss_function="Logloss",
        random_seed=SEED,
        thread_count=THREADS,
        task_type=cat_device,
        allow_writing_files=False,
        verbose=False
    )


# ==================================================
# 5. 训练一折并生成折外预测
# ==================================================

def run_fold(df, numeric, categorical, cat_cols,
             fold, cat_device):

    fold_id = fold["fold"]

    a = fold["fit_end"]
    b = fold["cal_end"]
    c = fold["oof_end"]

    y = df["isFraud"].to_numpy(dtype=np.int64)
    amount = df["TransactionAmt"].to_numpy(dtype=np.float64)

    y_train = y[:a]
    y_cal = y[a:b]
    y_oof = y[b:c]

    for labels in [y_train, y_cal, y_oof]:
        assert len(np.unique(labels)) == 2

    output = df.iloc[b:c][[
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        "isFraud"
    ]].copy().set_index("TransactionID")

    output["fold"] = fold_id
    reports = []

    for name in ["LGB", "CAT"]:
        start = time.time()

        print("\n" + "=" * 65)
        print("当前时间折：", fold_id)
        print("当前模型：", name)
        print("训练数量：", len(y_train))
        print("阈值校准数量：", len(y_cal))
        print("折外预测数量：", len(y_oof))

        x_train, x_cal, x_oof = build_features(
            numeric, categorical, fold, name
        )

        model = build_model(name, cat_device)

        if name == "LGB":
            model.fit(
                x_train, y_train,
                categorical_feature=cat_cols
            )
        else:
            model.fit(
                x_train, y_train,
                cat_features=cat_cols
            )

        # 模型未使用校准集或OOF区间进行训练
        cal_scores = model.predict_proba(x_cal)[:, 1]

        assert np.isfinite(cal_scores).all()

        # 只使用校准集确定分类阈值
        threshold = find_thresholds(
            y_cal, cal_scores
        )["fpr1"]

        cal_alerts = cal_scores >= threshold
        cal_fpr = cal_alerts[y_cal == 0].mean()

        assert cal_fpr <= MAX_FPR + 1e-12

        # 正式预测未来的折外样本
        oof_scores = model.predict_proba(x_oof)[:, 1]

        assert np.isfinite(oof_scores).all()
        assert ((oof_scores >= 0) & (oof_scores <= 1)).all()

        oof_alerts = oof_scores >= threshold

        output[f"OOF_{name}_RAW"] = oof_scores
        output[f"threshold_{name}"] = threshold
        output[f"alert_{name}"] = oof_alerts

        for split, labels, scores, amounts in [
            ("calibration", y_cal, cal_scores, amount[a:b]),
            ("oof", y_oof, oof_scores, amount[b:c])
        ]:
            result = evaluate(labels, scores, amounts, threshold)

            result.update({
                "fold": fold_id,
                "model": f"OOF_{name}_RAW",
                "split": split,
                "transaction_count": len(labels),
                "fraud_count": int(labels.sum()),
                "train_seconds": time.time() - start
            })

            reports.append(result)

        result = reports[-1]

        print("校准集阈值：", threshold)
        print("校准集FPR：", cal_fpr)
        print("OOF AP：", result["ap"])
        print("OOF Recall：", result["recall"])
        print("OOF FPR：", result["fpr"])
        print("耗时：", round(time.time() - start, 2))

        # 保存各折模型，避免后续重复训练
        if name == "LGB":
            model.booster_.save_model(str(
                BASE_DIR / f"OOF_LGB_RAW_fold{fold_id}.txt"
            ))
        else:
            model.save_model(str(
                BASE_DIR / f"OOF_CAT_RAW_fold{fold_id}.cbm"
            ))

        del model, x_train, x_cal, x_oof

    # 两个树模型均未告警的交易
    output["tree_miss_count"] = (
        (~output["alert_LGB"]).astype(np.int8)
        + (~output["alert_CAT"]).astype(np.int8)
    )

    # 注意：只有真实欺诈才称为漏报欺诈
    output["tree_hard_fraud"] = (
        (output["isFraud"] == 1)
        & (output["tree_miss_count"] == 2)
    )

    output["allowed_for_expert_training"] = True

    assert output.index.is_unique
    assert np.array_equal(
        output.index.to_numpy(),
        df.iloc[b:c]["TransactionID"].to_numpy()
    )

    output.to_parquet(
        BASE_DIR / f"hard_oof_tree_fold{fold_id}.parquet"
    )

    pd.DataFrame(reports).to_csv(
        BASE_DIR / f"hard_oof_tree_report_fold{fold_id}.csv",
        index=False
    )

    print("\n当前折共同漏报欺诈：",
          output["tree_hard_fraud"].sum())

    print("当前折预测结果已保存")


# ==================================================
# 6. 汇总所有折外预测
# ==================================================

def summarize(df, folds):
    paths = [
        BASE_DIR / f"hard_oof_tree_fold{i}.parquet"
        for i in range(1, 4)
    ]

    if not all(p.exists() for p in paths):
        print("部分时间折尚未完成，暂不汇总")
        return

    frames = []

    for fold, path in zip(folds, paths):
        frame = pd.read_parquet(path)

        expected_ids = df.iloc[
            fold["oof_start"]:fold["oof_end"]
        ]["TransactionID"].to_numpy()

        assert np.array_equal(
            frame.index.to_numpy(), expected_ids
        )

        assert (frame["fold"] == fold["fold"]).all()
        frames.append(frame)

    oof = pd.concat(frames)

    assert oof.index.is_unique
    assert len(oof) == sum(f["oof_count"] for f in folds)
    assert oof["allowed_for_expert_training"].all()

    oof.to_parquet(BASE_DIR / "hard_oof_tree_scores.parquet")

    reports = pd.concat([
        pd.read_csv(
            BASE_DIR / f"hard_oof_tree_report_fold{i}.csv"
        )
        for i in range(1, 4)
    ], ignore_index=True)

    reports.to_csv(
        BASE_DIR / "hard_oof_tree_report.csv",
        index=False
    )

    positive = oof[oof["isFraud"] == 1]
    negative = oof[oof["isFraud"] == 0]

    distribution = pd.DataFrame({
        "miss_count": [0, 1, 2],
        "fraud_count": [
            (positive["tree_miss_count"] == k).sum()
            for k in range(3)
        ],
        "normal_count": [
            (negative["tree_miss_count"] == k).sum()
            for k in range(3)
        ]
    })

    distribution["fraud_ratio"] = (
        distribution["fraud_count"] / len(positive)
    )

    distribution.to_csv(
        BASE_DIR / "hard_oof_tree_distribution.csv",
        index=False
    )

    columns = [
        "fold", "model", "split", "ap",
        "precision", "recall", "fpr",
        "amount_recall", "tp", "fp"
    ]

    print("\n" + "=" * 90)
    print("时序折外模型评价")
    print(reports[columns].round(6).to_string(index=False))

    print("\n两个树模型的困难样本分布")
    print(distribution.round(6).to_string(index=False))

    print("\n" + "=" * 65)
    print("全部树模型OOF实验完成")
    print("OOF交易数量：", len(oof))
    print("OOF欺诈数量：", len(positive))
    print("两个模型共同漏报欺诈：",
          oof["tree_hard_fraud"].sum())

    print("原始训练集内部时序隔离：通过")
    print("未使用验证集训练模型")
    print("未使用测试集")
    print("OOF交易ID无重复：通过")
    print("尚未训练困难样本专家")
    print("全部结果已保存")


# ==================================================
# 7. 主程序
# ==================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cat-device",
        choices=["CPU", "GPU"],
        default="CPU"
    )

    parser.add_argument(
        "--fold",
        type=int,
        choices=[0, 1, 2, 3],
        default=0
    )

    args = parser.parse_args()

    start = time.time()

    df, numeric, categorical, cat_cols = load_data()
    folds = build_folds(df)

    for fold in folds:
        if args.fold != 0 and fold["fold"] != args.fold:
            continue

        run_fold(
            df, numeric, categorical,
            cat_cols, fold, args.cat_device
        )

    summarize(df, folds)

    print("总耗时：", round(time.time() - start, 2), "秒")


if __name__ == "__main__":
    main()