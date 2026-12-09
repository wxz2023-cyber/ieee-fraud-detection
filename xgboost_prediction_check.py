from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parent

print("XGBoost版本：", xgb.__version__)
print("Pandas版本：", pd.__version__)
print("NumPy版本：", np.__version__)


# ==================================================
# 1. 读取原始数据
# ==================================================

train = pd.read_parquet(
    BASE_DIR / "train_split.parquet"
)

val = pd.read_parquet(
    BASE_DIR / "val_split.parquet"
)

y_train = train["isFraud"].to_numpy()
y_val = val["isFraud"].to_numpy()

train_ids = train["TransactionID"].to_numpy()
val_ids = val["TransactionID"].to_numpy()

X_train = train.drop(
    columns=["TransactionID", "isFraud"]
).reset_index(drop=True)

X_val = val.drop(
    columns=["TransactionID", "isFraud"]
).reset_index(drop=True)


# ==================================================
# 2. 构建金额特征
# ==================================================

def build_amount_features(data):

    amount = data["TransactionAmt"].astype("float64")

    features = pd.DataFrame(index=data.index)

    features["amt_log"] = np.log1p(amount)

    features["amt_bin"] = pd.cut(
        amount,
        bins=[
            0, 10, 25, 50, 100,
            250, 500, 1000, np.inf
        ],
        labels=False,
        right=False
    )

    milli = np.rint(amount * 1000)

    features["amt_fraction"] = (
        milli % 1000
    ) / 1000

    features["amt_has_subcent"] = (
        (milli % 10 != 0)
        .astype("float32")
        .where(amount.notna())
    )

    features["amt_mod10"] = (
        milli % 10000
    ) / 1000

    features["amt_mod100"] = (
        milli % 100000
    ) / 1000

    return features


train_amount = build_amount_features(X_train)
val_amount = build_amount_features(X_val)


# ==================================================
# 3. 统一类别编码
# ==================================================

categorical_cols = [
    col for col in X_train.columns

    if pd.api.types.is_string_dtype(
        X_train[col].dtype
    )

    or isinstance(
        X_train[col].dtype,
        pd.CategoricalDtype
    )
]

for col in [
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2"
]:

    if (
        col in X_train.columns
        and col not in categorical_cols
    ):

        categorical_cols.append(col)

for col in categorical_cols:

    X_train[col] = (
        X_train[col]
        .astype("string")
        .astype("category")
    )

    X_val[col] = pd.Categorical(
        X_val[col].astype("string"),
        categories=X_train[col].cat.categories
    )


# ==================================================
# 4. 读取历史行为特征
# ==================================================

def load_history(filename, ids):

    history = pd.read_parquet(
        BASE_DIR / filename
    )

    history = history.set_index(
        "TransactionID",
        verify_integrity=True
    )

    assert len(history) == len(ids)

    assert history.index.difference(
        pd.Index(ids)
    ).empty

    history = history.loc[ids]

    cols = [
        col for col in history.columns
        if col.startswith("E1_")
    ]

    assert len(cols) == 8

    return history[cols].reset_index(drop=True)


train_history = load_history(
    "v9_train_history_features.parquet",
    train_ids
)

val_history = load_history(
    "v9_val_history_features.parquet",
    val_ids
)


# ==================================================
# 5. 恢复XGB-D的446维输入特征
# ==================================================

X_train = pd.concat(
    [
        X_train,
        train_amount,
        train_history
    ],
    axis=1
)

X_val = pd.concat(
    [
        X_val,
        val_amount,
        val_history
    ],
    axis=1
)

assert X_train.shape[1] == 446
assert X_val.shape[1] == 446

print("训练集维度：", X_train.shape)
print("验证集维度：", X_val.shape)


# ==================================================
# 6. 加载已经训练好的模型
# ==================================================

model = xgb.XGBClassifier()

model.load_model(
    str(BASE_DIR / "XGB_D_model.json")
)

booster = model.get_booster()

assert booster.feature_names == X_val.columns.tolist()

best_iteration = model.best_iteration

best_score = float(model.best_score)

iteration_range = (
    0,
    best_iteration + 1
)

print("=" * 60)
print("已保存模型基本信息")
print("=" * 60)

print("最佳迭代索引：", best_iteration)

print("最佳训练轮数：", best_iteration + 1)

print("模型实际轮数：", booster.num_boosted_rounds())

print("训练阶段记录的最佳AP：", best_score)


# ==================================================
# 7. 读取之前保存的预测结果
# ==================================================

saved = pd.read_csv(
    BASE_DIR / "XGB_D_predictions.csv"
)

saved = saved.set_index(
    "TransactionID",
    verify_integrity=True
)

assert len(saved) == len(val_ids)

saved = saved.loc[val_ids]

assert np.array_equal(
    saved["isFraud"].to_numpy(),
    y_val
)

saved_scores = saved[
    "fraud_score"
].to_numpy(dtype="float64")


# ==================================================
# 8. 定义统一检查函数
# ==================================================

results = []


def check_scores(name, scores):

    scores = np.asarray(
        scores,
        dtype="float64"
    ).reshape(-1)

    assert len(scores) == len(y_val)
    assert np.isfinite(scores).all()

    ap = average_precision_score(
        y_val,
        scores
    )

    roc_auc = roc_auc_score(
        y_val,
        scores
    )

    difference = np.abs(
        scores - saved_scores
    )

    result = {

        "method": name,

        "ap": ap,

        "roc_auc": roc_auc,

        "ap_gap_vs_training": ap - best_score,

        "mean_score_difference": difference.mean(),

        "max_score_difference": difference.max()
    }

    results.append(result)

    print("=" * 60)

    for key, value in result.items():

        print(key, "：", value)


# ==================================================
# 9. 检查原来保存的预测结果
# ==================================================

check_scores(
    "saved_predictions",
    saved_scores
)


# ==================================================
# 10. 使用CPU predict_proba
# ==================================================

model.set_params(device="cpu")

cpu_scores = model.predict_proba(
    X_val,
    iteration_range=iteration_range
)[:, 1]

check_scores(
    "cpu_predict_proba",
    cpu_scores
)


# ==================================================
# 11. 使用DMatrix预测
# ==================================================

dval = xgb.DMatrix(

    X_val,

    label=y_val,

    enable_categorical=True,

    nthread=10
)

booster.set_param({
    "device": "cpu"
})

cpu_dmatrix_scores = booster.predict(

    dval,

    iteration_range=iteration_range
)

check_scores(
    "cpu_dmatrix",
    cpu_dmatrix_scores
)


# ==================================================
# 12. 使用GPU进行DMatrix预测
# ==================================================

try:

    booster.set_param({
        "device": "cuda"
    })

    gpu_dmatrix_scores = booster.predict(

        dval,

        iteration_range=iteration_range
    )

    check_scores(
        "gpu_dmatrix",
        gpu_dmatrix_scores
    )

except Exception as e:

    print("GPU DMatrix检查失败：", e)


# ==================================================
# 13. 检查QuantileDMatrix预测
# ==================================================

try:

    qtrain = xgb.QuantileDMatrix(

        X_train,

        label=y_train,

        enable_categorical=True,

        max_bin=127,

        nthread=10
    )

    qval = xgb.QuantileDMatrix(

        X_val,

        label=y_val,

        enable_categorical=True,

        max_bin=127,

        ref=qtrain,

        nthread=10
    )

    for device in ["cpu", "cuda"]:

        try:

            booster.set_param({
                "device": device
            })

            scores = booster.predict(

                qval,

                iteration_range=iteration_range
            )

            check_scores(
                f"{device}_quantile_dmatrix",
                scores
            )

        except Exception as e:

            print(device, "预测失败：", e)

except Exception as e:

    print("QuantileDMatrix构建失败：", e)


# ==================================================
# 14. 输出检查结果
# ==================================================

report = pd.DataFrame(results)

print("=" * 100)
print("XGBoost预测一致性检查结果")
print("=" * 100)

print(
    report.round(8).to_string(index=False)
)

report.to_csv(

    BASE_DIR /
    "xgboost_prediction_check.csv",

    index=False
)

print("=" * 60)
print("训练阶段最佳AP：", best_score)

print("预测检查完成")
print("没有重新训练模型")
print("没有修改原始模型文件")
print("测试集未参与检查")
print("=" * 60)