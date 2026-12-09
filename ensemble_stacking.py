import argparse
import tempfile
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from catboost import CatBoostClassifier, Pool

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAMES = [
    "LGB",
    "XGB_D",
    "CAT_D"
]


# ==================================================
# 1. 设置训练设备
# ==================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--device",
    choices=["cuda", "cpu"],
    default="cuda"
)

args = parser.parse_args()


# ==================================================
# 2. 读取原始训练集
# ==================================================

train = pd.read_parquet(
    BASE_DIR / "train_split.parquet"
)

train = train.sort_values(
    ["TransactionDT", "TransactionID"]
).reset_index(drop=True)

assert train["TransactionID"].is_unique

train_ids = train["TransactionID"].to_numpy()

y_train = train["isFraud"].to_numpy(
    dtype="int8"
)

train_times = train["TransactionDT"].to_numpy()

assert np.isin(y_train, [0, 1]).all()

print("训练集数量：", len(train))


# ==================================================
# 3. 读取已经构建好的历史行为特征
# ==================================================

history = pd.read_parquet(
    BASE_DIR / "v9_train_history_features.parquet"
)

history = history.set_index(
    "TransactionID",
    verify_integrity=True
)

assert len(history) == len(train_ids)

assert history.index.difference(
    pd.Index(train_ids)
).empty

history = history.loc[train_ids]

e1_cols = [
    col for col in history.columns
    if col.startswith("E1_")
]

assert len(e1_cols) == 8

history = history[e1_cols].reset_index(
    drop=True
)


# ==================================================
# 4. 构建金额特征
# ==================================================

def build_amount_features(data):

    amount = data["TransactionAmt"].astype(
        "float64"
    )

    features = pd.DataFrame(
        index=data.index
    )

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


# ==================================================
# 5. 恢复446维特征矩阵
# ==================================================

X_raw = train.drop(
    columns=[
        "TransactionID",
        "isFraud"
    ]
).reset_index(drop=True)

assert X_raw.shape[1] == 432

categorical_cols = [
    col for col in X_raw.columns

    if pd.api.types.is_string_dtype(
        X_raw[col].dtype
    )

    or isinstance(
        X_raw[col].dtype,
        pd.CategoricalDtype
    )
]

for col in [
    "card1", "card2", "card3",
    "card5", "addr1", "addr2"
]:

    if col not in categorical_cols:

        categorical_cols.append(col)

X = pd.concat(
    [
        X_raw,
        build_amount_features(X_raw),
        history
    ],
    axis=1
)

assert X.shape[1] == 446

print("特征矩阵维度：", X.shape)
print("类别特征数量：", len(categorical_cols))


# ==================================================
# 6. 读取之前确定的模型最佳训练轮数
# ==================================================

previous = pd.read_csv(
    BASE_DIR / "traditional_models_summary.csv"
).set_index("model")

assert previous.index.is_unique

base_iterations = {

    "LGB": int(
        previous.loc[
            "V10_V9A_T2",
            "best_iteration"
        ]
    ),

    "XGB_D": int(
        previous.loc[
            "XGB_D",
            "best_iteration"
        ]
    ),

    "CAT_D": int(
        previous.loc[
            "CAT_D",
            "best_iteration"
        ]
    )
}

print("一级模型训练轮数：")

print(base_iterations)


# ==================================================
# 7. 根据不同模型处理类别特征
# ==================================================

def prepare_fold_data(
    X_train_fold,
    X_valid_fold,
    model_name
):

    X_tr = X_train_fold.copy()

    X_va = X_valid_fold.copy()

    for col in categorical_cols:

        if model_name == "CAT_D":

            X_tr[col] = (
                ("V:" + X_tr[col].astype("string"))
                .fillna("M:")
                .astype(object)
            )

            X_va[col] = (
                ("V:" + X_va[col].astype("string"))
                .fillna("M:")
                .astype(object)
            )

        elif model_name == "XGB_D":

            X_tr[col] = (
                X_tr[col]
                .astype("string")
                .astype("category")
            )

            X_va[col] = pd.Categorical(
                X_va[col].astype("string"),

                categories=X_tr[
                    col
                ].cat.categories
            )

        else:

            X_tr[col] = X_tr[col].astype(
                "category"
            )

            X_va[col] = pd.Categorical(
                X_va[col],

                categories=X_tr[
                    col
                ].cat.categories
            )

    return X_tr, X_va


# ==================================================
# 8. 定义LightGBM折外训练函数
# ==================================================

def train_lgb(X_tr, y_tr, X_va):

    model = lgb.LGBMClassifier(

        objective="binary",

        n_estimators=base_iterations["LGB"],

        learning_rate=0.05,

        num_leaves=63,

        min_child_samples=20,

        max_bin=127,

        class_weight=None,

        device_type="cpu",

        n_jobs=10,

        force_col_wise=True,

        random_state=42,

        verbosity=-1
    )

    model.fit(
        X_tr,
        y_tr,
        categorical_feature=categorical_cols
    )

    scores = model.predict_proba(
        X_va
    )[:, 1]

    return scores


# ==================================================
# 9. 定义XGBoost折外训练函数
# ==================================================

def train_xgb(X_tr, y_tr, X_va):

    model = xgb.XGBClassifier(

        objective="binary:logistic",

        n_estimators=base_iterations["XGB_D"],

        learning_rate=0.05,

        max_depth=8,

        min_child_weight=1,

        max_bin=127,

        subsample=1.0,

        colsample_bytree=1.0,

        reg_alpha=0,

        reg_lambda=1,

        scale_pos_weight=1,

        tree_method="hist",

        grow_policy="depthwise",

        device=args.device,

        enable_categorical=True,

        n_jobs=10,

        random_state=42
    )

    model.fit(
        X_tr,
        y_tr,
        verbose=False
    )

    # 复用此前验证有效的预测方法：
    # 保存模型 -> 重新加载 -> CPU DMatrix预测

    with tempfile.TemporaryDirectory() as folder:

        model_path = str(
            Path(folder) / "fold_model.json"
        )

        model.save_model(model_path)

        booster = xgb.Booster()

        booster.load_model(model_path)

        booster.set_param({

            "device": "cpu",

            "nthread": 10
        })

        dval = xgb.DMatrix(

            X_va,

            enable_categorical=True,

            nthread=10
        )

        scores = booster.predict(

            dval,

            iteration_range=(
                0,
                booster.num_boosted_rounds()
            )
        )

    return scores


# ==================================================
# 10. 定义CatBoost折外训练函数
# ==================================================

def train_cat(X_tr, y_tr, X_va):

    train_pool = Pool(

        X_tr,

        label=y_tr,

        cat_features=categorical_cols,

        thread_count=10
    )

    val_pool = Pool(

        X_va,

        cat_features=categorical_cols,

        thread_count=10
    )

    params = {

        "iterations": base_iterations["CAT_D"],

        "learning_rate": 0.05,

        "depth": 8,

        "loss_function": "Logloss",

        "l2_leaf_reg": 3,

        "border_count": 127,

        "boosting_type": "Plain",

        "grow_policy": "SymmetricTree",

        "max_ctr_complexity": 1,

        "counter_calc_method": "SkipTest",

        "has_time": True,

        "random_seed": 42,

        "thread_count": 10,

        "task_type": (
            "GPU"
            if args.device == "cuda"
            else "CPU"
        ),

        "allow_writing_files": False,

        "verbose": False
    }

    if args.device == "cuda":

        params["devices"] = "0"

    model = CatBoostClassifier(**params)

    model.fit(
        train_pool,
        use_best_model=False
    )

    scores = model.predict_proba(

        val_pool,

        task_type="CPU",

        thread_count=10

    )[:, 1]

    return scores


train_functions = {

    "LGB": train_lgb,

    "XGB_D": train_xgb,

    "CAT_D": train_cat
}


# ==================================================
# 11. 构建时间顺序折外预测
# ==================================================

n = len(train)

boundaries = []

for fraction in [0.4, 0.6, 0.8]:

    cut_time = train_times[
        int(n * fraction)
    ]

    # 相同时间戳的交易不拆开
    boundary = np.searchsorted(

        train_times,

        cut_time,

        side="left"
    )

    boundaries.append(
        int(boundary)
    )

boundaries.append(n)

assert all(
    a < b
    for a, b in zip(
        boundaries[:-1],
        boundaries[1:]
    )
)

oof = pd.DataFrame(

    np.nan,

    index=np.arange(n),

    columns=MODEL_NAMES
)

fold_numbers = np.zeros(
    n,
    dtype="int8"
)

fold_results = []


# ==================================================
# 12. 依次训练三个时间折
# ==================================================

for fold in range(3):

    train_end = boundaries[fold]

    valid_end = boundaries[fold + 1]

    assert (
        train_times[train_end - 1]
        < train_times[train_end]
    )

    X_fold_train = X.iloc[
        :train_end
    ]

    X_fold_valid = X.iloc[
        train_end:valid_end
    ]

    y_fold_train = y_train[
        :train_end
    ]

    y_fold_valid = y_train[
        train_end:valid_end
    ]

    assert len(np.unique(y_fold_train)) == 2
    assert len(np.unique(y_fold_valid)) == 2

    print("=" * 70)

    print("当前时间折：", fold + 1)

    print("训练数量：", len(X_fold_train))

    print("预测数量：", len(X_fold_valid))

    print("预测区间欺诈数量：", y_fold_valid.sum())

    print("=" * 70)

    for name in MODEL_NAMES:

        print("当前训练模型：", name)

        start = time.time()

        X_tr, X_va = prepare_fold_data(

            X_fold_train,

            X_fold_valid,

            name
        )

        scores = train_functions[name](

            X_tr,

            y_fold_train,

            X_va
        )

        scores = np.asarray(
            scores,
            dtype="float64"
        )

        assert len(scores) == len(y_fold_valid)

        assert np.isfinite(scores).all()

        assert (
            (scores >= 0)
            & (scores <= 1)
        ).all()

        oof.loc[

            train_end:valid_end - 1,

            name

        ] = scores

        ap = average_precision_score(
            y_fold_valid,
            scores
        )

        roc_auc = roc_auc_score(
            y_fold_valid,
            scores
        )

        seconds = time.time() - start

        fold_results.append({

            "fold": fold + 1,

            "model": name,

            "train_count": len(y_fold_train),

            "valid_count": len(y_fold_valid),

            "ap": ap,

            "roc_auc": roc_auc,

            "seconds": seconds
        })

        print("折外AP：", ap)

        print("折外ROC-AUC：", roc_auc)

        print("耗时：", round(seconds, 2))

        del X_tr, X_va

    fold_numbers[
        train_end:valid_end
    ] = fold + 1


# ==================================================
# 13. 整理折外预测矩阵
# ==================================================

oof_mask = oof.notna().all(
    axis=1
).to_numpy()

assert oof_mask.sum() == (
    n - boundaries[0]
)

assert not oof_mask[
    :boundaries[0]
].any()

oof_data = oof.loc[
    oof_mask
].copy()

oof_data["TransactionID"] = train_ids[
    oof_mask
]

oof_data["TransactionDT"] = train_times[
    oof_mask
]

oof_data["isFraud"] = y_train[
    oof_mask
]

oof_data["fold"] = fold_numbers[
    oof_mask
]

oof_data = oof_data.set_index(
    "TransactionID",
    verify_integrity=True
)

oof_data.to_parquet(

    BASE_DIR / "stacking_oof_scores.parquet"
)

fold_report = pd.DataFrame(
    fold_results
)

fold_report.to_csv(

    BASE_DIR / "stacking_oof_report.csv",

    index=False
)

print("=" * 70)

print("折外预测全部完成")

print("折外预测矩阵维度：", oof_data.shape)

print(
    "折外欺诈样本数量：",
    oof_data["isFraud"].sum()
)

print(fold_report.round(6).to_string(index=False))


# ==================================================
# 14. 读取之前Voting保存的验证集预测
# ==================================================

data = pd.read_parquet(

    BASE_DIR / "voting_val_scores.parquet"
)

val = pd.read_parquet(

    BASE_DIR / "val_split.parquet",

    columns=[
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        "isFraud"
    ]
).set_index(
    "TransactionID",
    verify_integrity=True
)

assert data.index.is_unique

assert len(data) == len(val)

assert data.index.difference(
    val.index
).empty

assert not data.index.isin(
    train_ids
).any()

val = val.loc[data.index]

for col in [
    "isFraud",
    "TransactionDT",
    "TransactionAmt"
]:

    assert np.array_equal(

        data[col].to_numpy(),

        val[col].to_numpy()
    )

data = data.sort_values(
    "TransactionDT",
    kind="stable"
)

y_meta = oof_data[
    "isFraud"
].to_numpy(dtype="int8")

y_val = data[
    "isFraud"
].to_numpy(dtype="int8")

amount = data[
    "TransactionAmt"
].to_numpy(dtype="float64")

assert np.isfinite(amount).all()
assert (amount >= 0).all()

assert train_times.max() < (
    data["TransactionDT"].min()
)

# 沿用Voting的时间划分
fit_mask = (
    data["fusion_split"] == "development"
).to_numpy()

check_mask = (
    data["fusion_split"] == "check"
).to_numpy()

assert np.all(fit_mask ^ check_mask)

assert (
    data.loc[fit_mask, "TransactionDT"].max()
    < data.loc[check_mask, "TransactionDT"].min()
)

assert len(np.unique(y_val[fit_mask])) == 2
assert len(np.unique(y_val[check_mask])) == 2


# ==================================================
# 15. 定义二级模型输入转换函数
# ==================================================

def transform_scores(matrix, transform):

    matrix = np.asarray(
        matrix,
        dtype="float64"
    )

    assert np.isfinite(matrix).all()

    assert (
        (matrix >= 0)
        & (matrix <= 1)
    ).all()

    if transform == "raw":

        return matrix

    if transform == "logit":

        p = np.clip(
            matrix,
            1e-6,
            1 - 1e-6
        )

        return np.log(
            p / (1 - p)
        )

    raise ValueError(
        "未知转换方法"
    )


# ==================================================
# 16. 定义四种Stacking实验
# ==================================================

experiments = {

    "STACK_RAW_2": (

        ["LGB", "CAT_D"],

        "raw"
    ),

    "STACK_RAW_3": (

        ["LGB", "XGB_D", "CAT_D"],

        "raw"
    ),

    "STACK_LOGIT_2": (

        ["LGB", "CAT_D"],

        "logit"
    ),

    "STACK_LOGIT_3": (

        ["LGB", "XGB_D", "CAT_D"],

        "logit"
    )
}

# 之前已经完成的模型作为对照
score_dict = {

    name: data[name].to_numpy(dtype="float64")

    for name in [

        "LGB",

        "XGB_D",

        "CAT_D",

        "SOFT_BEST",

        "SOFT_EQUAL_2",

        "SOFT_EQUAL_3"
    ]
}

meta_models = {}

coefficient_results = []


# ==================================================
# 17. 训练四个逻辑回归二级模型
# ==================================================

for name, config in experiments.items():

    columns, transform = config

    X_meta_train = transform_scores(

        oof_data[columns].to_numpy(),

        transform
    )

    X_meta_val = transform_scores(

        data[columns].to_numpy(),

        transform
    )

    model = Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "lr",

            LogisticRegression(

                C=1.0,

                max_iter=1000,

                random_state=42
            )
        )
    ])

    # 注意：只用训练集折外预测训练二级模型
    model.fit(

        X_meta_train,

        y_meta
    )

    scores = model.predict_proba(
        X_meta_val
    )[:, 1]

    assert np.isfinite(scores).all()

    score_dict[name] = scores

    meta_models[name] = {

        "pipeline": model,

        "columns": columns,

        "transform": transform
    }

    lr = model.named_steps["lr"]

    scaler = model.named_steps["scaler"]

    # 将标准化后的系数恢复到转换前特征尺度
    coefficients = (
        lr.coef_[0]
        / scaler.scale_
    )

    intercept = (

        lr.intercept_[0]

        - np.dot(
            coefficients,
            scaler.mean_
        )
    )

    result = {

        "model": name,

        "transform": transform,

        "intercept": intercept
    }

    for col, coef in zip(
        columns,
        coefficients
    ):

        result[
            f"coef_{col}"
        ] = coef

    coefficient_results.append(result)

    print("=" * 60)

    print("二级模型：", name)

    print("输入特征：", columns)

    print("模型系数：", coefficients)

    print("截距：", intercept)


# ==================================================
# 18. 定义统一评价函数
# ==================================================

def safe_divide(a, b):

    return a / b if b > 0 else np.nan


def evaluate(y, scores, amt, threshold):

    pred = scores >= threshold

    tp = int(np.sum((y == 1) & pred))

    fp = int(np.sum((y == 0) & pred))

    fn = int(np.sum((y == 1) & ~pred))

    tn = int(np.sum((y == 0) & ~pred))

    ap = np.nan

    roc_auc = np.nan

    if len(np.unique(y)) == 2:

        ap = average_precision_score(
            y, scores
        )

        roc_auc = roc_auc_score(
            y, scores
        )

    return {

        "threshold": threshold,

        "ap": ap,

        "roc_auc": roc_auc,

        "accuracy": safe_divide(
            tp + tn,
            len(y)
        ),

        "precision": safe_divide(
            tp,
            tp + fp
        ),

        "recall": safe_divide(
            tp,
            tp + fn
        ),

        "f1": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),

        "fpr": safe_divide(
            fp,
            fp + tn
        ),

        "amount_recall": safe_divide(

            amt[(y == 1) & pred].sum(),

            amt[y == 1].sum()
        ),

        "tp": tp,

        "fp": fp,

        "fn": fn,

        "tn": tn
    }


# ==================================================
# 19. 搜索业务阈值
# ==================================================

def find_thresholds(y, scores):

    order = np.argsort(
        -scores,
        kind="stable"
    )

    sorted_y = y[order]

    sorted_scores = scores[order]

    last = np.r_[

        sorted_scores[:-1]
        != sorted_scores[1:],

        True
    ]

    tp = np.cumsum(
        sorted_y == 1
    )[last]

    fp = np.cumsum(
        sorted_y == 0
    )[last]

    positive = np.sum(y == 1)

    negative = np.sum(y == 0)

    fn = positive - tp

    report = pd.DataFrame({

        "threshold": sorted_scores[last],

        "precision": tp / (tp + fp),

        "recall": tp / positive,

        "f1": 2 * tp / (
            2 * tp + fp + fn
        ),

        "fpr": fp / negative
    })

    thresholds = {
        "default": 0.5
    }

    best = report.sort_values(

        ["f1", "precision", "threshold"],

        ascending=False

    ).iloc[0]

    thresholds["max_f1"] = float(
        best["threshold"]
    )

    # Precision >= 80%
    candidates = report[
        report["precision"] >= 0.8
    ]

    if not candidates.empty:

        best = candidates.sort_values(

            ["recall", "precision", "threshold"],

            ascending=False

        ).iloc[0]

        thresholds["p80"] = float(
            best["threshold"]
        )

    # FPR <= 1%
    candidates = report[
        report["fpr"] <= 0.01
    ]

    if not candidates.empty:

        best = candidates.sort_values(

            ["recall", "fpr", "threshold"],

            ascending=[False, True, False]

        ).iloc[0]

        thresholds["fpr1"] = float(
            best["threshold"]
        )

    else:

        thresholds["fpr1"] = np.inf

    return thresholds


# ==================================================
# 20. 只在较早验证集选择Stacking方案
# ==================================================

development_results = []

development_thresholds = {}

for name, scores in score_dict.items():

    thresholds = find_thresholds(

        y_val[fit_mask],

        scores[fit_mask]
    )

    development_thresholds[name] = thresholds

    result = evaluate(

        y_val[fit_mask],

        scores[fit_mask],

        amount[fit_mask],

        thresholds["fpr1"]
    )

    result["model"] = name

    development_results.append(result)

development_report = pd.DataFrame(
    development_results
)

stack_candidates = development_report[

    development_report["model"].isin(
        experiments.keys()
    )
]

best_stack = stack_candidates.sort_values(

    ["recall", "ap", "amount_recall"],

    ascending=False

).iloc[0]["model"]

print("=" * 60)

print("开发集选出的最佳Stacking模型：")

print(best_stack)

print("=" * 60)


# ==================================================
# 21. E6代理实体分组
# ==================================================

support = data[
    "E6_train_support"
].to_numpy()

valid = data[
    "E6_valid"
].to_numpy(dtype=bool)

groups = {

    "cold_start": (
        valid & (support == 0)
    ),

    "long_tail": (
        valid
        & (support >= 1)
        & (support <= 4)
    ),

    "medium": (
        valid
        & (support >= 5)
        & (support <= 19)
    ),

    "head": (
        valid & (support >= 20)
    ),

    "missing": ~valid
}


# ==================================================
# 22. 评价全部单模型和集成模型
# ==================================================

full_results = []

check_results = []

group_results = []

for name, scores in score_dict.items():

    dev_thresholds = development_thresholds[
        name
    ]

    # --------------------------------------------------
    # 22.1 后半段验证集固定阈值评价
    # --------------------------------------------------

    for strategy, threshold in dev_thresholds.items():

        result = evaluate(

            y_val[check_mask],

            scores[check_mask],

            amount[check_mask],

            threshold
        )

        result.update({

            "model": name,

            "strategy": strategy
        })

        check_results.append(result)

    # --------------------------------------------------
    # 22.2 完整验证集探索性评价
    # 不重新选择Stacking模型
    # --------------------------------------------------

    full_thresholds = find_thresholds(

        y_val,

        scores
    )

    for strategy, threshold in full_thresholds.items():

        result = evaluate(

            y_val,

            scores,

            amount,

            threshold
        )

        result.update({

            "model": name,

            "strategy": strategy
        })

        full_results.append(result)

    # --------------------------------------------------
    # 22.3 后半段验证集分组评价
    # --------------------------------------------------

    threshold = dev_thresholds["fpr1"]

    for group_name, group_mask in groups.items():

        mask = check_mask & group_mask

        if mask.sum() == 0:

            continue

        result = evaluate(

            y_val[mask],

            scores[mask],

            amount[mask],

            threshold
        )

        result.update({

            "model": name,

            "group": group_name,

            "transaction_count": int(
                mask.sum()
            ),

            "fraud_count": int(
                y_val[mask].sum()
            )
        })

        group_results.append(result)


# ==================================================
# 23. 生成综合评价排行榜
# ==================================================

def build_summary(report):

    summary = report[

        report["strategy"] == "default"

    ][[
        "model",
        "ap",
        "roc_auc"
    ]].copy()

    for strategy in [
        "max_f1",
        "p80",
        "fpr1"
    ]:

        subset = report[

            report["strategy"] == strategy

        ][[

            "model",

            "precision",

            "recall",

            "f1",

            "fpr",

            "amount_recall",

            "threshold"
        ]].copy()

        subset = subset.rename(

            columns={

                col: f"{strategy}_{col}"

                for col in subset.columns

                if col != "model"
            }
        )

        summary = summary.merge(

            subset,

            on="model",

            how="left"
        )

    return summary


full_report = pd.DataFrame(
    full_results
)

check_report = pd.DataFrame(
    check_results
)

group_report = pd.DataFrame(
    group_results
)

full_summary = build_summary(
    full_report
)

check_summary = build_summary(
    check_report
)

full_summary = full_summary.sort_values(

    ["fpr1_recall", "ap"],

    ascending=False
)


# ==================================================
# 24. 保存所有实验结果
# ==================================================

reports = {

    "stacking_development_report.csv":
        development_report,

    "stacking_full_comparison.csv":
        full_report,

    "stacking_temporal_comparison.csv":
        check_report,

    "stacking_full_summary.csv":
        full_summary,

    "stacking_temporal_summary.csv":
        check_summary,

    "stacking_group_comparison.csv":
        group_report,

    "stacking_coefficients.csv":
        pd.DataFrame(coefficient_results)
}

for filename, report in reports.items():

    report.to_csv(

        BASE_DIR / filename,

        index=False
    )

# 保存全部二级模型及其开发集阈值
for name, artifact in meta_models.items():

    artifact["thresholds"] = (
        development_thresholds[name]
    )

    joblib.dump(

        artifact,

        BASE_DIR / f"{name}_model.joblib"
    )

# 保存开发集选出的模型名称
(
    BASE_DIR / "stacking_selected_model.txt"
).write_text(
    best_stack,
    encoding="utf-8"
)

# 保存逐笔预测结果
prediction_data = data[[

    "isFraud",

    "TransactionAmt",

    "TransactionDT",

    "E6_train_support",

    "E6_valid",

    "fusion_split"

]].copy()

for name, scores in score_dict.items():

    prediction_data[name] = scores

prediction_data.to_parquet(

    BASE_DIR / "stacking_val_scores.parquet"
)


# ==================================================
# 25. 输出模型系数
# ==================================================

print("=" * 100)

print("Stacking二级模型系数")

print("=" * 100)

print(

    pd.DataFrame(coefficient_results)

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 26. 输出完整验证集排行榜
# ==================================================

show_cols = [

    "model",

    "ap",

    "roc_auc",

    "max_f1_f1",

    "p80_recall",

    "fpr1_recall",

    "fpr1_amount_recall"
]

print("=" * 100)

print("完整验证集探索性排行榜")

print("=" * 100)

print(

    full_summary[show_cols]

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 27. 输出时间顺序评价结果
# ==================================================

print("=" * 100)

print("后半段验证集固定阈值评价")

print("=" * 100)

print(

    check_report[

        check_report["strategy"] == "fpr1"

    ][[

        "model",

        "ap",

        "roc_auc",

        "precision",

        "recall",

        "f1",

        "fpr",

        "amount_recall",

        "tp",

        "fp"
    ]]

    .sort_values(
        "recall",
        ascending=False
    )

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 28. 输出冷启动与长尾评价
# ==================================================

for group_name in [
    "cold_start",
    "long_tail"
]:

    subset = group_report[

        group_report["group"] == group_name
    ]

    print("=" * 100)

    print("后半段验证集分组评价：", group_name)

    print("=" * 100)

    print(

        subset[[

            "model",

            "precision",

            "recall",

            "f1",

            "fpr",

            "ap",

            "roc_auc",

            "amount_recall"

        ]]

        .round(6)

        .to_string(index=False)
    )


# ==================================================
# 29. 实验完成
# ==================================================

print("=" * 60)

print("Stacking集成学习全部完成")

print("折外一级模型训练数量：9")

print("二级模型训练数量：4")

print("折外预测样本数量：", len(oof_data))

print("开发集选出的最佳Stacking模型：", best_stack)

print("二级模型仅使用训练集折外预测训练")

print("较晚验证集采用固定阈值评价")

print("测试集未参与实验")

print("原始数据未被修改")

print("全部实验结果已保存")

print("=" * 60)