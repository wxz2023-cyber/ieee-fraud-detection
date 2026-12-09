import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.nn import functional as F

from transformer_generative_pretraining import (
    GenerativeTransactionTransformer,
    load_pretraining_data,
    build_simple_baselines,
    forward_batch
)

from transformer_discriminative_baseline import (
    build_groups
)

from gnn_mlp_baseline import (
    set_seed,
    evaluate,
    find_thresholds
)


BASE_DIR = Path(__file__).resolve().parent

SEED = 42
TIME_WEIGHT = 0.5

ANOMALY_MODELS = [
    "ANOM_AMOUNT",
    "ANOM_PRODUCT",
    "ANOM_TIME",
    "ANOM_COMBINED",
    "ANOM_MARKOV",
    "ANOM_GLOBAL"
]

BASELINE_MODELS = [
    "LGB",
    "CAT_D",
    "SOFT_BEST",
    "FUSE_GNN",
    "FUSE_CONTROL",
    "MLP_B",
    "SAGE_E1",
    "HET_MEAN",
    "HET_T3_WINDOW",
    "TR_SELF",
    "TR_E1",
    "TR_E1_W3"
]


# ==================================================
# 1. 加载预训练Transformer
# ==================================================

def load_pretrained_model(data):

    device = data["x_num"].device

    checkpoint = torch.load(
        BASE_DIR / "GEN_E1_pretrained.pt",
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["relation"] == "E1"

    assert checkpoint["amount_classes"] == 8

    assert checkpoint["product_classes"] == 5

    assert checkpoint["product_token_offset"] == 2

    assert (
        checkpoint["encoder_config"]
        == data["model_config"]
    )

    assert np.isclose(
        checkpoint["time_mean"],
        data["time_mean"]
    )

    assert np.isclose(
        checkpoint["time_std"],
        data["time_std"]
    )

    model = GenerativeTransactionTransformer(
        checkpoint["encoder_config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state"]
    )

    # 冻结所有参数
    for parameter in model.parameters():

        parameter.requires_grad_(False)

    model.eval()

    assert not any(
        p.requires_grad
        for p in model.parameters()
    )

    print("=" * 70)
    print("生成式预训练模型加载完成")
    print("=" * 70)

    print("最佳Epoch：", checkpoint["best_epoch"])

    print(
        "最佳开发集Loss：",
        checkpoint["best_dev_loss"]
    )

    print(
        "模型总参数量：",
        sum(p.numel() for p in model.parameters())
    )

    print("可训练参数量：0")
    print("全部模型参数已冻结")

    return model


# ==================================================
# 2. 定义Huber异常评分
# ==================================================

def huber_score(error):

    absolute_error = np.abs(error)

    return np.where(
        absolute_error <= 1,
        0.5 * error ** 2,
        absolute_error - 0.5
    )


# ==================================================
# 3. 计算综合异常分数
# ==================================================

def combine_scores(
    amount_nll,
    product_nll,
    time_huber
):

    product_valid = np.isfinite(product_nll)

    time_valid = np.isfinite(time_huber)

    safe_product = np.where(
        product_valid,
        product_nll,
        0.0
    )

    safe_time = np.where(
        time_valid,
        time_huber,
        0.0
    )

    numerator = (
        amount_nll
        + safe_product
        + TIME_WEIGHT * safe_time
    )

    denominator = (
        1.0
        + product_valid.astype("float64")
        + TIME_WEIGHT * time_valid.astype("float64")
    )

    result = numerator / denominator

    assert np.isfinite(result).all()

    assert (result >= 0).all()

    return result


# ==================================================
# 4. 将非负异常分数转换到[0, 1)
# ==================================================

def normalize_score(score):

    score = np.asarray(
        score,
        dtype="float64"
    )

    # 单项无效目标暂不产生该项异常证据
    score = np.where(
        np.isfinite(score),
        score,
        0.0
    )

    assert (score >= 0).all()

    result = score / (1.0 + score)

    assert np.isfinite(result).all()

    assert (
        (result >= 0) & (result < 1)
    ).all()

    return result


# ==================================================
# 5. 验证异常评分公式
# ==================================================

def check_scoring():

    error = np.array([
        0.0, 0.5, 1.0, 2.0, -2.0
    ])

    expected = np.array([
        0.0, 0.125, 0.5, 1.5, 1.5
    ])

    assert np.allclose(
        huber_score(error),
        expected
    )

    amount = np.array([1.0, 2.0])

    product = np.array([0.5, 1.0])

    temporal = np.array([1.0, np.nan])

    combined = combine_scores(
        amount,
        product,
        temporal
    )

    assert np.allclose(
        combined,
        [0.8, 1.5]
    )

    print("=" * 60)
    print("Huber异常分数检查：通过")
    print("缺失时间目标检查：通过")
    print("综合异常评分检查：通过")


# ==================================================
# 6. 批量提取生成式异常特征
# ==================================================

@torch.inference_mode()
def extract_transformer_features(
    model,
    data,
    rows,
    batch_size
):

    device = data["x_num"].device

    rows = torch.as_tensor(
        rows,
        dtype=torch.long,
        device=device
    )

    result = []

    model.eval()

    for batch_rows in rows.split(batch_size):

        outputs = forward_batch(
            model,
            data,
            batch_rows
        )

        amount_logits = outputs["amount_logits"]

        product_logits = outputs["product_logits"]

        time_prediction = outputs["time_prediction"]

        amount_target = data[
            "amount_target"
        ][batch_rows]

        product_target = data[
            "product_target"
        ][batch_rows]

        gap_target = data[
            "gap_target"
        ][batch_rows]

        # ------------------------------------------
        # 6.1 金额负对数似然
        # ------------------------------------------

        amount_log_probs = F.log_softmax(
            amount_logits,
            dim=-1
        )

        amount_nll = -amount_log_probs.gather(
            1,
            amount_target[:, None]
        ).squeeze(1)

        amount_correct = (
            amount_logits.argmax(dim=1)
            == amount_target
        )

        # ------------------------------------------
        # 6.2 类别负对数似然
        # ------------------------------------------

        product_valid = product_target >= 0

        safe_product = product_target.clamp_min(0)

        product_log_probs = F.log_softmax(
            product_logits,
            dim=-1
        )

        product_nll = -product_log_probs.gather(
            1,
            safe_product[:, None]
        ).squeeze(1)

        product_nll = product_nll.masked_fill(
            ~product_valid,
            float("nan")
        )

        product_correct = (
            (
                product_logits.argmax(dim=1)
                == product_target
            )
            & product_valid
        )

        # ------------------------------------------
        # 6.3 时间预测误差
        # ------------------------------------------

        time_valid = torch.isfinite(gap_target)

        predicted_log_gap = (
            time_prediction * data["time_std"]
            + data["time_mean"]
        )

        signed_error = (
            gap_target - predicted_log_gap
        )

        standardized_error = (
            signed_error / data["time_std"]
        )

        absolute_error = standardized_error.abs()

        time_huber = torch.where(
            absolute_error <= 1,
            0.5 * standardized_error.square(),
            absolute_error - 0.5
        )

        time_huber = time_huber.masked_fill(
            ~time_valid,
            float("nan")
        )

        # ------------------------------------------
        # 6.4 保存逐笔交易异常特征
        # ------------------------------------------

        row_np = batch_rows.cpu().numpy()

        frame = pd.DataFrame({

            "TransactionID":
                data["node_ids"][row_np],

            "gen_amount_nll":
                amount_nll.cpu().numpy(),

            "gen_product_nll":
                product_nll.cpu().numpy(),

            "gen_time_huber":
                time_huber.cpu().numpy(),

            "gen_amount_probability":
                torch.exp(-amount_nll).cpu().numpy(),

            "gen_product_probability":
                torch.exp(-product_nll).cpu().numpy(),

            "gen_amount_correct":
                amount_correct.cpu().numpy(),

            "gen_product_correct":
                product_correct.cpu().numpy(),

            "gen_predicted_log_gap":
                predicted_log_gap.cpu().numpy(),

            "gen_time_signed_error":
                signed_error.cpu().numpy(),

            "gen_time_absolute_error":
                signed_error.abs().cpu().numpy(),

            "product_valid":
                product_valid.cpu().numpy(),

            "time_valid":
                time_valid.cpu().numpy(),

            "E1_history_length":
                data["history_lengths"][
                    batch_rows,
                    data["relation_index"]
                ].cpu().numpy()
        })

        result.append(frame)

    features = pd.concat(
        result,
        ignore_index=True
    ).set_index("TransactionID")

    assert features.index.is_unique

    assert len(features) == len(rows)

    assert np.array_equal(

        features.index.to_numpy(),

        data["node_ids"][
            rows.cpu().numpy()
        ]
    )

    features["gen_combined_raw"] = combine_scores(

        features["gen_amount_nll"].to_numpy(),

        features["gen_product_nll"].to_numpy(),

        features["gen_time_huber"].to_numpy()
    )

    assert np.array_equal(

        features["time_valid"].to_numpy(),

        features["E1_history_length"].to_numpy() > 0
    )

    print("=" * 70)
    print("生成式异常特征提取完成")
    print("=" * 70)

    print("异常特征矩阵：", features.shape)

    print(
        "有效金额异常数量：",
        features["gen_amount_nll"].notna().sum()
    )

    print(
        "有效类别异常数量：",
        features["product_valid"].sum()
    )

    print(
        "有效时间异常数量：",
        features["time_valid"].sum()
    )

    print("逐笔交易ID一致性检查：通过")

    return features


# ==================================================
# 7. 提取简单模型的异常评分
# ==================================================

def extract_simple_features(
    name,
    baseline,
    data,
    rows
):

    n = len(rows)

    amount_target = data["amount_np"][rows]

    product_target = data["product_np"][rows]

    gap_target = data["gap_np"][rows]

    if name == "GLOBAL":

        amount_probs = np.broadcast_to(
            baseline["amount_probs"],
            (n, 8)
        )

        product_probs = np.broadcast_to(
            baseline["product_probs"],
            (n, 5)
        )

        predicted_gap = np.full(
            n,
            data["time_median"]
        )

    elif name == "MARKOV":

        amount_probs = baseline[
            "amount_transition"
        ][
            baseline["last_amount"][rows]
        ]

        product_probs = baseline[
            "product_transition"
        ][
            baseline["last_product"][rows]
        ]

        predicted_gap = baseline[
            "previous_gap"
        ][rows]

    else:

        raise ValueError(name)

    positions = np.arange(n)

    # 金额异常
    amount_nll = -np.log(
        amount_probs[positions, amount_target]
    )

    # 类别异常
    product_valid = product_target >= 0

    safe_product = np.maximum(
        product_target,
        0
    )

    product_nll = -np.log(
        product_probs[positions, safe_product]
    )

    product_nll = np.where(
        product_valid,
        product_nll,
        np.nan
    )

    # 时间异常
    standardized_error = (
        gap_target - predicted_gap
    ) / data["time_std"]

    time_huber = huber_score(
        standardized_error
    )

    combined = combine_scores(
        amount_nll,
        product_nll,
        time_huber
    )

    return {

        f"{name.lower()}_amount_nll":
            amount_nll,

        f"{name.lower()}_product_nll":
            product_nll,

        f"{name.lower()}_time_huber":
            time_huber,

        f"{name.lower()}_combined_raw":
            combined
    }


# ==================================================
# 8. 读取欺诈评价数据
# ==================================================

def load_evaluation_data(data, features):

    # 到这个步骤才读取欺诈标签
    previous = pd.read_parquet(
        BASE_DIR / "transformer_val_scores.parquet"
    )

    assert previous.index.is_unique

    assert len(previous) == len(features)

    assert previous.index.difference(
        features.index
    ).empty

    previous = previous.loc[
        features.index
    ].copy()

    raw_val = pd.read_parquet(
        BASE_DIR / "val_split.parquet",
        columns=[
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "isFraud"
        ]
    ).set_index("TransactionID")

    assert raw_val.index.is_unique

    raw_val = raw_val.loc[
        features.index
    ]

    for column in [
        "TransactionDT",
        "TransactionAmt",
        "isFraud"
    ]:

        assert np.array_equal(
            previous[column].to_numpy(),
            raw_val[column].to_numpy()
        )

    y = previous[
        "isFraud"
    ].to_numpy(dtype="int64")

    amount = previous[
        "TransactionAmt"
    ].to_numpy(dtype="float64")

    fit_mask = (
        previous["fusion_split"] == "development"
    ).to_numpy()

    check_mask = (
        previous["fusion_split"] == "check"
    ).to_numpy()

    assert np.all(fit_mask ^ check_mask)

    assert np.array_equal(
        data["val_rows"][fit_mask],
        data["dev_rows"]
    )

    assert np.array_equal(
        data["val_rows"][check_mask],
        data["check_rows"]
    )

    assert np.isin(y, [0, 1]).all()

    assert y.sum() == 4611

    assert np.isfinite(amount).all()

    data["val_data"] = previous

    data["fit_mask"] = fit_mask

    data["check_mask"] = check_mask

    data["amount"] = amount

    print("=" * 70)
    print("欺诈评价数据读取完成")
    print("=" * 70)

    print("验证集交易数量：", len(y))
    print("验证集欺诈数量：", y.sum())

    print("较早验证集数量：", fit_mask.sum())

    print("较晚验证集数量：", check_mask.sum())

    print("异常特征构建期间未使用欺诈标签")

    return previous, y, amount, fit_mask, check_mask


# ==================================================
# 9. 分析正常与欺诈交易的异常分布
# ==================================================

def analyze_distributions(
    features,
    y,
    check_mask
):

    columns = [
        "gen_amount_nll",
        "gen_product_nll",
        "gen_time_huber",
        "gen_combined_raw",
        "markov_combined_raw",
        "global_combined_raw"
    ]

    results = []

    for column in columns:

        values = features[
            column
        ].to_numpy(dtype="float64")

        for label in [0, 1]:

            group_mask = (
                check_mask & (y == label)
            )

            mask = (
                group_mask & np.isfinite(values)
            )

            valid = values[mask]

            if len(valid) == 0:

                continue

            results.append({

                "feature": column,

                "label": label,

                "count": len(valid),

                "coverage":
                    mask.sum() / group_mask.sum(),

                "mean": valid.mean(),

                "std": valid.std(),

                "median": np.median(valid),

                "p90": np.quantile(valid, 0.90),

                "p99": np.quantile(valid, 0.99)
            })

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "anomaly_distribution.csv",
        index=False
    )

    print("=" * 110)
    print("正常与欺诈交易异常分数分布")
    print("=" * 110)

    print(
        report.round(6).to_string(index=False)
    )

    return report


# ==================================================
# 10. 构建异常评分模型
# ==================================================

def build_score_dict(features, previous):

    mapping = {

        "ANOM_AMOUNT":
            "gen_amount_nll",

        "ANOM_PRODUCT":
            "gen_product_nll",

        "ANOM_TIME":
            "gen_time_huber",

        "ANOM_COMBINED":
            "gen_combined_raw",

        "ANOM_MARKOV":
            "markov_combined_raw",

        "ANOM_GLOBAL":
            "global_combined_raw"
    }

    scores = {}

    for name, column in mapping.items():

        scores[name] = normalize_score(
            features[column].to_numpy()
        )

    for name in BASELINE_MODELS:

        scores[name] = previous[
            name
        ].to_numpy(dtype="float64")

    for name, values in scores.items():

        assert len(values) == len(features)

        assert np.isfinite(values).all()

        assert (
            (values >= 0) & (values <= 1)
        ).all(), name

    return scores


# ==================================================
# 11. 统一欺诈识别评价
# ==================================================

def evaluate_models(
    data,
    features,
    scores,
    y,
    amount
):

    fit_mask = data["fit_mask"]

    check_mask = data["check_mask"]

    groups = build_groups(data)

    # 增加有无E1历史的对照分析
    has_e1 = (
        features["E1_history_length"].to_numpy() > 0
    )

    groups["E1_has_history"] = has_e1

    groups["E1_no_history"] = ~has_e1

    dev_results = []
    full_results = []
    check_results = []
    group_results = []
    threshold_results = []

    for name, score in scores.items():

        # ------------------------------------------
        # 11.1 开发集确定阈值
        # ------------------------------------------

        thresholds = find_thresholds(
            y[fit_mask],
            score[fit_mask]
        )

        threshold = thresholds["fpr1"]

        dev_result = evaluate(

            y[fit_mask],

            score[fit_mask],

            amount[fit_mask],

            threshold
        )

        dev_result["model"] = name

        dev_results.append(dev_result)

        threshold_results.append({

            "model": name,

            "strategy": "fpr1",

            "threshold": threshold
        })

        # ------------------------------------------
        # 11.2 完整验证集探索性评价
        # ------------------------------------------

        full_threshold = find_thresholds(
            y,
            score
        )["fpr1"]

        full_result = evaluate(
            y,
            score,
            amount,
            full_threshold
        )

        full_result["model"] = name

        full_results.append(full_result)

        # ------------------------------------------
        # 11.3 后半段固定阈值评价
        # ------------------------------------------

        check_result = evaluate(

            y[check_mask],

            score[check_mask],

            amount[check_mask],

            threshold
        )

        check_result["model"] = name

        check_results.append(check_result)

        # ------------------------------------------
        # 11.4 各交易群体评价
        # ------------------------------------------

        for group, group_mask in groups.items():

            mask = check_mask & group_mask

            if not mask.any():

                continue

            if len(np.unique(y[mask])) < 2:

                continue

            result = evaluate(
                y[mask],
                score[mask],
                amount[mask],
                threshold
            )

            result.update({

                "model": name,

                "group": group,

                "transaction_count":
                    int(mask.sum()),

                "fraud_count":
                    int(y[mask].sum())
            })

            group_results.append(result)

    dev_report = pd.DataFrame(dev_results)

    full_report = pd.DataFrame(full_results)

    check_report = pd.DataFrame(check_results)

    group_report = pd.DataFrame(group_results)

    # ----------------------------------------------
    # 11.5 仅使用开发集选择最佳异常模型
    # ----------------------------------------------

    candidates = dev_report[
        dev_report["model"].isin(
            ANOMALY_MODELS
        )
    ]

    selected = candidates.sort_values(

        ["recall", "ap", "amount_recall"],

        ascending=False

    ).iloc[0]["model"]

    (
        BASE_DIR / "anomaly_selected_model.txt"
    ).write_text(
        selected,
        encoding="utf-8"
    )

    reports = {

        "anomaly_development.csv":
            dev_report,

        "anomaly_full_comparison.csv":
            full_report,

        "anomaly_temporal_comparison.csv":
            check_report,

        "anomaly_group_comparison.csv":
            group_report,

        "anomaly_thresholds.csv":
            pd.DataFrame(threshold_results)
    }

    for filename, report in reports.items():

        report.to_csv(
            BASE_DIR / filename,
            index=False
        )

    # ----------------------------------------------
    # 11.6 输出统一评价结果
    # ----------------------------------------------

    columns = [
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
    ]

    for title, report in [

        ("开发集1%误报约束评价", dev_report),

        ("完整验证集探索性评价", full_report),

        ("后半段验证集固定阈值评价", check_report)
    ]:

        print("=" * 110)
        print(title)
        print("=" * 110)

        print(
            report[columns]
            .sort_values("recall", ascending=False)
            .round(6)
            .to_string(index=False)
        )

    # ----------------------------------------------
    # 11.7 输出重点群体结果
    # ----------------------------------------------

    focus_models = ANOMALY_MODELS + [

        "SOFT_BEST",

        "LGB",

        "HET_T3_WINDOW",

        "TR_SELF",

        "TR_E1"
    ]

    for group in [

        "cold_start",

        "cold_no_E6_past",

        "cold_seen_in_val",

        "long_tail",

        "E1_has_history",

        "E1_no_history"
    ]:

        subset = group_report[

            (group_report["group"] == group)

            & group_report["model"].isin(
                focus_models
            )
        ]

        print("=" * 110)

        print("后半段验证集分组：", group)

        print("=" * 110)

        print(
            subset[columns]
            .round(6)
            .to_string(index=False)
        )

    return selected


# ==================================================
# 12. 复核真实交易3341327
# ==================================================

def show_real_example(features):

    row = features.loc[3341327]

    print("=" * 70)
    print("真实交易3341327异常评分")
    print("=" * 70)

    columns = [

        "E1_history_length",

        "gen_amount_probability",

        "gen_product_probability",

        "gen_amount_nll",

        "gen_product_nll",

        "gen_time_signed_error",

        "gen_time_huber",

        "gen_combined_raw",

        "markov_combined_raw",

        "global_combined_raw"
    ]

    for column in columns:

        print(
            column,
            "：",
            row[column]
        )

    assert np.isclose(

        row["gen_amount_nll"],

        1.2136685848236084,

        atol=1e-4
    )

    assert np.isclose(

        row["gen_product_probability"],

        0.9882541,

        atol=1e-4
    )

    score = normalize_score(
        [row["gen_combined_raw"]]
    )[0]

    print("最终归一化异常评分：", score)

    print("真实交易预训练结果复核：通过")


# ==================================================
# 13. 主程序
# ==================================================

def main():

    start = time.time()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=512
    )

    args = parser.parse_args()

    assert args.batch_size > 0

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError("CUDA不可用")

    device = torch.device(args.device)

    torch.set_num_threads(10)

    set_seed(SEED)

    print("运行设备：", device)

    # ----------------------------------------------
    # 13.1 检查评分机制
    # ----------------------------------------------

    check_scoring()

    # ----------------------------------------------
    # 13.2 加载历史序列及自监督目标
    # ----------------------------------------------

    data = load_pretraining_data(device)

    # ----------------------------------------------
    # 13.3 加载预训练模型
    # ----------------------------------------------

    model = load_pretrained_model(data)

    # 只提取验证集异常特征
    # 避免把模型对自身训练数据的预测
    # 误认为折外异常特征
    rows = data["val_rows"]

    features = extract_transformer_features(

        model,

        data,

        rows,

        args.batch_size
    )

    # ----------------------------------------------
    # 13.4 计算简单基准异常分数
    # ----------------------------------------------

    baseline = build_simple_baselines(data)

    for name in ["GLOBAL", "MARKOV"]:

        simple_features = extract_simple_features(

            name,

            baseline,

            data,

            rows
        )

        for column, values in simple_features.items():

            features[column] = values

    # ----------------------------------------------
    # 13.5 保存不含欺诈标签的异常特征
    # ----------------------------------------------

    assert "isFraud" not in features.columns

    features.to_parquet(
        BASE_DIR / "transformer_anomaly_features.parquet"
    )

    print("异常特征构建及保存完成")
    print("特征文件不包含欺诈标签")

    # ----------------------------------------------
    # 13.6 读取欺诈评价标签
    # ----------------------------------------------

    (
        previous,
        y,
        amount,
        fit_mask,
        check_mask

    ) = load_evaluation_data(
        data,
        features
    )

    # ----------------------------------------------
    # 13.7 分析异常分数分布
    # ----------------------------------------------

    analyze_distributions(

        features,

        y,

        check_mask
    )

    # ----------------------------------------------
    # 13.8 构建异常评分
    # ----------------------------------------------

    scores = build_score_dict(
        features,
        previous
    )

    # ----------------------------------------------
    # 13.9 统一欺诈评价
    # ----------------------------------------------

    selected = evaluate_models(

        data,

        features,

        scores,

        y,

        amount
    )

    # ----------------------------------------------
    # 13.10 保存全部模型评分
    # ----------------------------------------------

    output = previous.copy()

    for name in ANOMALY_MODELS:

        output[name] = scores[name]

    output.to_parquet(

        BASE_DIR /
        "transformer_anomaly_val_scores.parquet"
    )

    # ----------------------------------------------
    # 13.11 真实交易复核
    # ----------------------------------------------

    show_real_example(features)

    print("=" * 70)
    print("Transformer生成式行为异常评分全部完成")
    print("=" * 70)

    print("评价交易数量：", len(features))

    print("异常评分模型数量：", len(ANOMALY_MODELS))

    print("全部评价模型数量：", len(scores))

    print("开发集选出的最佳异常模型：", selected)

    print("模型参数全部冻结")

    print("没有重新训练任何模型")

    print("没有生成训练集内拟合异常特征")

    print("欺诈标签仅用于评价及阈值选择")

    print("异常特征构建未使用欺诈标签")

    print("历史交易严格早于当前交易")

    print("较晚验证集采用固定阈值")

    print("测试集未参与实验")

    print("原始数据未被修改")

    print(
        "总耗时：",
        round(time.time() - start, 2),
        "秒"
    )

    print("全部实验结果已保存")

    print("=" * 70)


if __name__ == "__main__":

    main()