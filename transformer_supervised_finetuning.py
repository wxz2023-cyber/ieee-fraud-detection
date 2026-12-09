import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

from transformer_discriminative_baseline import (
    FraudTransformer,
    load_supervised_data,
    train_one_epoch,
    predict,
    build_groups
)

from gnn_mlp_baseline import (
    set_seed,
    evaluate,
    find_thresholds
)


BASE_DIR = Path(__file__).resolve().parent

SEED = 42
MAX_EPOCHS = 30
PATIENCE = 5

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001


# ==================================================
# 1. 定义实验配置
# ==================================================

EXPERIMENTS = {

    "GEN_FREEZE": {
        "freeze_encoder": True,
        "pos_weight": 1.0
    },

    "GEN_FT": {
        "freeze_encoder": False,
        "pos_weight": 1.0
    },

    "GEN_FT_W3": {
        "freeze_encoder": False,
        "pos_weight": 3.0
    }
}


BASELINE_MODELS = [
    "LGB",
    "CAT_D",
    "SOFT_BEST",
    "FUSE_GNN",
    "FUSE_CONTROL",
    "MLP_B",
    "SAGE_E1",
    "SAGE_ALL",
    "HET_MEAN",
    "HET_ATTN",
    "HET_T3_WINDOW",
    "HET_T5_WEIGHT",
    "TR_SELF",
    "TR_E1",
    "TR_E1_W3",
    "ANOM_COMBINED"
]


# ==================================================
# 2. 定义支持冻结编码器的Transformer
# ==================================================

class FineTuningTransformer(FraudTransformer):

    def __init__(
        self,
        encoder_config,
        freeze_encoder=False
    ):

        super().__init__(
            encoder_config=encoder_config,
            use_history=True
        )

        self.freeze_encoder = freeze_encoder

        if freeze_encoder:

            for parameter in (
                self.history_encoder.parameters()
            ):

                parameter.requires_grad_(False)

    def train(self, mode=True):

        # 正常切换模型训练或推理模式
        super().train(mode)

        # 如果编码器被冻结
        # 同时关闭编码器内部Dropout
        if self.freeze_encoder:

            self.history_encoder.eval()

        return self


# ==================================================
# 3. 加载预训练模型权重
# ==================================================

def load_pretrained_checkpoint(data):

    checkpoint = torch.load(
        BASE_DIR / "GEN_E1_pretrained.pt",
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["relation"] == "E1"

    assert (
        checkpoint["encoder_config"]
        == data["model_config"]
    )

    assert "encoder_state" in checkpoint

    assert checkpoint["best_epoch"] > 0

    print("=" * 70)
    print("生成式预训练权重加载完成")
    print("=" * 70)

    print(
        "预训练最佳Epoch：",
        checkpoint["best_epoch"]
    )

    print(
        "预训练最佳开发集Loss：",
        checkpoint["best_dev_loss"]
    )

    print(
        "编码器状态字典数量：",
        len(checkpoint["encoder_state"])
    )

    return checkpoint


# ==================================================
# 4. 构建微调模型
# ==================================================

def build_model(
    data,
    checkpoint,
    experiment
):

    device = data["x_num"].device

    model = FineTuningTransformer(
        encoder_config=data["model_config"],
        freeze_encoder=experiment["freeze_encoder"]
    ).to(device)

    # ----------------------------------------------
    # 4.1 加载预训练Transformer
    # ----------------------------------------------

    model.history_encoder.load_state_dict(
        checkpoint["encoder_state"],
        strict=True
    )

    # ----------------------------------------------
    # 4.2 检查预训练权重迁移是否成功
    # ----------------------------------------------

    current_state = (
        model.history_encoder.state_dict()
    )

    max_difference = 0.0

    for name, old_value in (
        checkpoint["encoder_state"].items()
    ):

        new_value = current_state[
            name
        ].detach().cpu()

        assert torch.equal(
            old_value,
            new_value
        ), name

        if old_value.is_floating_point():

            difference = (
                old_value - new_value
            ).abs().max().item()

            max_difference = max(
                max_difference,
                difference
            )

    assert max_difference == 0.0

    # ----------------------------------------------
    # 4.3 统计参数数量
    # ----------------------------------------------

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen_parameters = (
        total_parameters
        - trainable_parameters
    )

    print("预训练参数迁移：通过")

    print("权重最大差异：", max_difference)

    print("总参数数量：", total_parameters)

    print(
        "可训练参数数量：",
        trainable_parameters
    )

    print(
        "冻结参数数量：",
        frozen_parameters
    )

    if experiment["freeze_encoder"]:

        assert not any(
            p.requires_grad
            for p in (
                model.history_encoder.parameters()
            )
        )

    else:

        assert all(
            p.requires_grad
            for p in (
                model.history_encoder.parameters()
            )
        )

    return model


# ==================================================
# 5. 检查冻结与微调梯度
# ==================================================

def check_training_gradients(model):

    encoder_parameters = list(
        model.history_encoder.parameters()
    )

    head_parameters = (
        list(model.fusion.parameters())
        + list(model.classifier.parameters())
    )

    # 分类头必须具有有效梯度
    for parameter in head_parameters:

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

    head_has_gradient = any(
        p.grad.abs().sum().item() > 0
        for p in head_parameters
    )

    assert head_has_gradient

    if model.freeze_encoder:

        assert all(
            p.grad is None
            for p in encoder_parameters
        )

        assert not model.history_encoder.training

        print("冻结编码器无梯度：通过")
        print("冻结编码器Dropout已关闭")

    else:

        gradients = [
            p.grad
            for p in encoder_parameters
            if p.grad is not None
        ]

        assert len(gradients) > 0

        assert all(
            torch.isfinite(g).all().item()
            for g in gradients
        )

        assert any(
            g.abs().sum().item() > 0
            for g in gradients
        )

        print("预训练编码器有效梯度：通过")

    print("分类头梯度检查：通过")


# ==================================================
# 6. 检查编码器权重实际变化
# ==================================================

def measure_encoder_change(model, checkpoint):

    state = model.history_encoder.state_dict()

    maximum = 0.0

    squared_sum = 0.0

    initial_squared_sum = 0.0

    for name, old_value in (
        checkpoint["encoder_state"].items()
    ):

        if not old_value.is_floating_point():
            continue

        new_value = state[
            name
        ].detach().cpu()

        difference = (
            new_value.double()
            - old_value.double()
        )

        maximum = max(
            maximum,
            difference.abs().max().item()
        )

        squared_sum += (
            difference.square().sum().item()
        )

        initial_squared_sum += (
            old_value.double()
            .square().sum().item()
        )

    relative_change = (
        np.sqrt(squared_sum)
        / max(
            np.sqrt(initial_squared_sum),
            1e-12
        )
    )

    if model.freeze_encoder:

        assert maximum == 0.0

    else:

        assert maximum > 0.0

    return maximum, float(relative_change)


# ==================================================
# 7. 训练单个微调模型
# ==================================================

def train_experiment(
    name,
    experiment,
    data,
    checkpoint,
    batch_size
):

    set_seed(SEED)

    device = data["x_num"].device

    print("=" * 70)
    print("当前训练模型：", name)
    print("冻结编码器：", experiment["freeze_encoder"])
    print("正样本权重：", experiment["pos_weight"])
    print("=" * 70)

    model = build_model(
        data,
        checkpoint,
        experiment
    )

    trainable = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            experiment["pos_weight"],
            dtype=torch.float32,
            device=device
        )
    )

    train_rows = torch.as_tensor(
        data["train_rows"],
        dtype=torch.long,
        device=device
    )

    val_rows = data["val_rows"]

    fit_mask = data["fit_mask"]

    check_mask = data["check_mask"]

    dev_rows = val_rows[fit_mask]

    y_dev = data["labels"][dev_rows]

    generator = torch.Generator(
        device=device
    )

    generator.manual_seed(SEED)

    best_ap = -np.inf

    best_epoch = 0

    best_state = None

    bad_epochs = 0

    history = []

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    start = time.time()

    # ----------------------------------------------
    # 7.1 正式训练
    # ----------------------------------------------

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        epoch_start = time.time()

        # 复用之前判别式Transformer训练函数
        loss = train_one_epoch(
            model,
            optimizer,
            criterion,
            data,
            train_rows,
            batch_size,
            generator,
            check_gradient=False
        )

        # 第一轮完成后检查梯度
        if epoch == 1:

            check_training_gradients(model)

        dev_scores = predict(
            model,
            data,
            dev_rows,
            batch_size
        )

        dev_ap = average_precision_score(
            y_dev,
            dev_scores
        )

        dev_auc = roc_auc_score(
            y_dev,
            dev_scores
        )

        improved = dev_ap > best_ap

        if improved:

            best_ap = dev_ap

            best_epoch = epoch

            bad_epochs = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

        else:

            bad_epochs += 1

        seconds = time.time() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": loss,
            "dev_ap": dev_ap,
            "dev_roc_auc": dev_auc,
            "seconds": seconds
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {loss:.6f} | "
            f"AP {dev_ap:.6f} | "
            f"ROC-AUC {dev_auc:.6f} | "
            f"{seconds:.2f}s"
            + (" | Best" if improved else "")
        )

        pd.DataFrame(history).to_csv(
            BASE_DIR / f"{name}_history.csv",
            index=False
        )

        if bad_epochs >= PATIENCE:

            print("触发提前停止")

            break

    train_seconds = time.time() - start

    assert best_state is not None

    peak_memory = (
        torch.cuda.max_memory_allocated(device)
        / 1024 ** 3
        if device.type == "cuda"
        else 0.0
    )

    # ----------------------------------------------
    # 7.2 恢复最佳模型参数
    # ----------------------------------------------

    model.load_state_dict(best_state)

    max_change, relative_change = (
        measure_encoder_change(
            model,
            checkpoint
        )
    )

    print(
        "编码器最大参数变化：",
        max_change
    )

    print(
        "编码器相对参数变化：",
        relative_change
    )

    # ----------------------------------------------
    # 7.3 保存最佳模型
    # ----------------------------------------------

    model_config = {
        "encoder_config": data["model_config"],
        "use_history": True
    }

    model_path = BASE_DIR / f"{name}_model.pt"

    torch.save({

        "model_state": best_state,

        "model_config": model_config,

        "experiment": experiment,

        "relation": "E1",

        "initialization":
            "GEN_E1_pretrained",

        "pretraining_epoch":
            checkpoint["best_epoch"],

        "best_epoch": best_epoch,

        "best_dev_ap": float(best_ap)

    }, model_path)

    # ----------------------------------------------
    # 7.4 重新加载检查
    # ----------------------------------------------

    restored_checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    # 推理时可以使用原始FraudTransformer
    restored_model = FraudTransformer(
        **restored_checkpoint["model_config"]
    ).to(device)

    restored_model.load_state_dict(
        restored_checkpoint["model_state"],
        strict=True
    )

    old_scores = predict(
        model,
        data,
        dev_rows,
        batch_size
    )

    restored_scores = predict(
        restored_model,
        data,
        dev_rows,
        batch_size
    )

    max_score_gap = np.max(
        np.abs(
            old_scores - restored_scores
        )
    )

    restored_ap = average_precision_score(
        y_dev,
        restored_scores
    )

    assert max_score_gap < 1e-5

    assert abs(
        restored_ap - best_ap
    ) < 1e-5

    # ----------------------------------------------
    # 7.5 预测后半段验证集
    # ----------------------------------------------

    scores = np.empty(
        len(val_rows),
        dtype="float64"
    )

    scores[fit_mask] = restored_scores

    scores[check_mask] = predict(
        restored_model,
        data,
        val_rows[check_mask],
        batch_size
    )

    assert np.isfinite(scores).all()

    # ----------------------------------------------
    # 7.6 保存逐笔预测分数
    # ----------------------------------------------

    pd.DataFrame({

        "TransactionID":
            data["val_data"].index,

        "isFraud":
            data["labels"][val_rows],

        "fraud_score":
            scores

    }).to_csv(
        BASE_DIR / f"{name}_predictions.csv",
        index=False
    )

    result = {

        "model": name,

        "freeze_encoder":
            experiment["freeze_encoder"],

        "pos_weight":
            experiment["pos_weight"],

        "best_epoch":
            best_epoch,

        "best_dev_ap":
            best_ap,

        "parameter_count":
            sum(
                p.numel()
                for p in model.parameters()
            ),

        "trainable_parameters":
            sum(
                p.numel()
                for p in trainable
            ),

        "encoder_max_change":
            max_change,

        "encoder_relative_change":
            relative_change,

        "max_score_gap":
            max_score_gap,

        "train_seconds":
            train_seconds,

        "peak_memory_gb":
            peak_memory,

        "batch_size":
            batch_size
    }

    print("=" * 70)

    print("最佳Epoch：", best_epoch)

    print("最佳开发集AP：", best_ap)

    print("重新加载AP：", restored_ap)

    print("最大预测差异：", max_score_gap)

    print("预测一致性检查：通过")

    print("=" * 70)

    return scores, result


# ==================================================
# 8. 加载已有模型预测结果
# ==================================================

def load_previous_scores(data):

    previous = pd.read_parquet(
        BASE_DIR /
        "transformer_anomaly_val_scores.parquet"
    )

    val_data = data["val_data"]

    assert previous.index.is_unique

    assert len(previous) == len(val_data)

    assert previous.index.difference(
        val_data.index
    ).empty

    previous = previous.loc[
        val_data.index
    ].copy()

    metadata_columns = [
        "isFraud",
        "TransactionDT",
        "TransactionAmt",
        "E6_train_support",
        "E6_valid",
        "fusion_split"
    ]

    for col in metadata_columns:

        pd.testing.assert_series_equal(
            previous[col],
            val_data[col],
            check_dtype=False
        )

    scores = {
        name: previous[name].to_numpy(
            dtype="float64"
        )
        for name in BASELINE_MODELS
    }

    for name, score in scores.items():

        assert np.isfinite(score).all(), name

        assert (
            (score >= 0) & (score <= 1)
        ).all(), name

    print("已有模型预测数量：", len(scores))

    print("交易ID及标签一致性检查：通过")

    return previous, scores


# ==================================================
# 9. 统一评价所有模型
# ==================================================

def evaluate_models(data, scores):

    y = data["labels"][
        data["val_rows"]
    ]

    amount = data["amount"]

    fit_mask = data["fit_mask"]

    check_mask = data["check_mask"]

    groups = build_groups(data)

    dev_results = []

    full_results = []

    check_results = []

    group_results = []

    local_results = []

    threshold_results = []

    for name, score in scores.items():

        assert len(score) == len(y)

        assert np.isfinite(score).all()

        # ------------------------------------------
        # 9.1 较早验证集确定分类阈值
        # ------------------------------------------

        threshold = find_thresholds(
            y[fit_mask],
            score[fit_mask]
        )["fpr1"]

        threshold_results.append({
            "model": name,
            "strategy": "fpr1",
            "threshold": threshold
        })

        result = evaluate(
            y[fit_mask],
            score[fit_mask],
            amount[fit_mask],
            threshold
        )

        result["model"] = name

        dev_results.append(result)

        # ------------------------------------------
        # 9.2 后半段验证集固定阈值评价
        # ------------------------------------------

        result = evaluate(
            y[check_mask],
            score[check_mask],
            amount[check_mask],
            threshold
        )

        result["model"] = name

        check_results.append(result)

        # ------------------------------------------
        # 9.3 完整验证集探索性评价
        # ------------------------------------------

        full_threshold = find_thresholds(
            y,
            score
        )["fpr1"]

        result = evaluate(
            y,
            score,
            amount,
            full_threshold
        )

        result["model"] = name

        full_results.append(result)

        # ------------------------------------------
        # 9.4 各群体固定阈值评价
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
                "transaction_count": int(mask.sum()),
                "fraud_count": int(y[mask].sum())
            })

            group_results.append(result)

            # --------------------------------------
            # 9.5 相同子群体误报约束探索性评价
            # --------------------------------------

            local_threshold = find_thresholds(
                y[mask],
                score[mask]
            )["fpr1"]

            result = evaluate(
                y[mask],
                score[mask],
                amount[mask],
                local_threshold
            )

            result.update({
                "model": name,
                "group": group
            })

            local_results.append(result)

    dev_report = pd.DataFrame(dev_results)

    full_report = pd.DataFrame(full_results)

    check_report = pd.DataFrame(check_results)

    group_report = pd.DataFrame(group_results)

    local_report = pd.DataFrame(local_results)

    # ----------------------------------------------
    # 9.6 开发集选择最佳微调模型
    # ----------------------------------------------

    candidates = dev_report[
        dev_report["model"].isin(
            EXPERIMENTS.keys()
        )
    ]

    selected = candidates.sort_values(
        ["recall", "ap", "amount_recall"],
        ascending=False
    ).iloc[0]["model"]

    (
        BASE_DIR / "finetuning_selected_model.txt"
    ).write_text(
        selected,
        encoding="utf-8"
    )

    # ----------------------------------------------
    # 9.7 保存评价报告
    # ----------------------------------------------

    reports = {

        "finetuning_development.csv":
            dev_report,

        "finetuning_full_comparison.csv":
            full_report,

        "finetuning_temporal_comparison.csv":
            check_report,

        "finetuning_group_comparison.csv":
            group_report,

        "finetuning_subgroup_fpr.csv":
            local_report,

        "finetuning_thresholds.csv":
            pd.DataFrame(threshold_results)
    }

    for filename, report in reports.items():

        report.to_csv(
            BASE_DIR / filename,
            index=False
        )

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
            .sort_values(
                "recall",
                ascending=False
            )
            .round(6)
            .to_string(index=False)
        )

    focus_models = [
        "SOFT_BEST",
        "LGB",
        "HET_MEAN",
        "HET_T3_WINDOW",
        "TR_SELF",
        "TR_E1",
        "TR_E1_W3",
        "GEN_FREEZE",
        "GEN_FT",
        "GEN_FT_W3"
    ]

    for group in [
        "cold_start",
        "cold_no_E6_past",
        "cold_seen_in_val",
        "long_tail"
    ]:

        subset = group_report[
            (group_report["group"] == group)
            & group_report["model"].isin(
                focus_models
            )
        ]

        print("=" * 110)

        print(
            "后半段验证集群体评价：",
            group
        )

        print("=" * 110)

        print(
            subset[columns]
            .round(6)
            .to_string(index=False)
        )

        local_subset = local_report[
            (local_report["group"] == group)
            & local_report["model"].isin(
                focus_models
            )
        ]

        print("子群体1%误报约束探索性比较：")

        print(
            local_subset[[
                "model",
                "recall",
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

    return selected, check_report


# ==================================================
# 10. 分析预训练带来的增量价值
# ==================================================

def analyze_improvement(check_report):

    pairs = [

        ("TR_E1", "GEN_FREEZE"),

        ("TR_E1", "GEN_FT"),

        ("TR_E1_W3", "GEN_FT_W3"),

        ("GEN_FREEZE", "GEN_FT"),

        ("GEN_FT", "GEN_FT_W3")
    ]

    indexed = check_report.set_index(
        "model"
    )

    results = []

    for baseline, candidate in pairs:

        old = indexed.loc[baseline]

        new = indexed.loc[candidate]

        results.append({

            "baseline":
                baseline,

            "candidate":
                candidate,

            "baseline_ap":
                old["ap"],

            "candidate_ap":
                new["ap"],

            "delta_ap":
                new["ap"] - old["ap"],

            "relative_ap_improvement":
                (
                    new["ap"] - old["ap"]
                ) / max(old["ap"], 1e-12),

            "delta_recall":
                new["recall"] - old["recall"],

            "delta_precision":
                new["precision"] - old["precision"],

            "delta_f1":
                new["f1"] - old["f1"],

            "delta_fpr":
                new["fpr"] - old["fpr"],

            "delta_amount_recall":
                (
                    new["amount_recall"]
                    - old["amount_recall"]
                ),

            "delta_tp":
                int(new["tp"] - old["tp"]),

            "delta_fp":
                int(new["fp"] - old["fp"]),

            "candidate_fpr":
                new["fpr"],

            "satisfy_fpr_limit":
                bool(new["fpr"] <= 0.01)
        })

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR /
        "finetuning_improvement.csv",
        index=False
    )

    print("=" * 120)
    print("生成式预训练增量价值分析")
    print("=" * 120)

    print(
        report.round(6)
        .to_string(index=False)
    )

    return report


# ==================================================
# 11. 主程序
# ==================================================

def main():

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

    print("PyTorch版本：", torch.__version__)

    print("训练设备：", device)

    if device.type == "cuda":

        print(
            "GPU名称：",
            torch.cuda.get_device_name(0)
        )

    # ----------------------------------------------
    # 11.1 加载监督训练数据
    # ----------------------------------------------

    data = load_supervised_data(device)

    assert data["relation_index"] == (
        data["relations"].index("E1")
    )

    # ----------------------------------------------
    # 11.2 加载生成式预训练权重
    # ----------------------------------------------

    checkpoint = load_pretrained_checkpoint(
        data
    )

    # ----------------------------------------------
    # 11.3 加载已有模型预测分数
    # ----------------------------------------------

    previous, scores = load_previous_scores(
        data
    )

    # ----------------------------------------------
    # 11.4 依次训练三个微调模型
    # ----------------------------------------------

    training_results = []

    for name, experiment in (
        EXPERIMENTS.items()
    ):

        prediction, result = train_experiment(

            name,

            experiment,

            data,

            checkpoint,

            args.batch_size
        )

        scores[name] = prediction

        training_results.append(result)

        pd.DataFrame(training_results).to_csv(

            BASE_DIR /
            "finetuning_training_summary.csv",

            index=False
        )

        if device.type == "cuda":

            torch.cuda.empty_cache()

    # ----------------------------------------------
    # 11.5 输出训练汇总
    # ----------------------------------------------

    print("=" * 120)
    print("生成式Transformer监督微调训练汇总")
    print("=" * 120)

    print(
        pd.DataFrame(training_results)
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 11.6 统一评价所有模型
    # ----------------------------------------------

    selected, check_report = (
        evaluate_models(
            data,
            scores
        )
    )

    # ----------------------------------------------
    # 11.7 分析预训练增量价值
    # ----------------------------------------------

    analyze_improvement(
        check_report
    )

    # ----------------------------------------------
    # 11.8 保存全部预测分数
    # ----------------------------------------------

    output = previous.copy()

    for name in EXPERIMENTS:

        output[name] = scores[name]

    output.to_parquet(

        BASE_DIR /
        "transformer_finetuning_val_scores.parquet"
    )

    print("=" * 70)

    print("生成式Transformer监督微调全部完成")

    print("=" * 70)

    print(
        "新增训练模型数量：",
        len(EXPERIMENTS)
    )

    print(
        "全部评价模型数量：",
        len(scores)
    )

    print(
        "开发集选出的最佳微调模型：",
        selected
    )

    print("预训练权重迁移检查：通过")

    print("冻结编码器检查：通过")

    print("全参数微调检查：通过")

    print("编码器参数变化检查：通过")

    print("全部模型预测一致性检查：通过")

    print("异常分数未参与本次模型训练")

    print("历史欺诈标签未参与序列编码")

    print("较晚验证集未参与梯度训练或提前停止")

    print("测试集未参与实验")

    print("原始数据未被修改")

    print("全部实验结果已保存")

    print("=" * 70)


if __name__ == "__main__":

    main()