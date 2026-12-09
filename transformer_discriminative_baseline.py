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

from transformer_input_encoder import (
    TransactionTransformer,
    load_sequence_data
)

from gnn_mlp_baseline import (
    set_seed,
    evaluate,
    find_thresholds,
    build_summary
)


BASE_DIR = Path(__file__).resolve().parent

SEED = 42
MAX_EPOCHS = 30
PATIENCE = 5

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

EXPERIMENTS = {
    "TR_SELF": {
        "use_history": False,
        "pos_weight": 1.0
    },
    "TR_E1": {
        "use_history": True,
        "pos_weight": 1.0
    },
    "TR_E1_W3": {
        "use_history": True,
        "pos_weight": 3.0
    }
}


# ==================================================
# 1. 定义判别式Transformer模型
# ==================================================

class FraudTransformer(nn.Module):

    def __init__(
        self,
        encoder_config,
        use_history=True
    ):
        super().__init__()

        self.use_history = use_history

        hidden_dim = encoder_config["hidden_dim"]
        dropout = encoder_config["dropout"]

        # 复用历史Transformer编码器
        self.history_encoder = TransactionTransformer(
            **encoder_config
        )

        # 当前交易128维 + 历史行为128维
        self.fusion = nn.Sequential(
            nn.Linear(
                hidden_dim * 2,
                hidden_dim
            ),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Linear(
            hidden_dim,
            1
        )

    def forward(
        self,
        x_num,
        x_cat,
        times,
        rows,
        history_ids
    ):

        # ------------------------------------------
        # 1.1 编码当前交易
        # ------------------------------------------

        transaction_encoder = (
            self.history_encoder
            .input_encoder
            .transaction_encoder
        )

        current_h = transaction_encoder(
            x_num[rows],
            x_cat[rows]
        )

        # [B, 128]

        # ------------------------------------------
        # 1.2 编码历史交易
        # ------------------------------------------

        if not self.use_history:

            # TR_SELF仅使用BOS
            # 不向Transformer提供任何历史交易
            history_ids = history_ids[:, :0]

        history_h = self.history_encoder(
            x_num,
            x_cat,
            times,
            history_ids
        )

        # [B, 128]

        # ------------------------------------------
        # 1.3 拼接当前交易与历史行为
        # ------------------------------------------

        combined = torch.cat(
            [
                current_h,
                history_h
            ],
            dim=1
        )

        # [B, 256]

        # ------------------------------------------
        # 1.4 欺诈风险预测
        # ------------------------------------------

        h = self.fusion(combined)

        logits = self.classifier(h)

        return logits.squeeze(-1)


# ==================================================
# 2. 加载监督训练数据
# ==================================================

def load_supervised_data(device):

    data = load_sequence_data(device)

    labels = np.load(
        BASE_DIR / "gnn_node_labels.npy"
    )

    assert labels.ndim == 1
    assert len(labels) == len(data["node_ids"])
    assert np.isin(labels, [0, 1]).all()

    data["labels"] = labels

    data["y_tensor"] = torch.from_numpy(
        labels
    ).to(
        device=device,
        dtype=torch.float32
    )

    # 复用GNN阶段最终预测结果
    previous = pd.read_parquet(
        BASE_DIR / "gnn_final_val_scores.parquet"
    )

    assert previous.index.is_unique

    val_ids = data["node_ids"][
        data["val_rows"]
    ]

    assert len(previous) == len(val_ids)

    assert previous.index.difference(
        pd.Index(val_ids)
    ).empty

    previous = previous.loc[val_ids].copy()

    # 验证标签和交易ID一致
    assert np.array_equal(
        previous["isFraud"].to_numpy(),
        labels[data["val_rows"]]
    )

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

    raw_val = raw_val.loc[val_ids]

    for col in [
        "TransactionDT",
        "TransactionAmt",
        "isFraud"
    ]:

        assert np.array_equal(
            raw_val[col].to_numpy(),
            previous[col].to_numpy()
        )

    dev_mask = (
        previous["fusion_split"]
        == "development"
    ).to_numpy()

    check_mask = (
        previous["fusion_split"]
        == "check"
    ).to_numpy()

    assert np.all(dev_mask ^ check_mask)

    assert (
        previous.loc[
            dev_mask, "TransactionDT"
        ].max()
        <
        previous.loc[
            check_mask, "TransactionDT"
        ].min()
    )

    y_val = labels[data["val_rows"]]

    assert len(np.unique(y_val[dev_mask])) == 2
    assert len(np.unique(y_val[check_mask])) == 2

    data["val_data"] = previous
    data["fit_mask"] = dev_mask
    data["check_mask"] = check_mask

    data["amount"] = previous[
        "TransactionAmt"
    ].to_numpy(dtype="float64")

    assert np.isfinite(data["amount"]).all()
    assert (data["amount"] >= 0).all()

    data["relation_index"] = (
        data["relations"].index("E1")
    )

    print("=" * 70)
    print("Transformer监督训练数据加载完成")
    print("=" * 70)

    print("训练集交易数量：", len(data["train_rows"]))

    print(
        "训练集欺诈数量：",
        labels[data["train_rows"]].sum()
    )

    print("验证集交易数量：", len(y_val))

    print("验证集欺诈数量：", y_val.sum())

    print("较早验证集数量：", dev_mask.sum())

    print("较晚验证集数量：", check_mask.sum())

    print("数据一致性检查：通过")

    return data


# ==================================================
# 3. 统一模型前向传播
# ==================================================

def forward_batch(model, data, rows):

    relation_index = data["relation_index"]

    history_ids = data["history_ids"][
        rows,
        relation_index,
        :
    ]

    logits = model(
        data["x_num"],
        data["x_cat"],
        data["times"],
        rows,
        history_ids
    )

    return logits


# ==================================================
# 4. 模型批量预测
# ==================================================

@torch.no_grad()
def predict(
    model,
    data,
    rows,
    batch_size
):

    model.eval()

    device = data["x_num"].device

    rows = torch.as_tensor(
        rows,
        dtype=torch.long,
        device=device
    )

    predictions = []

    for batch_rows in rows.split(batch_size):

        logits = forward_batch(
            model,
            data,
            batch_rows
        )

        scores = torch.sigmoid(logits)

        predictions.append(
            scores.cpu().numpy()
        )

    scores = np.concatenate(
        predictions
    ).astype("float64")

    assert np.isfinite(scores).all()

    assert (
        (scores >= 0) & (scores <= 1)
    ).all()

    return scores


# ==================================================
# 5. 验证梯度是否真正传播到Transformer
# ==================================================

def check_gradients(model):

    encoder = model.history_encoder

    parameters = {
        "交易Embedding":
            encoder.input_encoder
            .transaction_encoder
            .category_encoder
            .embedding.weight,

        "BOS":
            encoder.input_encoder.bos,

        "位置Embedding":
            encoder.input_encoder
            .position_embedding.weight,

        "时间编码器":
            encoder.input_encoder
            .temporal_encoder.network[0].weight,

        "Transformer注意力层":
            encoder.transformer
            .layers[0]
            .self_attn.in_proj_weight,

        "分类层":
            model.classifier.weight
    }

    print("=" * 60)
    print("反向传播梯度检查")
    print("=" * 60)

    for name, parameter in parameters.items():

        grad = parameter.grad

        if grad is None:

            print(name, "：无梯度")

            assert (
                not model.use_history
                and name == "时间编码器"
            )

            continue

        assert torch.isfinite(grad).all()

        grad_norm = grad.norm().item()

        print(
            name,
            "梯度范数：",
            round(grad_norm, 8)
        )

        if model.use_history:

            assert grad_norm > 0, (
                f"{name}梯度为0"
            )

    print("梯度检查：通过")


# ==================================================
# 6. 训练一个Epoch
# ==================================================

def train_one_epoch(
    model,
    optimizer,
    criterion,
    data,
    train_rows,
    batch_size,
    generator,
    check_gradient=False
):

    model.train()

    device = data["x_num"].device

    order = torch.randperm(
        len(train_rows),
        generator=generator,
        device=device
    )

    shuffled_rows = train_rows[order]

    total_loss = torch.zeros(
        (),
        device=device
    )

    for step, batch_rows in enumerate(
        shuffled_rows.split(batch_size)
    ):

        batch_y = data["y_tensor"][batch_rows]

        optimizer.zero_grad(
            set_to_none=True
        )

        # 前向传播
        logits = forward_batch(
            model,
            data,
            batch_rows
        )

        # 计算损失
        loss = criterion(
            logits,
            batch_y
        )

        # 反向传播
        loss.backward()

        # 第一轮的第一个Batch检查梯度
        if check_gradient and step == 0:

            check_gradients(model)

        # 梯度裁剪
        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
            error_if_nonfinite=True
        )

        # 更新模型全部参数
        optimizer.step()

        total_loss += (
            loss.detach()
            * len(batch_rows)
        )

    mean_loss = (
        total_loss.item()
        / len(train_rows)
    )

    assert np.isfinite(mean_loss)

    return mean_loss


# ==================================================
# 7. 训练单个Transformer模型
# ==================================================

def train_experiment(
    name,
    experiment,
    data,
    batch_size
):

    set_seed(SEED)

    device = data["x_num"].device

    # 独立随机生成器
    # 保证各组实验的训练样本打乱顺序一致
    generator = torch.Generator(
        device=device
    )

    generator.manual_seed(SEED)

    config = {
        "encoder_config": dict(
            data["model_config"]
        ),
        "use_history": experiment["use_history"]
    }

    model = FraudTransformer(
        **config
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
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

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 70)
    print("当前训练模型：", name)
    print("使用历史序列：", experiment["use_history"])
    print("正样本权重：", experiment["pos_weight"])
    print("可训练参数数量：", parameter_count)
    print("Batch Size：", batch_size)
    print("=" * 70)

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
        1, MAX_EPOCHS + 1
    ):

        epoch_start = time.time()

        train_loss = train_one_epoch(
            model,
            optimizer,
            criterion,
            data,
            train_rows,
            batch_size,
            generator,
            check_gradient=(epoch == 1)
        )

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
            "train_loss": train_loss,
            "dev_ap": dev_ap,
            "dev_roc_auc": dev_auc,
            "seconds": seconds
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {train_loss:.6f} | "
            f"AP {dev_ap:.6f} | "
            f"ROC-AUC {dev_auc:.6f} | "
            f"{seconds:.2f}s"
            + (" | Best" if improved else "")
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
    # 7.2 恢复最佳模型
    # ----------------------------------------------

    model.load_state_dict(best_state)

    model_path = BASE_DIR / f"{name}_model.pt"

    torch.save({
        "model_state": best_state,
        "model_config": config,
        "experiment": experiment,
        "relation": "E1",
        "best_epoch": best_epoch,
        "best_dev_ap": float(best_ap)
    }, model_path)

    # ----------------------------------------------
    # 7.3 重新加载模型检查预测一致性
    # ----------------------------------------------

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    restored_model = FraudTransformer(
        **checkpoint["model_config"]
    ).to(device)

    restored_model.load_state_dict(
        checkpoint["model_state"]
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
    # 7.4 预测后半段验证集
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
    # 7.5 保存实验结果
    # ----------------------------------------------

    pd.DataFrame(history).to_csv(
        BASE_DIR / f"{name}_history.csv",
        index=False
    )

    pd.DataFrame({
        "TransactionID": data["val_data"].index,
        "isFraud": data["labels"][val_rows],
        "fraud_score": scores
    }).to_csv(
        BASE_DIR / f"{name}_predictions.csv",
        index=False
    )

    result = {
        "model": name,
        "use_history": experiment["use_history"],
        "pos_weight": experiment["pos_weight"],
        "best_epoch": best_epoch,
        "best_dev_ap": best_ap,
        "parameter_count": parameter_count,
        "train_seconds": train_seconds,
        "peak_memory_gb": peak_memory,
        "max_score_gap": max_score_gap
    }

    print("=" * 60)
    print("最佳Epoch：", best_epoch)
    print("最佳开发集AP：", best_ap)
    print("重新加载后AP：", restored_ap)
    print("最大预测误差：", max_score_gap)
    print("预测一致性检查：通过")
    print("GPU峰值显存GiB：", peak_memory)
    print("训练耗时：", train_seconds)

    return scores, result


# ==================================================
# 8. 构建冷启动及长尾群体
# ==================================================

def build_groups(data):

    val_data = data["val_data"]

    support = pd.to_numeric(
        val_data["E6_train_support"]
    ).to_numpy(
        dtype="float64",
        na_value=np.nan
    )

    valid = val_data[
        "E6_valid"
    ].to_numpy(dtype=bool)

    cold = valid & (support == 0)

    long_tail = (
        valid
        & (support >= 1)
        & (support <= 4)
    )

    medium = (
        valid
        & (support >= 5)
        & (support <= 19)
    )

    head = valid & (support >= 20)

    missing = ~valid

    # 根据Transformer历史长度判断
    # 当前交易是否存在真实的E6历史
    e6_index = data["relations"].index("E6")

    val_rows = torch.as_tensor(
        data["val_rows"],
        dtype=torch.long,
        device=data["x_num"].device
    )

    e6_lengths = data["history_lengths"][
        val_rows,
        e6_index
    ].cpu().numpy()

    real_cold = cold & (e6_lengths == 0)

    seen_in_val = cold & (e6_lengths > 0)

    assert cold.sum() == 12367
    assert long_tail.sum() == 16113

    assert real_cold.sum() == 8612
    assert seen_in_val.sum() == 3755

    assert (
        cold.sum()
        + long_tail.sum()
        + medium.sum()
        + head.sum()
        + missing.sum()
        == len(val_data)
    )

    return {
        "cold_start": cold,
        "cold_no_E6_past": real_cold,
        "cold_seen_in_val": seen_in_val,
        "long_tail": long_tail,
        "medium": medium,
        "head": head,
        "missing": missing
    }


# ==================================================
# 9. 统一评价所有模型
# ==================================================

def evaluate_models(data, score_dict):

    y = data["labels"][data["val_rows"]]

    amount = data["amount"]

    fit_mask = data["fit_mask"]
    check_mask = data["check_mask"]

    groups = build_groups(data)

    dev_results = []
    full_results = []
    check_results = []
    group_results = []
    threshold_results = []
    local_results = []

    for name, scores in score_dict.items():

        assert len(scores) == len(y)
        assert np.isfinite(scores).all()

        # ------------------------------------------
        # 9.1 开发集确定业务阈值
        # ------------------------------------------

        dev_thresholds = find_thresholds(
            y[fit_mask],
            scores[fit_mask]
        )

        result = evaluate(
            y[fit_mask],
            scores[fit_mask],
            amount[fit_mask],
            dev_thresholds["fpr1"]
        )

        result["model"] = name

        dev_results.append(result)

        # ------------------------------------------
        # 9.2 后半段固定阈值评价
        # ------------------------------------------

        for strategy, threshold in (
            dev_thresholds.items()
        ):

            result = evaluate(
                y[check_mask],
                scores[check_mask],
                amount[check_mask],
                threshold
            )

            result.update({
                "model": name,
                "strategy": strategy
            })

            check_results.append(result)

            threshold_results.append({
                "model": name,
                "strategy": strategy,
                "threshold": threshold
            })

        # ------------------------------------------
        # 9.3 完整验证集探索性评价
        # ------------------------------------------

        full_thresholds = find_thresholds(
            y,
            scores
        )

        for strategy, threshold in (
            full_thresholds.items()
        ):

            result = evaluate(
                y,
                scores,
                amount,
                threshold
            )

            result.update({
                "model": name,
                "strategy": strategy
            })

            full_results.append(result)

        # ------------------------------------------
        # 9.4 冷启动与长尾评价
        # ------------------------------------------

        for group, group_mask in groups.items():

            mask = check_mask & group_mask

            if not mask.any():
                continue

            result = evaluate(
                y[mask],
                scores[mask],
                amount[mask],
                dev_thresholds["fpr1"]
            )

            result.update({
                "model": name,
                "group": group,
                "transaction_count": int(
                    mask.sum()
                ),
                "fraud_count": int(
                    y[mask].sum()
                )
            })

            group_results.append(result)

            # 相同子群体1%误报约束比较
            # 仅用于探索性排序诊断
            if len(np.unique(y[mask])) == 2:

                local_threshold = find_thresholds(
                    y[mask],
                    scores[mask]
                )["fpr1"]

                result = evaluate(
                    y[mask],
                    scores[mask],
                    amount[mask],
                    local_threshold
                )

                result.update({
                    "model": name,
                    "group": group
                })

                local_results.append(result)

    # ----------------------------------------------
    # 9.5 开发集选择最佳历史Transformer
    # ----------------------------------------------

    dev_report = pd.DataFrame(dev_results)

    candidates = dev_report[
        dev_report["model"].isin([
            "TR_E1",
            "TR_E1_W3"
        ])
    ]

    best_model = candidates.sort_values(
        ["recall", "ap", "amount_recall"],
        ascending=False
    ).iloc[0]["model"]

    full_report = pd.DataFrame(full_results)

    check_report = pd.DataFrame(check_results)

    group_report = pd.DataFrame(group_results)

    local_report = pd.DataFrame(local_results)

    full_summary = build_summary(full_report)

    check_summary = build_summary(check_report)

    # ----------------------------------------------
    # 9.6 保存全部评价结果
    # ----------------------------------------------

    reports = {
        "transformer_dev_report.csv":
            dev_report,

        "transformer_full_comparison.csv":
            full_report,

        "transformer_temporal_comparison.csv":
            check_report,

        "transformer_full_summary.csv":
            full_summary,

        "transformer_temporal_summary.csv":
            check_summary,

        "transformer_group_comparison.csv":
            group_report,

        "transformer_subgroup_fpr.csv":
            local_report,

        "transformer_thresholds.csv":
            pd.DataFrame(threshold_results)
    }

    for filename, report in reports.items():

        report.to_csv(
            BASE_DIR / filename,
            index=False
        )

    (
        BASE_DIR /
        "transformer_selected_model.txt"
    ).write_text(
        best_model,
        encoding="utf-8"
    )

    # ----------------------------------------------
    # 9.7 输出较早验证集结果
    # ----------------------------------------------

    print("=" * 110)
    print("较早验证集1%误报约束评价")
    print("=" * 110)

    print(
        dev_report[[
            "model",
            "ap",
            "recall",
            "fpr",
            "amount_recall"
        ]]
        .sort_values(
            "recall",
            ascending=False
        )
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 9.8 输出完整验证集排行榜
    # ----------------------------------------------

    print("=" * 110)
    print("完整验证集探索性排行榜")
    print("=" * 110)

    print(
        full_summary[[
            "model",
            "ap",
            "roc_auc",
            "max_f1_f1",
            "p80_recall",
            "fpr1_recall",
            "fpr1_amount_recall"
        ]]
        .sort_values(
            "fpr1_recall",
            ascending=False
        )
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 9.9 后半段固定阈值评价
    # ----------------------------------------------

    print("=" * 110)
    print("后半段验证集固定阈值评价")
    print("=" * 110)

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

    # ----------------------------------------------
    # 9.10 输出关键群体结果
    # ----------------------------------------------

    for group in [
        "cold_start",
        "cold_no_E6_past",
        "cold_seen_in_val",
        "long_tail"
    ]:

        subset = group_report[
            group_report["group"] == group
        ]

        print("=" * 110)
        print("后半段验证集分组：", group)
        print("=" * 110)

        print(
            subset[[
                "model",
                "ap",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "fpr",
                "amount_recall"
            ]]
            .round(6)
            .to_string(index=False)
        )

        subset = local_report[
            local_report["group"] == group
        ]

        print("子群体1%误报约束探索性比较：")

        print(
            subset[[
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

    return best_model


# ==================================================
# 10. 主程序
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
    # 10.1 加载数据
    # ----------------------------------------------

    data = load_supervised_data(device)

    previous = data["val_data"]

    # 已有传统模型及GNN模型作为对照
    baseline_models = [
        "LGB",
        "CAT_D",
        "SOFT_BEST",
        "FUSE_GNN",
        "FUSE_CONTROL",
        "MLP_A",
        "MLP_B",
        "SAGE_SELF",
        "SAGE_E1",
        "SAGE_ALL",
        "HET_MEAN",
        "HET_ATTN",
        "HET_T3_WINDOW",
        "HET_T5_WEIGHT"
    ]

    score_dict = {
        name: previous[name].to_numpy(
            dtype="float64"
        )
        for name in baseline_models
    }

    # ----------------------------------------------
    # 10.2 依次训练三个Transformer模型
    # ----------------------------------------------

    training_results = []

    for name, experiment in EXPERIMENTS.items():

        scores, result = train_experiment(
            name,
            experiment,
            data,
            args.batch_size
        )

        score_dict[name] = scores

        training_results.append(result)

        pd.DataFrame(training_results).to_csv(
            BASE_DIR /
            "transformer_training_summary.csv",
            index=False
        )

        if device.type == "cuda":

            torch.cuda.empty_cache()

    print("=" * 110)
    print("Transformer训练汇总")
    print("=" * 110)

    print(
        pd.DataFrame(training_results)
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 10.3 统一模型评价
    # ----------------------------------------------

    best_model = evaluate_models(
        data,
        score_dict
    )

    # ----------------------------------------------
    # 10.4 保存逐笔交易风险分数
    # ----------------------------------------------

    output = previous[[
        "isFraud",
        "TransactionAmt",
        "TransactionDT",
        "E6_train_support",
        "E6_valid",
        "fusion_split"
    ]].copy()

    for name, scores in score_dict.items():

        output[name] = scores

    output.to_parquet(
        BASE_DIR / "transformer_val_scores.parquet"
    )

    print("=" * 70)
    print("判别式Transformer基线实验全部完成")
    print("=" * 70)

    print("新增模型数量：", len(EXPERIMENTS))

    print("全部评价模型数量：", len(score_dict))

    print("开发集选择的最佳历史Transformer：", best_model)

    print("Embedding与Transformer梯度检查通过")

    print("全部模型预测一致性检查通过")

    print("历史序列严格早于当前交易")

    print("历史欺诈标签未参与编码")

    print("没有进行生成式预训练")

    print("较晚验证集未参与梯度训练或提前停止")

    print("测试集未参与实验")

    print("原始数据未被修改")

    print("全部实验结果已保存")

    print("=" * 70)


if __name__ == "__main__":

    main()