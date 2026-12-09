import argparse
import json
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


BASE_DIR = Path(__file__).resolve().parent

SEED = 42
BATCH_SIZE = 1024
MAX_EPOCHS = 30
PATIENCE = 5

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001


# ==================================================
# 1. 设置随机种子
# ==================================================

def set_seed(seed=42):

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ==================================================
# 2. 定义类别Embedding编码器
# ==================================================

class CategoricalEncoder(nn.Module):

    def __init__(
        self,
        cardinalities,
        embedding_dim=8
    ):

        super().__init__()

        # 为每种类别特征分配独立的索引区间
        offsets = np.r_[
            0,
            np.cumsum(cardinalities[:-1])
        ]

        self.register_buffer(

            "offsets",

            torch.tensor(
                offsets,
                dtype=torch.long
            )
        )

        self.embedding = nn.Embedding(

            num_embeddings=sum(cardinalities),

            embedding_dim=embedding_dim
        )

    def forward(self, x_cat):

        global_ids = x_cat + self.offsets

        embedding = self.embedding(
            global_ids
        )

        return embedding.flatten(
            start_dim=1
        )


# ==================================================
# 3. 定义共享交易特征编码器
# 后续GNN可以直接复用
# ==================================================

class TransactionEncoder(nn.Module):

    def __init__(
        self,
        numeric_dim,
        cardinalities,
        embedding_dim=8,
        hidden_dim=128,
        dropout=0.15
    ):

        super().__init__()

        self.category_encoder = (
            CategoricalEncoder(
                cardinalities,
                embedding_dim
            )
        )

        input_dim = (

            numeric_dim

            + len(cardinalities)
            * embedding_dim
        )

        self.network = nn.Sequential(

            nn.Linear(input_dim, 256),

            nn.LayerNorm(256),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(256, hidden_dim),

            nn.LayerNorm(hidden_dim),

            nn.GELU(),

            nn.Dropout(dropout)
        )

    def forward(self, x_num, x_cat):

        categorical_embedding = (
            self.category_encoder(x_cat)
        )

        x = torch.cat(

            [
                x_num,
                categorical_embedding
            ],

            dim=1
        )

        return self.network(x)


# ==================================================
# 4. 定义完整MLP欺诈识别模型
# ==================================================

class FraudMLP(nn.Module):

    def __init__(
        self,
        numeric_dim,
        cardinalities,
        embedding_dim=8,
        hidden_dim=128,
        dropout=0.15
    ):

        super().__init__()

        self.encoder = TransactionEncoder(

            numeric_dim,

            cardinalities,

            embedding_dim,

            hidden_dim,

            dropout
        )

        self.classifier = nn.Linear(
            hidden_dim,
            1
        )

    def forward(self, x_num, x_cat):

        h = self.encoder(
            x_num,
            x_cat
        )

        logits = self.classifier(h)

        return logits.squeeze(-1)


# ==================================================
# 5. 读取上一阶段构建的数据
# ==================================================

def load_data(device):

    with open(

        BASE_DIR / "gnn_preprocess.json",

        encoding="utf-8"

    ) as f:

        metadata = json.load(f)

    x_num_np = np.load(
        BASE_DIR / "gnn_x_num.npy"
    )

    x_cat_np = np.load(
        BASE_DIR / "gnn_x_cat.npy"
    )

    labels = np.load(
        BASE_DIR / "gnn_node_labels.npy"
    )

    split = np.load(
        BASE_DIR / "gnn_node_split.npy"
    )

    transaction_ids = np.load(

        BASE_DIR /
        "gnn_node_transaction_ids.npy"
    )

    assert x_num_np.shape == (472432, 818)
    assert x_cat_np.shape == (472432, 37)

    assert len(labels) == len(transaction_ids)

    assert len(split) == len(labels)

    assert len(np.unique(transaction_ids)) == len(labels)

    assert np.isin(labels, [0, 1]).all()

    assert np.isin(split, [0, 1]).all()

    assert np.isfinite(x_num_np).all()

    cardinalities = [

        item["cardinality"]

        for item in metadata["categorical"]
    ]

    for j, cardinality in enumerate(cardinalities):

        assert x_cat_np[:, j].min() >= 0

        assert x_cat_np[:, j].max() < cardinality

    # 转换为PyTorch张量
    x_num = torch.from_numpy(
        x_num_np
    ).to(
        device=device,
        dtype=torch.float32
    )

    x_cat = torch.from_numpy(
        x_cat_np
    ).to(
        device=device,
        dtype=torch.long
    )

    y_tensor = torch.from_numpy(
        labels
    ).to(
        device=device,
        dtype=torch.float32
    )

    del x_num_np, x_cat_np

    train_rows = np.flatnonzero(
        split == 0
    )

    val_rows = np.flatnonzero(
        split == 1
    )

    assert len(train_rows) == 354324
    assert len(val_rows) == 118108

    # 复用Voting阶段的时间划分及预测结果
    val_data = pd.read_parquet(

        BASE_DIR /
        "voting_val_scores.parquet"
    )

    assert val_data.index.is_unique

    assert len(val_data) == len(val_rows)

    val_ids = transaction_ids[val_rows]

    assert val_data.index.difference(
        pd.Index(val_ids)
    ).empty

    val_data = val_data.loc[val_ids].copy()

    assert np.array_equal(

        val_data["isFraud"].to_numpy(),

        labels[val_rows]
    )

    # 检查与原始验证集的数据一致性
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

            val_data[col].to_numpy()
        )

    fit_mask = (

        val_data["fusion_split"]
        == "development"

    ).to_numpy()

    check_mask = (

        val_data["fusion_split"]
        == "check"

    ).to_numpy()

    assert np.all(fit_mask ^ check_mask)

    assert (

        val_data.loc[
            fit_mask, "TransactionDT"
        ].max()

        <

        val_data.loc[
            check_mask, "TransactionDT"
        ].min()
    )

    assert len(
        np.unique(labels[val_rows][fit_mask])
    ) == 2

    assert len(
        np.unique(labels[val_rows][check_mask])
    ) == 2

    amount = val_data[
        "TransactionAmt"
    ].to_numpy(dtype="float64")

    assert np.isfinite(amount).all()
    assert (amount >= 0).all()

    model_config = {

        "numeric_dim": x_num.shape[1],

        "cardinalities": cardinalities,

        "embedding_dim": metadata["embedding_dim"],

        "hidden_dim": 128,

        "dropout": 0.15
    }

    print("数值特征张量：", tuple(x_num.shape))
    print("类别特征张量：", tuple(x_cat.shape))

    print("训练集数量：", len(train_rows))
    print("验证集数量：", len(val_rows))

    print("较早验证集数量：", fit_mask.sum())
    print("较晚验证集数量：", check_mask.sum())

    print("数据所在设备：", x_num.device)

    return {

        "x_num": x_num,

        "x_cat": x_cat,

        "y_tensor": y_tensor,

        "labels": labels,

        "train_rows": train_rows,

        "val_rows": val_rows,

        "val_data": val_data,

        "fit_mask": fit_mask,

        "check_mask": check_mask,

        "amount": amount,

        "model_config": model_config,

        "metadata": metadata
    }


# ==================================================
# 6. 定义模型预测函数
# ==================================================

@torch.no_grad()
def predict(
    model,
    x_num,
    x_cat,
    rows,
    batch_size=BATCH_SIZE
):

    model.eval()

    rows = torch.as_tensor(

        rows,

        dtype=torch.long,

        device=x_num.device
    )

    predictions = []

    for batch_rows in rows.split(batch_size):

        logits = model(

            x_num[batch_rows],

            x_cat[batch_rows]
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
# 7. 训练一个Epoch
# ==================================================

def train_one_epoch(

    model,

    optimizer,

    criterion,

    x_num,

    x_cat,

    y_tensor,

    train_rows
):

    model.train()

    shuffled_indices = torch.randperm(

        len(train_rows),

        device=x_num.device
    )

    shuffled_rows = train_rows[
        shuffled_indices
    ]

    total_loss = torch.zeros(

        (),

        device=x_num.device
    )

    for batch_rows in shuffled_rows.split(
        BATCH_SIZE
    ):

        batch_num = x_num[batch_rows]

        batch_cat = x_cat[batch_rows]

        batch_y = y_tensor[batch_rows]

        # 清空上一批次的梯度
        optimizer.zero_grad(
            set_to_none=True
        )

        # 前向传播
        logits = model(
            batch_num,
            batch_cat
        )

        # 计算损失
        loss = criterion(
            logits,
            batch_y
        )

        # 反向传播
        loss.backward()

        # 梯度裁剪
        nn.utils.clip_grad_norm_(

            model.parameters(),

            max_norm=5.0
        )

        # 更新模型参数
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
# 8. 完整模型训练及提前停止
# ==================================================

def train_experiment(
    name,
    pos_weight,
    data,
    device
):

    set_seed(SEED)

    x_num = data["x_num"]
    x_cat = data["x_cat"]

    y_tensor = data["y_tensor"]

    labels = data["labels"]

    val_rows = data["val_rows"]

    fit_mask = data["fit_mask"]
    check_mask = data["check_mask"]

    train_rows = torch.as_tensor(

        data["train_rows"],

        dtype=torch.long,

        device=device
    )

    dev_rows = val_rows[fit_mask]

    check_rows = val_rows[check_mask]

    y_dev = labels[dev_rows]

    config = data["model_config"]

    model = FraudMLP(
        **config
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(

        pos_weight=torch.tensor(

            float(pos_weight),

            device=device
        )
    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY
    )

    parameter_count = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    print("=" * 70)
    print("当前训练模型：", name)
    print("正样本权重：", pos_weight)
    print("可训练参数数量：", parameter_count)
    print("=" * 70)

    best_ap = -np.inf

    best_epoch = 0

    best_state = None

    bad_epochs = 0

    history = []

    start = time.time()

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        epoch_start = time.time()

        train_loss = train_one_epoch(

            model,

            optimizer,

            criterion,

            x_num,

            x_cat,

            y_tensor,

            train_rows
        )

        dev_scores = predict(

            model,

            x_num,

            x_cat,

            dev_rows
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

            # 独立保存最佳模型参数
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

    # 恢复最佳Epoch的参数
    model.load_state_dict(best_state)

    model_path = (

        BASE_DIR / f"{name}_model.pt"
    )

    torch.save({

        "model_state": best_state,

        "model_config": config,

        "best_epoch": best_epoch,

        "pos_weight": pos_weight,

        "best_dev_ap": float(best_ap)

    }, model_path)

    # 保存之后重新加载，检查预测一致性
    checkpoint = torch.load(

        model_path,

        map_location="cpu",

        weights_only=True
    )

    loaded_model = FraudMLP(

        **checkpoint["model_config"]

    ).to(device)

    loaded_model.load_state_dict(

        checkpoint["model_state"]
    )

    old_scores = predict(

        model,

        x_num,

        x_cat,

        dev_rows
    )

    dev_scores = predict(

        loaded_model,

        x_num,

        x_cat,

        dev_rows
    )

    max_score_gap = np.max(

        np.abs(old_scores - dev_scores)
    )

    assert max_score_gap < 1e-6

    restored_ap = average_precision_score(

        y_dev,

        dev_scores
    )

    assert abs(restored_ap - best_ap) < 1e-5

    # 后半段只在训练完成之后预测
    check_scores = predict(

        loaded_model,

        x_num,

        x_cat,

        check_rows
    )

    scores = np.empty(
        len(val_rows),
        dtype="float64"
    )

    scores[fit_mask] = dev_scores

    scores[check_mask] = check_scores

    pd.DataFrame(history).to_csv(

        BASE_DIR / f"{name}_history.csv",

        index=False
    )

    pd.DataFrame({

        "TransactionID": data["val_data"].index,

        "isFraud": labels[val_rows],

        "fraud_score": scores

    }).to_csv(

        BASE_DIR / f"{name}_predictions.csv",

        index=False
    )

    print("=" * 60)

    print("最佳Epoch：", best_epoch)

    print("最佳开发集AP：", best_ap)

    print("重新加载后AP：", restored_ap)

    print("最大预测误差：", max_score_gap)

    print("预测一致性检查：通过")

    print("训练耗时：", round(train_seconds, 2))

    result = {

        "model": name,

        "pos_weight": pos_weight,

        "best_epoch": best_epoch,

        "best_dev_ap": best_ap,

        "parameter_count": parameter_count,

        "train_seconds": train_seconds,

        "max_score_gap": max_score_gap
    }

    return scores, result


# ==================================================
# 9. 定义统一评价指标
# ==================================================

def safe_divide(a, b):

    return a / b if b > 0 else np.nan


def evaluate(y, scores, amount, threshold):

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

            amount[(y == 1) & pred].sum(),

            amount[y == 1].sum()
        ),

        "tp": tp,

        "fp": fp,

        "fn": fn,

        "tn": tn
    }


# ==================================================
# 10. 搜索业务分类阈值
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

    assert positive > 0 and negative > 0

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
# 11. 构建冷启动、长尾及实时冷启动分组
# ==================================================

def build_groups(data):

    val_data = data["val_data"]

    support = val_data[

        "E6_train_support"

    ].to_numpy()

    valid = val_data[

        "E6_valid"

    ].to_numpy(dtype=bool)

    cold_start = valid & (support == 0)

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

    past_counts = np.load(

        BASE_DIR / "gnn_past_counts.npy"
    )

    e6_index = data[

        "metadata"

    ]["relations"].index("E6")

    e6_past = past_counts[

        data["val_rows"],

        e6_index
    ]

    real_cold = (

        cold_start

        & (e6_past == 0)
    )

    seen_in_val = (

        cold_start

        & (e6_past > 0)
    )

    assert cold_start.sum() == 12367

    assert real_cold.sum() == 8612

    assert seen_in_val.sum() == 3755

    assert long_tail.sum() == 16113

    assert (

        cold_start.sum()

        + long_tail.sum()

        + medium.sum()

        + head.sum()

        + missing.sum()

        == len(val_data)
    )

    return {

        "cold_start": cold_start,

        "long_tail": long_tail,

        "medium": medium,

        "head": head,

        "missing": missing,

        "cold_no_E6_past": real_cold,

        "cold_seen_in_val": seen_in_val
    }


# ==================================================
# 12. 生成模型综合排行榜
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

            "threshold",

            "precision",

            "recall",

            "f1",

            "fpr",

            "amount_recall"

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


# ==================================================
# 13. 统一评价传统模型与MLP
# ==================================================

def evaluate_models(data, score_dict):

    y = data["labels"][
        data["val_rows"]
    ]

    amount = data["amount"]

    fit_mask = data["fit_mask"]

    check_mask = data["check_mask"]

    groups = build_groups(data)

    development_results = []

    full_results = []

    check_results = []

    group_results = []

    threshold_results = []

    # ----------------------------------------------
    # 13.1 只使用开发集选择最佳MLP
    # ----------------------------------------------

    development_thresholds = {}

    for name, scores in score_dict.items():

        thresholds = find_thresholds(

            y[fit_mask],

            scores[fit_mask]
        )

        development_thresholds[name] = thresholds

        result = evaluate(

            y[fit_mask],

            scores[fit_mask],

            amount[fit_mask],

            thresholds["fpr1"]
        )

        result["model"] = name

        development_results.append(result)

    development_report = pd.DataFrame(

        development_results
    )

    mlp_candidates = development_report[

        development_report["model"].isin(

            ["MLP_A", "MLP_B"]
        )
    ]

    best_mlp = mlp_candidates.sort_values(

        ["recall", "ap", "amount_recall"],

        ascending=False

    ).iloc[0]["model"]

    print("=" * 60)

    print("开发集选出的最佳MLP：", best_mlp)

    # ----------------------------------------------
    # 13.2 完整验证集及时间顺序评价
    # ----------------------------------------------

    for name, scores in score_dict.items():

        assert len(scores) == len(y)

        assert np.isfinite(scores).all()

        # 完整验证集探索性评价
        full_thresholds = find_thresholds(

            y, scores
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

        # 后半段验证集固定阈值评价
        dev_thresholds = (

            development_thresholds[name]
        )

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
        # 13.3 冷启动及长尾分组评价
        # ------------------------------------------

        threshold = dev_thresholds["fpr1"]

        for group_name, group_mask in (

            groups.items()
        ):

            mask = check_mask & group_mask

            if mask.sum() == 0:

                continue

            result = evaluate(

                y[mask],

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
                    y[mask].sum()
                )
            })

            group_results.append(result)

    # ----------------------------------------------
    # 13.4 保存评价结果
    # ----------------------------------------------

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

    reports = {

        "mlp_development_report.csv":
            development_report,

        "mlp_full_comparison.csv":
            full_report,

        "mlp_temporal_comparison.csv":
            check_report,

        "mlp_full_summary.csv":
            full_summary,

        "mlp_temporal_summary.csv":
            check_summary,

        "mlp_group_comparison.csv":
            group_report,

        "mlp_thresholds.csv":
            pd.DataFrame(threshold_results)
    }

    for filename, report in reports.items():

        report.to_csv(

            BASE_DIR / filename,

            index=False
        )

    # 保存开发集选择的模型名称
    (
        BASE_DIR / "mlp_selected_model.txt"

    ).write_text(

        best_mlp,

        encoding="utf-8"
    )

    # ----------------------------------------------
    # 13.5 输出完整验证集排行榜
    # ----------------------------------------------

    show_cols = [

        "model",

        "ap",

        "roc_auc",

        "max_f1_f1",

        "p80_recall",

        "fpr1_recall",

        "fpr1_amount_recall"
    ]

    print("=" * 110)

    print("完整验证集探索性排行榜")

    print("=" * 110)

    print(

        full_summary[show_cols]

        .sort_values(

            "fpr1_recall",

            ascending=False
        )

        .round(6)

        .to_string(index=False)
    )

    # ----------------------------------------------
    # 13.6 输出后半段验证集表现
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
    # 13.7 输出关键子群体表现
    # ----------------------------------------------

    for group_name in [

        "cold_start",

        "cold_no_E6_past",

        "cold_seen_in_val",

        "long_tail"
    ]:

        subset = group_report[

            group_report["group"]
            == group_name
        ]

        print("=" * 100)

        print("后半段验证集分组：", group_name)

        print("=" * 100)

        print(

            subset[[

                "model",

                "transaction_count",

                "fraud_count",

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

    return best_mlp


# ==================================================
# 14. 主程序
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--device",

        choices=["cuda", "cpu"],

        default="cuda"
    )

    args = parser.parse_args()

    if (

        args.device == "cuda"

        and not torch.cuda.is_available()
    ):

        raise RuntimeError(

            "CUDA不可用，请使用--device cpu"
        )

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

    # 读取特征张量
    data = load_data(device)

    # 传统模型作为对照
    score_dict = {

        name: data["val_data"][name].to_numpy(

            dtype="float64"
        )

        for name in [

            "LGB",

            "CAT_D",

            "SOFT_BEST",

            "SOFT_EQUAL_2",

            "SOFT_EQUAL_3"
        ]
    }

    # 两组控制变量实验
    experiments = {

        "MLP_A": 1.0,

        "MLP_B": 3.0
    }

    training_results = []

    for name, pos_weight in experiments.items():

        scores, result = train_experiment(

            name,

            pos_weight,

            data,

            device
        )

        score_dict[name] = scores

        training_results.append(result)

    training_report = pd.DataFrame(

        training_results
    )

    training_report.to_csv(

        BASE_DIR / "mlp_training_summary.csv",

        index=False
    )

    print("=" * 100)

    print("MLP训练汇总")

    print("=" * 100)

    print(

        training_report

        .round(6)

        .to_string(index=False)
    )

    best_mlp = evaluate_models(

        data,

        score_dict
    )

    # 保存所有模型逐笔预测结果
    prediction_data = data["val_data"][[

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

        BASE_DIR / "mlp_val_scores.parquet"
    )

    print("=" * 60)

    print("MLP深度学习基线全部完成")

    print("训练模型数量：", len(experiments))

    print("最佳MLP模型：", best_mlp)

    print("Embedding参数参与反向传播")

    print("没有使用邻居特征进行消息聚合")

    print("全部模型预测一致性检查通过")

    print("较晚验证集未参与梯度训练或提前停止")

    print("测试集未参与实验")

    print("原始数据未被修改")

    print("全部实验结果已保存")

    print("=" * 60)


if __name__ == "__main__":

    main()