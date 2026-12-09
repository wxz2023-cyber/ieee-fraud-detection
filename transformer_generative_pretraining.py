import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.nn import functional as F

from transformer_input_encoder import (
    TransactionTransformer,
    load_sequence_data
)

from gnn_mlp_baseline import set_seed


BASE_DIR = Path(__file__).resolve().parent

SEED = 42

MAX_EPOCHS = 20
PATIENCE = 4

LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001

TIME_WEIGHT = 0.5

AMOUNT_CLASSES = 8
PRODUCT_CLASSES = 5

IGNORE_INDEX = -100


# ==================================================
# 1. 定义生成式交易预测模型
# ==================================================

class GenerativeTransactionTransformer(nn.Module):

    def __init__(self, encoder_config):

        super().__init__()

        hidden_dim = encoder_config["hidden_dim"]

        # 复用已有Transformer历史编码器
        self.encoder = TransactionTransformer(
            **encoder_config
        )

        # 金额区间预测头
        self.amount_head = nn.Linear(
            hidden_dim,
            AMOUNT_CLASSES
        )

        # ProductCD类别预测头
        self.product_head = nn.Linear(
            hidden_dim,
            PRODUCT_CLASSES
        )

        # 标准化时间间隔预测头
        self.time_head = nn.Linear(
            hidden_dim,
            1
        )

    def forward(
        self,
        x_num,
        x_cat,
        times,
        history_ids
    ):

        # 只编码历史交易
        # 不输入当前交易实际属性
        history_h = self.encoder(
            x_num,
            x_cat,
            times,
            history_ids
        )

        # [B, 128]

        amount_logits = self.amount_head(
            history_h
        )

        product_logits = self.product_head(
            history_h
        )

        time_prediction = self.time_head(
            history_h
        ).squeeze(-1)

        return {
            "amount_logits": amount_logits,
            "product_logits": product_logits,
            "time_prediction": time_prediction,
            "history_embedding": history_h
        }


# ==================================================
# 2. 加载自监督预训练数据
# ==================================================

def load_pretraining_data(device):

    data = load_sequence_data(device)

    n = len(data["node_ids"])

    relation_index = data["relations"].index("E1")

    data["relation_index"] = relation_index

    # ----------------------------------------------
    # 2.1 读取自监督预测目标
    # ----------------------------------------------

    amount = np.load(
        BASE_DIR /
        "transformer_target_amount_bin.npy"
    )

    raw_product = np.load(
        BASE_DIR /
        "transformer_target_product.npy"
    )

    all_gaps = np.load(
        BASE_DIR /
        "transformer_target_log_gap.npy"
    )

    gap = all_gaps[:, relation_index].copy()

    assert amount.shape == (n,)
    assert raw_product.shape == (n,)

    assert all_gaps.shape == (
        n,
        len(data["relations"])
    )

    assert amount.min() >= 0
    assert amount.max() < AMOUNT_CLASSES

    assert data["metadata"][
        "product_cardinality"
    ] == 7

    assert raw_product.min() >= 0
    assert raw_product.max() <= 6

    # ----------------------------------------------
    # 2.2 转换ProductCD类别编码
    # ----------------------------------------------

    product_valid = (
        (raw_product >= 2)
        & (raw_product <= 6)
    )

    product = np.where(
        product_valid,
        raw_product - 2,
        IGNORE_INDEX
    ).astype("int64")

    # 原始Token 2~6
    # 转换为预测类别 0~4

    # ----------------------------------------------
    # 2.3 检查时间目标有效性
    # ----------------------------------------------

    gap_valid = np.isfinite(gap)

    lengths = data["history_lengths"][
        :, relation_index
    ].cpu().numpy()

    assert np.array_equal(
        gap_valid,
        lengths > 0
    )

    assert (gap[gap_valid] > 0).all()

    # ----------------------------------------------
    # 2.4 仅使用训练集计算时间标准化参数
    # ----------------------------------------------

    train_rows = data["train_rows"]

    train_gap = gap[train_rows]

    valid_train_gap = train_gap[
        np.isfinite(train_gap)
    ]

    time_mean = float(
        valid_train_gap.mean(dtype="float64")
    )

    time_std = float(
        valid_train_gap.std(dtype="float64")
    )

    time_median = float(
        np.median(valid_train_gap)
    )

    assert time_std > 0

    # ----------------------------------------------
    # 2.5 沿用之前的时间验证集划分
    # ----------------------------------------------

    # 只读取划分信息，不读取欺诈标签
    split_info = pd.read_parquet(
        BASE_DIR / "transformer_val_scores.parquet",
        columns=[
            "TransactionDT",
            "fusion_split"
        ]
    )

    val_ids = data["node_ids"][
        data["val_rows"]
    ]

    assert split_info.index.is_unique
    assert len(split_info) == len(val_ids)

    assert split_info.index.difference(
        pd.Index(val_ids)
    ).empty

    split_info = split_info.loc[val_ids]

    dev_mask = (
        split_info["fusion_split"]
        == "development"
    ).to_numpy()

    check_mask = (
        split_info["fusion_split"]
        == "check"
    ).to_numpy()

    assert np.all(dev_mask ^ check_mask)

    assert (
        split_info.loc[
            dev_mask, "TransactionDT"
        ].max()
        <
        split_info.loc[
            check_mask, "TransactionDT"
        ].min()
    )

    dev_rows = data["val_rows"][dev_mask]

    check_rows = data["val_rows"][check_mask]

    actual_times = data["times"][
        torch.as_tensor(
            data["val_rows"],
            dtype=torch.long,
            device=device
        )
    ].cpu().numpy()

    assert np.array_equal(
        actual_times,
        split_info["TransactionDT"].to_numpy()
    )

    # ----------------------------------------------
    # 2.6 保存NumPy目标
    # ----------------------------------------------

    data["amount_np"] = amount

    data["product_np"] = product

    data["gap_np"] = gap

    data["time_mean"] = time_mean
    data["time_std"] = time_std
    data["time_median"] = time_median

    data["dev_rows"] = dev_rows
    data["check_rows"] = check_rows

    # ----------------------------------------------
    # 2.7 转换为GPU训练张量
    # ----------------------------------------------

    data["amount_target"] = torch.as_tensor(
        amount,
        dtype=torch.long,
        device=device
    )

    data["product_target"] = torch.as_tensor(
        product,
        dtype=torch.long,
        device=device
    )

    data["gap_target"] = torch.as_tensor(
        gap,
        dtype=torch.float32,
        device=device
    )

    print("=" * 70)
    print("生成式自监督数据加载完成")
    print("=" * 70)

    print("训练集数量：", len(train_rows))
    print("较早验证集数量：", len(dev_rows))
    print("较晚验证集数量：", len(check_rows))

    print("金额目标类别数量：", AMOUNT_CLASSES)
    print("ProductCD实际类别数量：", PRODUCT_CLASSES)

    print(
        "有效训练时间目标数量：",
        len(valid_train_gap)
    )

    print("训练时间目标均值：", time_mean)
    print("训练时间目标标准差：", time_std)
    print("训练时间目标中位数：", time_median)

    print("自监督数据一致性检查：通过")
    print("没有读取欺诈标签")

    return data


# ==================================================
# 3. 读取当前Batch的历史序列
# ==================================================

def forward_batch(model, data, rows):

    history = data["history_ids"][
        rows,
        data["relation_index"],
        :
    ]

    return model(
        data["x_num"],
        data["x_cat"],
        data["times"],
        history
    )


# ==================================================
# 4. 计算多任务自监督损失
# ==================================================

def calculate_losses(
    outputs,
    amount_target,
    product_target,
    gap_target,
    time_mean,
    time_std
):

    amount_logits = outputs["amount_logits"]

    product_logits = outputs["product_logits"]

    time_prediction = outputs["time_prediction"]

    # ----------------------------------------------
    # 4.1 金额交叉熵
    # ----------------------------------------------

    amount_sum = F.cross_entropy(
        amount_logits,
        amount_target,
        reduction="sum"
    )

    amount_count = amount_logits.new_tensor(
        amount_target.numel()
    )

    amount_loss = (
        amount_sum / amount_count
    )

    # ----------------------------------------------
    # 4.2 类别交叉熵
    # ----------------------------------------------

    product_valid = (
        product_target != IGNORE_INDEX
    )

    product_sum = F.cross_entropy(
        product_logits,
        product_target,
        ignore_index=IGNORE_INDEX,
        reduction="sum"
    )

    product_count = product_valid.sum().to(
        amount_logits.dtype
    )

    product_loss = (
        product_sum
        / product_count.clamp_min(1)
    )

    # ----------------------------------------------
    # 4.3 时间Huber Loss
    # ----------------------------------------------

    time_valid = torch.isfinite(
        gap_target
    )

    # 先处理NaN，再计算损失
    # 避免NaN进入反向传播
    safe_gap = torch.where(
        time_valid,
        gap_target,
        torch.full_like(
            gap_target,
            time_mean
        )
    )

    standardized_gap = (
        safe_gap - time_mean
    ) / time_std

    time_error = F.smooth_l1_loss(
        time_prediction,
        standardized_gap,
        reduction="none"
    )

    time_sum = (
        time_error
        * time_valid.to(time_error.dtype)
    ).sum()

    time_count = time_valid.sum().to(
        amount_logits.dtype
    )

    time_loss = (
        time_sum
        / time_count.clamp_min(1)
    )

    # ----------------------------------------------
    # 4.4 总损失
    # ----------------------------------------------

    total_loss = (
        amount_loss
        + product_loss
        + TIME_WEIGHT * time_loss
    )

    # ----------------------------------------------
    # 4.5 评价指标
    # ----------------------------------------------

    amount_correct = (
        amount_logits.argmax(dim=1)
        == amount_target
    ).sum()

    product_correct = (
        (
            product_logits.argmax(dim=1)
            == product_target
        )
        & product_valid
    ).sum()

    # 恢复到log1p时间尺度
    predicted_log_gap = (
        time_prediction * time_std
        + time_mean
    )

    absolute_error = (
        predicted_log_gap - safe_gap
    ).abs()

    time_absolute_sum = (
        absolute_error
        * time_valid.to(absolute_error.dtype)
    ).sum()

    # 保存各项指标的分子和分母
    # 最终按照实际有效样本数量计算
    statistics = torch.stack([
        amount_sum.detach(),
        product_sum.detach(),
        time_sum.detach(),
        amount_correct.float(),
        product_correct.float(),
        time_absolute_sum.detach(),
        amount_count,
        product_count,
        time_count
    ])

    return total_loss, statistics


# ==================================================
# 5. 将累计统计量转换为评价指标
# ==================================================

def summarize_statistics(statistics):

    values = statistics.tolist()

    (
        amount_sum,
        product_sum,
        time_sum,
        amount_correct,
        product_correct,
        time_absolute_sum,
        amount_count,
        product_count,
        time_count
    ) = values

    assert amount_count > 0
    assert product_count > 0
    assert time_count > 0

    amount_nll = amount_sum / amount_count

    product_nll = product_sum / product_count

    time_huber = time_sum / time_count

    total_loss = (
        amount_nll
        + product_nll
        + TIME_WEIGHT * time_huber
    )

    return {
        "total_loss": total_loss,

        "amount_nll": amount_nll,

        "amount_accuracy":
            amount_correct / amount_count,

        "product_nll": product_nll,

        "product_accuracy":
            product_correct / product_count,

        "time_huber": time_huber,

        "time_log_mae":
            time_absolute_sum / time_count,

        "amount_count": int(amount_count),

        "product_count": int(product_count),

        "time_count": int(time_count)
    }


# ==================================================
# 6. 验证预测头和Mask机制
# ==================================================

def check_loss_function():

    outputs = {
        "amount_logits": torch.zeros(
            3, AMOUNT_CLASSES
        ),

        "product_logits": torch.zeros(
            3, PRODUCT_CLASSES
        ),

        "time_prediction": torch.zeros(3)
    }

    amount = torch.tensor([1, 3, 5])

    product = torch.tensor([
        0, 2, IGNORE_INDEX
    ])

    gap = torch.tensor([
        5.0, 7.0, float("nan")
    ])

    loss, stats = calculate_losses(
        outputs,
        amount,
        product,
        gap,
        time_mean=6.0,
        time_std=2.0
    )

    assert torch.isfinite(loss)

    assert stats[6].item() == 3
    assert stats[7].item() == 2
    assert stats[8].item() == 2

    print("=" * 60)
    print("多任务损失测试")
    print("=" * 60)

    print("金额有效目标：", stats[6].item())

    print("类别有效目标：", stats[7].item())

    print("时间有效目标：", stats[8].item())

    print("总损失：", loss.item())

    print("缺失类别Mask：通过")

    print("缺失时间Mask：通过")

    print("多任务损失检查：通过")


# ==================================================
# 7. 检查反向传播
# ==================================================

def check_gradients(model):

    parameters = {
        "BOS":
            model.encoder.input_encoder.bos,

        "位置Embedding":
            model.encoder.input_encoder
            .position_embedding.weight,

        "时间编码器":
            model.encoder.input_encoder
            .temporal_encoder.network[0].weight,

        "Transformer注意力":
            model.encoder.transformer
            .layers[0].self_attn.in_proj_weight,

        "金额预测头":
            model.amount_head.weight,

        "类别预测头":
            model.product_head.weight,

        "时间预测头":
            model.time_head.weight
    }

    print("=" * 60)
    print("生成式模型梯度检查")
    print("=" * 60)

    for name, parameter in parameters.items():

        grad = parameter.grad

        assert grad is not None, name

        assert torch.isfinite(grad).all(), name

        grad_norm = grad.norm().item()

        assert grad_norm > 0, name

        print(
            name,
            "梯度范数：",
            round(grad_norm, 8)
        )

    # 检查交易编码器是否获得有效梯度
    transaction_parameters = (
        model.encoder.input_encoder
        .transaction_encoder.parameters()
    )

    has_gradient = any(
        p.grad is not None
        and p.grad.abs().sum().item() > 0
        for p in transaction_parameters
    )

    assert has_gradient

    print("交易编码器梯度检查：通过")
    print("全部梯度检查：通过")


# ==================================================
# 8. 训练一个Epoch
# ==================================================

def train_one_epoch(
    model,
    optimizer,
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
        device=device,
        generator=generator
    )

    shuffled_rows = train_rows[order]

    total_statistics = torch.zeros(
        9,
        dtype=torch.float64,
        device=device
    )

    for step, rows in enumerate(
        shuffled_rows.split(batch_size)
    ):

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = forward_batch(
            model,
            data,
            rows
        )

        loss, stats = calculate_losses(
            outputs,

            data["amount_target"][rows],

            data["product_target"][rows],

            data["gap_target"][rows],

            data["time_mean"],

            data["time_std"]
        )

        assert torch.isfinite(loss)

        loss.backward()

        if check_gradient and step == 0:

            check_gradients(model)

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
            error_if_nonfinite=True
        )

        optimizer.step()

        total_statistics += stats.double()

    return summarize_statistics(
        total_statistics.cpu()
    )


# ==================================================
# 9. 评价生成式模型
# ==================================================

@torch.no_grad()
def evaluate_model(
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

    total_statistics = torch.zeros(
        9,
        dtype=torch.float64,
        device=device
    )

    for batch_rows in rows.split(batch_size):

        outputs = forward_batch(
            model,
            data,
            batch_rows
        )

        loss, stats = calculate_losses(
            outputs,

            data["amount_target"][batch_rows],

            data["product_target"][batch_rows],

            data["gap_target"][batch_rows],

            data["time_mean"],

            data["time_std"]
        )

        assert torch.isfinite(loss)

        total_statistics += stats.double()

    return summarize_statistics(
        total_statistics.cpu()
    )


# ==================================================
# 10. 构建简单行为预测基准
# ==================================================

def build_simple_baselines(data):

    relation_index = data["relation_index"]

    histories = data["history_ids"][
        :, relation_index, :
    ].cpu().numpy()

    lengths = data["history_lengths"][
        :, relation_index
    ].cpu().numpy()

    times = data["times"].cpu().numpy()

    amount = data["amount_np"]

    product = data["product_np"]

    train_rows = data["train_rows"]

    n = len(lengths)

    row_indices = np.arange(n)

    # ----------------------------------------------
    # 10.1 找到最近一笔历史交易
    # ----------------------------------------------

    last_position = np.maximum(
        lengths - 1,
        0
    )

    last_ids = histories[
        row_indices,
        last_position
    ]

    safe_last_ids = np.maximum(
        last_ids,
        0
    )

    # 金额类别8作为无历史状态
    last_amount = np.where(
        lengths > 0,
        amount[safe_last_ids],
        AMOUNT_CLASSES
    ).astype("int64")

    # 类别5作为无历史或未知状态
    previous_product = product[safe_last_ids]

    last_product = np.where(
        (
            (lengths > 0)
            & (previous_product >= 0)
        ),
        previous_product,
        PRODUCT_CLASSES
    ).astype("int64")

    # ----------------------------------------------
    # 10.2 训练集全局类别分布
    # ----------------------------------------------

    amount_counts = np.bincount(
        amount[train_rows],
        minlength=AMOUNT_CLASSES
    ).astype("float64")

    # 拉普拉斯平滑
    amount_probs = (
        amount_counts + 1
    ) / (
        amount_counts.sum()
        + AMOUNT_CLASSES
    )

    train_product = product[train_rows]

    valid_product = train_product >= 0

    product_counts = np.bincount(
        train_product[valid_product],
        minlength=PRODUCT_CLASSES
    ).astype("float64")

    product_probs = (
        product_counts + 1
    ) / (
        product_counts.sum()
        + PRODUCT_CLASSES
    )

    # ----------------------------------------------
    # 10.3 马尔可夫金额转移矩阵
    # ----------------------------------------------

    amount_transition = np.zeros(
        (
            AMOUNT_CLASSES + 1,
            AMOUNT_CLASSES
        ),
        dtype="float64"
    )

    np.add.at(
        amount_transition,
        (
            last_amount[train_rows],
            amount[train_rows]
        ),
        1
    )

    # 使用全局概率作为平滑先验
    amount_transition += (
        10.0 * amount_probs[None, :]
    )

    amount_transition /= amount_transition.sum(
        axis=1,
        keepdims=True
    )

    # ----------------------------------------------
    # 10.4 马尔可夫类别转移矩阵
    # ----------------------------------------------

    product_transition = np.zeros(
        (
            PRODUCT_CLASSES + 1,
            PRODUCT_CLASSES
        ),
        dtype="float64"
    )

    valid_rows = train_rows[
        product[train_rows] >= 0
    ]

    np.add.at(
        product_transition,
        (
            last_product[valid_rows],
            product[valid_rows]
        ),
        1
    )

    product_transition += (
        10.0 * product_probs[None, :]
    )

    product_transition /= product_transition.sum(
        axis=1,
        keepdims=True
    )

    # ----------------------------------------------
    # 10.5 使用最近两笔历史计算时间基准
    # ----------------------------------------------

    previous_gap = np.full(
        n,
        data["time_median"],
        dtype="float64"
    )

    has_two = np.flatnonzero(
        lengths >= 2
    )

    newest = histories[
        has_two,
        lengths[has_two] - 1
    ]

    second_newest = histories[
        has_two,
        lengths[has_two] - 2
    ]

    gaps = (
        times[newest]
        - times[second_newest]
    )

    assert np.all(gaps >= 0)

    previous_gap[has_two] = np.log1p(
        gaps
    )

    return {
        "amount_probs": amount_probs,

        "product_probs": product_probs,

        "amount_transition": amount_transition,

        "product_transition": product_transition,

        "last_amount": last_amount,

        "last_product": last_product,

        "previous_gap": previous_gap
    }


# ==================================================
# 11. 评价简单行为预测基准
# ==================================================

def evaluate_simple_baseline(
    name,
    baseline,
    data,
    rows
):

    n = len(rows)

    if name == "GLOBAL_FREQ":

        amount_probs = np.broadcast_to(
            baseline["amount_probs"],
            (n, AMOUNT_CLASSES)
        ).copy()

        product_probs = np.broadcast_to(
            baseline["product_probs"],
            (n, PRODUCT_CLASSES)
        ).copy()

        predicted_gap = np.full(
            n,
            data["time_median"],
            dtype="float64"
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

    standardized_prediction = (
        predicted_gap - data["time_mean"]
    ) / data["time_std"]

    outputs = {
        # log概率可以作为交叉熵的logits
        "amount_logits": torch.from_numpy(
            np.log(amount_probs)
        ).double(),

        "product_logits": torch.from_numpy(
            np.log(product_probs)
        ).double(),

        "time_prediction": torch.from_numpy(
            standardized_prediction
        ).double()
    }

    _, statistics = calculate_losses(
        outputs,

        torch.as_tensor(
            data["amount_np"][rows],
            dtype=torch.long
        ),

        torch.as_tensor(
            data["product_np"][rows],
            dtype=torch.long
        ),

        torch.as_tensor(
            data["gap_np"][rows],
            dtype=torch.float64
        ),

        data["time_mean"],

        data["time_std"]
    )

    return summarize_statistics(
        statistics
    )


# ==================================================
# 12. 正式进行生成式预训练
# ==================================================

def train_pretraining_model(
    data,
    batch_size
):

    set_seed(SEED)

    device = data["x_num"].device

    config = dict(
        data["model_config"]
    )

    model = GenerativeTransactionTransformer(
        config
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    train_rows = torch.as_tensor(
        data["train_rows"],
        dtype=torch.long,
        device=device
    )

    generator = torch.Generator(
        device=device
    )

    generator.manual_seed(SEED)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 70)
    print("GEN_E1生成式Transformer预训练")
    print("=" * 70)

    print("模型参数量：", parameter_count)
    print("Batch Size：", batch_size)

    print("学习率：", LEARNING_RATE)
    print("金额损失权重：", 1.0)
    print("类别损失权重：", 1.0)
    print("时间损失权重：", TIME_WEIGHT)

    best_loss = float("inf")

    best_epoch = 0

    best_state = None

    bad_epochs = 0

    history = []

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    start = time.time()

    for epoch in range(
        1, MAX_EPOCHS + 1
    ):

        epoch_start = time.time()

        # ------------------------------------------
        # 12.1 自监督训练
        # ------------------------------------------

        train_metrics = train_one_epoch(
            model,
            optimizer,
            data,
            train_rows,
            batch_size,
            generator,
            check_gradient=(epoch == 1)
        )

        # ------------------------------------------
        # 12.2 较早验证集评价
        # ------------------------------------------

        dev_metrics = evaluate_model(
            model,
            data,
            data["dev_rows"],
            batch_size
        )

        dev_loss = dev_metrics[
            "total_loss"
        ]

        improved = dev_loss < best_loss

        if improved:

            best_loss = dev_loss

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

        record = {
            "epoch": epoch,
            "seconds": seconds
        }

        for key, value in train_metrics.items():

            record[f"train_{key}"] = value

        for key, value in dev_metrics.items():

            record[f"dev_{key}"] = value

        history.append(record)

        print(
            f"Epoch {epoch:02d} | "

            f"Train Loss "
            f"{train_metrics['total_loss']:.6f} | "

            f"Dev Loss {dev_loss:.6f} | "

            f"Amount NLL "
            f"{dev_metrics['amount_nll']:.6f} | "

            f"Product NLL "
            f"{dev_metrics['product_nll']:.6f} | "

            f"Time MAE "
            f"{dev_metrics['time_log_mae']:.6f} | "

            f"{seconds:.2f}s"

            + (" | Best" if improved else "")
        )

        # 每轮保存日志
        pd.DataFrame(history).to_csv(
            BASE_DIR / "GEN_E1_history.csv",
            index=False
        )

        if bad_epochs >= PATIENCE:

            print("触发提前停止")

            break

    assert best_state is not None

    train_seconds = time.time() - start

    peak_memory = (
        torch.cuda.max_memory_allocated(device)
        / 1024 ** 3
        if device.type == "cuda"
        else 0.0
    )

    # ----------------------------------------------
    # 12.3 恢复最佳模型参数
    # ----------------------------------------------

    model.load_state_dict(best_state)

    encoder_state = {
        key: value.detach().cpu().clone()

        for key, value
        in model.encoder.state_dict().items()
    }

    checkpoint = {
        "model_state": best_state,

        "encoder_state": encoder_state,

        "encoder_config": config,

        "best_epoch": best_epoch,

        "best_dev_loss": float(best_loss),

        "relation": "E1",

        "amount_classes": AMOUNT_CLASSES,

        "product_classes": PRODUCT_CLASSES,

        "product_token_offset": 2,

        "time_mean": data["time_mean"],

        "time_std": data["time_std"],

        "time_weight": TIME_WEIGHT
    }

    model_path = (
        BASE_DIR / "GEN_E1_pretrained.pt"
    )

    torch.save(
        checkpoint,
        model_path
    )

    # ----------------------------------------------
    # 12.4 重新加载检查模型
    # ----------------------------------------------

    restored_checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    restored_model = (
        GenerativeTransactionTransformer(
            restored_checkpoint["encoder_config"]
        ).to(device)
    )

    restored_model.load_state_dict(
        restored_checkpoint["model_state"]
    )

    restored_dev = evaluate_model(
        restored_model,
        data,
        data["dev_rows"],
        batch_size
    )

    loss_gap = abs(
        restored_dev["total_loss"]
        - best_loss
    )

    assert loss_gap < 1e-5

    # 额外检查三个预测头的一致性
    sample_rows = torch.as_tensor(
        data["dev_rows"][:batch_size],
        dtype=torch.long,
        device=device
    )

    model.eval()
    restored_model.eval()

    with torch.no_grad():

        old_outputs = forward_batch(
            model,
            data,
            sample_rows
        )

        new_outputs = forward_batch(
            restored_model,
            data,
            sample_rows
        )

    max_prediction_gap = 0.0

    for key in [
        "amount_logits",
        "product_logits",
        "time_prediction",
        "history_embedding"
    ]:

        difference = (
            old_outputs[key]
            - new_outputs[key]
        ).abs().max().item()

        max_prediction_gap = max(
            max_prediction_gap,
            difference
        )

    assert max_prediction_gap < 1e-5

    # ----------------------------------------------
    # 12.5 较晚验证集评价
    # ----------------------------------------------

    check_metrics = evaluate_model(
        restored_model,
        data,
        data["check_rows"],
        batch_size
    )

    summary = {
        "model": "GEN_E1",

        "best_epoch": best_epoch,

        "best_dev_loss": best_loss,

        "restored_dev_loss":
            restored_dev["total_loss"],

        "loss_gap": loss_gap,

        "max_prediction_gap": max_prediction_gap,

        "parameter_count": parameter_count,

        "train_seconds": train_seconds,

        "peak_memory_gb": peak_memory,

        "batch_size": batch_size
    }

    pd.DataFrame([summary]).to_csv(
        BASE_DIR / "GEN_E1_training_summary.csv",
        index=False
    )

    print("=" * 70)
    print("生成式模型训练完成")
    print("=" * 70)

    print(
        pd.DataFrame([summary])
        .round(6)
        .to_string(index=False)
    )

    print("模型重新加载一致性检查：通过")

    return (
        restored_model,
        restored_dev,
        check_metrics
    )


# ==================================================
# 13. 真实交易生成式预测演示
# ==================================================

@torch.no_grad()
def show_real_example(model, data):

    model.eval()

    device = data["x_num"].device

    positions = np.flatnonzero(
        data["node_ids"] == 3341327
    )

    assert len(positions) == 1

    row = int(positions[0])

    rows = torch.tensor(
        [row],
        dtype=torch.long,
        device=device
    )

    outputs = forward_batch(
        model,
        data,
        rows
    )

    amount_probs = torch.softmax(
        outputs["amount_logits"],
        dim=-1
    )[0].cpu().numpy()

    product_probs = torch.softmax(
        outputs["product_logits"],
        dim=-1
    )[0].cpu().numpy()

    actual_amount = int(
        data["amount_np"][row]
    )

    actual_product = int(
        data["product_np"][row]
    )

    actual_log_gap = float(
        data["gap_np"][row]
    )

    predicted_log_gap = (
        outputs["time_prediction"][0].item()
        * data["time_std"]
        + data["time_mean"]
    )

    amount_nll = float(
        -np.log(
            max(
                amount_probs[actual_amount],
                1e-12
            )
        )
    )

    print("=" * 70)
    print("真实交易3341327生成式预测")
    print("=" * 70)

    print(
        "金额概率分布：",
        amount_probs.round(6)
    )

    print(
        "真实金额Token：",
        actual_amount
    )

    print(
        "真实金额Token预测概率：",
        amount_probs[actual_amount]
    )

    print(
        "金额负对数似然：",
        amount_nll
    )

    print("-" * 60)

    print(
        "ProductCD概率分布：",
        product_probs.round(6)
    )

    print(
        "对应原始ProductCD Token：",
        [2, 3, 4, 5, 6]
    )

    if actual_product >= 0:

        print(
            "真实ProductCD Token：",
            actual_product + 2
        )

        print(
            "真实类别预测概率：",
            product_probs[actual_product]
        )

    print("-" * 60)

    print(
        "实际log时间间隔：",
        actual_log_gap
    )

    print(
        "预测log时间间隔：",
        predicted_log_gap
    )

    print(
        "历史行为Embedding前8维：",
        outputs["history_embedding"][
            0, :8
        ].cpu().numpy().round(6)
    )

    print("真实交易生成式预测检查：通过")


# ==================================================
# 14. 保存预训练配置
# ==================================================

def save_pretraining_metadata(data):

    metadata = {
        "model": "GEN_E1",

        "relation": "E1",

        "amount_classes": AMOUNT_CLASSES,

        "product_classes": PRODUCT_CLASSES,

        "product_token_offset": 2,

        "time_mean": data["time_mean"],

        "time_std": data["time_std"],

        "time_median": data["time_median"],

        "time_loss": "standardized_huber",

        "time_weight": TIME_WEIGHT,

        "learning_rate": LEARNING_RATE,

        "seed": SEED,

        "encoder_config": data["model_config"],

        "fraud_labels_used": False,

        "test_included": False
    }

    with open(
        BASE_DIR /
        "transformer_pretraining_metadata.json",

        "w",

        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )


# ==================================================
# 15. 主程序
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
    # 15.1 验证损失函数
    # ----------------------------------------------

    check_loss_function()

    # ----------------------------------------------
    # 15.2 加载自监督数据
    # ----------------------------------------------

    data = load_pretraining_data(device)

    # ----------------------------------------------
    # 15.3 构建简单预测基准
    # ----------------------------------------------

    baseline = build_simple_baselines(data)

    results = []

    for name in [
        "GLOBAL_FREQ",
        "MARKOV"
    ]:

        for split, rows in [
            ("development", data["dev_rows"]),
            ("check", data["check_rows"])
        ]:

            metrics = evaluate_simple_baseline(
                name,
                baseline,
                data,
                rows
            )

            metrics.update({
                "model": name,
                "split": split
            })

            results.append(metrics)

    baseline_report = pd.DataFrame(results)

    baseline_report.to_csv(
        BASE_DIR /
        "transformer_pretraining_baselines.csv",
        index=False
    )

    print("=" * 110)
    print("简单行为预测基准")
    print("=" * 110)

    print(
        baseline_report[[
            "model",
            "split",
            "total_loss",
            "amount_nll",
            "amount_accuracy",
            "product_nll",
            "product_accuracy",
            "time_huber",
            "time_log_mae"
        ]]
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 15.4 正式生成式预训练
    # ----------------------------------------------

    (
        model,
        dev_metrics,
        check_metrics

    ) = train_pretraining_model(
        data,
        args.batch_size
    )

    # ----------------------------------------------
    # 15.5 汇总全部模型结果
    # ----------------------------------------------

    dev_metrics.update({
        "model": "GEN_E1",
        "split": "development"
    })

    check_metrics.update({
        "model": "GEN_E1",
        "split": "check"
    })

    results.extend([
        dev_metrics,
        check_metrics
    ])

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR /
        "transformer_pretraining_comparison.csv",
        index=False
    )

    for split in [
        "development",
        "check"
    ]:

        subset = report[
            report["split"] == split
        ]

        print("=" * 110)
        print("自监督预测模型排行榜：", split)
        print("=" * 110)

        print(
            subset[[
                "model",
                "total_loss",
                "amount_nll",
                "amount_accuracy",
                "product_nll",
                "product_accuracy",
                "time_huber",
                "time_log_mae"
            ]]
            .sort_values("total_loss")
            .round(6)
            .to_string(index=False)
        )

    # ----------------------------------------------
    # 15.6 真实交易演示
    # ----------------------------------------------

    show_real_example(
        model,
        data
    )

    # ----------------------------------------------
    # 15.7 保存配置
    # ----------------------------------------------

    save_pretraining_metadata(data)

    print("=" * 70)

    print("Transformer生成式自监督预训练全部完成")

    print("=" * 70)

    print("预训练关系：E1")

    print("金额预测任务：完成")

    print("ProductCD预测任务：完成")

    print("时间间隔预测任务：完成")

    print("全局频率基准：完成")

    print("马尔可夫预测基准：完成")

    print("模型重新加载检查：通过")

    print("缺失目标Mask检查：通过")

    print("历史交易严格早于当前交易")

    print("当前交易实际属性未输入Transformer")

    print("没有读取欺诈标签")

    print("标准化参数仅使用训练集计算")

    print("较晚验证集未参与梯度训练或提前停止")

    print("测试集未参与实验")

    print("原始数据未被修改")

    print("预训练权重及实验结果已保存")

    print("=" * 70)


if __name__ == "__main__":

    main()