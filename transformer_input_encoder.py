import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from torch import nn

from gnn_mlp_baseline import (
    TransactionEncoder,
    set_seed
)


BASE_DIR = Path(__file__).resolve().parent

SEED = 42

HIDDEN_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FFN_DIM = 512

DROPOUT = 0.15
BATCH_SIZE = 256


# ==================================================
# 1. 读取上一阶段构建的序列数据
# ==================================================

def load_sequence_data(device):

    with open(
        BASE_DIR / "gnn_preprocess.json",
        encoding="utf-8"
    ) as f:
        feature_metadata = json.load(f)

    with open(
        BASE_DIR / "transformer_sequence_metadata.json",
        encoding="utf-8"
    ) as f:
        sequence_metadata = json.load(f)

    x_num = np.load(
        BASE_DIR / "gnn_x_num.npy"
    )

    x_cat = np.load(
        BASE_DIR / "gnn_x_cat.npy"
    )

    history_ids = np.load(
        BASE_DIR / "transformer_history_ids.npy"
    )

    history_lengths = np.load(
        BASE_DIR / "transformer_history_lengths.npy"
    )

    node_ids = np.load(
        BASE_DIR / "gnn_node_transaction_ids.npy"
    )

    split = np.load(
        BASE_DIR / "gnn_node_split.npy"
    )

    with np.load(
        BASE_DIR / "gnn_temporal_graph.npz",
        allow_pickle=False
    ) as graph:

        times = graph["transaction_times"]

        assert np.array_equal(
            node_ids,
            graph["transaction_ids"]
        )

        assert np.array_equal(
            split == 0,
            graph["train_mask"]
        )

        assert np.array_equal(
            split == 1,
            graph["val_mask"]
        )

    n = len(node_ids)

    relations = sequence_metadata["relations"]

    max_history = sequence_metadata["max_history"]

    cardinalities = [
        item["cardinality"]
        for item in feature_metadata["categorical"]
    ]

    assert x_num.shape == (n, 818)

    assert x_cat.shape == (n, 37)

    assert history_ids.shape == (
        n,
        len(relations),
        max_history
    )

    assert history_lengths.shape == (
        n,
        len(relations)
    )

    assert history_ids.min() >= -1

    assert history_ids.max() < n

    assert np.isfinite(x_num).all()

    assert np.array_equal(
        (history_ids >= 0).sum(axis=2),
        history_lengths
    )

    assert not sequence_metadata[
        "includes_current_transaction"
    ]

    for j, cardinality in enumerate(cardinalities):

        assert x_cat[:, j].min() >= 0

        assert x_cat[:, j].max() < cardinality

    train_rows = np.flatnonzero(split == 0)

    val_rows = np.flatnonzero(split == 1)

    assert len(train_rows) == 354324

    assert len(val_rows) == 118108

    model_config = {

        "numeric_dim": x_num.shape[1],

        "cardinalities": cardinalities,

        "embedding_dim": feature_metadata[
            "embedding_dim"
        ],

        "hidden_dim": HIDDEN_DIM,

        "max_history": max_history,

        "num_heads": NUM_HEADS,

        "num_layers": NUM_LAYERS,

        "ffn_dim": FFN_DIM,

        "dropout": DROPOUT
    }

    # 转换为PyTorch张量
    data = {

        "x_num": torch.from_numpy(x_num).to(
            device=device,
            dtype=torch.float32
        ),

        "x_cat": torch.from_numpy(x_cat).to(
            device=device,
            dtype=torch.long
        ),

        "history_ids": torch.from_numpy(
            history_ids
        ).to(
            device=device,
            dtype=torch.long
        ),

        "history_lengths": torch.from_numpy(
            history_lengths
        ).to(
            device=device,
            dtype=torch.long
        ),

        "times": torch.from_numpy(times).to(
            device=device,
            dtype=torch.long
        ),

        "node_ids": node_ids,

        "train_rows": train_rows,

        "val_rows": val_rows,

        "relations": relations,

        "model_config": model_config,

        "metadata": sequence_metadata
    }

    print("=" * 70)
    print("Transformer序列数据加载完成")
    print("=" * 70)

    print("数值特征：", data["x_num"].shape)

    print("类别特征：", data["x_cat"].shape)

    print("历史序列：", data["history_ids"].shape)

    print("历史长度：", data["history_lengths"].shape)

    print("交易时间：", data["times"].shape)

    print("训练集数量：", len(train_rows))

    print("验证集数量：", len(val_rows))

    print("数据所在设备：", device)

    return data


# ==================================================
# 2. 定义时间编码器
# ==================================================

class TemporalEncoder(nn.Module):

    def __init__(self, hidden_dim=128):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                2,
                hidden_dim,
                bias=False
            ),

            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
                bias=False
            )
        )

    def forward(self, gaps, gap_valid):

        # 对时间间隔进行对数变换
        log_gap = torch.log1p(
            gaps.float().clamp_min(0)
        )

        # 缩放对数时间，控制输入尺度
        log_gap = log_gap / 10.0

        # 第一个特征：对数时间间隔
        # 第二个特征：是否存在合法时间间隔
        temporal_features = torch.stack(

            [
                log_gap,
                gap_valid.float()
            ],

            dim=-1
        )

        # 无效位置清零
        temporal_features = (
            temporal_features.masked_fill(
                ~gap_valid.unsqueeze(-1),
                0.0
            )
        )

        return self.network(
            temporal_features
        )


# ==================================================
# 3. 构建完整历史序列输入编码器
# ==================================================

class HistoryInputEncoder(nn.Module):

    def __init__(
        self,
        numeric_dim,
        cardinalities,
        embedding_dim=8,
        hidden_dim=128,
        max_history=20,
        dropout=0.15
    ):

        super().__init__()

        self.hidden_dim = hidden_dim

        self.max_history = max_history

        # ------------------------------------------
        # 3.1 复用之前的交易特征编码器
        # ------------------------------------------

        self.transaction_encoder = TransactionEncoder(

            numeric_dim=numeric_dim,

            cardinalities=cardinalities,

            embedding_dim=embedding_dim,

            hidden_dim=hidden_dim,

            dropout=dropout
        )

        # ------------------------------------------
        # 3.2 创建可训练BOS向量
        # ------------------------------------------

        self.bos = nn.Parameter(
            torch.zeros(1, 1, hidden_dim)
        )

        nn.init.normal_(
            self.bos,
            mean=0.0,
            std=0.02
        )

        # ------------------------------------------
        # 3.3 创建位置Embedding
        # ------------------------------------------

        self.position_embedding = nn.Embedding(

            max_history + 1,

            hidden_dim
        )

        nn.init.normal_(

            self.position_embedding.weight,

            mean=0.0,

            std=0.02
        )

        # ------------------------------------------
        # 3.4 创建时间编码器
        # ------------------------------------------

        self.temporal_encoder = TemporalEncoder(
            hidden_dim
        )

        self.norm = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x_num,
        x_cat,
        times,
        history_ids
    ):

        # history_ids: [B, K]
        batch_size, k = history_ids.shape

        assert k <= self.max_history

        device = history_ids.device

        # ------------------------------------------
        # 3.5 判断有效历史位置
        # ------------------------------------------

        valid_mask = history_ids >= 0

        lengths = valid_mask.sum(dim=1)

        # 验证有效历史连续排列
        positions = torch.arange(
            k,
            device=device
        )

        expected_mask = (
            positions[None, :]
            < lengths[:, None]
        )

        assert torch.equal(
            valid_mask,
            expected_mask
        )

        # ------------------------------------------
        # 3.6 对真实历史交易进行编码
        # ------------------------------------------

        history_h = self.bos.new_zeros(

            batch_size,

            k,

            self.hidden_dim
        )

        valid_ids = history_ids[valid_mask]

        if valid_ids.numel() > 0:

            # 批次内节点去重
            unique_ids, inverse = torch.unique(

                valid_ids,

                return_inverse=True
            )

            # 共享交易特征编码器
            encoded = self.transaction_encoder(

                x_num[unique_ids],

                x_cat[unique_ids]
            )

            # 恢复序列原来的排列
            history_h[valid_mask] = encoded[
                inverse
            ]

        # ------------------------------------------
        # 3.7 构建历史序列内部的时间间隔
        # ------------------------------------------

        safe_ids = history_ids.clamp_min(0)

        history_times = times[safe_ids]

        gaps = torch.zeros_like(history_ids)

        gap_valid = torch.zeros_like(
            valid_mask
        )

        if k > 1:

            adjacent_valid = (

                valid_mask[:, 1:]

                & valid_mask[:, :-1]
            )

            adjacent_gaps = (

                history_times[:, 1:]

                - history_times[:, :-1]
            )

            gaps[:, 1:] = torch.where(

                adjacent_valid,

                adjacent_gaps,

                0
            )

            gap_valid[:, 1:] = adjacent_valid

        # 第一个历史Token没有序列内部时间间隔
        temporal_h = self.temporal_encoder(

            gaps,

            gap_valid
        )

        # ------------------------------------------
        # 3.8 在序列最前面加入BOS
        # ------------------------------------------

        bos = self.bos.expand(

            batch_size,

            -1,

            -1
        )

        tokens = torch.cat(

            [
                bos,
                history_h + temporal_h
            ],

            dim=1
        )

        # [B, K+1, H]

        # ------------------------------------------
        # 3.9 加入位置编码
        # ------------------------------------------

        position_ids = torch.arange(

            k + 1,

            device=device
        )

        position_h = self.position_embedding(
            position_ids
        )

        tokens = tokens + position_h.unsqueeze(0)

        tokens = self.norm(tokens)

        tokens = self.dropout(tokens)

        # ------------------------------------------
        # 3.10 构建Padding Mask
        # ------------------------------------------

        # PyTorch中True表示需要被屏蔽
        bos_padding = torch.zeros(

            batch_size,

            1,

            dtype=torch.bool,

            device=device
        )

        padding_mask = torch.cat(

            [
                bos_padding,
                ~valid_mask
            ],

            dim=1
        )

        tokens = tokens.masked_fill(

            padding_mask.unsqueeze(-1),

            0.0
        )

        return {

            "tokens": tokens,

            "padding_mask": padding_mask,

            "lengths": lengths,

            "gaps": gaps,

            "gap_valid": gap_valid
        }


# ==================================================
# 4. 定义Transformer历史编码器
# ==================================================

class TransactionTransformer(nn.Module):

    def __init__(
        self,
        numeric_dim,
        cardinalities,
        embedding_dim=8,
        hidden_dim=128,
        max_history=20,
        num_heads=4,
        num_layers=2,
        ffn_dim=512,
        dropout=0.15
    ):

        super().__init__()

        assert hidden_dim % num_heads == 0

        self.input_encoder = HistoryInputEncoder(

            numeric_dim=numeric_dim,

            cardinalities=cardinalities,

            embedding_dim=embedding_dim,

            hidden_dim=hidden_dim,

            max_history=max_history,

            dropout=dropout
        )

        # ------------------------------------------
        # 4.1 定义单个Transformer Block
        # ------------------------------------------

        encoder_layer = nn.TransformerEncoderLayer(

            d_model=hidden_dim,

            nhead=num_heads,

            dim_feedforward=ffn_dim,

            dropout=dropout,

            activation="gelu",

            batch_first=True,

            norm_first=True
        )

        # ------------------------------------------
        # 4.2 堆叠多个Transformer Block
        # ------------------------------------------

        self.transformer = nn.TransformerEncoder(

            encoder_layer,

            num_layers=num_layers,

            norm=nn.LayerNorm(hidden_dim),

            enable_nested_tensor=False
        )

        # ------------------------------------------
        # 4.3 构建因果注意力掩码
        # ------------------------------------------

        causal_mask = torch.triu(

            torch.ones(

                max_history + 1,

                max_history + 1,

                dtype=torch.bool
            ),

            diagonal=1
        )

        self.register_buffer(

            "causal_mask",

            causal_mask,

            persistent=False
        )

    def forward(
        self,
        x_num,
        x_cat,
        times,
        history_ids,
        return_details=False
    ):

        # ------------------------------------------
        # 4.4 编码历史交易
        # ------------------------------------------

        encoded = self.input_encoder(

            x_num,

            x_cat,

            times,

            history_ids
        )

        tokens = encoded["tokens"]

        padding_mask = encoded["padding_mask"]

        lengths = encoded["lengths"]

        seq_len = tokens.shape[1]

        # 获取当前序列长度对应的因果掩码
        causal_mask = self.causal_mask[
            :seq_len, :seq_len
        ]

        # ------------------------------------------
        # 4.5 Transformer前向传播
        # ------------------------------------------

        hidden_states = self.transformer(

            tokens,

            mask=causal_mask,

            src_key_padding_mask=padding_mask
        )

        # 填充位置输出清零
        hidden_states = hidden_states.masked_fill(

            padding_mask.unsqueeze(-1),

            0.0
        )

        # ------------------------------------------
        # 4.6 提取最后一个有效位置
        # ------------------------------------------

        batch_indices = torch.arange(

            len(lengths),

            device=tokens.device
        )

        # 因为最前面加入了BOS，
        # 所以lengths就是最后有效位置的索引
        history_embedding = hidden_states[

            batch_indices,

            lengths
        ]

        # [B, H]

        if return_details:

            return {

                "history_embedding":
                    history_embedding,

                "hidden_states":
                    hidden_states,

                "input_tokens":
                    tokens,

                "padding_mask":
                    padding_mask,

                "causal_mask":
                    causal_mask,

                "lengths":
                    lengths,

                "gaps":
                    encoded["gaps"],

                "gap_valid":
                    encoded["gap_valid"]
            }

        return history_embedding


# ==================================================
# 5. 验证Transformer前向传播
# ==================================================

@torch.no_grad()
def check_forward(model, data):

    model.eval()

    device = data["x_num"].device

    rng = np.random.default_rng(SEED)

    rows = rng.choice(

        data["train_rows"],

        size=BATCH_SIZE,

        replace=False
    )

    rows = torch.as_tensor(

        rows,

        dtype=torch.long,

        device=device
    )

    relation_index = data[
        "relations"
    ].index("E1")

    history = data["history_ids"][
        rows, relation_index, :
    ]

    result = model(

        data["x_num"],

        data["x_cat"],

        data["times"],

        history,

        return_details=True
    )

    print("=" * 70)
    print("Transformer前向传播验证")
    print("=" * 70)

    print("历史索引维度：", history.shape)

    for name, value in result.items():

        print(

            name,

            "维度：",

            tuple(value.shape),

            "类型：",

            value.dtype
        )

    assert result[
        "history_embedding"
    ].shape == (
        BATCH_SIZE,
        HIDDEN_DIM
    )

    assert result[
        "input_tokens"
    ].shape == (
        BATCH_SIZE,
        history.shape[1] + 1,
        HIDDEN_DIM
    )

    assert torch.isfinite(
        result["history_embedding"]
    ).all()

    assert torch.isfinite(
        result["hidden_states"]
    ).all()

    assert torch.equal(

        result["lengths"],

        data["history_lengths"][
            rows, relation_index
        ]
    )

    # 检查BOS没有被屏蔽
    assert not result[
        "padding_mask"
    ][:, 0].any()

    # 检查PAD对应的输出为0
    assert torch.all(

        result["hidden_states"][
            result["padding_mask"]
        ] == 0
    )

    assert torch.all(

        result["gaps"][
            result["gap_valid"]
        ] >= 0
    )

    print("张量维度检查：通过")

    print("数值有限性检查：通过")

    print("BOS检查：通过")

    print("Padding Mask检查：通过")

    print("历史时间间隔检查：通过")

    print("前向传播检查：通过")


# ==================================================
# 6. 验证Causal Mask是否真正有效
# ==================================================

@torch.no_grad()
def check_causal_mask(model, data):

    model.eval()

    row = int(

        np.flatnonzero(
            data["node_ids"] == 3341327
        )[0]
    )

    relation_index = data[
        "relations"
    ].index("E1")

    original = data["history_ids"][

        row:row + 1,

        relation_index,

        :
    ].clone()

    assert (original >= 0).sum().item() == 20

    # 原始完整序列
    result_original = model(

        data["x_num"],

        data["x_cat"],

        data["times"],

        original,

        return_details=True
    )

    # 删除最后一笔历史交易
    modified = original.clone()

    modified[:, -1] = -1

    result_modified = model(

        data["x_num"],

        data["x_cat"],

        data["times"],

        modified,

        return_details=True
    )

    # 比较BOS和前19笔历史交易的输出
    # 删除最后一笔交易不应该影响之前的位置
    before = result_original[
        "hidden_states"
    ][:, :-1, :]

    after = result_modified[
        "hidden_states"
    ][:, :-1, :]

    max_gap = (

        before - after

    ).abs().max().item()

    assert torch.allclose(

        before,

        after,

        atol=1e-5,

        rtol=1e-4
    )

    print("=" * 70)

    print("Causal Mask因果性验证")

    print("=" * 70)

    print("原始历史长度：", 20)

    print("修改后历史长度：", 19)

    print("前面位置最大输出差异：", max_gap)

    print("修改后续Token不影响前面位置：通过")


# ==================================================
# 7. 验证没有历史交易的情况
# ==================================================

@torch.no_grad()
def check_empty_history(model, data):

    model.eval()

    device = data["x_num"].device

    empty_history = torch.full(

        (4, data["metadata"]["max_history"]),

        -1,

        dtype=torch.long,

        device=device
    )

    result = model(

        data["x_num"],

        data["x_cat"],

        data["times"],

        empty_history,

        return_details=True
    )

    assert torch.all(
        result["lengths"] == 0
    )

    assert torch.all(
        result["padding_mask"][:, 1:]
    )

    assert not result[
        "padding_mask"
    ][:, 0].any()

    assert torch.isfinite(

        result["history_embedding"]

    ).all()

    # 空历史最终选择BOS输出
    assert torch.allclose(

        result["history_embedding"],

        result["hidden_states"][:, 0, :]
    )

    print("=" * 70)

    print("空历史序列验证")

    print("=" * 70)

    print("历史长度：", result["lengths"])

    print(

        "历史Embedding维度：",

        result["history_embedding"].shape
    )

    print("空历史BOS处理检查：通过")

    print("没有出现NaN：通过")


# ==================================================
# 8. 验证真实冷启动交易
# ==================================================

@torch.no_grad()
def check_real_example(model, data):

    model.eval()

    row = int(

        np.flatnonzero(
            data["node_ids"] == 3341327
        )[0]
    )

    print("=" * 70)
    print("真实交易3341327编码演示")
    print("=" * 70)

    observed_lengths = []

    for j, relation in enumerate(
        data["relations"]
    ):

        history = data["history_ids"][
            row:row + 1, j, :
        ]

        result = model(

            data["x_num"],

            data["x_cat"],

            data["times"],

            history,

            return_details=True
        )

        length = int(

            result["lengths"][0].item()
        )

        observed_lengths.append(length)

        embedding = result[
            "history_embedding"
        ]

        assert torch.isfinite(
            embedding
        ).all()

        print("-" * 60)

        print("代理实体关系：", relation)

        print("有效历史长度：", length)

        print(

            "含BOS有效Token数量：",

            length + 1
        )

        print(

            "被屏蔽Token数量：",

            result["padding_mask"].sum().item()
        )

        print(

            "历史Embedding维度：",

            tuple(embedding.shape)
        )

        print(

            "历史Embedding前8维：",

            embedding[0, :8].cpu().numpy().round(4)
        )

    assert observed_lengths == [20, 1, 0]

    print("真实冷启动交易检查：通过")


# ==================================================
# 9. 主程序
# ==================================================

def main():

    start = time.time()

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

        raise RuntimeError("CUDA不可用")

    device = torch.device(args.device)

    torch.set_num_threads(10)

    set_seed(SEED)

    print("PyTorch版本：", torch.__version__)

    print("运行设备：", device)

    # ----------------------------------------------
    # 9.1 加载已有数据
    # ----------------------------------------------

    data = load_sequence_data(device)

    # ----------------------------------------------
    # 9.2 初始化Transformer
    # ----------------------------------------------

    model = TransactionTransformer(

        **data["model_config"]

    ).to(device)

    print("=" * 70)

    print("Transformer模型结构")

    print("=" * 70)

    print(model)

    parameter_count = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    print("可训练参数数量：", parameter_count)

    # ----------------------------------------------
    # 9.3 验证前向传播
    # ----------------------------------------------

    check_forward(model, data)

    # ----------------------------------------------
    # 9.4 验证因果掩码
    # ----------------------------------------------

    check_causal_mask(model, data)

    # ----------------------------------------------
    # 9.5 验证空历史情况
    # ----------------------------------------------

    check_empty_history(model, data)

    # ----------------------------------------------
    # 9.6 验证真实交易
    # ----------------------------------------------

    check_real_example(model, data)

    # ----------------------------------------------
    # 9.7 保存模型结构配置
    # ----------------------------------------------

    with open(

        BASE_DIR / "transformer_encoder_config.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            data["model_config"],

            f,

            ensure_ascii=False,

            indent=2
        )

    print("=" * 70)

    print("Transformer输入编码器构建全部完成")

    print("=" * 70)

    print("历史序列最大长度：", 20)

    print("加入BOS后的序列长度：", 21)

    print("Transformer隐藏维度：", HIDDEN_DIM)

    print("注意力头数量：", NUM_HEADS)

    print("Transformer层数：", NUM_LAYERS)

    print("FFN隐藏维度：", FFN_DIM)

    print("可训练参数数量：", parameter_count)

    print("交易Embedding验证通过")

    print("位置Embedding验证通过")

    print("历史时间编码验证通过")

    print("Padding Mask验证通过")

    print("Causal Mask验证通过")

    print("空历史序列验证通过")

    print("真实冷启动交易验证通过")

    print("当前交易未参与历史编码")

    print("未读取当前交易时间预测目标")

    print("未读取欺诈标签")

    print("没有执行梯度训练")

    print("测试集未参与实验")

    print("模型结构配置已保存")

    print(

        "总耗时：",

        round(time.time() - start, 2),

        "秒"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()