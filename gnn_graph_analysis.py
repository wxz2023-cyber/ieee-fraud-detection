from pathlib import Path
import time

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

MAX_NEIGHBORS = 20
CHUNK_SIZE = 2048


# ==================================================
# 1. 读取图结构
# ==================================================

start_time = time.time()

graph = np.load(
    BASE_DIR / "gnn_temporal_graph.npz",
    allow_pickle=False
)

relations = graph["relation_names"].tolist()

transaction_ids = graph["transaction_ids"]
times = graph["transaction_times"]

train_mask = graph["train_mask"]
val_mask = graph["val_mask"]

n = len(transaction_ids)

val_rows = np.flatnonzero(val_mask)

n_val = len(val_rows)
n_relations = len(relations)

assert len(np.unique(transaction_ids)) == n

assert np.all(train_mask ^ val_mask)

assert np.all(times[1:] >= times[:-1])

assert (
    times[train_mask].max()
    < times[val_mask].min()
)

print("交易节点数量：", n)
print("训练集节点数量：", train_mask.sum())
print("验证集节点数量：", n_val)
print("关系类型：", relations)


# ==================================================
# 2. 读取验证集标签
# 仅用于描述性风险统计
# 不参与历史邻居构建
# ==================================================

val = pd.read_parquet(
    BASE_DIR / "val_split.parquet",
    columns=[
        "TransactionID",
        "TransactionDT",
        "isFraud"
    ]
)

val = val.set_index("TransactionID")

assert val.index.is_unique

assert len(val) == n_val

val = val.loc[
    transaction_ids[val_rows]
]

assert np.array_equal(
    val["TransactionDT"].to_numpy(),
    times[val_rows]
)

y = val["isFraud"].to_numpy(
    dtype="int8"
)

assert np.isin(y, [0, 1]).all()

print("验证集欺诈数量：", y.sum())


# ==================================================
# 3. 初始化历史邻居统计矩阵
# ==================================================

# 每一行代表一笔验证集交易
# 每一列代表一种图关系

past_counts = np.zeros(
    (n_val, n_relations),
    dtype="int64"
)

train_support = np.zeros(
    (n_val, n_relations),
    dtype="int64"
)

entity_valid = np.zeros(
    (n_val, n_relations),
    dtype=bool
)

last_gaps = np.full(
    (n_val, n_relations),
    np.nan,
    dtype="float64"
)

# 合法历史邻居的结束位置
history_ends = np.zeros(
    (n_val, n_relations),
    dtype="int64"
)

relation_edges = []

degree_results = []


# ==================================================
# 4. 安全除法
# ==================================================

def safe_divide(a, b):

    return a / b if b > 0 else np.nan


def safe_median(values):

    if len(values) == 0:
        return np.nan

    return np.median(values)


# ==================================================
# 5. 分析每一种关系
# ==================================================

for j, relation in enumerate(relations):

    print("=" * 70)
    print("正在分析关系：", relation)
    print("=" * 70)

    entity_ids = graph[
        f"{relation}_entity_ids"
    ]

    indptr = graph[
        f"{relation}_indptr"
    ]

    edge_rows = graph[
        f"{relation}_edge_rows"
    ]

    edge_times = graph[
        f"{relation}_edge_times"
    ]

    relation_edges.append(edge_rows)

    n_entities = len(indptr) - 1

    assert len(entity_ids) == n

    assert indptr[-1] == len(edge_rows)

    assert np.array_equal(
        edge_times,
        times[edge_rows]
    )

    # ----------------------------------------------
    # 5.1 计算实体节点度数
    # ----------------------------------------------

    degrees = np.diff(indptr)

    assert np.all(degrees >= 0)

    degree_results.append({

        "relation": relation,

        "entity_nodes": n_entities,

        "edges": len(edge_rows),

        "mean_degree": degrees.mean(),

        "median_degree": np.median(degrees),

        "p90_degree": np.quantile(
            degrees, 0.90
        ),

        "p99_degree": np.quantile(
            degrees, 0.99
        ),

        "max_degree": degrees.max()
    })

    # ----------------------------------------------
    # 5.2 验证集实体有效性
    # ----------------------------------------------

    val_entity_ids = entity_ids[val_rows]

    valid = val_entity_ids >= 0

    entity_valid[:, j] = valid

    # ----------------------------------------------
    # 5.3 统计训练集历史支持度
    # ----------------------------------------------

    train_valid = (
        train_mask & (entity_ids >= 0)
    )

    entity_train_counts = np.bincount(

        entity_ids[train_valid],

        minlength=n_entities
    )

    train_support[valid, j] = (
        entity_train_counts[
            val_entity_ids[valid]
        ]
    )

    # ----------------------------------------------
    # 5.4 获取边所对应的实体编号
    # ----------------------------------------------

    edge_entities = entity_ids[edge_rows]

    positions = np.arange(
        len(edge_rows),
        dtype="int64"
    )

    if len(edge_rows) == 0:
        continue

    # 检查每个实体内部的时间顺序
    same_entity = (
        edge_entities[1:]
        == edge_entities[:-1]
    )

    assert np.all(

        edge_times[1:][same_entity]
        >= edge_times[:-1][same_entity]
    )

    # ----------------------------------------------
    # 5.5 找到每个实体、每个时间戳
    #     对应的第一笔交易位置
    # ----------------------------------------------

    new_block = np.r_[

        True,

        (
            edge_entities[1:]
            != edge_entities[:-1]
        )

        |

        (
            edge_times[1:]
            != edge_times[:-1]
        )
    ]

    first_position = np.maximum.accumulate(

        np.where(
            new_block,
            positions,
            0
        )
    )

    # 当前实体在CSR数组中的起始位置
    entity_start = indptr[
        edge_entities
    ]

    # 严格早于当前时间的历史交易次数
    counts = (
        first_position - entity_start
    )

    assert (counts >= 0).all()

    # ----------------------------------------------
    # 5.6 找到验证集对应的边
    # ----------------------------------------------

    is_val_edge = val_mask[edge_rows]

    selected_rows = edge_rows[
        is_val_edge
    ]

    local_rows = np.searchsorted(

        val_rows,

        selected_rows
    )

    assert np.array_equal(

        val_rows[local_rows],

        selected_rows
    )

    past_counts[local_rows, j] = (
        counts[is_val_edge]
    )

    history_ends[local_rows, j] = (
        first_position[is_val_edge]
    )

    # ----------------------------------------------
    # 5.7 计算距上一笔历史交易的时间
    # ----------------------------------------------

    has_history = (

        is_val_edge

        & (counts > 0)
    )

    selected_rows = edge_rows[
        has_history
    ]

    local_rows = np.searchsorted(

        val_rows,

        selected_rows
    )

    previous_positions = (
        first_position[has_history] - 1
    )

    previous_times = edge_times[
        previous_positions
    ]

    gaps = (
        times[selected_rows]
        - previous_times
    )

    assert (gaps > 0).all()

    last_gaps[local_rows, j] = gaps

    # 验证集可用历史数
    # 至少包含全部对应训练集历史
    assert np.all(

        past_counts[:, j]
        >= train_support[:, j]
    )

    assert np.array_equal(

        past_counts[:, j] > 0,

        np.isfinite(last_gaps[:, j])
    )

    print(
        "验证集实体覆盖率：",
        round(valid.mean(), 6)
    )

    print(
        "动态历史覆盖率：",
        round(
            (past_counts[:, j] > 0).mean(),
            6
        )
    )

    print(
        "训练集历史覆盖率：",
        round(
            (train_support[:, j] > 0).mean(),
            6
        )
    )

    print(
        "最大实体度数：",
        degrees.max()
    )

    print("时间顺序检查：通过")


# ==================================================
# 6. 计算采样后的邻居数量
# ==================================================

sampled_counts = np.minimum(

    past_counts,

    MAX_NEIGHBORS
)

sampled_total = sampled_counts.sum(
    axis=1
)

history_relation_count = (

    past_counts > 0

).sum(axis=1)

e6_index = relations.index("E6")

alternative_indices = [

    j

    for j in range(n_relations)

    if j != e6_index
]

alternative_sampled_total = (

    sampled_counts[:, alternative_indices]

).sum(axis=1)

alternative_available = (

    past_counts[:, alternative_indices] > 0

).any(axis=1)

alternative_train_available = (

    train_support[:, alternative_indices] > 0

).any(axis=1)


# ==================================================
# 7. 计算跨关系去重后的邻居数量
# ==================================================

def count_unique_neighbors(matrix):

    ordered = np.sort(
        matrix,
        axis=1
    )

    different = np.concatenate(

        [

            np.ones(
                (len(ordered), 1),
                dtype=bool
            ),

            ordered[:, 1:]
            != ordered[:, :-1]
        ],

        axis=1
    )

    return np.sum(

        (ordered >= 0) & different,

        axis=1
    )


unique_neighbors = np.zeros(
    n_val,
    dtype="int64"
)

unique_alternative_neighbors = np.zeros(
    n_val,
    dtype="int64"
)

offsets = np.arange(

    1,

    MAX_NEIGHBORS + 1
)

print("=" * 70)
print("开始计算跨关系唯一邻居数量")
print("=" * 70)

for start in range(
    0,
    n_val,
    CHUNK_SIZE
):

    end = min(
        start + CHUNK_SIZE,
        n_val
    )

    current_rows = val_rows[start:end]

    blocks = []

    for j in range(n_relations):

        edges = relation_edges[j]

        count = sampled_counts[
            start:end, j
        ]

        history_end = history_ends[
            start:end, j
        ]

        # 从历史结束位置向前获取最近20笔
        indices = (

            history_end[:, None]

            - offsets[None, :]
        )

        valid_neighbor = (

            offsets[None, :]

            <= count[:, None]
        )

        block = np.full(

            (
                end - start,
                MAX_NEIGHBORS
            ),

            -1,

            dtype="int32"
        )

        if len(edges) > 0:

            block[valid_neighbor] = edges[
                indices[valid_neighbor]
            ]

            # 对实际采样的全部邻居进行时间检查
            batch_rows = np.broadcast_to(

                current_rows[:, None],

                block.shape
            )

            assert np.all(

                times[block[valid_neighbor]]

                < times[
                    batch_rows[valid_neighbor]
                ]
            )

        blocks.append(block)

    all_neighbors = np.concatenate(

        blocks,

        axis=1
    )

    alternative_neighbors = np.concatenate(

        [
            blocks[j]

            for j in alternative_indices
        ],

        axis=1
    )

    unique_neighbors[start:end] = (

        count_unique_neighbors(
            all_neighbors
        )
    )

    unique_alternative_neighbors[start:end] = (

        count_unique_neighbors(
            alternative_neighbors
        )
    )

assert np.all(

    unique_neighbors <= sampled_total
)

assert np.all(

    unique_alternative_neighbors

    <= alternative_sampled_total
)

assert np.array_equal(

    unique_alternative_neighbors > 0,

    alternative_available
)

print("全部验证集历史邻居去重完成")

print("采样邻居时间检查全部通过")


# ==================================================
# 8. 构建E6冷启动及长尾分组
# ==================================================

support = train_support[:, e6_index]

valid = entity_valid[:, e6_index]

cold_start = (

    valid & (support == 0)
)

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

head = (

    valid & (support >= 20)
)

missing = ~valid

assert sum(

    mask.sum()

    for mask in [

        cold_start,
        long_tail,
        medium,
        head,
        missing
    ]

) == n_val

# 与V9.2的分组结果进行一致性检查
assert cold_start.sum() == 12367
assert long_tail.sum() == 16113
assert medium.sum() == 20549
assert head.sum() == 36994
assert missing.sum() == 32085

# 进一步区分真正的实时无历史交易
cold_no_past = (

    cold_start

    & (past_counts[:, e6_index] == 0)
)

cold_seen_in_val = (

    cold_start

    & (past_counts[:, e6_index] > 0)
)

assert (

    cold_no_past.sum()

    + cold_seen_in_val.sum()

    == cold_start.sum()
)

groups = {

    "all": np.ones(n_val, dtype=bool),

    "cold_start": cold_start,

    "long_tail": long_tail,

    "medium": medium,

    "head": head,

    "missing": missing,

    "cold_no_E6_past": cold_no_past,

    "cold_seen_in_val": cold_seen_in_val
}

print("E6历史分组一致性检查：通过")


# ==================================================
# 9. 各分组、各关系的历史邻居分析
# ==================================================

relation_results = []

for group_name, mask in groups.items():

    count = int(mask.sum())

    if count == 0:
        continue

    for j, relation in enumerate(relations):

        local_counts = past_counts[
            mask, j
        ]

        local_sampled = sampled_counts[
            mask, j
        ]

        local_gaps = last_gaps[
            mask, j
        ]

        local_history = local_counts > 0

        result = {

            "group": group_name,

            "relation": relation,

            "transaction_count": count,

            "entity_coverage": (
                entity_valid[mask, j].mean()
            ),

            "history_coverage": (
                local_history.mean()
            ),

            "train_history_coverage": (

                train_support[mask, j] > 0

            ).mean(),

            "mean_past_neighbors": (
                local_counts.mean()
            ),

            "mean_sampled_neighbors": (
                local_sampled.mean()
            ),

            "median_past_when_available": (

                safe_median(
                    local_counts[local_history]
                )
            ),

            "sample_limit_rate": (

                local_counts > MAX_NEIGHBORS

            ).mean(),

            "median_last_gap_hours": (

                safe_median(
                    local_gaps[local_history]
                ) / 3600
            )
        }

        relation_results.append(result)


# ==================================================
# 10. 多关系互补性综合分析
# ==================================================

group_results = []

e1_index = relations.index("E1")
e4_index = relations.index("E4")

# 多粒度代理实体替代信息
proxy_available = (

    (past_counts[:, e1_index] > 0)

    |

    (past_counts[:, e4_index] > 0)
)

for group_name, mask in groups.items():

    count = int(mask.sum())

    if count == 0:
        continue

    available = (

        mask & alternative_available
    )

    unavailable = (

        mask & ~alternative_available
    )

    local_slots = sampled_total[mask]

    local_unique = unique_neighbors[mask]

    result = {

        "group": group_name,

        "transaction_count": count,

        "fraud_count": int(
            y[mask].sum()
        ),

        "fraud_rate": y[mask].mean(),

        "any_history_coverage": (

            history_relation_count[mask] > 0

        ).mean(),

        "alternative_coverage": (
            alternative_available[mask].mean()
        ),

        "train_only_alternative_coverage": (
            alternative_train_available[mask].mean()
        ),

        "proxy_E1_E4_coverage": (
            proxy_available[mask].mean()
        ),

        "mean_available_relations": (
            history_relation_count[mask].mean()
        ),

        "mean_sampled_neighbors": (
            local_slots.mean()
        ),

        "mean_unique_neighbors": (
            local_unique.mean()
        ),

        "mean_unique_alternative_neighbors": (

            unique_alternative_neighbors[mask]

            .mean()
        ),

        "median_unique_neighbors": (
            np.median(local_unique)
        ),

        "duplicate_rate": safe_divide(

            local_slots.sum()
            - local_unique.sum(),

            local_slots.sum()
        ),

        "no_alternative_count": int(
            unavailable.sum()
        ),

        "fraud_rate_with_alternative": safe_divide(

            y[available].sum(),

            available.sum()
        ),

        "fraud_rate_without_alternative": safe_divide(

            y[unavailable].sum(),

            unavailable.sum()
        )
    }

    group_results.append(result)


# ==================================================
# 11. 保存逐笔图结构统计特征
# ==================================================

feature_data = pd.DataFrame({

    "TransactionID": transaction_ids[val_rows],

    "TransactionDT": times[val_rows],

    "E6_train_support": support,

    "unique_neighbors": unique_neighbors,

    "unique_alternative_neighbors": (
        unique_alternative_neighbors
    ),

    "sampled_neighbors": sampled_total,

    "available_relations": (
        history_relation_count
    ),

    "alternative_available": (
        alternative_available.astype("int8")
    )
})

for j, relation in enumerate(relations):

    feature_data[
        f"{relation}_valid"
    ] = entity_valid[:, j].astype("int8")

    feature_data[
        f"{relation}_past_count"
    ] = past_counts[:, j]

    feature_data[
        f"{relation}_sampled_count"
    ] = sampled_counts[:, j]

    feature_data[
        f"{relation}_last_gap"
    ] = last_gaps[:, j]

# 注意：没有将欺诈标签保存为图输入特征
feature_data.to_parquet(

    BASE_DIR / "gnn_val_graph_features.parquet",

    index=False
)


# ==================================================
# 12. 保存全部统计报告
# ==================================================

degree_report = pd.DataFrame(
    degree_results
)

relation_report = pd.DataFrame(
    relation_results
)

group_report = pd.DataFrame(
    group_results
)

degree_report.to_csv(

    BASE_DIR / "gnn_degree_report.csv",

    index=False
)

relation_report.to_csv(

    BASE_DIR / "gnn_relation_history_report.csv",

    index=False
)

group_report.to_csv(

    BASE_DIR / "gnn_group_history_report.csv",

    index=False
)


# ==================================================
# 13. 输出实体节点度数
# ==================================================

print("=" * 110)

print("各关系实体节点度数统计")

print("=" * 110)

print(

    degree_report

    .round(4)

    .to_string(index=False)
)


# ==================================================
# 14. 输出冷启动及长尾关系覆盖率
# ==================================================

show_cols = [

    "relation",

    "entity_coverage",

    "history_coverage",

    "train_history_coverage",

    "mean_sampled_neighbors",

    "median_last_gap_hours"
]

for group_name in [

    "all",

    "cold_start",

    "cold_no_E6_past",

    "long_tail"
]:

    subset = relation_report[

        relation_report["group"]
        == group_name

    ].sort_values(

        "history_coverage",

        ascending=False
    )

    print("=" * 110)

    print("关系历史覆盖率：", group_name)

    print("=" * 110)

    print(

        subset[show_cols]

        .round(6)

        .to_string(index=False)
    )


# ==================================================
# 15. 输出各群体综合图结构分析
# ==================================================

print("=" * 120)

print("各群体多关系历史信息综合分析")

print("=" * 120)

print(

    group_report[[

        "group",

        "transaction_count",

        "fraud_count",

        "alternative_coverage",

        "train_only_alternative_coverage",

        "proxy_E1_E4_coverage",

        "mean_available_relations",

        "mean_sampled_neighbors",

        "mean_unique_neighbors",

        "duplicate_rate"

    ]]

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 16. 重点输出冷启动研究结果
# ==================================================

print("=" * 70)

print("E6冷启动历史信息补偿分析")

print("=" * 70)

print(

    "E6冷启动交易数量：",

    cold_start.sum()
)

print(

    "其中实时没有E6历史的交易：",

    cold_no_past.sum()
)

print(

    "在验证集期间已积累E6历史的交易：",

    cold_seen_in_val.sum()
)

print(

    "冷启动但存在其他关系历史的交易：",

    (cold_start & alternative_available).sum()
)

print(

    "冷启动且没有其他关系历史的交易：",

    (cold_start & ~alternative_available).sum()
)

print(

    "冷启动替代历史覆盖率：",

    alternative_available[cold_start].mean()
)

if cold_no_past.any():

    print(

        "实时无E6历史群体的替代历史覆盖率：",

        alternative_available[cold_no_past].mean()
    )

print(

    "冷启动平均去重后替代邻居数量：",

    unique_alternative_neighbors[
        cold_start
    ].mean()
)


# ==================================================
# 17. 检查之前展示的冷启动交易
# ==================================================

example = np.flatnonzero(

    transaction_ids[val_rows] == 3341327
)

if len(example) == 1:

    i = example[0]

    print("=" * 70)

    print("真实交易3341327复核")

    print("=" * 70)

    print(
        "各关系采样数量：",
        dict(
            zip(
                relations,
                sampled_counts[i].tolist()
            )
        )
    )

    print(
        "采样邻居总数：",
        sampled_total[i]
    )

    print(
        "去重后邻居数量：",
        unique_neighbors[i]
    )

    assert sampled_total[i] == 81
    assert unique_neighbors[i] == 78

    print("历史案例一致性检查：通过")


# ==================================================
# 18. 实验完成
# ==================================================

graph.close()

print("=" * 60)

print("GNN图结构探索性分析全部完成")

print("验证集交易数量：", n_val)

print("关系类型数量：", n_relations)

print("每种关系最大采样数量：", MAX_NEIGHBORS)

print("全部采样邻居时间检查通过")

print("欺诈标签未参与图特征构建")

print("没有重新训练任何模型")

print("测试集未参与分析")

print(
    "总耗时：",
    round(time.time() - start_time, 2),
    "秒"
)

print("全部分析结果已保存")

print("=" * 60)