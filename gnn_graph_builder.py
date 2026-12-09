from pathlib import Path
import time

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

MAX_NEIGHBORS = 20


# ==================================================
# 1. 定义异构图关系
# ==================================================

RELATIONS = {

    "E1": ["card1"],

    "E4": [
        "card1",
        "addr1"
    ],

    "E6": [
        "card1",
        "card2",
        "addr1",
        "P_emaildomain"
    ],

    "Card2": ["card2"],

    "Address": ["addr1"],

    "P_Email": ["P_emaildomain"],

    "R_Email": ["R_emaildomain"],

    "Device": ["DeviceInfo"]
}


# ==================================================
# 2. 读取构建图所需的字段
# ==================================================

required_columns = sorted({

    col

    for fields in RELATIONS.values()

    for col in fields
})

required_columns += [
    "TransactionID",
    "TransactionDT"
]

train = pd.read_parquet(

    BASE_DIR / "train_split.parquet",

    columns=required_columns
)

val = pd.read_parquet(

    BASE_DIR / "val_split.parquet",

    columns=required_columns
)

assert train["TransactionID"].is_unique
assert val["TransactionID"].is_unique

assert not train["TransactionID"].isin(
    val["TransactionID"]
).any()

assert (
    train["TransactionDT"].max()
    < val["TransactionDT"].min()
)

train["split"] = "train"
val["split"] = "val"

n_train = len(train)
n_val = len(val)

data = pd.concat(

    [train, val],

    ignore_index=True
)

data = data.sort_values(

    ["TransactionDT", "TransactionID"]

).reset_index(drop=True)

assert data["TransactionDT"].notna().all()

times = data["TransactionDT"].to_numpy(
    dtype="int64"
)

transaction_ids = data[
    "TransactionID"
].to_numpy()

train_mask = (
    data["split"] == "train"
).to_numpy()

val_mask = (
    data["split"] == "val"
).to_numpy()

assert np.all(times[1:] >= times[:-1])

assert np.all(train_mask ^ val_mask)

assert train_mask.sum() == n_train
assert val_mask.sum() == n_val

print("训练集交易数量：", n_train)
print("验证集交易数量：", n_val)
print("交易节点总数量：", len(data))

print("关系类型数量：", len(RELATIONS))


# ==================================================
# 3. 构建实体键
# 与V9的代理实体定义保持一致
# ==================================================

def build_entity(data, columns):

    entity = None

    for col in columns:

        value = data[col].astype("string")

        part = (

            value.str.len().astype("string")

            + ":"

            + value
        )

        if entity is None:

            entity = part

        else:

            entity = entity + "|" + part

    valid = data[columns].notna().all(
        axis=1
    )

    return entity.where(valid, pd.NA)


# ==================================================
# 4. 定义严格时间邻居查询函数
# ==================================================

def query_neighbors(

    row,

    entity_ids,

    indptr,

    edge_rows,

    edge_times,

    transaction_times,

    max_neighbors=20
):

    assert max_neighbors > 0

    entity_id = int(entity_ids[row])

    # 属性缺失，没有有效实体节点
    if entity_id == -1:

        return np.empty(
            0,
            dtype="int32"
        )

    # 找到该实体的全部关联交易位置
    start = indptr[entity_id]

    end = indptr[entity_id + 1]

    current_time = transaction_times[row]

    # 只保留严格早于当前交易的邻居
    cutoff = np.searchsorted(

        edge_times[start:end],

        current_time,

        side="left"
    )

    history_end = start + cutoff

    # 只保留最近K笔历史交易
    history_start = max(

        start,

        history_end - max_neighbors
    )

    neighbors = edge_rows[
        history_start:history_end
    ]

    return neighbors


# ==================================================
# 5. 小样本验证时间泄漏
# ==================================================

toy_times = np.array([
    100, 200, 200, 300, 400
])

toy_entity_ids = np.array([
    0, 0, 0, 0, -1
])

toy_indptr = np.array([
    0, 4
])

toy_edge_rows = np.array([
    0, 1, 2, 3
])

toy_edge_times = toy_times[
    toy_edge_rows
]

expected = [

    [],

    [0],

    [0],

    [0, 1, 2],

    []
]

for row, expected_rows in enumerate(expected):

    neighbors = query_neighbors(

        row,

        toy_entity_ids,

        toy_indptr,

        toy_edge_rows,

        toy_edge_times,

        toy_times
    )

    assert neighbors.tolist() == expected_rows

    print(
        "教学样本：", row,
        "合法邻居：", neighbors.tolist()
    )

# 验证最近邻居数量限制
assert query_neighbors(

    3,

    toy_entity_ids,

    toy_indptr,

    toy_edge_rows,

    toy_edge_times,

    toy_times,

    max_neighbors=2

).tolist() == [1, 2]

print("时间泄漏与邻居采样检查通过")


# ==================================================
# 6. 初始化图结构
# ==================================================

graph = {

    "transaction_ids": transaction_ids,

    "transaction_times": times,

    "train_mask": train_mask,

    "val_mask": val_mask,

    "relation_names": np.array(
        list(RELATIONS.keys()),
        dtype="U32"
    )
}

statistics = []

entity_dictionaries = []

cold_e6_rows = None

rng = np.random.default_rng(42)


# ==================================================
# 7. 依次构建八种关系
# ==================================================

for relation, fields in RELATIONS.items():

    print("=" * 70)

    print("当前关系：", relation)

    print("实体字段：", fields)

    start_time = time.time()

    # ----------------------------------------------
    # 7.1 生成代理实体
    # ----------------------------------------------

    entities = build_entity(
        data,
        fields
    )

    # 将字符串实体映射为整数节点编号
    # 缺失值对应-1
    entity_ids, unique_entities = pd.factorize(

        entities,

        sort=False
    )

    entity_ids = entity_ids.astype(
        "int32"
    )

    n_entities = len(unique_entities)

    valid = entity_ids >= 0

    # ----------------------------------------------
    # 7.2 建立交易到实体的边
    # ----------------------------------------------

    edge_rows = np.flatnonzero(
        valid
    ).astype("int32")

    # 首先按照实体ID排序
    # 同一实体内部按照交易行号排序
    # 交易行号本身已经按时间排列
    order = np.lexsort((

        edge_rows,

        entity_ids[edge_rows]
    ))

    edge_rows = edge_rows[order]

    edge_times = times[
        edge_rows
    ]

    # ----------------------------------------------
    # 7.3 计算每个实体的度数
    # ----------------------------------------------

    degrees = np.bincount(

        entity_ids[valid],

        minlength=n_entities
    ).astype("int64")

    # CSR邻接结构的起始位置指针
    indptr = np.r_[

        0,

        np.cumsum(degrees)
    ]

    assert len(indptr) == n_entities + 1

    assert indptr[-1] == len(edge_rows)

    assert np.array_equal(

        entity_ids[edge_rows],

        np.repeat(

            np.arange(n_entities),

            degrees
        )
    )

    # ----------------------------------------------
    # 7.4 统计训练集实体历史数量
    # ----------------------------------------------

    train_valid = train_mask & valid

    val_valid = val_mask & valid

    train_counts = np.bincount(

        entity_ids[train_valid],

        minlength=n_entities
    )

    val_counts = np.bincount(

        entity_ids[val_valid],

        minlength=n_entities
    )

    val_rows = np.flatnonzero(
        val_valid
    )

    cold_rows = val_rows[

        train_counts[
            entity_ids[val_rows]
        ] == 0
    ]

    if relation == "E6":

        cold_e6_rows = cold_rows.copy()

    # ----------------------------------------------
    # 7.5 检查动态历史可用性
    # ----------------------------------------------

    first_times = np.full(

        n_entities,

        np.iinfo(np.int64).max,

        dtype="int64"
    )

    np.minimum.at(

        first_times,

        entity_ids[valid],

        times[valid]
    )

    has_history = np.zeros(

        len(data),

        dtype=bool
    )

    has_history[valid] = (

        first_times[entity_ids[valid]]

        < times[valid]
    )

    # ----------------------------------------------
    # 7.6 随机检查邻居是否合法
    # ----------------------------------------------

    sample_rows = rng.choice(

        len(data),

        size=min(300, len(data)),

        replace=False
    )

    for row in sample_rows:

        neighbors = query_neighbors(

            row,

            entity_ids,

            indptr,

            edge_rows,

            edge_times,

            times,

            MAX_NEIGHBORS
        )

        assert len(neighbors) <= MAX_NEIGHBORS

        assert np.all(

            times[neighbors] < times[row]
        )

        assert np.all(

            entity_ids[neighbors]
            == entity_ids[row]
        )

        assert row not in neighbors

        assert bool(len(neighbors)) == bool(
            has_history[row]
        )

    # ----------------------------------------------
    # 7.7 保存图关系结构
    # ----------------------------------------------

    graph[
        f"{relation}_entity_ids"
    ] = entity_ids

    graph[
        f"{relation}_indptr"
    ] = indptr

    graph[
        f"{relation}_edge_rows"
    ] = edge_rows

    graph[
        f"{relation}_edge_times"
    ] = edge_times

    # ----------------------------------------------
    # 7.8 保存实体字典
    # ----------------------------------------------

    entity_dictionary = pd.DataFrame({

        "relation": relation,

        "entity_id": np.arange(
            n_entities
        ),

        "entity_key": np.asarray(
            unique_entities
        ),

        "first_transaction_time": first_times
    })

    entity_dictionaries.append(
        entity_dictionary
    )

    # ----------------------------------------------
    # 7.9 记录图结构统计结果
    # ----------------------------------------------

    result = {

        "relation": relation,

        "total_entity_nodes": n_entities,

        "train_entity_nodes": int(
            (train_counts > 0).sum()
        ),

        "val_new_entity_nodes": int(

            (
                (train_counts == 0)
                & (val_counts > 0)
            ).sum()
        ),

        "edge_count": len(edge_rows),

        "train_coverage": (
            train_valid.sum() / n_train
        ),

        "val_coverage": (
            val_valid.sum() / n_val
        ),

        "val_cold_transactions": len(
            cold_rows
        ),

        "val_cold_rate": (

            len(cold_rows)
            / val_valid.sum()

            if val_valid.sum() > 0

            else np.nan
        ),

        "val_with_past_neighbors_rate": (

            (val_mask & has_history).sum()
            / n_val
        ),

        "mean_degree": (

            degrees.mean()

            if len(degrees) > 0

            else np.nan
        ),

        "median_degree": (

            np.median(degrees)

            if len(degrees) > 0

            else np.nan
        ),

        "max_degree": (

            degrees.max()

            if len(degrees) > 0

            else 0
        ),

        "seconds": (
            time.time() - start_time
        )
    }

    statistics.append(result)

    for key, value in result.items():

        print(key, "：", value)

    print("历史邻居检查：通过")


# ==================================================
# 8. 保存图结构
# ==================================================

graph_path = (

    BASE_DIR / "gnn_temporal_graph.npz"
)

np.savez_compressed(

    graph_path,

    **graph
)

print("时序图结构已保存")


# ==================================================
# 9. 保存交易节点信息
# ==================================================

transaction_nodes = data[[

    "TransactionID",

    "TransactionDT",

    "split"

]].copy()

transaction_nodes.insert(

    0,

    "node_id",

    np.arange(len(data))
)

transaction_nodes.to_parquet(

    BASE_DIR / "gnn_transaction_nodes.parquet",

    index=False
)


# ==================================================
# 10. 保存实体节点字典
# ==================================================

entity_nodes = pd.concat(

    entity_dictionaries,

    ignore_index=True
)

entity_nodes.to_parquet(

    BASE_DIR / "gnn_entity_dictionary.parquet",

    index=False
)


# ==================================================
# 11. 保存图结构统计报告
# ==================================================

report = pd.DataFrame(
    statistics
)

report.to_csv(

    BASE_DIR / "gnn_graph_statistics.csv",

    index=False
)

print("=" * 110)

print("异构时序图结构统计")

print("=" * 110)

print(

    report.round(6).to_string(
        index=False
    )
)


# ==================================================
# 12. 检查E6分组与之前是否一致
# ==================================================

assert cold_e6_rows is not None

assert len(cold_e6_rows) == 12367, (
    "E6冷启动数量与之前实验不一致"
)

print("E6冷启动分组一致性检查通过")


# ==================================================
# 13. 统计一个冷启动交易的合法邻居
# ==================================================

example_row = int(
    cold_e6_rows[0]
)

print("=" * 70)

print("E6冷启动交易邻居演示")

print("=" * 70)

print(
    "TransactionID：",
    transaction_ids[example_row]
)

print(
    "当前交易时间：",
    times[example_row]
)

for relation in RELATIONS:

    neighbors = query_neighbors(

        example_row,

        graph[
            f"{relation}_entity_ids"
        ],

        graph[
            f"{relation}_indptr"
        ],

        graph[
            f"{relation}_edge_rows"
        ],

        graph[
            f"{relation}_edge_times"
        ],

        times,

        MAX_NEIGHBORS
    )

    print("-" * 50)

    print("关系类型：", relation)

    print("采样历史邻居数量：", len(neighbors))

    print(
        "邻居TransactionID：",
        transaction_ids[neighbors].tolist()
    )

    print(
        "邻居交易时间：",
        times[neighbors].tolist()
    )


# ==================================================
# 14. 汇总图结构
# ==================================================

total_entity_nodes = int(
    report["total_entity_nodes"].sum()
)

total_edges = int(
    report["edge_count"].sum()
)

print("=" * 60)

print("GNN异构时序图构建全部完成")

print("交易节点数量：", len(data))

print("实体节点数量：", total_entity_nodes)

print(
    "图节点总数量：",
    len(data) + total_entity_nodes
)

print("关系类型数量：", len(RELATIONS))

print("交易到实体的边数量：", total_edges)

print("每种关系最大采样邻居数：", MAX_NEIGHBORS)

print("图结构未使用欺诈标签")

print("邻居查询仅使用严格早于当前交易的记录")

print("测试集未参与图构建")

print("原始数据未被修改")

print("全部图结构文件已保存")

print("=" * 60)