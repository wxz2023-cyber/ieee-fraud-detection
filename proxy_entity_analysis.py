from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# 1. 定义代理实体构建方案
# ==================================================

entity_schemes = {
    "E1": [
        "card1"
    ],

    "E2": [
        "card1",
        "card2"
    ],

    "E3": [
        "card1",
        "card2",
        "card3",
        "card5"
    ],

    "E4": [
        "card1",
        "addr1"
    ],

    "E5": [
        "card1",
        "card2",
        "addr1"
    ],

    "E6": [
        "card1",
        "card2",
        "addr1",
        "P_emaildomain"
    ]
}


# ==================================================
# 2. 读取所需字段
# ==================================================

required_cols = sorted({
    col
    for cols in entity_schemes.values()
    for col in cols
})

train = pd.read_parquet(
    BASE_DIR / "train_split.parquet",
    columns=required_cols
)

val = pd.read_parquet(
    BASE_DIR / "val_split.parquet",
    columns=required_cols
)

print("=" * 60)
print("数据读取完成")
print("=" * 60)

print("训练集交易数量：", len(train))
print("验证集交易数量：", len(val))

print("使用字段：", required_cols)


# ==================================================
# 3. 定义代理实体构建函数
# ==================================================

def build_entity(data, columns):

    # 将每个字段转换为字符串
    first = data[columns[0]].astype("string")

    # 使用长度前缀避免组合字符串冲突
    entity = (
        first.str.len().astype("string")
        + ":"
        + first
    )

    # 依次拼接剩余字段
    for col in columns[1:]:

        value = data[col].astype("string")

        part = (
            value.str.len().astype("string")
            + ":"
            + value
        )

        entity = entity + "|" + part

    # 任何组合字段缺失，该实体就视为无效
    valid = data[columns].notna().all(axis=1)

    entity = entity.where(valid, pd.NA)

    return entity


# ==================================================
# 4. 定义安全比例计算函数
# ==================================================

def safe_ratio(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator


# ==================================================
# 5. 分析单个代理实体方案
# ==================================================

def analyze_entity(name, columns):

    print("=" * 70)
    print("当前代理实体方案：", name)
    print("组合字段：", columns)
    print("=" * 70)

    # --------------------------------------------------
    # 5.1 构建训练集与验证集代理实体
    # --------------------------------------------------

    train_entity = build_entity(
        train,
        columns
    )

    val_entity = build_entity(
        val,
        columns
    )

    train_valid = train_entity.notna()
    val_valid = val_entity.notna()

    train_valid_count = int(train_valid.sum())
    val_valid_count = int(val_valid.sum())

    # --------------------------------------------------
    # 5.2 统计训练集每个实体的交易次数
    # --------------------------------------------------

    train_counts = train_entity.value_counts(
        dropna=True
    )

    val_counts = val_entity.value_counts(
        dropna=True
    )

    entity_count = len(train_counts)

    # 仅出现一次的实体
    singleton_count = int(
        (train_counts == 1).sum()
    )

    # 出现次数为1至4次的实体
    low_frequency_count = int(
        (train_counts <= 4).sum()
    )

    # --------------------------------------------------
    # 5.3 计算验证集实体在训练集中的出现次数
    # --------------------------------------------------

    val_train_support = val_entity.map(
        train_counts
    )

    # 训练集不存在的有效代理实体
    cold_start_mask = (
        val_valid
        & val_train_support.isna()
    )

    # 训练集中仅出现1至4次的实体
    low_frequency_mask = (
        val_valid
        & val_train_support.between(1, 4)
    ).fillna(False)

    # 训练集中出现至少5次的实体
    warm_mask = (
        val_valid
        & (val_train_support >= 5)
    ).fillna(False)

    cold_count = int(cold_start_mask.sum())

    low_count = int(
        low_frequency_mask.sum()
    )

    warm_count = int(warm_mask.sum())

    missing_count = int(
        (~val_valid).sum()
    )

    # 检查所有验证集交易均被正确归类
    assert (
        cold_count
        + low_count
        + warm_count
        + missing_count
        == len(val)
    )

    # --------------------------------------------------
    # 5.4 汇总统计结果
    # --------------------------------------------------

    result = {

        "scheme": name,

        "fields": " + ".join(columns),

        "train_entities": entity_count,

        "val_entities": len(val_counts),

        "train_coverage": safe_ratio(
            train_valid_count,
            len(train)
        ),

        "val_coverage": safe_ratio(
            val_valid_count,
            len(val)
        ),

        "mean_transactions": train_counts.mean(),

        "median_transactions": train_counts.median(),

        "max_transactions": train_counts.max(),

        "singleton_entities": singleton_count,

        "singleton_entity_rate": safe_ratio(
            singleton_count,
            entity_count
        ),

        "low_frequency_entities": low_frequency_count,

        "low_frequency_entity_rate": safe_ratio(
            low_frequency_count,
            entity_count
        ),

        "val_cold_count": cold_count,

        "val_cold_rate": safe_ratio(
            cold_count,
            val_valid_count
        ),

        "val_low_frequency_count": low_count,

        "val_low_frequency_rate": safe_ratio(
            low_count,
            val_valid_count
        ),

        "val_warm_count": warm_count,

        "val_warm_rate": safe_ratio(
            warm_count,
            val_valid_count
        ),

        "val_missing_count": missing_count,

        "val_missing_rate": safe_ratio(
            missing_count,
            len(val)
        )
    }

    # --------------------------------------------------
    # 5.5 输出统计结果
    # --------------------------------------------------

    for key, value in result.items():

        print(key, "：", value)

    # --------------------------------------------------
    # 5.6 分析实体交易次数分布
    # --------------------------------------------------

    groups = {
        "1": train_counts == 1,

        "2-4": train_counts.between(2, 4),

        "5-9": train_counts.between(5, 9),

        "10-19": train_counts.between(10, 19),

        "20-49": train_counts.between(20, 49),

        "50-99": train_counts.between(50, 99),

        "100+": train_counts >= 100
    }

    distribution = []

    for group_name, mask in groups.items():

        count = int(mask.sum())

        transactions = int(
            train_counts[mask].sum()
        )

        distribution.append({

            "scheme": name,

            "transaction_group": group_name,

            "entity_count": count,

            "entity_rate": safe_ratio(
                count,
                entity_count
            ),

            "transaction_count": transactions,

            "transaction_rate": safe_ratio(
                transactions,
                train_valid_count
            )
        })

    distribution = pd.DataFrame(
        distribution
    )

    print("\n训练集实体交易次数分布：")

    print(
        distribution
        .round(6)
        .to_string(index=False)
    )

    return result, distribution


# ==================================================
# 6. 运行六种代理实体分析
# ==================================================

results = []

all_distributions = []

for name, columns in entity_schemes.items():

    result, distribution = analyze_entity(
        name,
        columns
    )

    results.append(result)

    all_distributions.append(
        distribution
    )


# ==================================================
# 7. 汇总全部实体方案
# ==================================================

comparison = pd.DataFrame(results)

show_cols = [

    "scheme",

    "train_entities",

    "train_coverage",

    "val_coverage",

    "mean_transactions",

    "median_transactions",

    "singleton_entity_rate",

    "val_cold_rate",

    "val_low_frequency_rate",

    "val_warm_rate"

]

print("=" * 110)
print("六种代理实体构建方案对比")
print("=" * 110)

print(
    comparison[show_cols]
    .round(6)
    .to_string(index=False)
)


# ==================================================
# 8. 保存实体统计报告
# ==================================================

comparison.to_csv(
    BASE_DIR / "proxy_entity_comparison.csv",
    index=False
)

distribution_report = pd.concat(
    all_distributions,
    ignore_index=True
)

distribution_report.to_csv(
    BASE_DIR / "proxy_entity_distribution.csv",
    index=False
)


# ==================================================
# 9. 对比之前V8交叉特征冷启动情况
# ==================================================

cross_path = (
    BASE_DIR / "v8_cross_statistics.csv"
)

if cross_path.exists():

    cross_report = pd.read_csv(
        cross_path
    )

    print("=" * 100)
    print("V8交叉特征冷启动统计")
    print("=" * 100)

    print(
        cross_report
        .round(6)
        .to_string(index=False)
    )

else:

    print("未找到V8交叉特征统计文件")


# ==================================================
# 10. 实验完成
# ==================================================

print("=" * 60)

print("V9.1 代理实体分析完成")

print("实体方案数量：", len(entity_schemes))

print("没有训练模型")

print("未使用欺诈标签")

print("测试集未参与实验")

print("原始数据未被修改")

print("统计报告已保存")

print("=" * 60)