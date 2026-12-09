import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ==================================================
# 1. 读取合并后的数据
# ==================================================

data = pd.read_parquet(
    BASE_DIR / "train_merged.parquet",
    columns=[
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        "isFraud"
    ]
)

print("原始数据维度：", data.shape)

# ==================================================
# 2. 选取时间最早的约60%交易
# ==================================================

data = data.sort_values(
    ["TransactionDT", "TransactionID"]
).reset_index(drop=True)

split_index = int(len(data) * 0.6)

cutoff_time = data.iloc[split_index]["TransactionDT"]

# 同一时间点的交易不跨集合
data = data[
    data["TransactionDT"] < cutoff_time
].copy()

print("本次分析样本数量：", len(data))
print("训练时间分界点：", cutoff_time)

# ==================================================
# 3. 交易金额描述性统计
# ==================================================

print("=" * 60)
print("一、交易金额统计")
print("=" * 60)

print(data["TransactionAmt"].describe())

print(
    "金额偏度：",
    data["TransactionAmt"].skew()
)

# ==================================================
# 4. 金额分箱
# ==================================================

bins = [
    0,
    10,
    25,
    50,
    100,
    250,
    500,
    1000,
    np.inf
]

labels = [
    "0-10",
    "10-25",
    "25-50",
    "50-100",
    "100-250",
    "250-500",
    "500-1000",
    "1000+"
]

data["amount_group"] = pd.cut(
    data["TransactionAmt"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

# ==================================================
# 5. 统计各金额区间的欺诈情况
# ==================================================

result = data.groupby(
    "amount_group",
    observed=False
).agg(
    total_count=("isFraud", "size"),
    fraud_count=("isFraud", "sum"),
    fraud_rate=("isFraud", "mean"),
    avg_amount=("TransactionAmt", "mean")
)

# 计算正常交易数量
result["normal_count"] = (
    result["total_count"]
    - result["fraud_count"]
)

# 计算每组交易数量占比
result["sample_ratio"] = (
    result["total_count"] / len(data)
)

# ==================================================
# 6. 计算欺诈风险提升倍数
# ==================================================

overall_fraud_rate = data["isFraud"].mean()

result["risk_lift"] = (
    result["fraud_rate"] / overall_fraud_rate
)

# ==================================================
# 7. 输出分析结果
# ==================================================

print("=" * 60)
print("二、不同金额区间的欺诈情况")
print("=" * 60)

print(result.round(4).to_string())

print("=" * 60)
print("三、风险分析")
print("=" * 60)

print(
    "训练部分整体欺诈率：",
    f"{overall_fraud_rate:.4%}"
)

print(
    "欺诈率最高的金额区间：",
    result["fraud_rate"].idxmax()
)

print(
    "欺诈率最低的金额区间：",
    result["fraud_rate"].idxmin()
)

# ==================================================
# 8. 分析金额对数变换
# ==================================================

data["log_amount"] = np.log1p(
    data["TransactionAmt"]
)

print("=" * 60)
print("四、金额对数变换分析")
print("=" * 60)

print(
    "原始金额偏度：",
    data["TransactionAmt"].skew()
)

print(
    "对数变换后偏度：",
    data["log_amount"].skew()
)

# ==================================================
# 9. 保存分析报告
# ==================================================

result.to_csv(
    BASE_DIR / "amount_analysis_report.csv"
)

print("=" * 60)
print("金额分析完成")
print("报告已保存：amount_analysis_report.csv")
print("原始数据未被修改")
print("=" * 60)