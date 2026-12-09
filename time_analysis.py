import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ==================================================
# 1. 读取数据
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

# 按照交易时间排序
data = data.sort_values(
    ["TransactionDT", "TransactionID"]
).reset_index(drop=True)

# ==================================================
# 2. 选取时间最早的60%交易
# ==================================================

split_index = int(len(data) * 0.6)

cutoff_time = data.iloc[split_index]["TransactionDT"]

data = data[
    data["TransactionDT"] < cutoff_time
].copy()

print("训练部分样本数量：", len(data))
print("训练时间分界点：", cutoff_time)

# ==================================================
# 3. 提取时间特征
# ==================================================

# 相对小时
data["hour"] = (
    data["TransactionDT"] // 3600
) % 24

# 相对天数
start_time = data["TransactionDT"].min()

data["day"] = (
    data["TransactionDT"] - start_time
) // 86400

# 相对周数
data["week"] = data["day"] // 7

# ==================================================
# 4. 整体时间统计
# ==================================================

overall_fraud_rate = data["isFraud"].mean()

print("=" * 60)
print("一、整体时间信息")
print("=" * 60)

print("交易数量：", len(data))
print("最小相对时间：", data["TransactionDT"].min())
print("最大相对时间：", data["TransactionDT"].max())
print("涉及相对天数：", data["day"].nunique())
print("涉及相对周数：", data["week"].nunique())

print(
    "整体欺诈率：",
    f"{overall_fraud_rate:.4%}"
)

# ==================================================
# 5. 定义时间统计函数
# ==================================================

def analyze_time(column):

    result = data.groupby(column).agg(
        total_count=("isFraud", "size"),
        fraud_count=("isFraud", "sum"),
        fraud_rate=("isFraud", "mean"),
        avg_amount=("TransactionAmt", "mean")
    )

    # 正常交易数量
    result["normal_count"] = (
        result["total_count"]
        - result["fraud_count"]
    )

    # 样本数量占比
    result["sample_ratio"] = (
        result["total_count"] / len(data)
    )

    # 风险提升倍数
    result["risk_lift"] = (
        result["fraud_rate"] / overall_fraud_rate
    )

    return result


# ==================================================
# 6. 相对小时分析
# ==================================================

hour_result = analyze_time("hour")

print("=" * 60)
print("二、不同相对小时的欺诈情况")
print("=" * 60)

print(hour_result.round(4).to_string())

print(
    "\n欺诈率最高的相对小时：",
    hour_result["fraud_rate"].idxmax()
)

print(
    "欺诈率最低的相对小时：",
    hour_result["fraud_rate"].idxmin()
)

# ==================================================
# 7. 每日交易分析
# ==================================================

day_result = analyze_time("day")

print("=" * 60)
print("三、每日交易分析")
print("=" * 60)

print("欺诈率最高的10天：")

print(
    day_result.sort_values(
        "fraud_rate",
        ascending=False
    ).head(10).round(4).to_string()
)

# ==================================================
# 8. 每周交易分析
# ==================================================

week_result = analyze_time("week")

print("=" * 60)
print("四、每周交易分析")
print("=" * 60)

print(week_result.round(4).to_string())

# ==================================================
# 9. 时间周期编码
# ==================================================

data["hour_sin"] = np.sin(
    2 * np.pi * data["hour"] / 24
)

data["hour_cos"] = np.cos(
    2 * np.pi * data["hour"] / 24
)

print("=" * 60)
print("五、时间周期编码示例")
print("=" * 60)

print(
    data[
        [
            "TransactionDT",
            "hour",
            "hour_sin",
            "hour_cos"
        ]
    ].head(10)
)

# ==================================================
# 10. 保存分析报告
# ==================================================

hour_result.to_csv(
    BASE_DIR / "hour_analysis_report.csv"
)

day_result.to_csv(
    BASE_DIR / "day_analysis_report.csv"
)

week_result.to_csv(
    BASE_DIR / "week_analysis_report.csv"
)

print("=" * 60)
print("交易时间分析完成")
print("报告已保存")
print("原始数据未被修改")
print("=" * 60)