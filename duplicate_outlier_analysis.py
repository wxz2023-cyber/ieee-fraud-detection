import pandas as pd
from pathlib import Path

# 获取当前项目路径
BASE_DIR = Path(__file__).resolve().parent

# ==================================================
# 1. 读取数据
# ==================================================

transaction = pd.read_csv(
    BASE_DIR / "train_transaction.csv",
    usecols=[
        "TransactionID",
        "isFraud",
        "TransactionDT",
        "TransactionAmt"
    ]
)

identity = pd.read_csv(
    BASE_DIR / "train_identity.csv",
    usecols=["TransactionID"]
)

# ==================================================
# 2. 重复值分析
# ==================================================

print("=" * 60)
print("一、重复值分析")
print("=" * 60)

print(
    "交易表重复ID数量：",
    transaction["TransactionID"].duplicated().sum()
)

print(
    "身份表重复ID数量：",
    identity["TransactionID"].duplicated().sum()
)

print(
    "交易表缺失ID数量：",
    transaction["TransactionID"].isna().sum()
)

print(
    "身份表缺失ID数量：",
    identity["TransactionID"].isna().sum()
)

print(
    "身份表中无法匹配的ID数量：",
    (~identity["TransactionID"].isin(
        transaction["TransactionID"]
    )).sum()
)

# ==================================================
# 3. 标签异常分析
# ==================================================

print("=" * 60)
print("二、标签异常分析")
print("=" * 60)

print(
    "缺失标签数量：",
    transaction["isFraud"].isna().sum()
)

print(
    "非0或1的标签数量：",
    (~transaction["isFraud"].isin([0, 1])).sum()
)

# ==================================================
# 4. 交易金额异常分析
# ==================================================

print("=" * 60)
print("三、交易金额异常分析")
print("=" * 60)

amount = transaction["TransactionAmt"]

print("最小交易金额：", amount.min())
print("最大交易金额：", amount.max())
print("平均交易金额：", amount.mean())
print("交易金额中位数：", amount.median())

print(
    "负数交易金额数量：",
    (amount < 0).sum()
)

print(
    "零金额交易数量：",
    (amount == 0).sum()
)

print(
    "缺失交易金额数量：",
    amount.isna().sum()
)

# ==================================================
# 5. 交易金额分位数分析
# ==================================================

print("=" * 60)
print("四、交易金额分位数")
print("=" * 60)

print(
    amount.quantile([
        0,
        0.01,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
        0.999,
        1
    ])
)

# ==================================================
# 6. IQR异常值检测
# ==================================================

print("=" * 60)
print("五、IQR异常值分析")
print("=" * 60)

# 计算第一、第三四分位数
Q1 = amount.quantile(0.25)
Q3 = amount.quantile(0.75)

# 计算四分位距
IQR = Q3 - Q1

# 计算异常值上下界
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# 找到极端金额交易
outlier_mask = (
    (amount < lower_bound)
    | (amount > upper_bound)
)

outliers = transaction[outlier_mask]

# 非极端金额交易
normal_amount = transaction[
    (~outlier_mask) & amount.notna()
]

print("Q1：", Q1)
print("Q3：", Q3)
print("IQR：", IQR)

print("异常值下界：", lower_bound)
print("异常值上界：", upper_bound)

print("极端金额交易数量：", len(outliers))

print(
    "极端金额交易占比：",
    f"{len(outliers) / len(transaction):.2%}"
)

if len(outliers) > 0:
    print(
        "极端金额交易欺诈比例：",
        f"{outliers['isFraud'].mean():.2%}"
    )

if len(normal_amount) > 0:
    print(
        "非极端金额交易欺诈比例：",
        f"{normal_amount['isFraud'].mean():.2%}"
    )

print(
    "全体交易欺诈比例：",
    f"{transaction['isFraud'].mean():.2%}"
)

# ==================================================
# 7. 交易时间异常分析
# ==================================================

print("=" * 60)
print("六、交易时间异常分析")
print("=" * 60)

time = transaction["TransactionDT"]

print("最小相对时间：", time.min())
print("最大相对时间：", time.max())

print(
    "数据时间跨度（天）：",
    (time.max() - time.min()) / 86400
)

print(
    "缺失时间数量：",
    time.isna().sum()
)

print(
    "是否按时间升序排列：",
    time.is_monotonic_increasing
)

print("=" * 60)
print("分析完成，原始数据未被修改。")
print("=" * 60)