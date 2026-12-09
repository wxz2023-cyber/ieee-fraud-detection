import json
from pathlib import Path

import pandas as pd

from final_history_replay import sha256_file

BASE = Path(__file__).resolve().parent


# 1. 加载实验结果
def load_results():
    files = {
        "models": "final_test_model_comparison.csv",
        "ensemble": "final_test_ensemble_analysis.csv",
        "amount": "final_financial_amount_report.csv",
        "scenarios": "final_financial_scenarios.csv",
        "increment": "final_financial_increment.csv",
        "shap": "final_shap_feature_group_report.csv",
        "families": "final_family_comparison.csv",
        "ablation": "final_longtail_ablation_summary.csv"
    }

    results = {
        name: pd.read_csv(BASE / filename)
        for name, filename in files.items()
    }

    manifest = json.loads(
        (BASE / "final_test_evaluation_manifest.json").read_text()
    )

    assert manifest["evaluation_completed"]
    assert manifest["test_count"] == 118108
    assert manifest["model_retrained"] is False
    assert manifest["threshold_adjusted_on_test"] is False

    for name, expected in manifest["assets"].items():
        assert sha256_file(BASE / name) == expected, name

    print("最终独立测试资产检查：通过")

    return results, files


# 2. 将DataFrame转换成Markdown表格
def markdown_table(df):
    df = df.round(6)
    columns = list(df.columns)

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |"
    ]

    for row in df.itertuples(index=False, name=None):
        values = [
            str(value).replace("|", "/")
            for value in row
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


# 3. 生成最终研究报告
def build_report(data):
    models = data["models"]
    test = models[models["split"] == "test"]
    soft = models[models["model"] == "SOFT_BEST"]

    final = test[
        test["model"] == "SOFT_BEST"
    ].iloc[0]

    central = data["scenarios"][
        (data["scenarios"]["recovery_rate"] == 0.5)
        & (data["scenarios"]["review_cost"] == 5)
        & (data["scenarios"]["false_alert_cost"] == 10)
    ]

    shap = data["shap"]

    derived = (
        shap[shap["feature_type"] != "原始交易特征"]
        .groupby("model")["contribution_share"]
        .sum()
        .reset_index()
    )

    increment = data["increment"]

    assert final["tp"] == 1943
    assert final["fp"] == 1315
    assert final["fn"] == 2121
    assert final["tn"] == 112729

    metrics = [
        "ap", "roc_auc", "precision", "recall",
        "f1", "fpr", "amount_recall"
    ]

    sections = [
        "# 基于机器学习与时序行为建模的交易欺诈识别研究",

        "## 一、研究背景\n"
        "研究针对金融交易中的类别不平衡、困难欺诈、"
        "关系伪装与时间泛化问题，构建可复现的风险预警系统。"
        "数据来自IEEE-CIS真实匿名支付欺诈数据集，"
        "并非经过确认的电商刷单专项数据集。",

        "## 二、数据集与实验设计\n"
        "- 总交易数量：590540\n"
        "- 训练集：354324\n"
        "- 验证集：118108\n"
        "- 独立测试集：118108\n"
        "- 采用严格时间顺序划分。\n"
        "- 分类阈值在开发集确定，测试阶段不重新调参。\n"
        "- 自主构建历史特征通过时间前缀不变性检查。",

        "## 三、研究技术路线\n"
        "传统机器学习 → 时序图神经网络 → "
        "生成式Transformer → 困难样本专家 → "
        "长尾欺诈学习 → 独立测试 → 可解释性分析。",

        "## 四、最终模型\n"
        "SOFT_BEST = 0.6 × LightGBM + 0.4 × CatBoost。\n\n"
        "输入特征：432维原始特征、6维金额特征、"
        "8维E1历史特征。\n\n"
        "固定阈值：0.1434815000723551。",

        "## 五、独立测试集最终成绩\n\n"
        + markdown_table(test[["model"] + metrics]),

        "## 六、最终混淆矩阵\n\n"
        + markdown_table(test[["model", "tp", "fp", "fn", "tn"]]),

        "## 七、时间泛化能力\n\n"
        + markdown_table(soft[["split"] + metrics]),

        "## 八、集成模型增量价值\n\n"
        + markdown_table(data["ensemble"]),

        "## 九、金融交易金额分析\n\n"
        + markdown_table(data["amount"]),

        "## 十、金融经济价值分析\n\n"
        + markdown_table(central[[
            "model", "avoided_loss", "total_cost",
            "net_value", "break_even_recovery"
        ]])
        + f"\n\n在{len(increment)}种假设情景中，"
        + f"集成模型同时优于两个单模型的情景数量为"
        + f"{int(increment['better_than_both'].sum())}。"
        + "\n\n上述结果为成本收益情景模拟，"
        + "不代表真实经济损失挽回金额。",

        "## 十一、SHAP模型可解释性分析\n\n"
        + markdown_table(shap[[
            "model", "feature_type", "feature_count",
            "per_feature_abs_shap", "contribution_share"
        ]])
        + "\n\n自主构建特征贡献占比：\n\n"
        + markdown_table(derived),

        "## 十二、各研究路线代表模型\n\n"
        + markdown_table(data["families"]),

        "## 十三、关键消融实验结论\n"
        "- 聚类频率与共同漏报率仅呈弱负相关。\n"
        "- 聚类均衡抽样提高部分低频模式召回率。\n"
        "- Focal Loss未取得稳定整体优势。\n"
        "- 监督对比学习略微改善剩余交易排序能力。\n"
        "- Transformer深度特征增强未改善整体泛化表现。\n"
        "- CARE-GNN和PC-GNN时序变体未稳定超越传统集成模型。\n"
        "- 最终根据验证阶段实验保留传统集成模型。",

        "## 十四、研究局限\n"
        "- 独立测试集误报率为1.1531%，未满足1%目标。\n"
        "- 时间泛化能力存在下降。\n"
        "- 高金额欺诈识别能力仍然不足。\n"
        "- 匿名交易特征的实际业务含义和实时可用性有限。\n"
        "- 聚类模式不等同于经过确认的真实欺诈类型。\n"
        "- CARE-GNN与PC-GNN属于时序启发式变体。\n"
        "- 多数深度学习实验为单随机种子实验。\n"
        "- 深度模型主要在验证集评价，未统一开展独立测试。\n"
        "- SHAP解释模型行为，不代表因果关系。\n"
        "- 经济收益依赖假设的业务成本参数。",

        "## 十五、研究结论\n"
        "传统树模型集成在当前数据集和实验配置下具有较好表现。"
        "严格时序评价揭示了未来交易识别中的泛化问题。"
        "自主构建的金额及历史特征在模型预测中具有较高贡献。"
        "进一步工作应重点关注时间漂移、金额风险和业务部署。"
    ]

    return "\n\n".join(sections)


# 4. 主程序
def main():
    data, files = load_results()

    report = build_report(data)
    path = BASE / "final_research_report.md"
    path.write_text(report, encoding="utf-8")

    manifest = {
        "candidate": "SOFT_BEST",
        "report": path.name,
        "report_sha256": sha256_file(path),
        "research_completed": True,
        "model_retrained": False,
        "threshold_adjusted": False,
        "source_assets": {
            filename: sha256_file(BASE / filename)
            for filename in files.values()
        }
    }

    (BASE / "final_research_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("=" * 70)
    print("最终实验报告生成完成")
    print("报告文件：", path.name)
    print("研究资产清单：final_research_manifest.json")
    print("纳入实验结果文件：", len(files))
    print("未重新训练任何模型")
    print("未修改模型阈值")
    print("第六阶段全部研究任务完成")


if __name__ == "__main__":
    main()