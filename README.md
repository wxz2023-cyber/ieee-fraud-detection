# IEEE-CIS 金融交易欺诈风险识别

本仓库保存参赛论文所用项目的研究脚本与汇总结果。第三章的独立测试、模型对照和模拟费用收益可分别查看 [测试结果](final_test_model_comparison.csv)、[各模型结果](final_all_model_comparison.csv)和[成本收益情景](final_financial_scenarios.csv)。完整实验概要见[项目报告](final_research_report.md)。

## 数据来源

从 [Kaggle IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) 下载竞赛数据。请用自己的 Kaggle 账户登录并遵守[竞赛规则](https://www.kaggle.com/competitions/ieee-fraud-detection/rules)。脚本从项目目录读取解压后的 CSV。论文的独立测试集来自有标签的原始训练数据按时间划分得到的留出段。Kaggle 的无标签 test CSV 属于另一份数据。

原始交易、逐笔预测、衍生明细和训练权重请在本地保存。仓库中的 SHAP 表是按特征组汇总的结果，经济价值是基于假设的模拟估计。

## 本地运行

下载并解压数据后，可按项目流程依次运行数据审计、合并和切分脚本，再运行模型及评估脚本。个别脚本依赖前一阶段生成的文件。环境记录在 `python_version.txt` 与 `requirements_full.txt`，后者保存了原训练环境快照，其中的环境本地路径需要按实际平台调整。部分深度模型训练脚本需要 CUDA。

`ensemble_voting.py` 的归档版本在第 1167 行有一处多余的 `s`，重新运行该脚本前需移除。原项目保留了相应的验证结果。
