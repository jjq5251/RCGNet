# 代码来源

RCGNet（Regional Reference and Competitive Guidance Network，区域参考与竞争引导网络）整理自历史实验名为 PriorPP 的完整实现。RRA、CEG、CQSC 分别对应原实现中的区域锚点构造、竞争可靠性交互和两轮 RQC。

Deep-stem ResNet-50、ASPP 和支持原型池化的相关代码来源为 [DMNet](https://github.com/HanboBizl/DMNet)。其论文为 Hanbo Bi 等人的 *Not just Learning from Others but Relying on Yourself: A new perspective on Few-Shot Segmentation in Remote Sensing*，IEEE Transactions on Geoscience and Remote Sensing，2023。
其原始说明致谢了 [PFENet](https://github.com/dvlab-research/PFENet) 与 [BAM](https://github.com/chunbolang/BAM)。本项目亦参考了 PFENet++ 的相关方法。

数据加载、增强与评估规则参考同一 DMNet 工程；`lists/iSAID/fss_list/` 保留历史 iSAID-5i 清单顺序和成员，只重写为数据根目录下的相对路径，并将支持池从 Python 字典文字转换为 JSON。数据集本体与训练权重不随代码发布。

`LICENSE` 中的 MIT 授权仅覆盖本项目有权授权的原创贡献，不重新授予第三方代码、数据或权重的许可。本次可核验的本地来源未附上游许可证，2026-10-25 检查的 DMNet 默认分支首页也未列出 LICENSE 文件；上游材料的许可状态仍需确认。此来源说明不替代上游许可或补充授权。
