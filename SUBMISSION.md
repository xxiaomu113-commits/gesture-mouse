# 提交文件清单

## 本地代码版本

`main` 为本地课程代码分支。代码仓库 URL 待填写。发布前使用 `git ls-tree -r --name-only HEAD` 核对完整文件清单。仓库中 `artifacts` 目录使用白名单，只跟踪下述文本证据。

| 范围 | 文件或用途 |
|---|---|
| 根目录 | `README.md`、`REPRODUCIBILITY.md`、`requirements.txt`、`SUBMISSION.md`、Git 规则 |
| `scripts/` | 标注与数据导出、训练与评估、单图和 Windows 部署入口、状态机与离线诊断源码 |
| `artifacts/stage01` 至 `stage03` | 公开数据描边脚本、来源与划分、预标注复核元数据、正式统计与校验 |
| `artifacts/stage04` | 冻结样本哈希、配置、锁定记录、逐轮日志、阈值扫描、指标与混淆矩阵 |
| `artifacts/stage05` | 域适配配置、真值来源索引、训练记录及验证状态 |
| `artifacts/model_final` | 基线、候选与推荐配置、权重校验和、分类训练记录、公开照片来源元数据 |
| `artifacts/delivery/model_metrics_summary.json` | 去除逐图和私有会话引用的最终汇总指标与混淆矩阵 |

## 课程提交与本地保管

- 报告位于 `output/pdf/学号待填+姓名待填+基于目标检测的手势操控.pdf`。报告单独交付，包含实际掩码对照及公开照片署名。源作业 PDF 保留在本地根目录。
- 报告第一页预留学号、姓名与可访问的代码仓库链接。文件名与报告内容由提交者补齐。私有目录中的 `build_report.py` 接受 `--student-id`、`--name` 和 `--repo`。它使用带 ReportLab 和 Pillow 的 Python 及 Windows 微软雅黑字体，在原工作区可重新生成报告。
- 本人实时演示视频由提交者独立提供，时长 10 秒至 2 分钟。命名为“学号+姓名+基于目标检测的手势操控”加视频扩展名。
- `data/`、各阶段 `private/`、`output/`、本地依赖环境、权重和二进制数据均有 Git 忽略规则。四份推理资产的来源与 SHA-256 见 `REPRODUCIBILITY.md`。完整实拍回归的本地素材另行保管。
