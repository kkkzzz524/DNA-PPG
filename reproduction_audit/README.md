# DNA-PPG 复现审计

[审计结论](09_final_reproduction_report.md) · [逐项验收](02_reproduction_progress.md) · [结果与区间](06_downstream_evaluation.md) · [问题清单](08_issues_and_solutions.md)

基线为 36fc883。详见 [环境与复查命令](01_project_overview.md)。已核对的 2,393 个原始文件大小及 414 个选定文件摘要在审计前后相同，见 [完整性记录](logs/integrity.txt)。该核验在向根 README 添加审计入口前执行。

在项目根目录运行 `.venv/Scripts/python reproduction_audit/render.py` 生成 `reproduction_audit/index.html`。渲染使用 Python Markdown 3.10.3，页面引用同目录下的 figures 和 logs。原始波形、受试者特征、折号明细、个体级图、文件清单与完整本地页面不纳入版本库。缺少这些图时渲染器会保留文字说明。正式测试记录见 logs/smoke.json，initial_bn_diagnostic.json 为审计脚本复用训练态 BN 后的失败诊断，其中 passed 只表示程序执行完成，不能作为复现通过的证据。

本次只做审计。生成脚本仅向本目录写结果，不对已有检查点执行续训。表中原始分数与置信区间有更多小数位，报告展示值已四舍五入。
