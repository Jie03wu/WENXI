# WENXI 问析

**上传一张表，选一个问题，看看数据能给出什么答案。**

问析是一款面向非编程用户的表格分析工具。用浏览器打开 CSV 或 Excel，就能检查数据质量、比较机器学习方法、查看误差并导出结果。你也可以只看统计图表，或用一句话让 AI 帮你选择任务。

**[在线体验 WENXI](https://wenxi-demo.streamlit.app/)** · [v0.1 源码](https://github.com/Jie03wu/WENXI/tree/v0.1) · [示例数据](tests/fixtures/) · [产品设计](PRD.md)

第一次使用可以直接点击「立即开始使用」并选择「预测月销量」。体验版会载入 36 个月的示例记录，预选未来 3 个月的预测任务，无需上传个人文件或配置密钥。

## 快速启动

需要 Git 和 [uv](https://docs.astral.sh/uv/)。已经有本地代码时，直接在包含 `app.py` 的项目目录中执行最后两行。

```bash
git clone https://github.com/Jie03wu/WENXI.git
cd WENXI
uv sync --locked --dev
uv run --locked streamlit run app.py
```

打开终端显示的本地地址，通常是 [localhost:8501](http://localhost:8501)。已有完整虚拟环境的 macOS 或 Linux 用户也可运行 `.venv/bin/python -m streamlit run app.py`。

**首次体验无需 API Key。** 数据检查、模型训练、评估、程序生成的结论和结果导出都可以独立运行。

### 公开体验版

使用 `uv run --locked streamlit run demo.py` 启动体验版。点击「立即开始使用」，选择任一示例即可载入数据并预选任务。你也可以上传脱敏表格。文件会发送到运行应用的服务器处理，请勿上传个人隐私或商业机密。

体验版跳过项目的 `.env` 配置，关闭 AI 建议和外部模型解读。部署时选择 `main` 分支、`demo.py` 入口及 Python 3.13，无需配置密钥。需要 AI 功能时请在本地使用 `app.py`。

## 用月销量样例完成第一次分析

1. 点击「立即开始使用」，上传 [时序_月销量.xlsx](tests/fixtures/时序_月销量.xlsx)。表中有 36 个月的历史销量。
2. 点击「下一步 · 选择任务」，选择「时间序列预测」。时间列选「月份」，数值列选「月销量_件」，预测长度设为 3 期。
3. 点击「开始分析」，查看历史回测排名，再比较选中方法和最近一期基线在测试集上的误差。
4. 进入「查看效果」，检查未来 3 个月的走势。展开历史测试表，就能逐月对照预测值与实际值。
5. 进入「分析与导出」，下载未来预测 CSV 和实验摘要 JSON。

**如何看懂结果？** 在这份样例中，线性趋势在回测中胜出，但最后 3 个月的平均绝对误差约为 14.08 件。每次沿用预测起点最近一个月的销量，平均误差约为 13.33 件。误差越小越好，因此这次测试没有显示线性趋势带来改善。仅凭 3 个月也很难判断长期表现。

## 还可以问什么

| 想回答的问题 | 任务和示例 | 建议设置 | 可以查看的结果 |
| --- | --- | --- | --- |
| 这套房大概值多少钱？ | [回归 · 房价](tests/fixtures/回归_房价.xlsx) | 预测「售价_万元」 | 测试集误差、残差图、逐行预测 |
| 哪些客户可能流失？ | [二分类 · 客户流失](tests/fixtures/二分类_客户流失.xlsx) | 预测「是否流失」 | 识别率、混淆矩阵、错判记录 |
| 哪些顾客消费习惯相近？ | [聚类 · 零售客群](tests/fixtures/聚类_零售客群.xlsx) | 使用到店次数、客单价和月消费 | 各组人数、典型取值、每条记录的分组 |
| 下季度每月销量是多少？ | [时序 · 月销量](tests/fixtures/时序_月销量.xlsx) | 按月预测 3 期 | 历史回测、基线比较、未来预测 |

也可以上传 [多工作表综合演示](tests/fixtures/多工作表_综合演示.xlsx)，预览并确认一张工作表。四类任务都支持导出结果 CSV 和实验摘要 JSON。回归与二分类导出的是测试集预测，v0.1 暂不支持对另一张新表批量预测。

## 使用自己的数据

- **文件范围**　一次分析一张表，支持 `.csv` 和 `.xlsx`，上限为 20 MB、10,000 行、200 列。单列和纯文本表也能浏览、统计。Excel 公式请先粘贴为值。
- **读取与核对**　可调整 CSV 编码、分隔符、表头和文本列。默认保留前导零和 `NA`、`NULL`、`NaN` 等文本，忽略全空行列。重复记录和极端值会提示核查，程序不会自动删除它们。
- **追溯问题**　通过「数据概况与质量」「描述性统计与分析」「数据预览」检查字段和源记录。CSV 可追溯到物理行，Excel 可追溯到工作表行号。候选文件或读取设置经确认后才会替换当前版本。
- **保存结果**　普通「返回首页」保留当前会话进度。「完成分析并返回首页」会清除本次数据和结果。刷新页面可能丢失进度，建议先下载结果。v0.1 不提供跨会话恢复或模型持久化。

### 如何选择验证方式

回归与二分类需要至少 30 条已有结果的历史记录。只选在实际预测时就能获得的字段。独立记录可随机划分，同一客户的多条记录可按客户分组，预测后续记录时可按时间先后划分。目前每次只能选一种划分方式。

| 任务 | 如何比较方法 | 如何判断效果 |
| --- | --- | --- |
| 回归 | 平均值基线、岭回归、随机森林、极端随机树、梯度提升树 | 按验证集平均绝对误差选模，测试集报告 MAE、RMSE 和 R² |
| 二分类 | 多数类基线、逻辑回归、随机森林、梯度提升树 | 按各类平均识别率选模，用混淆矩阵查看漏判和误判 |
| 聚类 | 在可行时比较 2 至 4 组的 K-means 和层次聚类，超过 2,000 行仅用 K-means | 结合轮廓分数和各组特征判断分组是否有用 |
| 时序预测 | 最近一期基线、简单指数平滑、线性趋势 | 用较早历史回测选模，最后一段历史做测试，再用全部历史预测未来 |

回归和二分类默认留出 20% 的记录用于测试，在训练部分进行三折交叉验证。填补、标准化和类别编码等步骤在每折训练数据上重新拟合。反复依据同一测试集调整配置，会降低评估的独立性。

时序任务要求每期一条记录、日期不重复、间隔规则且数值完整。可预测 1 至 30 期。预测未来 *h* 期至少需要 *3 + 3h* 条历史记录。

## 可选的 AI 功能

在项目根目录复制 [配置示例](.env.example) 为 `.env`，已有配置时请保留原文件。填入 `SILICONFLOW_API_KEY` 并重启应用。默认模型为 `deepseek-ai/DeepSeek-V4-Flash`，可用 `SILICONFLOW_MODEL` 和 `SILICONFLOW_BASE_URL` 调整模型与服务地址。

| 操作 | 发送给模型服务的内容 | 用户如何控制 |
| --- | --- | --- |
| [任务建议](src/simple_agent/skills/task_advisor/SKILL.md) | 输入的目标、补充说明、字段名、类型和统计信息 | 点击请求后才发送，可修改建议，点击「开始分析」后运行 |
| [结果解读](src/simple_agent/skills/result_interpreter/SKILL.md) | 实验摘要，可能包含文件名、工作表名、字段名、类别标签、质量提示与评估指标 | 点击「生成完整 AI 分析」后才发送，解读不会改动计算结果 |

这两项功能不会把整张原始表格发给模型服务。名称、摘要和手动输入的文字仍可能包含敏感信息，使用前请检查或脱敏。无需外部模型时，保持 API Key 为空。请勿提交本地密钥、业务表格或含敏感信息的导出文件。

## 开发与测试

```bash
uv run --locked ruff check app.py demo.py src tests
uv run --locked python -m pytest tests/unit_tests -q
```

[GitHub Actions](.github/workflows/checks.yml) 在推送到 `main` 和提交拉取请求时运行上述检查。测试使用真实的本地训练与模拟的 AI 响应，无需在线模型密钥。

| 入口 | 职责 |
| --- | --- |
| [app.py](app.py) · [web_app.py](src/simple_agent/web_app.py) | Streamlit 入口、步骤导航、评估与导出 |
| [data_import.py](src/simple_agent/data_import.py) · [import_ui.py](src/simple_agent/import_ui.py) | 文件解析、预览、源位置与版本确认 |
| [analysis_plan.py](src/simple_agent/analysis_plan.py) · [tabular.py](src/simple_agent/tabular.py) · [forecast.py](src/simple_agent/forecast.py) | 字段建议、校验、建模和回测 |
| [task_advisor.py](src/simple_agent/task_advisor.py) · [ai_analysis.py](src/simple_agent/ai_analysis.py) · [model_api.py](src/simple_agent/model_api.py) | AI 建议、解读与接口调用 |
| [tests/unit_tests](tests/unit_tests/) · [tests/fixtures](tests/fixtures/) | 页面流程测试、计算测试和示例文件 |

项目从 [LangChain Simple Agent Template](https://github.com/langchain-ai/simple-agent-template) 起步，沿用了 `simple_agent` 包名。当前分析流程由 Streamlit 和 Python 计算层执行。产品范围及后续设计见 [PRD](PRD.md)。
