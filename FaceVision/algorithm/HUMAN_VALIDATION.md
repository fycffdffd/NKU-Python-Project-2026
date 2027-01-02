# 自备样本与现场验证记录（待补）

FAMED 与 MMM 已单独开展[公开真人视频实验](PUBLIC_RESULTS.md)。以下方案与空表用于另行采集、自备录像和同伴盲评。公开数据结果、视觉模块已有的静态照片实验、视频事件示例和合成回放均不计入此表。

## 方案 A　已有视频，无需摄像头

适合自带录像或允许用于该实验的视频数据集。先核对来源、许可、参与者授权和允许展示的范围。在本地另记素材编号、来源、许可、原片时间段、人物编号和排除原因。仅能用于研究的素材不要放进答辩包。尽量选用有独立动作标注的连续原速片段，避开剪辑、变速、滤镜、遮挡、多人切换和边说话边做表情的镜头。按实际可见的面部动作标注，情绪标签不能直接替代动作标签。

1. 选同一人正面、光照稳定的镜头。开头保留约 2 秒自然表情，保证至少 1.5 秒连续有效中性观测。动作起势后保持约 1.2 秒，单眼闭合约 0.4 秒，然后回到自然表情至少 0.5 秒。缺少基线或复位的片段可单独展示视觉识别，不放入标准模板。
2. 在 FaceVision 目录，用安装了 requirements.txt 的 Python 运行。`--video` 读取本地文件路径，网页链接需先按素材许可取得本地文件。每个视频使用不同的新输出目录。下面将示例文件放在本地忽略目录 `runs/input/`。

```powershell
python main.py --video "runs/input/clip01.mp4" --headless --export --output runs/online01/clip01
Copy-Item examples/study_manifest.csv runs/online01/manifest.csv
```

3. 保留同目录的 `frames.jsonl` 与 `events.csv`。清单只复制一次，后续追加。逐段对照原视频、人工标注和事件表，核对 `action`、`start_ms`、自然结束 `reason=release`、静息和动作质量。详见[模板筛查](TEMPLATES.md)。示例行 `train,P01,clip01,smile,2050,standard,1,,` 仅说明格式，2050 要换成事件表中实际起点。`directory` 相对清单所在目录。未通过审核的候选填 `approved=0`。完全漏检的动作没有起点，另记漏检，不补造事件。
4. 同一人的所有视频共用同一匿名编号，包括不同账号转载的片段。模板组用 `train`，每个选定动作至少三段合格示范。测试组用 `test`，保留相同动作集合，按人和原始视频隔离，避免重剪片段重复。若无法确认人物是否重叠，只报告探索性结果。条件栏可用 `standard`、`normal`、`fast`、`slow` 或 `unknown`，按真实情况填写。未经盲评的两列留空。
5. 补齐两组后，在新目录生成独立的真人报告。若只有模板组，先运行第一条。不会更改合成演示页。

```powershell
python experiments/compare_scoring.py --manifest runs/online01/manifest.csv --build-only --output runs/human-bank
python experiments/compare_scoring.py --manifest runs/online01/manifest.csv --output runs/human-study
```

普通录像可比较模板距离、动态、幅度、保持和稳定性。若有预先规定的目标顺序，可按[自由回放](LIVE.md)复核序列。无实际提示送达时间时不计算响应分。录像不能验证实时交互延迟，也不能证明用户收到反馈后能否纠正动作。

## 方案 B　本人或同伴配合

按[采集向导](STUDY.md)操作，先征得同意。用 12 号脚本分别采集模板组与独立测试组。向导会写清单，勿用空表覆盖。可先做微笑、惊讶、张嘴三类小规模试验，再补全六类。

```powershell
python experiments/compare_scoring.py --manifest runs/P01/manifest.csv runs/P02/manifest.csv --output runs/human-live-study
```

## 记录与报告

先固定划分和参数。两位同伴独立观看相同片段，在看到算法结果之前，依据目标动作的完成幅度、连贯性和稳定保持程度各打 0–100 分，分别填入 `rater1` 和 `rater2`，同一列固定同一人。每位测试者每类需多个片段才有同人同动作可比对。若缺少有效对，写明无法计算。只在本地保留必要特征和清单。

| 项目 | 结果 | 核查依据 |
|---|---|---|
| 来源、许可范围、人员与动作划分 | 待登记 | 来源记录、去重表 |
| 模板组人数、分动作合格段数 | 待采集 | 清单、模板库 |
| 测试组人数、原始动作数、入选数及排除原因 | 待采集 | 独立标注、事件表、审核记录 |
| DTW 与线性法首选命中、距离及耗时 | 待实测 | comparison.csv、pairs.csv |
| 分条件指标与消融结果 | 待实测 | conditions.csv、ablation.csv |
| 盲评有效对数、算法与人工排序一致率、评委间一致率 | 待盲评 | summary.json |
| 实时提示、补测与纠错体验 | 待现场验证 | 有实际提示的独立记录 |

入选片段的命中率只反映筛查后的模板匹配。端到端评估另需独立标注全部动作，并保留漏检、误检和拒判。结果汇报时分开列出合成、已有视频、现场采集三种来源。
