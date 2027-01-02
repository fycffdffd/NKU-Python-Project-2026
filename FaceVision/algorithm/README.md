# 动作评价 · 算法模块与离线回放

[V1 实时接入与性能验证](REALTIME_V1.md)提供真人模板评分、三类顺序练习、六动作联调及匹配耗时复算入口。

[惊讶动作专项分析](SURPRISE.md)包含误判定位、九维特征匹配、两轮跨人验证及单段录像推断入口。

[公开真人视频实验](PUBLIC_RESULTS.md)使用 FAMED Part 3 与 MMM，包含[批处理与筛选、模板构建和对比实验说明](PUBLIC_STUDY.md)。两套源数据的录像和逐人输出仅保存在本地。

第七阶段提供[离线演示](../demo/index.html)、[答辩讲稿](../demo/DEFENSE.md)、[全量回归记录](../demo/REGRESSION.md)和[已有视频接入与真人验证预留表](HUMAN_VALIDATION.md)。

第二阶段已实现[个体特征归一化和标准动作模板构建](TEMPLATES.md)。回放不依赖 NumPy，构建模板时才需要 NumPy。

第三阶段的[动态评分与匹配路径说明](DTW.md)介绍如何使用同一套导出数据比较动作轨迹并定位偏差。

第四阶段的[整场评分与后端接入说明](SCORING.md)介绍如何使用同一套回放接口评估顺序、保持稳定性和综合表现。

第五阶段的[实时挑战与纠错反馈](LIVE.md)包含摄像头入口、合成演示、JSON 计划、预览状态和导出复核步骤。

第六阶段提供[真人示范采集、算法对比与消融实验](STUDY.md)和[合成实验结果及局限](EXPERIMENT_RESULTS.md)。

## 第一阶段 · 数据接口与离线回放

适配 FaceVision V9（`282e874`）的单人输出。用同一套数据结构读实时帧和离线帧，检查轨迹、质量、提示时间和动作起止。`ReplayInspector` 只检查回放数据。计算模仿得分请使用第四阶段的评分入口。回放按时间顺序处理特征数据，不播放画面，也不按真实时长等待。

## 1. 先运行随包示例

以下命令都从仓库的 **FaceVision** 目录执行。回放本身只需要 Python 3.10 或更新版本的标准库。

```powershell
python experiments/replay_challenge.py --demo --trace
```

[示例目录](../examples/replay_demo/) 中是手写的合成数据，包含 10 帧和 2 条提示。预期 8 帧有效、1 帧无人、1 帧拒判。微笑在丢脸时结束，张嘴在流末收尾，共 2 条事件。有效时间 600 / 900 ms，约 66.7%。帧有效率和时间覆盖率的分母不同。

## 2. 回放同学的实际导出

已经有同时包含 `frames.jsonl` 和 `events.csv` 的目录时，直接执行第二条命令。只用 `events.csv` 无法恢复逐帧特征。项目的 `results/event_demo` 只含事件示例。

```powershell
# 导出需要 V9 的推理环境。把 clip.mp4 换成本地录像，并使用新的输出目录。
python main.py --video ".\clip.mp4" --faces 1 --headless --export --output ".\runs\session01"

# 以下回放和导出摘要都无需推理依赖
python experiments/replay_challenge.py ".\runs\session01" --output ".\runs\session01\inspection.json"
```

- 也可在 V9 的 `11_动态事件记录.cmd` 中录制并正常退出，将生成的 `runs\时间戳` 目录作为回放输入。只需普通导出，不要求 `--full`。
- `--trace` 打印每帧的毫秒时间、轨迹、主标签、无效原因和普通事件。流末事件在汇总中单独标明。
- `--output` 只新建 JSON 摘要。已有文件不会被覆盖。省略该参数时只打印到终端。摘要不含原始图像、关键点或逐帧特征。
- `prompts.csv` 为可选扩展，现有 V9 不自动生成。表头为 `step_id,shown_ms`，步骤编号从 1 起且不重复。需要补测时可增加 `attempt` 列，首次填 1，同一步紧接的一次补测填 2。提示时间使用流内毫秒并严格递增。在时间达到提示时刻的首帧前调用 `ack_prompt`。没有记录时不会虚构提示或计算反应时间。
- 原始导出可能含个人特征。实际采集与报告放在已忽略的 `runs/` 下，勿提交到公开仓库。

## 3. 接口与约定

| 入口 | 用途 |
|---|---|
| [contracts.py](contracts.py) | `FrameSample`、`ActionEvent`、`StepSpec`、`LiveState` 和消费者协议 `ChallengeEngine` |
| [adapter.py](adapter.py) | `adapt_frame(result, label)` 和 `adapt_record(row)` 共用转换，`adapt_events(rows)` 可接收字典或 CSV 行 |
| [replay.py](replay.py) | 流式迭代 `read_frames(path)`、事件检查 `read_events(path)` 和驱动入口 `replay(directory, engine)` |
| [inspection.py](inspection.py) | 第一阶段消费者 `ReplayInspector`，后续可换为实现相同协议的评分器 |

### 程序内使用

```python
from algorithm import ReplayInspector, replay

def observe(sample, events):
    if sample.valid:
        print(sample.t_ms, sample.label, sample.cues["smile"])
    for event in events:
        print(event.action, event.duration_ms)

report = replay("examples/replay_demo", ReplayInspector(on_frame=observe))
print(report["events"])  # 包括流末事件
```

每场创建新消费者。回放器依次调用 `start(t_ms)`、可选的 `ack_prompt(step_id, t_ms)`、逐帧 `push(sample, events)`、一次 `finish(last_t_ms, tail_events)`。中途文件错误调用 `cancel("replay_error")`，不输出成功报告。评分器应在验证完成后再持久化结果。

### 实时接入示意

以下是供集成同学参考的插入点。当前的 [main.py](../main.py#L77) 仍按 V9 运行。使用原循环已经取得的结果，不要再调用一次推理。

```python
from algorithm import adapt_frame, adapt_events
from vision.reference import predict

# 准备一场会话，首帧前调用 engine.start(t)
# 在每帧 faces = model.process_all(frame, t) 之后
result = faces[0]
rows = tuple(dict(e) for e in model.events)
state = engine.push(adapt_frame(result, predict(result)), adapt_events(rows))
# 同一批 rows 也可交给原 CSV 写入器

# 流末由集成层统一取一次，替换 main.py 现有的独立收尾回调
tail = tuple(dict(e) for e in model.finish_events())
report = engine.finish(last_t_ms, adapt_events(tail))
# 导出开启时还需把同一批 tail 写入 events.csv
```

### 质量统计与回放边界

- 主标签使用实时 `predict(result)` 或导出的 `prediction`。附加动作 `tags`、强度 `intensity` 和分类分数用途不同。没有人脸的占位帧会保留。
- 第一阶段按 V9 完整的 24 个 `quality.adjusted` 键检查。缺失或非有限值不补零。拒判、遮挡、沿用旧结果、校准中、双眼闭合等帧保留时间及无效原因。多种原因可同时出现。双眼眨动事件仍保留给后续算法筛选。
- 只有相邻两帧均有效、轨迹与校准状态一致且间隔不超过 200 ms 时才累加有效时间。覆盖率分母为末帧减首帧，单帧时为 `null`。摘要用于检查数据，不代表准确率。
- 离线只读 `events.csv`，忽略帧内嵌套事件。按轨迹、动作、起止时间去重。相同标识的峰值或结束原因冲突会报错。起点、峰值、终点均须在该轨迹的帧流中出现，避免两份不匹配的文件混用。
- 事件 CSV 没有实际送达时间。普通事件按 `end_ms` 归入对应帧，`reason=eof` 的事件只传给 `finish`。例如丢脸事件可在最后一帧有效观测后才产生，回放不能复原其真实送达延迟。逐帧界面延迟需在实际设备上测量。
- 帧按行读取，事件、提示和事件边界索引保存在内存中。多人的 `faces` 包装、重复或倒退的时间戳、格式错误会报错并定位文件。

## 4. 测试

```powershell
python -S -m unittest discover -s tests -p test_adapter.py
python -S -m unittest discover -s tests -p test_replay.py
# 配好 V9 推理环境后再做全量回归
python -m unittest discover -s tests
```
