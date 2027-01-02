# 第二阶段 · 个体特征归一化与标准动作模板

从 **FaceVision** 目录执行。使用 Python 和 NumPy，沿用项目已有依赖。构建不访问相机，不导入 MediaPipe，不训练神经网络。第一阶段的回放仍可仅用标准库运行。

## 用合成曲线检查流程

```powershell
python experiments/build_templates.py --demo
python experiments/build_templates.py --demo --output runs/synthetic-v1.json
python experiments/build_templates.py --check runs/synthetic-v1.json
```

第一条预览，第二条新建文件，第三条重新读取并检查格式。已有文件不会被覆盖。合成数据模拟了不同的静息偏移、起势速度与动作幅度，每类 3 次，共 18 段。它只用于验证接口和计算，不能作为真人表现、准确率或实验结论。模板的 `source` 为 `synthetic`，与实际导出数据建成的 `v9_export` 库分开保存。

## 如何建立小组自己的模板

### 一、准备演示

1. 每段只拍一人，取得本人同意。以稳定正脸和放松表情开始，保持约 2–3 秒。先录微笑、惊讶、张嘴，调通后再加另外三类。每人可以在同一段录像里重复动作。
2. 每个动作从自然表情开始，做出动作，保持约 1.2 秒，回到自然表情并停留至少 0.5 秒。单眼闭合保持约 0.4 秒。最后一次做完也要复位再结束录像。中途换人需另录一段。
3. 每类建议由多名同学各做 3 次。模板集和最后的测试集分开，尽量按人划分。统一使用 V9 通用模式，或所有人均在校准完成后再开始。不要在演示中途切换模式。

### 二、取得带时间戳的特征

有 V9 单人导出目录时直接进行下一步。若已经有录像，按实际输入位置替换下列路径。

```powershell
python main.py --video ".\person01.mp4" --faces 1 --headless --export --output ".\runs\person01"
python experiments/replay_challenge.py ".\runs\person01"
```

也可用原有的 `11_动态事件记录.cmd` 录制，结束时按 Q，记下生成的目录。需要同一场次的 `frames.jsonl` 与 `events.csv`。只保存事件时长或截图无法重建动作曲线。第一阶段的 `replay_demo` 只有 900 ms，缺少足够的静息帧和正常复位，不能用来建模。

### 三、审核和选择示范

在 `runs/manifest.csv` 中列出审核通过的目录、动作和可选的事件起点。目录相对 **清单所在目录** 解析，也支持绝对路径。下面假设同一人的录像里已有三次合格微笑。

```csv
directory,action,start_ms
person01,smile,
```

将起点留空表示选中该目录内所有同名事件，仅当该类所有事件均已确认时使用。也可从 `events.csv` 逐条抄录准确的 `start_ms`，例如下面三行。时间是示意值，需换成实际数据。

```csv
directory,action,start_ms
person01,smile,2450
person02,smile,3100
person03,smile,2240
```

[示例清单](../examples/template_manifest.csv) 放在 `examples/` 下，对应三个 `runs/personXX` 目录。按需编辑副本。不要在同一份清单中重复选同一事件。标签来自审核人的选择，V9 预测仅作筛查，不能据此声称有独立人工标注的测试结果。

```powershell
python experiments/build_templates.py --manifest runs/manifest.csv
python experiments/build_templates.py --manifest runs/manifest.csv --output runs/group-v1.json
python experiments/build_templates.py --check runs/group-v1.json
```

默认每个选中动作至少 3 条合格记录，防止用两条等距离示范任意挑选。只有一条时可加 `--allow-single` 供开发演示，输出标注为单样本试用。可先构建部分动作，终端会列出未覆盖的类别。对缺失文件、重复选取、某一选中类别全部被拒、混合校准模式等情况，命令会返回错误。未通过筛查的片段会打印目录、动作、起点及原因。原始数据和真人模板请放在本地 `runs/` 中。

## 特征与计算规则

| 动作 | 按顺序取用的 adjusted 特征 | 权重 |
|---|---|---|
| 微笑 smile | smile, width, cheek, gap | .50 / .20 / .20 / .10 |
| 皱眉 frown | brow_down, brow, inner_gap, ear_max | .45 / .25 / .20 / .10 |
| 惊讶 surprise | brow_inner, brow_outer, eye_wide, gap, jaw | .25 / .15 / .25 / .20 / .15 |
| 张嘴 open | gap, jaw, width, brow_inner, eye_wide | .40 / .30 / .10 / .10 / .10 |
| 单眼闭合 wink | blink_diff, eye_ratio, ear_max, blink_min | .40 / .30 / .20 / .10 |
| 嘟嘴 pout | pucker, width, funnel, gap | .50 / .25 / .15 / .10 |

1. **静息参考。** [features.py](features.py) 在同一轨迹和校准模式下取第一段连续 1,500 ms、至少 10 帧的有效中性数据。相邻静息帧最多相隔 200 ms，拒判、额外动作等会重置本次采集。逐维中位数为基线 b，噪声为 1.4826 × MAD。基线不会写入公共模板。
2. **片段审核。** 只取自然结束的 `release` 事件，确认起点、峰值和终点有对应帧，主标签支持过半，动作至少 5 帧，单眼闭合至少 3 帧。动作前后各取最多 250 ms 的连续中性边界，至少各有一个中性观测。挑选模板比普通回放更严格，动作内有无效帧、轨迹变化、校准变化或相邻间隔超过 150 ms 时跳过。录制帧率太低时应改善采集，不能靠插值补出有效证据。
3. **保持中心。** 在原始时间线上取包含峰值且强度不低于峰值 80% 的连续段，最长按目标保持时长截取，逐维求中位数。缺少可靠强度时退到中间 50% 的帧，并计入 `fallback_count`。保持变化不能全落在静息噪声内。
4. **固定尺度。** 先对每个人计算 Δx = x − b，再按 50 ms 线性重采样。每个动作、每个特征的尺度是所有示范轨迹绝对变化的第 90 百分位、各段静息噪声中位数的 3 倍和下限中的最大值。距离比下限为 0.02，其他系数为 0.05。最终特征为 `clip(Δx / scale, -3, 3)`。新用户重新采静息基线，尺度保持不变。
5. **代表模板。** [templates.py](templates.py) 用约束多维 DTW 比较各示范的形状，先除以各段加权范数第 90 百分位（最低 0.20）。对角优先，非对角步代价加 0.02，进度窗口为两者中较大者，即 20% 或较短序列的一个采样步。累计距离除以路径长度，取平均距离最小的示范，同分取第一条。保存的轨迹保留幅度。各部位的目标保持中心取示范中位数，容差取 1.4826 × MAD 且最低 0.20。以上阈值为初始工程参数，需用独立真人录像评估。

## 第三阶段怎样使用已有模板

```python
from algorithm import read_frames
from algorithm.features import fit_baseline
from algorithm.templates import load_templates
from pathlib import Path

bank = load_templates("runs/group-v1.json")
template = bank["smile"]
stream = read_frames(Path("runs/test01/frames.jsonl"))
baseline = fit_baseline(stream)
for sample in stream:
    if sample.valid:
        z = template.transform(sample, baseline)
        print(sample.t_ms, dict(zip(template.keys, z.tolist())))
```

`fit_baseline` 会消费迭代器直到静息采集成功。用户换轨或校准模式变化时报错，此时应终止本场并重新采集。模板库文件记录版本、动作、字段顺序、权重、尺度、目标保持时长、中心、容差、代表轨迹及样本数。`representative_index` 从 0 开始，按该动作在合格示范中的顺序编号。动态相似度得分、最优路径可视化和局部偏差见[第三阶段使用说明](DTW.md)。

```powershell
python -m unittest discover -s tests -p test_templates.py -v
```
