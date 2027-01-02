# 第五阶段 · 实时表情挑战

在 `FaceVision` 目录运行。算法使用 Python 3.10+ 和 NumPy。主程序还需要项目的 V9 推理环境。摄像头挑战、文件回放和普通预览共用 V9 采集与事件检测。现有的 `--test` 仍用于七类准确率测试。

## 先试一场合成挑战

```powershell
python experiments/score_challenge.py --live-demo --output runs/my-live-demo
```

不调用摄像头。每 50 ms 推送一帧，模拟提示显示延迟、事件延迟和第二步遮挡。状态机应只补测一次，保留第三步的错做。脚本对比逐帧结果与同一组帧、事件、提示的整场复算结果，输出 `report.html` 和 `score.json`。这套示例只验证计算逻辑。

## 本地运行

启用[第一版轨迹复核](REALTIME_V1.md)可运行 `.\start.cmd --camera 0 --challenge examples/challenge_v1.json`。计划中的 `matcher` 指向本地模型，省略时沿用原始事件标签。

### 直接用摄像头练顺序

```powershell
.\start.cmd --camera 0 --challenge examples/challenge.json
```

在已安装项目依赖的环境中也可以把 `.\start.cmd` 换成 `python main.py`。Windows 的启动脚本会检查和配置本地环境。示例计划含五个目标，无模板时只给顺序分和顺序反馈。

### 体验带模板的分项评分

```powershell
# 已有这份合成库可跳过生成
python experiments/build_templates.py --demo --output runs/phase2-synthetic.json
.\start.cmd --camera 0 --challenge examples/challenge_demo.json
```

在预览面板按空格开始。保持自然表情，看到目标后开始动作，完成后自然放松。等待系统自动进入下一步。按 M 切换轮廓，按 Q 或 Esc 取消。结束时窗口停留在成绩页，按空格关闭。挑战中禁用数字教学和 C、R 校准快捷键。若模板需要已校准数据，在启动时指定 `--calibrate` 或 `--reference`，等校准完成后再开始。合成示例使用未校准模式。

正式实验先按[模板构建说明](TEMPLATES.md)准备独立示范库，再在 `examples` 中另存计划，例如 `group.json`。

```json
{
  "actions": ["smile", "frown", "surprise", "wink", "pout"],
  "response_limit_ms": 1500,
  "templates": "../runs/group-v1.json"
}
```

- 模板路径相对于计划文件，支持绝对路径。目标支持 smile、frown、surprise、open、wink、pout，可重复。保持时间取自模板，无模板时用默认值。
- 缺少目标类别时整场降级为顺序练习。指定的模板文件损坏或不存在会直接报错。合成模板在预览与报告中有专门标识。
- 摄像头挑战需要单人和可见窗口。与 `--test`、`--teach`、`--no-reject` 和 `--report` 互斥。

### 留存与复核

默认仅在本地时间戳目录的 `result/` 保存成绩 JSON 和 HTML，不写入逐帧数据或视频。需要精确复核时显式使用 `--export`，在开始后记录 V9 特征、动作事件与提示时间。指定输出时使用新目录，以免混入历史数据。

```powershell
python main.py --camera 0 --challenge examples/group.json --export --output runs/live01
python experiments/score_challenge.py --session runs/live01 --challenge examples/group.json --output runs/check01
```

使用同一版模板和相同计划，比较 `runs/live01/result/score.json` 和 `runs/check01/score.json`。后者从 `frames.jsonl`、`events.csv`、`prompts.csv` 重新计算。补测按 `attempt=2` 保留。取消只收尾已经启用的导出，不发成绩。中止的记录不能用作完整测试。逐帧特征、可选的原始点位与视频应留在获得许可的本地环境。

已有录像可按自由回放模式运行。视频文件没有现场显示时间，响应分留空，不与实时模式混排。

```powershell
python main.py --video clip.mp4 --headless --challenge examples/group.json --output runs/video01
```

## 实时控制与系统接口

[LiveChallenge](live.py) 接收 [FrameSample 和 ActionEvent](contracts.py)，只缓存本场特征与事件，不持有画面。由 [ChallengeRun](../challenge_stream.py) 连接 [主程序](../main.py) 和 [预览面板](../vision/dashboard.py)。后续前端可直接消费 `engine.state`，后端从 `finish` 取得与[第四阶段](SCORING.md)兼容的字典。

| 状态 | 进入下一步的条件 |
| --- | --- |
| READY | 用户按空格，调用 `start(t_ms)`。 |
| BASELINE | 同轨迹同校准模式，连续自然表情至少 1500 ms 且至少 10 帧。无效帧或超过 200 ms 的采样间断重计。 |
| CUE | 首次显示目标后调用 `ack_prompt(step_id, shown_ms)`。未确认时不启动计时。 |
| PERFORM | 调用 `push(sample, events)`。连续主标签时长用于进度提示。完整时窗结束后进入复位，最终保持分按有效高强度段计算。 |
| RESET | 连续自然表情至少 300 ms，等待 V9 释放事件。超过 2 秒仍未复位会提示。单步评估后预留 1.5 秒阅读反馈，维持自然表情再继续。 |
| RETRY | 观测不合格可补测一次。错做、漏做和低分不补测。补测仍无效时本场不计总分。 |
| DONE | 最后一轮复位后统一接收尾事件，调用 `finish`，重复调用返回缓存。 |
| CANCELLED | 主动退出、换轨或校准模式改变时清空本场缓存，不结算。 |

**时钟和事件。** 相机时钟以流内毫秒为准，显示时间取本帧时间加取帧后到窗口刷新完成的耗时估计，包含软硬件延迟。事件按起点归属窗口。即使当前没有人脸也会读取 `model.events`。导出和评分共用同一批事件，收尾只调用一次 `model.finish_events()`。动作结束后才运行当前步骤的对齐和 DTW，最终再统一结算。

**反馈依据。** [feedback.py](feedback.py) 输出 `step_id, code, feature, observed, reference, text`。每步最多两条，优先采集问题和顺序问题。幅度建议按权重乘标准化误差平方排序，仅在保持段证据充足且偏差超过一个容差时提示方向。系统把惊讶识别为张嘴时，还需眉头和睁眼特征同时低于模板容差才给出眉眼提示。时长、稳定性、DTW 局部偏差和响应建议分别取自对应分项。分数及建议描述本次可见动作与示范的差异，阈值仍需独立真人实验验证。

## 验证

```powershell
python -m unittest discover -s tests -p test_live.py
python -m unittest discover -s tests -p test_challenge_stream.py
python -m unittest discover -s tests
```

第一组无需视觉依赖。第二组使用模拟摄像头、真实 V9 事件器、预览绘制和导出回放，并把项目自带图片送入 SceneVision 验证尾事件。自动化测试不会打开实体摄像头。实际帧率、显示延迟和纠错建议效果仍需用目标设备验证。
