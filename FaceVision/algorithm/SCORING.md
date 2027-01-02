# 第四阶段 · 整场表情动作评价

本阶段接收 V9 已识别的单人动作和特征，输出动作顺序、幅度、动态、保持、系统观测响应和综合分。沿用[数据接口](README.md)、[动作模板](TEMPLATES.md)及[第三阶段 DTW](DTW.md)。只需 Python 3.10+ 和 NumPy。从 `FaceVision` 目录运行下列命令。

## 试跑五步挑战

```powershell
python experiments/score_challenge.py --demo --output runs/my-score-demo
```

打开新目录中的 `report.html` 查看明细，`score.json` 供后端和测试读取。两个文件均可离线使用。输出目录须为新路径，省略 `--output` 时只打印摘要。

演示生成六类合成模板和一场带提示的逐帧输入。第三步要求惊讶，系统识别为张嘴，四次正确匹配使顺序分为 80。第二步皱眉保持了 1200 ms，但波动使保持分降到 60.34。第四步单眼闭合很稳定，只持续了 300 / 400 ms，保持分为 75。第五步在提示后 1000 ms 开始，响应分为 41.67。匹配质量均值约 92.33，综合分约 73.87。各项来自计算，不能据此推断真人识别准确率。

## 换成 V9 数据

用 V9 单人导出的 `frames.jsonl` 和 `events.csv`。完整评分需要开头连续有效的中性表情至少 1500 ms、至少 10 帧，整场保持同一轨迹和校准模式。将第二阶段的模板库与测试录像分开采集。目标动作可重复，可选 `smile frown surprise open wink pout`。

```powershell
python experiments/score_challenge.py --session runs/test01 --plan smile frown surprise wink pout --templates runs/group-v1.json --output runs/test01-score
python experiments/score_challenge.py --session runs/test01 --plan smile frown surprise wink pout --sequence-only
```

有实际显示时间的场次，另在同一目录提供 `prompts.csv`。V9 默认不生成该文件。示例使用流内毫秒。

```csv
step_id,shown_ms
1,2000
2,6000
3,10000
4,14000
5,18000
```

- **提示模式 guided** 依次按实际显示时间 p 开窗，范围为 `[p, p + 响应上限 + 目标保持时间 + 500)`。默认响应上限 1500 ms，普通动作保持 1200 ms，单眼闭合 400 ms。按事件起点归属，窗外动作不能顶替别的步骤。持续到窗外的事件保留原始边界，主标签支持、轨迹和保持只用窗内证据。提前开始且跨入提示窗的动作要求复位。
- **自由回放 replay** 没有提示时，整场统一对齐，响应时间及响应分为 `null`。两种模式的分数应分开比较。
- **补测** 如有补测，全表增加 `attempt` 列，首次填 1。只有观测无效时才能紧接着为同一步加一行，填 2 并提供新显示时间。各窗不能重叠。原始尝试保留在 `attempts`，只有最后一次进入结算。清晰可见的错做、漏做或分数较低都不能补测。

## 评分怎么算

1. [事件筛选和序列回溯](sequence.py)。过滤双眼眨动、重复事件，合并间隔小于 150 ms 且中间持续为同一动作的碎片。重叠超过短事件一半时，按主标签支持时长、平均强度、起点选主动作，次动作留在 `secondary`。该过程不读取目标。对 m 个目标和 n 个观测执行加权编辑距离，匹配代价 0，错做和漏做各 1，多做 0.6。最小累计代价为 E，顺序分 `S = max(0, 100 × (1 − E/m))`。同代价优先更多正确配对，再优先正确配对观测下标之和较小的路径。时间与回溯空间均为 O(mn)。
2. [分项评分](scoring.py)。仅为匹配成功的动作计算质量。用同一场的静息基线和模板尺度归一化。取峰值所在、强度至少为峰值 80% 的连续区间，最长为目标时长。强度缺失时退回中间 50% 并标记 `fallback`。幅度分 `A = 100 × exp(−Σ wₖ eₖ² / 2)`，其中 e 为保持中位数与模板中心的差除以该维容差。动态分 D 沿用第三阶段的形状归一化 DTW。
3. 保持段每维波动 `sₖ = 1.4826 × MADₖ`，MAD 是各值到中位数的绝对距离的中位数。加权波动 `v = √(Σ wₖ sₖ²)`。稳定分为 `100 × exp(−v / 0.30)`，保持分 H 等于稳定分乘以有效保持时长达标率，上限 100。仅累加相邻有效原始帧之间的时间。用于 DTW 的短缺口插值不增加时长，单帧保持得 0 分。
4. 系统观测响应时间为动作开始时间减去提示显示时间，包含采集和识别延迟。300 ms 内响应分 R 为 100，随后线性降至响应上限处的 0。窗内晚起的动作仍可获得其他分项。
5. [整场结算](session.py)。有提示时 `Q = 0.30A + 0.30D + 0.25H + 0.15R`，自由回放用 `Q = (0.30A + 0.30D + 0.25H) / 0.85`。综合分为 `S / 100 × mean(Q)`。错做、漏做、多做只通过 S 扣分。整场证据充分但没有正确匹配时综合分为 0。计算和 JSON 保留浮点值，报告展示两位小数。

## 和后端对接

```python
from algorithm import replay
from algorithm.session import SessionScorer, make_plan
from algorithm.templates import load_templates

bank = load_templates("runs/group-v1.json")
plan = make_plan(["smile", "frown", "surprise", "wink", "pout"], bank)
report = replay("runs/test01", SessionScorer(plan, bank))
print(report["status"], report["total"])
```

每场新建一个 `SessionScorer`。它实现第一阶段接口，缓存单场特征和事件，在 `finish` 收齐尾事件后结算。再次调用返回缓存。当前不驱动摄像头、提示界面或实时进度。

摄像头挑战由第五阶段的 [LiveChallenge](LIVE.md) 驱动，结算复用本文规则。报告的 `feedback` 列表同时供实时面板和离线报告使用。

| 字段 | 使用方式 |
| --- | --- |
| `status` | `complete` 可读综合分，`sequence_only` 表示缺目标模板或只练顺序，`incomplete` 表示证据不足。后两者的总分为 `null`，不要转为 0。 |
| `operations` | 按对齐路径列出步骤、目标、观测、事件、代价和分项。操作依次可为 match、substitute、delete、insert。无对应目标的自由回放插入项没有步骤编号。 |
| `scores.hold_detail` | 保持起止、有效时长、目标时长、波动、稳定分和各维偏差。另有同级的 `response_ms`、`dtw_distance` 和 `worst_region`。 |
| `attempts`、`valid_windows`、`retries`、`retry_rate` | 每次观测窗的覆盖率、最长缺口、异常和副动作，最终有效窗口数、补测次数及补测次数占计划步数的比例。自由回放只有一个整场窗。 |
| `issues` | 覆盖率低于 70%、连续缺测超过 400 ms、窗尾提前超过 200 ms 中断、轨迹或校准切换、事件截断、主标签证据不足等均需排查。未完成场次不发布顺序分和总分。 |

## 独立验证

```powershell
python -m unittest discover -s tests -p test_sequence.py
python -m unittest discover -s tests -p test_scoring.py
```

阈值和权重是当前实验初值。后续应用独立人员或独立场次验证错误位置、同伴排序一致性和补测率，并记录不同帧率的影响。
