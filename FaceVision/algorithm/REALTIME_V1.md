# V1 实时挑战与评分

## V11 视觉层联调

个人分支在核心算法提交 `2d967b8` 的基础上合入视觉层 `694463e`。下文的 V9 指初版数据协议和历史实验。V11 继续提供相同的单人特征、时间戳和事件字段，旧计划与回放数据仍可使用。

- 合并后全量回归覆盖 22 个模块，206 项通过，其中 V10 新增 7 项、V11 新增 8 项。六动作合成联调在 NumPy 和本机 C 两种模式下均通过。
- 用 V11 重新处理 MMM 第二场闭嘴微笑原片的 767 帧。将真人模板计划的目标设为连续三次微笑，三次均完成评分，直接处理视频与重新读取导出记录的成绩 JSON 完全一致。另用首个动作和模拟提示驱动实时状态机，单步与最终结算只调用一次匹配器，结果与整场复算一致。未使用实体摄像头。
- 用原有 153 段 FAMED 特征检查两种加速实现，分类、最近示范和距离均通过冻结结果核验。这部分复用旧特征，不能用于估计 V11 的真人识别准确率。

## 运行挑战

从 `FaceVision` 目录运行。已有本地实验数据时，可以直接选择对应的挑战计划。预览窗口按空格开始，保持自然表情至少 1.5 秒，再按提示做动作、放松，按 Q 退出。

| 计划 | 动作与用途 |
|---|---|
| [challenge_v1.json](../examples/challenge_v1.json) | 真人短时模板，皱眉 460 ms、微笑 1,200 ms，给出顺序、分项和综合分 |
| [challenge_v1_practice.json](../examples/challenge_v1_practice.json) | 微笑、皱眉、惊讶，给出顺序分和纠错反馈 |
| [challenge_v1_demo.json](../examples/challenge_v1_demo.json) | 六动作全流程，使用真实 V1 匹配器和合成质量模板，仅供联调 |

```powershell
.\start.cmd --camera 0 --challenge examples/challenge_v1.json
.\start.cmd --camera 0 --challenge examples/challenge_v1_practice.json
```

需要复核同一场时，在相机命令末尾添加 `--export --output runs/session-v1`，使用新目录。结束后执行以下命令。

```powershell
python experiments/score_challenge.py --session runs/session-v1 --challenge examples/challenge_v1.json --output runs/replay-v1
```

### 匹配器与评分模板

- `matcher` 指向 [V1 冻结模型](SURPRISE.md) `runs/surprise-v1/frozen/model.json`。三类共 32 条训练示范，模型回答“动作更像哪一类”。未填该字段时兼容旧计划。路径相对计划 JSON 解析，文件缺失或格式错误会在开始前报错。
- `templates` 指向[动作质量模板](PUBLIC_STUDY.md)。本机 `runs/public-study/results/compact/templates.json` 有皱眉与微笑两类。惊讶短片已能参与分类，但完整释放和保持时长样本尚不足。补齐[合格示范](TEMPLATES.md)后，把包含三类的模板库路径加到三类练习计划即可启用综合评分。任何目标缺少模板时，整场沿用顺序练习模式。
- 代码仓库不包含本地模型、真人特征、摄像头记录或编译产物。在其他电脑复现需按上述实验说明在获准的本地环境准备数据。合成库可用 `python experiments/build_templates.py --demo --output runs/phase2-synthetic.json` 生成，已有文件可跳过。

### 复核发生在动作结束后

1. V9 负责帧标签、预览进度、拒判与事件边界。合并碎片、处理重叠及校验主标签证据后，[复核模块](review.py)仅处理微笑、皱眉和惊讶的自然释放事件。它看不到目标动作。没有事件时不会补造动作，张嘴、单眼闭合、嘟嘴沿用 V9。
2. 按本场静息基线去中心，在原事件两侧各取最多 250 ms 连续中性上下文，按 50 ms 重采样。观察窗异常、缺少未校准基线、轨迹不足 600 ms、缺少正向变化或距离并列时保留原判。采集质量与补测规则仍然有效。单动作短片实验另用片头 5 个有效帧作为参考，不能把其准确率直接套用到实时挑战。
3. 9 维变化特征与每条训练轨迹做约束 DTW。每类取距离最近的两名不同示范者求均值，选择均值最小的类别。只启用第一版。单步反馈与最终结算共享本场缓存，原事件及完整去基线轨迹都相同才复用，完成或取消后清空。
4. [整场结算](session.py)以复核结果做编辑距离对齐。匹配成功后，[动作评分](scoring.py)用原始事件检查主标签与时间，用匹配类别的质量模板计算幅度、动态、保持和响应。分类距离不计入分数。保留原始强度与采集记录。
5. 在 `report.html` 展开采集记录，查看原判、复核结果、三类距离或回退原因。`score.json` 的 `attempts[].classification[]` 另存示范编号。逐帧文件和事件表保持原样。

### 加速和复算

[NumPy 实现](fast_match.py)按反对角线批量计算带内格子，复用最近四种长度的下标。过大的矩阵回到逐示范滚动计算。[可选 C 实现](match_v1.c)仅保留两行累计代价与路径长度。两种实现都沿用原有窗口、拉伸代价与平局优先级。质量评分仍保留完整的 DTW 回溯与误差定位。

本机已用 Windows GCC 构建。其他机器可直接用 NumPy。以下命令在有 GCC 的 Windows 环境中生成本地加速库。设置 `$env:FACEVISION_NUMPY_ONLY='1'` 可单独验证 NumPy 路径。

```powershell
New-Item -ItemType Directory -Force algorithm/build | Out-Null
gcc -std=c11 -O3 -ffp-contract=off -Wall -Wextra -shared -static-libgcc algorithm/match_v1.c -o algorithm/build/match_v1.dll
```

在本机 Windows、Python 3.13.14、NumPy 2.2.6 上，轮换执行顺序，预热后逐片计时。时间包括轨迹变换、全部示范距离及近邻聚合，不含视频读取、视觉推理、质量评分或绘制。

| V1 实现 | 中位数 | P95 | 中位数加速比 |
|---|---:|---:|---:|
| 原始逐条匹配 | 78.30 ms | 129.94 ms | 1.00× |
| NumPy 批量 | 40.79 ms | 77.18 ms | 1.92× |
| 本机 C 加速 | 1.60 ms | 2.63 ms | 49.03× |

FAMED 开发组 28 段、第一轮 68 段、第二轮 57 段，共 153 段。两条加速路径的分类和每类最近示范编号全部与冻结记录一致。每种实现核对 4,896 个示范距离，最大绝对差小于 5 × 10⁻¹⁶。此处检查实现的一致性，未新增独立受试者。

### 联调和回归记录

```powershell
python experiments/check_realtime_v1.py --output runs/verify-v1/six
python experiments/benchmark_v1.py --output runs/verify-v1/benchmark.json
python experiments/regression.py --output runs/verify-v1/regression
```

- [六动作联调](../experiments/check_realtime_v1.py)使用合成输入，第二步模拟一次遮挡，第三步故意把惊讶轨迹标为微笑。复核前匹配 5/6，复核后 6/6，补测一次，两次结算共执行 3 次 V1 匹配。两种加速路径都通过逐帧与离线结果对照。该例仅验证流程。
- MMM 同一人的 6 段微笑录像按三次微笑计划回放，3 段完整，共 9 个动作进入复核和评分，另外 3 段因缺测或截断未结算。将第二场闭嘴微笑的首个动作逐帧送入实时状态机，用 5,000 ms 响应上限、模拟提示时刻 1,500 ms，单步与最终累计只匹配一次，最终报告与离线复算一致。
- 本机全量回归 20 个模块、191 项通过，无失败或跳过。验证使用模拟摄像头、V9 事件器、已导出的真人特征和合成输入。实体摄像头帧率及真人现场效果尚未测量。
