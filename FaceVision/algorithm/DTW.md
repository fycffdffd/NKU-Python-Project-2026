# 第三阶段 · 动态相似度、匹配路径与误差定位

本阶段评价一次动作的变化过程。使用 [第二阶段模板](TEMPLATES.md) 中的特征顺序、归一化尺度和权重。输入是一次完整的同类动作。动态分 D 不包含动作完成顺序、反应时间或静态幅度分。以下命令从 **FaceVision** 目录执行，依赖 NumPy。

## 先看合成对照

```powershell
python experiments/compare_dtw.py --demo
python experiments/compare_dtw.py --demo --output runs/my-dtw-demo
```

输出路径须为新目录。打开其中的 `report.html`，切换动作、特征，拖动滑块或点击任一图表逐格查看。报告可断网打开。旁边的 `alignment.json` 保留完整路径、特征曲线、逐格局部距离和诊断信息。报告含动作特征，建议保存在已忽略的 `runs/` 目录里。

合成对照使用同一条惊讶模板。第一组直接与原样匹配，第二组将 47 个点改为 57 个点并改变起势与回落的节奏，第三组再将 1,200–1,550 ms 内的睁眼变化量降至原来的 20%。结果仅验证算法行为。示例曲线没有由真人采集，不能用来报告真人准确率。

| 合成输入 | 线性对照距离 | DTW 平均距离 | 动态分 |
|---|---:|---:|---:|
| 原始轨迹 | 0 | 0 | 100.00 |
| 仅改变节奏 | 0.1634 | 0.0212 | 95.84 |
| 改变节奏并减小睁眼幅度 | 0.2195 | 0.0720 | 86.59 |

第三组应给出 `hold`、`eye_wide`、1,200–1,550 ms。仅改变节奏时也可能出现较小的局部误差，原因包括离散采样、插值和拉伸代价。最大偏差用于定位，应结合数值大小解读。

## 用 V9 的真实导出评分

先用第二阶段建立独立示范库，待评数据使用新录制的单人动作。保持同样的校准模式。开头静息 2–3 秒，随后依次示范并回到中性，最后复位后再结束。

```powershell
python experiments/compare_dtw.py --session runs/test01 --templates runs/group-v1.json --output runs/test01-dtw
python experiments/compare_dtw.py --session runs/test01 --templates runs/group-v1.json --action smile --start-ms 2450
```

第二条中的时间须换成 `events.csv` 里的实际事件起点。省略筛选参数会依次检查六类主动动作。脚本自动读取同目录的 `frames.jsonl` 和 `events.csv`。同一场有多个可用动作时，报告上方可切换。没有同类模板或采集质量不合格时会说明原因。部分可评时，跳过的动作列在报告末尾。全部不可评时返回非零状态且不生成误导性的零分。

- 原始帧必须来自同一轨迹和校准模式，须有足够静息基线、正确类别的主标签支持和完整的动作前后边界。当前只给自然复位的 `release` 事件打分。丢人、遮挡或流结束截断的动作需重录。
- 只允许在动作内部跨过短暂的低置信度拒判，且相邻有效观测间隔须 ≤150 ms。拒判时间点记录在 `interpolated_ms`，不计入原始有效样本数。建模板仍执行严格的示范筛选。
- 第一阶段合成回放样例缺少足长的中性基线和自然释放事件，不能用作这里的真人输入。

## Python 接入

```python
from pathlib import Path
from algorithm import read_frames, read_events
from algorithm.templates import load_templates
from algorithm.dynamic import score_event

folder = Path("runs/test01")
frames = list(read_frames(folder / "frames.jsonl"))
bank = load_templates("runs/group-v1.json")
for event in read_events(folder / "events.csv"):
    if event.action not in bank:
        continue
    try:
        result = score_event(frames, event, bank[event.action])
    except ValueError as exc:
        print("无法评分", event.start_ms, exc)
        continue
    print(result["score"], result["worst_region"])
```

实时集成时应保留基线、动作及复位后的观测，收齐一个完整片段后调用一次。若已有按模板特征顺序、固定尺度和 50 ms 间隔处理的 z 矩阵，可直接调用 `score_trajectory(z, template, start_ms=...)`。这里的起点是第一个重采样点，通常早于事件起点。底层 `dtw.align` 直接对传入的矩阵计算代价，需要自行先做形状归一化。

## 计算口径

1. **形状归一化。** 将用户和模板各自除以 `max(各采样点加权范数的 P90, 0.20)`。这样不同速度和整体幅度的动作仍可比较形状。若只是按同一比例缩小所有特征，动态分可能仍接近满分，绝对幅度由后续模块单独评价。
2. **带约束的动态规划。** 局部距离为 `sqrt(Σ w[k] × (x[i,k] - y[j,k])²)`。默认窗口为 `|i/m - j/n| ≤ max(0.20, 1/min(m,n))`，递推时 i、j 从 1 开始。斜向不罚，横向和纵向每步加 0.02。选累计代价最小的路径，平局顺序为对角、上、左。显式指定更窄的窗口后可能无解，此时抛出异常。
3. **路径与得分。** 回溯到起点后逆序输出 `path`。每一对为从 0 开始的 `[用户索引, 模板索引]`，同一个索引可以重复。用路径格数归一化累计代价得到 d。动态分 `D = 100 × exp(-d / sigma)`，默认 sigma 为 0.5。线性对照按相对进度将模板插值到用户长度后逐点取平均距离。参数为初始工程值，尚未经独立真人样本标定。
4. **误差分解。** 每格局部距离按各特征的加权平方残差占比分摊。所有 `feature_contributions` 之和加上 `stretch_cost / len(path)` 等于 `distance`。这分解的是距离，不是扣分百分比。
5. **时间定位。** 模板加权范数峰值附近连续达到峰值 80% 的区间为保持，两侧为起势、回落。`worst_phase` 是按匹配格平均距离最大的阶段。`worst_region` 先对每个用户时刻的多次匹配取均值，再从最大值向两边找不低于一半峰值的连续区间。局部主导特征与全局主导特征可能不同。局部区间的 `peak_ms` 为整组特征的偏差峰值，`feature_peak_ms` 为该特征贡献最大的时刻，均为用户流内时间。`template_ms` 相对于模板起点。`signed_error` 为用户形状值减模板形状值。完全一致时不生成虚假的偏差区间。
6. **复杂度。** [dtw.py](dtw.py) 只计算窗口内的格子。假设可行格数为 B、每格特征维度为 d，则时间为 O(Bd)。仅选模板时滚动保存两行，回溯时额外保存 O(B) 个前驱方向。评分与模板选取共用同一递推。

```powershell
python -m unittest discover -s tests -p test_dtw.py -v
```
