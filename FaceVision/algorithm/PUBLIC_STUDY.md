# 真人视频实验与模板使用

[项目入口](../../README.md) · [现场采集协议](STUDY.md) · [个人录像与盲评](HUMAN_VALIDATION.md)

本实验使用 FAMED Part 3 和 MMM 的原始视频。视觉层沿用 V9 单人模式。源任务和自动筛查替代了逐段人员确认，因此不写回向导的 approved 字段，不将结果标记为人工盲评。

## 本地操作

在 FaceVision 目录执行，推荐 64 位 Python 3.13 和项目 requirements.txt 的固定依赖。归档放在 `runs/public-study/`。使用前，请先核对各自的使用条款。数据集和个人派生特征均保留在忽略目录中。

| 原包 | 来源 | SHA-256 |
|---|---|---|
| famed_part3.zip | [FAMED 原版 Part 3](https://chrislongmore.co.uk/famed/) | `a6ca2c398fa83d47785ede1fb341ae83973c7feadfb09642be4106b53b5f5e99` |
| MMM.zip | [Zenodo 16636409](https://zenodo.org/records/16636409) | `c64afa75320a90249f464624b68a3b56f3b17a1a637734532bd8cd60fa318b5a` |

```powershell
python experiments/public_videos.py runs/public-study --dataset famed --workers 5
python experiments/public_videos.py runs/public-study --dataset mmm --workers 3
python experiments/public_study.py runs/public-study --output runs/public-study/recheck --repeats 3
```

前两条分别读取原包，验证 ZIP 文件完整性并写出全部视频目录。MMM 还核对 Zenodo 公布的 MD5。处理时每个视频新建独立模型并按原时间顺序读取，避免跨视频继承跟踪、滤波和事件状态。每片仅临时展开一份视频，完成后删除临时副本。`features/` 按片保存 V9 精简帧、事件与摘要。重跑会复用相同来源及内容摘要的已完成缓存。更换模型、视觉代码或依赖后请在新目录重建缓存。第三条读取缓存并重新开展实验，输出必须是新目录。

## 样本划分

- FAMED 共 864 个 MOV 文件。选取 12 人 × 3 种造型 × 微笑、惊讶、生气 3 项正面任务，共 108 段，另选 12 段常规造型的正面谈话作对照。21–26 号训练，27–30 号独立测试，31–32 号演示。同一人的不同造型不跨组。生气只作为皱眉的代理标签，需在报告注明标注误差。
- MMM 共 237 个 MP4 文件。按原包 README，保留 `video_no-cut` 下 99_1N 和 99_2N 共 49 段原始无电极视频，排除佩戴电极、模型移除电极及已裁剪副本。两场均属于同一人。指定功能动作与情绪模仿分开，露齿笑归微笑，鼻部收缩不归嘟嘴，闭双眼不归单眼闭合。
- 原片内容哈希去重。`screening.csv` 每个入选原片一行，保留漏检、无效观测、时长不足和缺失复位等原因。对话录像只统计是否检出张嘴，未对说话口型逐帧标注，不能把检出次数解释为误报次数。

## 协议与指标

### 1. 原标准与 MMM 跨场次

`check_clip` 要求连续 1500 ms 中性基线、自然 release、动作前后真实中性帧、动作内有效观测和主标签过半。训练另要求连续高强度保持达到目标的 75%，普通动作至少 900 ms。FAMED 每片最多取首个合格事件。每类至少 3 个训练示范才写正式模板。

MMM 功能动作可能在同一原片中重复多次。`mmm_events.csv` 逐条记录不重叠事件，第一场建库，第二场只复测已建库类别。`mmm_strict/` 中的模板来自 1N。若只有一个类别，复测只报告幅度、动态、保持及无响应项的综合质量，单类不报告分类命中。不能据此判断跨人泛化或评分与人类判断的一致性。

额外的嘟嘴分析源于第一场录像中动作边界伴随眨眼的观察。仅在动作外允许短暂闭眼或低置信度，前后均须在 250 ms 内找到同轨中性观测。保留完整静息、自然释放、动作内有效帧、主特征和 900 ms 平台要求，不拼接被眨眼分开的动作。来自两场的合格事件满 3 个时输出 `pout_demo/`，只作事后展示，不计算留出成绩。

### 2. FAMED 整段轨迹对照

短片常在开头几百毫秒就已起势。对照统一用前 5 个有效帧的中位数作为起始参考，不假设已有 1.5 秒中性期。每片至少 10 个有效观测、600 ms 有效跨度、80% 有效率，首尾与相邻缺口各不超过 150 ms，首 5 帧在开头 300 ms 内。同一轨迹、无校准。按 50 ms 等间隔重采样全部特征。

训练另要求主特征相对起始参考的增量连续 200 ms 超过 0.05 及三倍稳健噪声。微笑、皱眉分别用嘴角上扬、眉毛下压。惊讶允许内眉、外眉或睁眼指标提供证据。每个任务至少 3 名训练者。只用训练组估计尺度并选平均形状距离最小的代表轨迹。`short_templates.json` 专供整段距离实验，其峰段来自短片，不得用作实时保持时长标准。

测试组使用相同的整片窗口，不看主标签是否命中，不按得分筛选。将所有入选测试片段与全部可用类别比较。`test_pairs.csv` 和 `test_predictions.csv` 保存逐对距离与逐片预测。`test_comparison.csv` 对比约束 DTW 和线性重采样，并分别去掉起始参考、改成等权、去掉形状归一化、只用首段示范。首选平局算未命中。每个模板把同类与异类距离两两比较，平局计半次，最后按模板宏平均。距离核先预热，每对重复三次，耗时随硬件和负载变化。另可从报告下拉菜单查看演示与 MMM 的整片观察，不与 FAMED 独立测试合并。

### 3. FAMED 短时挑战

`compact/` 只用 21–26 号人物的完整自然释放事件。紧邻起势前至少 5 帧且达到 150 ms 的连续中性，结束后有真实中性复位。保留动作有效性与主标签要求，训练至少有 200 ms 的强度平台并通过幅度检查。每类至少 3 段、2 人，保持目标取训练平台时长中位数。`compact_scores.csv` 只评价测试组符合条件的首个匹配事件，并提供删除幅度、动态、保持或其子项后的分数。没有人工排序时只能分析分数敏感性。

在新输出目录打开 `report.html`。用已有计划体验实时挑战时，在 FaceVision 目录执行以下命令，只有该命令会打开相机。

```powershell
python main.py --camera 0 --challenge runs/public-study/results/compact/challenge.json
```

## 引用与展示

- [FAMED](https://chrislongmore.co.uk/famed/) 仅限非商业学术用途。演示和出版只使用 31、32 号的画面。不得将视频提供给第三方。引用 Longmore, C. A. & Tree, J. J. (2013). *Motion as a cue to face recognition: Evidence from congenital prosopagnosia*. Neuropsychologia, 51, 864–875.
- [MMM](https://zenodo.org/records/16636409) 采用 CC BY-NC 4.0。本实验从无电极原视频提取特征并重算轨迹与评分。按照[项目页](https://inf-cv.uni-jena.de/home/research/datasets/mimics-and-muscles/)列出相关工作。Büchner et al. (2025), [EIFER](https://doi.org/10.1109/CVPR52734.2025.00029) · Büchner et al. (2023), [MC-CycleGAN](https://doi.org/10.1007/978-3-031-45382-3_22) · Guntinas-Lichius et al. (2023), *High-resolution surface electromyographic activities of facial muscles during the six basic emotional expressions in healthy adults*, Scientific Reports.
