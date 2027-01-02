# 第七阶段 · 全量回归与演示验收

**本轮结果**　Windows CPU，Python 3.13.14。17 个模块共 167 项通过，失败、错误、跳过均为 0。测试运行用时 79.304 秒，不含演示重算和浏览器验收。

| 范围 | 测试模块及通过数 | 合计 |
|---|---|---:|
| 视觉识别与兼容性 | vision 15、scene 9、v6 16、v7 11、v8 16 | 67 |
| 数据接入和回放 | adapter 8、replay 9 | 17 |
| 标准模板与匹配 | templates 13、dtw 10 | 23 |
| 顺序与综合评分 | sequence 8、scoring 13 | 21 |
| 实时挑战和联调 | live 11、challenge_stream 5 | 16 |
| 采集、审核与实验 | sample_capture 1、review 6、study 11 | 18 |
| 离线演示 | final_demo 5 | 5 |

实装依赖与 requirements.txt 一致。MediaPipe 0.10.35、opencv-contrib-python 4.13.0.92、NumPy 2.2.6、Pillow 12.2.0、onnxruntime-directml 1.24.4。本轮指定 CPU，不代表其他设备的性能。

## 额外验收

| 检查 | 观测结果 |
|---|---|
| 本地 MP4 输入 | 随包示例图片生成 30 帧测试文件，使用 --video、--headless、--export 读取，取得 30 条 JSON 帧记录与事件表头。只验证文件读取与导出 |
| 挑战回放 | 31 秒、621 帧。皱眉遮挡补测一次，惊讶错做为张嘴，五步匹配四步，顺序 80、质量约 92.33、总分 73.87 |
| 轨迹报告 | 同形 100，改变节奏 95.84，减小睁眼幅度后 86.59。关键偏差在 1.20–1.55 秒 |
| 实验重算 | 种子 2026，每对计时 3 次。两次重算的 2,268 行候选配对除计时列外一致。模板、逐段评分、消融、条件、对齐、序列及示例错误文件逐字节一致 |
| 独立演示页 | Edge 本地副本打开，检查 1280×720 布局、播放暂停、补测与结算跳转、四章切换、DTW 特征切换及短保持条件筛选 54 段 |

上述附加检查单列，不计入 167 项。未请求实体相机，未开展真人示范采集、跨人测试、人工盲评或现场纠错体验测试。受控实验采用合成轨迹，部分序列噪声来自项目已有静态预测。所有通过数均为软件测试结果，不能用来估计真人识别准确率。

## 复现

在完整项目的 FaceVision 目录下，用已安装固定依赖的 Python 执行。每次指定新目录，以保留原始结果。

```powershell
python experiments/regression.py --output runs/check-new
python experiments/final_demo.py --output runs/defense-new
python experiments/compare_scoring.py --demo --seed 2026 --repeats 3 --output runs/study-new
```

第一条输出 `unittest.log` 和 `regression.json`，含测试名、状态、时间和依赖版本。发现失败、错误或跳过时检查日志，先处理首个出错模块。第二条输出独立的 `index.html` 和 score、dtw、study 三个目录。第三条独立复算实验。核对数值时排除计时字段，保留实际耗时用于同机对照。

课堂演示见[四分钟讲稿](DEFENSE.md)。如只需展示，直接打开[离线页](index.html)。
