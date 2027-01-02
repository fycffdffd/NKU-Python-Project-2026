# NKU-Python-Project-2026
南开大学2026Python程序设计课程大作业

## FaceVision · 表情动作识别与评价

**课堂演示**　下载后直接打开 [离线答辩页](FaceVision/demo/index.html)，或在 Windows 双击 [13_离线答辩演示.cmd](FaceVision/13_离线答辩演示.cmd)。页面自带数据，无需联网、安装 Python 或打开摄像头。网页仓库的源码预览不会执行演示脚本。

[四分钟讲稿与答辩问答](FaceVision/demo/DEFENSE.md) · [第七阶段回归记录](FaceVision/demo/REGRESSION.md) · [已有视频接入与真人验证预留表](FaceVision/algorithm/HUMAN_VALIDATION.md)

视觉层将摄像头或本地视频转换成面部特征、质量标记和动作事件。核心算法用自然表情估计个体基线，为六类主动动作建模。DTW 对齐单次动作，编辑距离对齐整场顺序，状态机根据观测质量控制纠错和补测。离线答辩页使用合成挑战与受控实验。

**公开真人视频实验**　[实验结果与局限](FaceVision/algorithm/PUBLIC_RESULTS.md) · [数据来源、筛选协议与复算](FaceVision/algorithm/PUBLIC_STUDY.md)。FAMED 按人留出，MMM 按场次复测，现场挑战和人工盲评仍待补。原片和逐人特征不随仓库分发。

### 重新生成演示与回归报告

[惊讶动作专项优化与两轮留出验证](FaceVision/algorithm/SURPRISE.md)说明三类单动作短片的新版匹配方法和局限。

[V1 实时挑战与评分](FaceVision/algorithm/REALTIME_V1.md)已接入摄像头和离线回放。备好本地匹配器及真人模板后，运行 `.\FaceVision\start.cmd --camera 0 --challenge examples/challenge_v1.json`。

在仓库根目录执行，输出路径需为新目录。生成演示需要 NumPy，全量回归需安装 [固定版本依赖](FaceVision/requirements.txt)，推荐 64 位 Python 3.13。两条命令都不会打开实体摄像头。

```powershell
python FaceVision/experiments/final_demo.py --output FaceVision/runs/my-defense
python FaceVision/experiments/regression.py --output FaceVision/runs/my-check
```

第一条生成 `index.html` 和三份分报告，第二条生成 `regression.json` 和 `unittest.log`。原始视频、个人特征和真人实验结果保留在项目本地的 `FaceVision/runs/` 中。

### 分阶段接口与实验

[视觉识别与导出](FaceVision/README.md) · [核心算法接口与离线回放](FaceVision/algorithm/README.md)

在仓库根目录用 Python 3.10 或更新版本运行合成示例。无需安装视觉依赖或打开摄像头。

```powershell
python FaceVision/experiments/replay_challenge.py --demo --trace
```

第二阶段增加[个体归一化与动作模板构建](FaceVision/algorithm/TEMPLATES.md)，需要 NumPy。下面的命令用 18 段合成曲线演示六类模板的构建，不需要摄像头。

```powershell
python FaceVision/experiments/build_templates.py --demo
```

第三阶段支持[动态相似度评分、路径回溯与偏差定位](FaceVision/algorithm/DTW.md)。以下命令在新目录中生成交互报告 `report.html` 和完整对齐数据 `alignment.json`。

```powershell
python FaceVision/experiments/compare_dtw.py --demo --output FaceVision/runs/my-dtw-demo
```

第四阶段支持[加权编辑距离、保持稳定性和综合评分](FaceVision/algorithm/SCORING.md)。运行五步合成挑战后，打开新目录中的 `report.html` 查看每一步，或读取 `score.json` 对接后端。

```powershell
python FaceVision/experiments/score_challenge.py --demo --output FaceVision/runs/my-score-demo
```

第五阶段支持[实时挑战、自动补测、纠错与系统联调](FaceVision/algorithm/LIVE.md)。可先用合成输入观察每一步状态切换，不需要摄像头。

```powershell
python FaceVision/experiments/score_challenge.py --live-demo --output FaceVision/runs/my-live-demo
```

在 Windows 上用 `.\FaceVision\start.cmd --camera 0 --challenge examples/challenge.json` 运行顺序练习。在窗口按空格开始，按 Q 退出。完整分项评分需在计划中指定模板库。

第六阶段提供[真人采集与独立验证协议](FaceVision/algorithm/STUDY.md)和[受控实验结果](FaceVision/algorithm/EXPERIMENT_RESULTS.md)。Windows 双击 [12_真人模板与评分实验.cmd](FaceVision/12_真人模板与评分实验.cmd) 打开设置向导。以下复现命令只使用合成轨迹与已有静态预测，不会打开摄像头。

```powershell
python FaceVision/experiments/compare_scoring.py --demo --seed 2026 --repeats 3 --output FaceVision/runs/my-study
```
