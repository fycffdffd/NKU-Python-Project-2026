# FaceVision V11 | 七类面部动作识别

**核心算法与答辩**　[离线演示](demo/index.html) · [讲稿与问答](demo/DEFENSE.md) · [回归记录](demo/REGRESSION.md) · [算法接口](algorithm/README.md) · [导入本地视频与真人验证](algorithm/HUMAN_VALIDATION.md)。合成挑战与[公开真人视频实验](algorithm/PUBLIC_RESULTS.md)分开报告。

支持七类主表情、复合动作和最多六人同框。支持照片、视频、摄像头，程序在本地处理图像。系统识别可见的动作，不能据此推断一个人的真实情绪。默认运行图片演示，只有显式选用摄像头的入口才请求相机。

**严重遮嘴时建议先校准**　双击 05，正对镜头并保持面部无遮挡、眼睛睁开、自然合唇 3 秒。校准成功后再测试遮挡。换人按 R 清除，按 C 重新校准。单张图片可以通过 --reference 指定同一人的自然照。

**提交阅读顺序**　先打开 [V11 实验图表](results/report.html) 和 [真实视频事件示例](results/event_demo/events.html)，再看下方使用说明。随包 Word 文档为 V5 基础实验，新增实验以本文和 V11 图表为准。报告可离线查看。个人档案和原始实验照片均未打包。

![七类预览](results/preview.png)

## Windows 快速启动

请完整解压，保留 models 和 vision 目录。双击下列脚本即可。本机原目录使用已经安装好的虚拟环境。换电脑时建议安装 64 位 Python 3.13，首次运行会在项目内创建 .venv 并联网安装 requirements.txt。推理权重已随包提供，无需安装 PyTorch。

| 脚本 | 操作 |
|---|---|
| 01_图片演示.cmd | 打开示例，自动保存带标记的人脸和特征 |
| 02_摄像头预览.cmd | 实时查看七类分数、轮廓、采集提示和 FPS |
| 03_摄像头准确率测试.cmd | 空格开始，七类各做 3 次，共 21 轮，约 84 秒 |
| 04_每类十次测试.cmd | 空格开始，每类 10 次，共 70 轮，约 4 分 40 秒 |
| 05_个人校准预览.cmd | 正对镜头，保持自然表情 3 秒，自动进入带个人校准的预览 |
| 06_多人同框.cmd | 默认最多 4 人，Tab 切换右侧分析对象，画面中的编号为临时轨迹编号 |
| 07_离线自检.cmd | 自动发现并运行全部单元及集成测试，使用内置照片和模拟相机，不请求本机摄像头 |
| 08_个人增量学习.cmd | 单人预览，按对应数字登记动作，保存到 profiles/default.json |
| 09_个人档案准确率测试.cmd | 读取档案，空格开始，每类 10 轮。测试中锁定档案 |
| 10_实验分析图表.cmd | 根据随包 JSON 重新生成并打开实验报告，不调用摄像头 |
| 11_动态事件记录.cmd | 预览并保存帧特征、动作事件和时间轴，按 Q 完成导出 |
| 12_真人模板与评分实验.cmd | 打开采集与实验向导，可选择仅复算合成实验 |
| 13_离线答辩演示.cmd | 打开四章离线演示，无需安装 Python、连接网络或使用摄像头 |

M 切换轮廓、网格和原图，Q 或 Esc 退出。普通预览按 S 保存叠加图和特征。相机预览左右镜像，导出图和关键点保持原始方向。预览分数经过归一化，不能当成预测正确的概率。相机被占用时先关闭其他视频应用，也可尝试其他设备编号。

## V11 使用和实测

**先测再学**　用 04 建立个人对照成绩。再用 08，保持一个动作稳定时按一次对应数字。1 中性、2 微笑、3 皱眉、4 惊讶、5 张嘴、6 单眼眨眼、7 嘟嘴。建议每类做 3 次，每次放松再重新做，确认侧栏显示“已学习”。至少登记两类。个人档案必须包含通用模型最看好的类别，且最近两类距离有明显差异。登记三类以上时，特征非常接近且明显领先的个人样本可以纠正原来的高分误判。用 09 重新做一轮新的动作，比较两次 runs 子目录中的 report.html。R 只重置当前会话的静息校准。要重新学习，退出后移走自己的 JSON 档案。换人请使用不同文件，程序不会自动识别档案主人。不要向公共仓库提交 profiles 或 runs。

**视频事件**　11 会在退出后生成 runs/时间戳/events.html 和 events.csv。也可使用下方命令分析已有视频。动作需要 3 个有效帧和至少 150 ms，单眼动作为 60 ms。记录峰值与最后一个有效帧，短暂抖动允许合并，间隔超过 400 ms、断流、失去轨迹或质量不足会截断。双眼眨动需先睁眼、持续闭合至少两帧且时长为 40–500 ms，再睁眼。两次眨动间隔 60–450 ms 时额外生成 double_blink。blink 和 double_blink 是时间事件，七类主标签保持不变。事件起止为可观察范围，eof 表示视频结束时动作仍在持续。未对真实眨眼事件进行人工逐帧标注。

~~~powershell
.\start.cmd --video "D:\demo\clip.mp4" --export --headless
.\start.cmd --camera 0 --profile profiles/user2.json
.\start.cmd --image "D:\demo\smile.jpg" --teach smile --profile profiles/user2.json
.\start.cmd --report
~~~

### V11 识别优化与复测

V11 增加可见轮廓复核，改善中性和嘟嘴之间的混淆。个人校准完成后，系统会将当前帧与自然表情比较。下表使用无参考模式，个人学习和视频项目单列。所有拒判与漏检计错。详细的校准效果见下方及离线报告第 03g 至 03i 节。

| 试验 | V10 答对 | V11 答对 | V11 准确率 | 测试范围 |
|---|---:|---:|---:|---|
| 七类固定原图 | 153/160 | 153/160 | 95.63% | IMPA、Yale，开发回归 |
| CK+ | 308/320 | 308/320 | 96.25% | 123人，四类真值，七类输出 |
| FEI | 378/400 | 378/400 | 94.50% | 200人，中性与微笑 |
| 低清新闻照 | 32/35 | 32/35 | 91.43% | 张嘴与惊讶，人工近似标注 |
| 模拟低清 | 150/160 | 150/160 | 93.75% | 缩小后以JPEG质量48压缩再放大 |
| 组合干扰 | 145/160 | 145/160 | 90.63% | ±13°旋转、变暗、缩小、压缩 |
| 随机纹理遮嘴 | 130/160 | 132/160 | 82.50% | 随机尺寸、位置、角度和纹理 |
| 随机纹理遮眼 | 150/160 | 150/160 | 93.75% | 单眼遮挡，随机参数 |
| 模拟布料遮嘴 | 136/160 | 139/160 | 86.88% | 斜向纹理和颗粒，局部椭圆 |
| 模拟镜片遮眼 | 147/160 | 147/160 | 91.88% | 深色纹理，遮挡单眼 |
| 矩形遮嘴 | 135/160 | 135/160 | 84.38% | 纯色矩形 |
| 矩形遮右眼 | 151/160 | 151/160 | 94.38% | 纯色矩形 |
| FEI遮嘴 | 360/400 | 360/400 | 90.00% | 椭圆遮挡，两类真值 |
| FEI遮眼 | 382/400 | 382/400 | 95.50% | 椭圆遮挡，两类真值 |
| 短暂遮嘴 | 152/160 | 152/160 | 95.00% | 动作保持，静帧重放 |
| 遮嘴时换动作 | 135/160 | 135/160 | 84.38% | 同一人换动作，静帧重放 |
| 个人学习前 | 149/160 | 149/160 | 93.13% | 变暗和压缩后测试 |
| 个人学习后 | 156/160 | 156/160 | 97.50% | 同一照片原图登记 |

**低清与姿态**　沿用小脸旋转放大复查。遇到张嘴与惊讶的混淆时，同时检查下颌、唇距、口内灰度、眉部变化与局部轮廓。新闻照中张嘴答对 18/20，惊讶答对 14/15。组合干扰下总体为 145/160，其中皱眉 17/20、单眼眨眼 8/10。新闻照标签经过人工近似判断，样本量小。

### 严重遮嘴专项

**无参考**　保持 V10 的遮挡检测和五路局部复核。当中性和嘟嘴为前两名时，按眼距归一化人脸，在多种尺度下压低遮挡中心的梯度，比较鼻梁、脸颊和下颌周边纹理。缺少可见动作信息的单帧仍会误判。

**有参考**　个人校准只在单人模式生效。系统在内存中保留一张对齐的 160×208 灰度参考图。对有纹理的单独遮嘴，结合参考图和当前帧提取方向梯度差值、局部对比度及稠密光流。两侧小块允许四像素平移，降低轻微头动的影响。静息分数与其余六类动作分数分开估算，结合原模型判断。低纹理、参考失配或登记失败时使用无参考判断。参考图不写进个人档案，清除校准或关闭模型会释放。程序不会验证参考图和当前用户的身份，换人请重新校准。

**训练**　沿用原训练侧 IMPA、Yale 的 23 人、128 张照片。八种遮嘴变换共 1024 项。train_relative.py 复用 train_challenge.py 的缓存，按清单检查标签和训练划分，输出 models/relative.npz。运行时不需要样本库。分类器未用测试人物训练，但已按旧回归错例调整规则。

**配对测试**　用同一批 160 张原图生成不同的随机遮挡，记录 V10、V11 无参考、V11 有参考三列。关闭视频记忆，校准按人单独进行，没有用目标动作登记。每组有 30 张中性照与登记照同源，可能高估校准收益。排除这部分后剩下 130 张其他动作照片，输出仍可选七类。参数冻结后只以最后三个种子作复测。以下各行独立阅读，不能把重复变换当作新人物。

| 随机遮嘴组别 | V10 | V11 无参考 | V11 有参考 |
|---|---:|---:|---:|
| 原后三组，开发对照 | 379/480 · 78.96% | 395/480 · 82.29% | 437/480 · 91.04% |
| 原后三组，排除同源中性照 | 319/390 · 81.79% | 331/390 · 84.87% | 347/390 · 88.97% |
| 最后三组，冻结后复测 | 389/480 · 81.04% | 398/480 · 82.92% | 434/480 · 90.42% |
| 最后三组，排除同源中性照 | 327/390 · 83.85% | 335/390 · 85.90% | 344/390 · 88.21% |

V10 对照列来自上版存档。新增两批随机遮嘴由原 V10 在相同种子和样本上单独运行，结果见 results/v10/fresh_seeds.csv 和 results/v10/confirm_seeds.csv。复测脚本按种子、条件和文件名匹配对照列。

最后三组种子为 1009311、1378693、1907221。三组有参考分别答对 144、145、145 张。无参考识别和排除同源照片的结果仍未达 90%。有参考时微笑 81/90、皱眉 56/60、惊讶 77/90、张嘴 52/60、单眼眨眼 29/30、嘟嘴 49/60。参考中性照的合成遮挡版本为 90/90，须结合跨照片负对照解释。以上均为合成遮挡，未测试真实口罩和手部遮挡。

**中性负对照**　CK+ 每人按文件名选第一段序列的中性首帧登记。另取第二、三、四段的中性首帧合成遮挡。两张照片来自不同序列。第二、三段用于开发，第四段仅用于最终复测。原图登记失败时保留无参考预测。各组人物有重合，单独评估中性召回率。清单和下载地址见 examples/ck_rest_*.csv，不随包提供原始照片。第四段的 90 人中，无参考答对 83 人，有参考答对 81 人。校准会带来误改，未能在所有条件下提高成绩。复现时把清单中 query 列所列的文件放在 ck_final，与原始 reference 文件同目录。

**接入说明**　vision/relative.py 负责参考差分与轮廓复核。quality.contour_review 和 quality.relative_review 用于查看复核依据，分数均未校准为正确概率。调用方始终用 vision.reference.predict 获取最终动作，拒判仍需展示为无法判定。

**个人档案**　保留原有 16 维特征和按类别统计的均值。档案里缺少通用模型首选类别时跳过修正。新规则只在已登记至少三类、最近类别的标准化距离小于 0.75、比次近类别的距离小至少 0.85 且不到其 40% 时才允许较强修正。其余匹配沿用有限加分。测试用同一人的原图登记，再用变暗和压缩的副本评估，通用模型答对 149 张，应用个人档案后答对 156 张。这项模拟无法估计重新拍摄或跨天使用的收益。

**视频**　同一轨迹连续 3 帧稳定，分数至少 0.60、可见区域相似度至少 0.96 时，最多沿用 280 毫秒。进入或退出沿用阶段重置平滑状态，防止超时后继续受旧标签影响。静帧重放对照中，保持同一动作时沿用 151/160 次，其中有 2 次把原本正确的判断改错。切换到同一人其他动作时，沿用 0/160 次。遮挡期间不登记个人样本或生成新的动作事件。参考照片若遮挡、出框或曝光异常会提示重新选择。双眼闭合的合格帧可参与眨眼计时，七类分类仍然拒判。新增双侧闭合与嘴型联合检查。30 张双眼闭合对照中，V10 有 4 张被误认作其他动作，V11 全部拒判。

**运行速度**　同一段 72 帧视频预热 5 帧后，DirectML GPU 1 中位处理耗时 19.78 ms，CPU 为 65.36 ms，逐帧预测一致。不含解码和绘制，视频无逐帧真值。固定纹理遮嘴另取 45 张图片交替测试，去掉前 5 张后，无参考中位耗时 52.51 ms，使用参考照时 77.08 ms。三组光流并行计算。耗时不包含校准登记。

**适用范围**　固定图库和部分模拟干扰参与过开发或误差分析，结果用于回归检查。原图与个人学习模拟重复使用同一人物照片，个人学习只能说明对模拟亮度和压缩扰动的适应性。所有实验均未使用本机摄像头。

### 数据和复核

- [V11 实验报告](results/report.html) · [V10 存档](results/v10/report.html) · [最终复测](results/confirm_seeds.csv) · [中性负对照](results/rest_final.csv) · [V9 存档](results/v9/report.html) · [六组随机遮挡](results/extra_seeds.csv) · [遮挡处理耗时](results/texture_timing.json) · [V8 存档](results/v8/report.html) · [随机干扰明细](results/variable_rows.csv) · [纹理与低清明细](results/stress_rows.csv) · [组合干扰明细](results/combined_rows.csv) · [独显和 CPU 计时](results/v11_timing.json) · [V7 存档](results/v7/report.html) · [V6 存档](results/v6/report.html) · [跨库预测](results/ck_predictions.csv) · [固定回归](results/regression.json) · [静态遮挡明细](results/v7_rows.csv) · [短时遮挡](results/continuity_rows.csv) · [新图库与低清明细](results/holdout_rows.csv) · [初次测试统计](results/holdout_initial.json)
- [CK+ 来源与说明](https://github.com/spenceryee/CS229/blob/master/CK%2B/Readme.txt)　Lucey 等，The Extended Cohn-Kanade Dataset (CK+)，2010。按 [固定清单](examples/ck_protocol.csv) 取 123 人各一张按文件名排序最靠前的中性照和快乐 69 张、愤怒 45 张、惊讶 83 张。快乐近似微笑，愤怒近似皱眉。权重训练不读取 CK+，但 V7 至 V9 的开发都参考了该库表现。七类输出保留，三类没有真值时不计算召回率。
- [FEI Face Database](https://fei.edu.br/~cet/facedatabase.html)　使用手工对齐的两个压缩包，a 和 b 分别对应中性及微笑。清单见 [fei_protocol.csv](examples/fei_protocol.csv)。FEI 未参与权重训练，原图 V7 为 375/400，V8 与 V9 均为 378/400。两类椭圆遮挡按眼距、鼻尖与眼角确定，不依赖嘴宽。仅做研究，图像不随包分发。来源致谢 C. E. Thomaz 和 G. A. Giraldi，A new ranking method for Principal Components Analysis and its application to face image analysis，Image and Vision Computing，2010。
- [muxspace](https://github.com/muxspace/facial_expressions)　从该项目 surprise 标签里尝试获取 120 张新图，部分网络请求失败。从成功取得的样本中人工选出明显张嘴 20 张和近似惊讶 15 张，先固定 [辅助清单](examples/field_protocol.csv)，再运行推理。标签为单次目视近似判断，未经专家复核。与旧图库做了文件哈希去重，无法保证所有身份不重合。该组用于排查低清画面，不能视为新图库独立准确率。以上各库无法排除第三方预训练模型已见过部分图片。
- vision/robust.py 提供二次判别、遮挡分类器及短时记忆。quality 字段中的 hidden_regions 表示疑似被遮挡部位，partial 表示启动局部推理，continuity_ms 表示沿用清晰结果的时长，visible_similarity 表示可见区纹理相似度。geometry_review、aperture_review 和 normalized_sharpness 用于诊断。下游请始终先调用 predict，拒判时不要直接取最大分数。
- vision/temporal.py 以最近 5 帧的 20 维特征控制平滑，--ema 切换固定时间常数。vision/personal.py 按类别记录 16 维动作特征均值和样本数。vision/events.py 输出各轨迹已完成的事件，结束时用 finish_events() 获取剩余片段。charts.py 重建离线 HTML 和 SVG，event_chart.py 导出动作时间轴。

### V11 复现实验

本机使用下列路径。在另一台电脑上把 $py 和 $data 改为自己的路径。照片按 examples/samples.csv 的 file 列排放，CK+ 由有权使用的研究者按清单的 name 列放入 ck_final。重训属于可选项，会改写对应权重，建议在项目副本内操作。FEI 官方两个手工对齐压缩包按顺序另存为 fei1.zip 和 fei2.zip，新闻照按清单名称放进 challenge7 子目录，目录均在 $data 下。重建图表只需运行 10，无需训练或获取样本。下文 V5 的五折为历史结果。交叉验证时会禁用固定复核模型，避免在不同人物划分之间误用权重。

~~~powershell
$py = "..\..\work\venv\Scripts\python.exe"
$data = "..\..\work"
# 部分重训脚本需要 scikit-learn
& $py -m pip install "scikit-learn==1.10.0"
& $py train_visible.py --data $data
& $py temporal_lab.py train --data $data
& $py train_robust.py --data $data
& $py train_challenge.py --data $data
& $py train_occluded.py --check
& $py train_relative.py --data $data
# 评估与生成报告
& $py temporal_lab.py test --data $data
& $py validate_v6.py regression --data $data
& $py validate_v6.py cross --data "$data\ck_final"
& $py validate_v7.py continuity --data $data
& $py validate_v7.py holdout --data $data
& $py stress.py --data $data
& $py combined_check.py --data $data
& $py tests/perturbations.py $data --write
& $py tests/perturbations.py $data --extra --write
& $py tests/perturbations.py $data --fresh --write
& $py tests/perturbations.py $data --final --write
& $py tests/rest_pairs.py "$data\ck_final"
& $py tests/rest_pairs.py "$data\ck_final" --new
& $py tests/rest_pairs.py "$data\ck_final" --final
& $py tests/texture_timing.py $data
& $py timing.py "$data\single_face.mp4" --output results/v11_timing.json
& $py charts.py
~~~

### 其他功能

- **个人校准**　单人视频按 C 采集至少 15 个连续合格帧，R 重置。眼睛睁开、自然闭唇、放松眉毛。03 和 04 号脚本在按空格前可按 C。基准取中位数。个人模式比较眉头下压、眼裂开度、嘴宽与唇距等变化，对近似中性的结果进行有限修正。遮挡、明显转头或中断会打断采集。基准仅在会话内有效，长时间漏检或轨迹突变会清除。换人请按 R，避免沿用上一个人的基准。
- **曝光与姿态**　按亮度分位数拉伸暗图或低对比高亮图，必要时做局部直方图均衡。摄像头画面始终显示原图。用 14 个三维锚点和 solvePnP 估计转头、俯仰和歪头角度，使用逆旋转补偿关键点几何特征。角度以未镜像输入为准，使用近似内参，不能替代相机标定。
- **复合动作**　每个人保留一个七类主标签。附加标签来自独立的眼、眉和唇部强度规则，支持微笑与单眼眨眼同时出现。七条分类分数归一化，强度条彼此独立。强度来自动作代理量，不能解释为百分之多少的真实情绪。中性和其他动作互斥。
- **时间分析**　视频显示最近 10 秒的强度曲线、出现、保持、回落、持续时间和峰值。用迟滞阈值减少标签来回跳动。按 S 保存含侧栏的 analysis.png，--export 逐帧保存事件状态。质量不合格时中断事件，丢失轨迹后丢弃历史。
- **解释与拒识**　橙色点标出动作涉及的关键点，微笑箭头表示典型方向。依次将外观、网络输出、表情系数、动作特征四组输入替换为训练均值，显示对主类网络原始得分影响最大的一组。这个差值只解释当前帧分类网络，不含时序滤波与后处理。最高分低于 0.33、前两名差小于 0.045、双眼闭合或严重质量问题会触发无法判定。遮挡检查基于局部纹理和出框情况，可能漏判。
- **多人**　每张脸独立计算分数、强度和时间状态。按中心与尺寸进行短时匹配，快速交叉或遮挡时可能交换编号。多人模式不支持个人校准与引导测试。最大 6 人是软件配置上限，实际同框验证为两人。

### 怎样完成一轮测试

请单人正对镜头，避免逆光。随机顺序按固定种子生成。每轮先准备 2 秒，再保持 2 秒。测试隐藏预测，动作提示只用于计分。保持阶段至少取得 5 帧，超过半数的同一标签成为本轮答案，帧数不足、无多数、最终拒判或漏检均计错。按轮次统计，不能把相邻视频帧当成独立测试样本。

| 动作 | 接口标签 | 做法 |
|---|---|---|
| 中性 | neutral | 放松眉眼，自然合唇 |
| 微笑 | smile | 嘴角向两侧上扬 |
| 皱眉 | frown | 眉头向内、向下收紧 |
| 惊讶 | surprise | 抬眉睁大眼，嘴略张成圆形 |
| 张嘴 | open | 放松眉眼，张大嘴 |
| 单眼眨眼 | wink | 闭住一只眼，另一只眼睁开。这里识别单眼闭合姿势，不计瞬间眨眼次数 |
| 嘟嘴 | pout | 双唇收拢前伸，做亲吻口型 |

每轮结束自动更新 runs/时间戳/ 中的 **各类成绩.csv**、score.json（含混淆矩阵和 complete 完成标志）、samples.csv（逐帧分数和质量标志）和 quality.csv（姿态、附加标签、校准与拒识原因）。测试脚本默认不保存人脸图像和视频。中途退出请检查 complete。取得参与者同意后再采集或分享数据。

每类 10 轮中，9 轮正确即为 90% 召回率。若希望以 5 个百分点为单位，运行下方每类 20 轮的命令。建议多名未参与调试的人分别测试，先完成正常光验证，再分别记录弱光、眼镜和转头情况。分开记录不同条件的结果，调参后另找参与者复测。

~~~powershell
.\start.cmd --camera 0 --test --repeats 20
.\start.cmd --camera 1 --enhance
.\start.cmd --image "D:\demo\group.jpg" --faces 4
.\start.cmd --video "D:\demo\clip.mp4" --reference "D:\demo\rest.jpg" --export
.\start.cmd --image "D:\demo\face.jpg" --draw mesh
.\start.cmd --video "D:\demo\input.mp4" --headless --export --full --save-video
~~~

--no-adaptive、--no-pose、--no-reject 分别关闭自动曝光、姿态几何补偿和附加拒识。--calibrate 使用视频开头校准，--reference 可直接提供自然表情照片，两者互斥。--enhance 在低照度下对定位图像的亮度通道做 CLAHE。--tau 75 控制平滑时间常数，设为 0 可关闭附加平滑和神经门控。--export 输出 frames.jsonl、events.csv 和 events.html，--full 附加全部关键点，--save-video 写入无音频的 overlay.mp4。--output 指定保存目录。--headless 不显示窗口。

## V5 基线实验存档

[逐类成绩表](results/七类识别成绩.csv) · [五折详情](results/scene_cv.json) · [五折预测](results/scene_cv.csv) · [分阶段对比](results/ablation.csv) · [条件测试](results/conditions.json) · [流程验证](results/scenarios.json)

| 测试 | 正确数 | 总体准确率 | 覆盖率 | 已给出标签中的正确率 |
|---|---:|---:|---:|---:|
| 按人物分组五折 | 273/288 | 94.79% | 100% | 94.79% |
| 固定原图回归 | 152/160 | 95.00% | 98.12% | 96.82% |
| 模拟弱光 | 151/160 | 94.38% | 99.38% | 94.97% |
| 模拟提亮 | 151/160 | 94.38% | 100% | 94.38% |
| 平面旋转 22° | 147/160 | 91.88% | 99.38% | 92.45% |

每张原图只计一次，拒判和漏检计错。七类主标签的五折精确率、召回率和 F1 均超过 90%。旧版本五折为 265/288。V5 在每折用训练侧人物单独拟合网络、口型复核器和头姿模板。五折成绩用于比较设计，样本数量较少，尤其是单眼眨眼只有 15 张正例。两套测试有重叠，均非独立盲测。尚未使用本机摄像头。

### 如何理解校准收益

[个人校准对比表](results/个人校准对比.csv) · [逐图配对明细](results/calibration_pairs.csv) · [按人物五折配对](results/paired_cv.csv)

- 固定回归的 30 张自然表情图只用于注册，其他 130 张动作图逐一对比，校准失败的 2 人也在分母中。模拟暗图且关闭曝光补偿、姿态修正和附加拒识时，正确数由 110 增至 118，改对 8 张，没有新增错误。在默认配置下，原图从 123 增至 124，模拟弱光和提亮各从 121 增至 122，旋转条件下仍为 118，其中改对和改错各 1 张。
- 五折中 53 人有 46 人通过静态校准，仍在全部 235 张非中性动作照上计分。原图正确数由 223 增至 224。冻结规则后另测伽马 1.8 与 JPEG 质量 65 的合成压力条件，正确数由 213 增至 215。两种条件均无新增错误。使用的是相同人物的衍生照片。
- 配对实验只评估六个非中性动作。注册与评估照片分离。按人物成组进行一万次有放回抽样，表内的区间只反映这批人的变动范围，未覆盖调参偏差。未见显著差别的条件不宜声称稳定提升。中性检查另见 results/rest_controls.csv，已去掉与常规图重复的 6 条。其余 44 条记录的主标签在校准前后均保持一致，不能当成中性准确率。
- results/ablation.json 和 ablation_rows.csv 记录各阶段。base_ 使用 V5 分类器，关闭曝光、姿态补偿和附加拒识。A 是固定规则，B 是融合模型含局部复核，C 增加校准，D 再加曝光与姿态补偿，E 加分数平滑，F 加拒识。前四组评暗图，E 与 F 将原图、旋转、暗图组成间隔 40 ms 的模拟序列，仅计最后一帧。D、E、F 均答对 122/130。
- examples/conditions.csv 有 50 条 Yale 光照及眼镜条件记录，6 条与常规照片哈希相同。全部检出，48 条产生标签。只测检出与稳定性，不作为新增独立七类准确率。两个不同人物照片拼接成的 8 帧序列保持独立编号。既有照片缺少完整的复合标签真值，复合动作只做流程与逻辑验证。
- V4 历史指标与预测保存在 results/v4/。更早的基础分类器复现材料包括 first_pass.json、summary.json、predictions.csv、cv.json、cv.csv 和 timing.json。首次 144/160，利用错例调整后基础模型为 152/160。新版启用质量拒识，成绩请使用上述新版文件。各类精确率、召回率、F1 及混淆矩阵均在 JSON 内。矩阵按行表示真值，列表示预测。
- 训练标签由拍摄任务和目视筛选得到，可能与实际表情不同。单眼眨眼主测试只来自 Yale，类别与来源有关。不能排除预训练模型见过公开图像。

## 供算法、前端和后端接入

~~~python
import cv2
from vision import SceneVision, draw_face
from vision.reference import predict

frame = cv2.imread("examples/astronaut.png")
with SceneVision(video=False) as engine:
    result = engine.process(frame, 0)
    label = predict(result)
    overlay = draw_face(frame, result, "contour")
    payload = {"prediction": label, **result.to_dict(points=True, raw=True)}
~~~

- 每条视频流复用一个 SceneVision(video=True)。传入 uint8 BGR 画面与严格递增的毫秒时间戳，也可省略时间使用单调时钟。独立照片使用 video=False。仅提取关键点时使用 FaceVision(fusion=False)。
- vision/scene.py 对外提供 process_all，返回按轨迹编号排列的 FrameResult 列表。无人脸时返回一个 detected=False 的占位结果。单人 process 返回第一项。quality 中的 track_id、tags、intensity、pose、ongoing、ended、logit_delta、rejection 分别为编号、标签、强度、姿态、当前事件、结束事件、特征贡献与拒识原因。字段在无脸或拒识时可能为空或缺失，先检查 detected 和 predict。命令行多人 JSON 使用 faces 数组，无人脸时为空数组。
- vision/review.py 用眼距归一化的 64 和 80 像素口部窗口提取方向梯度直方图（HOG），通过三个岭回归器辅助区分中性与嘟嘴、惊讶与张嘴。它也将个人基准与当前眼、眉、嘴的相对变化转换为有上限的分数修正。quality 内的 mouth_review、before_calibration 和 calibration_shift 分别记录局部模型输出、校准前候选标签和校准偏移。候选标签尚未经过拒识和时间滤波。
- vision/adaptive.py 实现光照、姿态、校准、强度、归因及拒识。vision/sequence.py 记录动作历史。vision/dashboard.py 绘制分析侧栏。vision/core.py 封装 MediaPipe、图像缩放、静态图漏检补边重试、质量检测与时间平滑。landmarks 为 478×3，x、y 分别乘原图宽高，z 表示相对深度。blendshapes 为 52 个系数。raw_landmarks 和 raw_blendshapes 保留原始值。视频漏检、尺寸变化或长间隔会重置外部滤波。
- vision/signals.py 计算眼裂开度、左右眼差异、眉毛与唇部相对距离等 24 项特征。vision/fusion.py 利用五点对齐、双尺度与镜像，合并 512 维外观特征、7 项网络输出、52 项系数和 24 项辅助特征。12 个小型神经网络取平均，再用眉眼与开口程度校正。训练时另设闭眼干扰类。请调用 predict 处理 no_face 和 uncertain，勿直接对 action_scores 取最大值。
- vision/sources.py 处理文件和视频流。vision/draw.py 提供 draw_face 和带中文侧栏的 preview。vision/trials.py 控制测试顺序与结果存储。quality.flags 提示亮度、模糊、角度和裁切问题，不据此剔除错例。
- vision/device.py 自动查找 NVIDIA 显卡，以 DirectML 加速外观网络。MediaPipe 仍用 CPU。可设置环境变量 FACEVISION_DEVICE 为 cpu、opencv 或 DirectML 设备编号。训练使用本机的 RTX 5060 Laptop 与 PyTorch CUDA。实测同一段 72 帧视频，两种后端逐帧分类一致。预热 5 帧后单帧处理耗时中位数由 OpenCV CPU 的 83.51 ms 降至 DirectML 的 26.34 ms，不含读取、绘制和写盘。

## 复测与训练

在项目目录打开 PowerShell。本机缓存位于项目以外的工作目录，压缩包不含在线样本。换机先运行 01，再将 $py 改为 ".\.venv\Scripts\python.exe"，将 $data 改为 ".\samples"。新电脑首次运行样本测试和提取脚本时分别加 --download，程序按 [清单](examples/samples.csv) 获取公开图片并校验 SHA-256。网络资源可能失效。请遵守相应来源的使用条件。

~~~powershell
$py = "..\..\work\venv\Scripts\python.exe"
$data = "..\..\work"
& $py -m unittest discover -s tests -v
& $py experiments.py --data $data --output runs\ablation
& $py conditions.py --data $data --output runs\conditions
& $py scenario_checks.py --data $data --output runs\scenarios
& $py evaluate.py --data $data --output runs\base
& $py timing.py "$data\single_face.mp4"
~~~

可选重训需要另一个装有 PyTorch 的 Python 环境。以下为本机路径，换机请设置为自己的解释器。训练数据共 556 张，553 张可提取特征。对 IMPA、Yale、Wikimedia 的训练照片添加镜像与亮度变化，共得 875 组输入。原图与增强图共享样本权重，训练中做类别平衡。训练结果如需接入，请将生成的 candidate.npz 放到 models/seven.npz，把 candidate_mouth.npz 放到 models/mouth.npz。交叉验证池包括固定测试照片，仅供分折训练，不能直接发布。

~~~powershell
$trainer = "D:\ComfyUI_windows_portable\python_embeded\python.exe"
& $py extract.py --data $data --out features.npz
& $trainer train.py features.npz --out candidate.npz
& $py train_review.py --data $data --out candidate_mouth.npz
& $py extract.py --data $data --cv --out pool.npz
& $py cross_validate.py pool.npz --trainer $trainer --data $data --scene --paired --output runs\cv
~~~

train_review.py 只用训练侧 82 张相关照片拟合局部口型权重。--paired 会在五折中额外测试校准及伽马 1.8 变换加 JPEG 质量 65 的压缩场景。可运行 summarize_results.py 复核随包 results 下的汇总并重建两张中文成绩表。evaluate.py 单独评估早期基础分类器，对比 V5 使用 experiments.py 和 cross_validate.py --scene。

固定划分中 IMPA 的 1–18 号与 Yale 的 1–5 号参加训练，其余用于回归。五折按两个图库各自的人物编号减一后对 5 取余，轮流排除一组人物及其全部增强图。每折重新训练，其他辅助训练集保持不变。图像哈希和来源人物标识用于查重，不能完全排除跨图库的同人照片。随机种子固定，环境与浮点精度差异仍可能改变结果。

## 数据、模型与致谢

- [IMPA-FACE3D](https://app.visgraf.impa.br/database/faces/about/) 的 38 人公开缩略图来自[图库](https://app.visgraf.impa.br/database/faces/pictures/)。编号 00、01、04、03、07、09、08 分别对应中性、微笑、皱眉、惊讶、张嘴、嘟嘴和闭眼干扰。原拍摄任务是动作的近似标签，愤怒不一定伴随明显皱眉。
- [Yale Face Database](https://github.com/rejupillai/yalefaces/tree/main/dataset/yalefacedb) 使用 15 人的 normal、happy、surprised、wink、sleepy。仅用于研究，不随包分发照片。致谢 Yale Face Database。P. Belhumeur, J. Hespanha, D. Kriegman, “Eigenfaces vs. Fisherfaces: Recognition Using Class Specific Linear Projection,” IEEE Transactions on Pattern Analysis and Machine Intelligence, July 1997, pp. 711–720.
- [muxspace](https://github.com/muxspace/facial_expressions) 由助手目视筛选可见动作，未经独立专家复核。另从 [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:People_winking) 补充 10 张单眼眨眼训练图。各文件适用原作者授权。
- [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python) 使用 [float16 第 1 版](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)。模型校验值见 vision/core.py。
- [OpenCV Zoo](https://huggingface.co/opencv/facial_expression_recognition) 的 fer.onnx 按 [Apache 2.0](models/OPENCV_LICENSE.txt) 随包提供。项目将批量改为 4，移除图输入中重复声明的权重和旧形状元数据，新增 481 层输出，保留原预训练权重。原始文件 SHA-256 为 4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9。
- [NASA / scikit-image 示例图](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) 用于展示。[Py-Feat 单人视频](https://github.com/cosanlab/py-feat/blob/4ebb4ecade769d02e962d18c5e6704f01045d931/feat/tests/data/single_face.mp4) 用于测速，另存为 single_face.mp4 后可用 timing.py 复测。
