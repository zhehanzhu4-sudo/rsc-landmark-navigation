# 视角、遮挡与新证据如何影响地标记忆

计算神经科学课程小组项目 · RSC Landmark Navigation

22组 · 陈锦怡 · 梁昱彤 · 姚汶杏 · 朱哲翰

观察者转身后，怎样把同一个地标放回地图上的正确位置？看不见它时，记忆能保持多久？如果地标悄悄移动，旧记忆会帮助还是妨碍更新？

我们在二维五地标环境中，以压后皮层（retrosplenial cortex，RSC）对视觉地标和空间参照系的整合为研究动机，用单帧神经网络和门控循环单元（GRU）分别测试定位、保持和更新。**朝向信息改善了定位，GRU 有助于在遮挡时保持位置，但在地标移位后，直接保留最近一次观测比 GRU 更准确。**

[实验报告《地标位置的编码、保持与更新》](RSC_protocol_report.pdf) · [主实验汇总](results_fov5/summary.csv) · [配对差值与区间](results_fov5/strict_protocol/paired_effects.csv)

![原地旋转的定位与离散度、持续遮挡误差、移位后再遮挡误差](results_fov5/experiments.png)

## 从行为表现到记忆机制

五地标实验中，GRU 能在遮挡时保持位置，却可能在地标移动后沿用旧位置。为解释这一现象，我们进一步检查隐藏状态，并在八地标环境中区分两种情况：一次观测出错，或地标真的移动了。

| 研究层次 | 检验方法 | 结果入口 |
| --- | --- | --- |
| 五地标行为 | 在同一批场景比较含朝向与去朝向的 MLP、GRU 和保存最近观测的基线 | [三个主实验](results_fov5/experiments.png) |
| 五地标机制 | 解码隐藏状态，干预循环记忆，移除位姿输入，区分能读出什么与哪些信息影响预测 | [机制说明](新增内容说明.md) · [表征](results_fov5/representation_analysis/) · [位姿消融](results_fov5/pose_ablation/) |
| 八地标扩展 | 用运动 GRU 估计位姿，分别学习地标作为参照的可靠性和位置更新门 | [五项实验与结果](rsc_v2/README.md) |

八地标模型在最后一次观测出错时比最近五次均值更稳健（误差 0.0355 和 0.1696）。但如果同样的观测来自真实移位，模型仍偏向旧位置（误差 0.8055）。仅凭这段观测无法区分两种情况。两套任务的输入和测试条件不同，误差只在各自协议内比较。模型检验的是空间记忆的计算假设，不能据此推断真实 RSC 神经元采用了相同机制。

## 快速复现

使用合成数据，无需下载外部数据集。以下命令从包含本文件和 `run_protocol.py` 的项目根目录运行。复现会改写 `results_fov5/` 内的实验输出。建议在独立解压副本或新克隆中操作，保留初始结果用于对照。

### 1. 配置环境

已验证的环境为 Linux x86-64、Python 3.11.18、NumPy 1.24.3、Matplotlib 3.7.5、PyTorch 2.4.1+cpu。使用 CPU 即可。建议单独建立 Python 3.11 环境。已安装其他 Python 版本时可保留原环境。

Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux 或 macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

在 Linux x86-64 或 Windows x64 上使用 CPU 时，可先装 PyTorch 官方 CPU 版。macOS 可跳过这一步，直接用下一组命令安装依赖。

```bash
python -m pip install "torch==2.4.1" --index-url https://download.pytorch.org/whl/cpu
```

然后安装项目依赖，检查解释器和包版本。

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import sys,numpy,matplotlib,torch; print(sys.version); print(numpy.__version__,matplotlib.__version__,torch.__version__)"
```

若 PowerShell 不允许激活虚拟环境，可把后续命令开头的 `python` 换成 `.\.venv\Scripts\python.exe`。若找不到 NumPy 1.24.3 的安装包，先用 `python --version` 确认当前环境为 Python 3.11，再检查包源。

### 2. 检查已有结果

运行 `python verify_all.py` 可一次检查两套实验。成功时最后一行显示 `All 7 checks passed.`。若有报错，可按下面的顺序逐项检查。

```bash
python environment.py
python verify_results.py
python check_submission.py
python verify_strict.py
python verify_representation.py
python verify_pose_ablation.py
python -B rsc_v2/verify.py
```

第一条检查视野、几何变换、遮挡和配对场景。第二条用九个逐试次 NPZ 文件复算主实验均值与种子间标准差。这两项只需 NumPy。

第三条 `python check_submission.py` 可进一步检查默认配置、权重文件结构、训练日志、总表与分表的一致性，并从逐试次数据复算 768 行分种子结果、256 行证据汇总和 16 行首次达标统计。该命令只读取已有文件。后四条分别检查严格协议、隐藏状态分析、位姿消融与八地标模型。

### 3. 重跑五地标实验与机制分析

```bash
python run_protocol.py
```

脚本先运行三项行为实验和严格协议，再运行 `representation_analysis.py` 和 `pose_ablation.py`，最后运行四个校验脚本。保留 `results_fov5/seed_*/models.pt` 和 `results_fov5/pose_ablation/models_*.pt` 中种子 7、19、43 的权重。任一步失败都会中止。成功时输出包含以下内容。

```text
experiment1_rotation: verified 26 aggregate rows and 512 trials per seed.
experiment2_occlusion: verified 824 aggregate rows and 512 trials per seed.
experiment3_update: verified 620 aggregate rows and 512 trials per seed.
Verified cue curves, held-out event counts, censoring, landmark groups and independent sequential replay.
```

以上流程会重新生成三项实验、扩展结果及相关图表。它不会重新训练、生成静态演示或重排 PDF。严格协议使用固定目录、测试样本数和种子。请保持默认参数，避免将小样本或不同视野的结果混入正式输出。

### 4. 重跑八地标扩展

在根目录运行，保留五地标权重作为对照。完整评估和快速测试分别写入新目录，重复运行时请更换输出路径。

```bash
python -B rsc_v2/run.py --quick --out rsc_v2/replay/quick
python -B rsc_v2/run.py --out rsc_v2/replay/full
python -B rsc_v2/verify.py --out rsc_v2/replay/full
```

### 5. 可选的从头训练

下方训练五地标主模型。需要重新训练位姿消融模型时，在运行 `run_protocol.py` 前另执行 `python pose_ablation.py --train`。八地标训练见[扩展说明](rsc_v2/README.md)。

在另一份项目副本内运行。第一条命令将覆盖随附权重和训练日志。

```bash
python train.py
python run_protocol.py
```

在已验证环境中，从头训练和随附权重复现均通过完整校验。重训时浮点数可能有微小差异，尤其是误差刚好接近 0.15 的个别试次。比较结果时请同时查看连续误差和阈值达标率。

若只想快速验证训练接口，下面三条命令会另建小样本目录。该配置只含一个种子，种子间标准差为 NaN。请勿用它替换正式结果。

```bash
python train.py --out smoke_results --seeds 7 --n-train 16 --n-val 8 --frame-epochs 1 --memory-epochs 1
python evaluate.py --out smoke_results --seeds 7 --n-test 16
python verify_results.py --out smoke_results
```

## 模型和神经科学问题

RSC 的动物研究提示，视觉地标能为定位提供参照，身体与环境参照系的信息也能在该脑区联合表征。我们把这一问题简化为从相对自身的观测估计地标的环境坐标。模拟直接给出自身位姿和地标身份，没有拟合真实神经记录，也没有学习自主寻路策略。

| 环节 | 计算实现 | 用于检验 |
|---|---|---|
| 观测 | 五地标、水平视野 ±60°。每轴高斯噪声标准差 0.04。不可见时身体坐标和可见标记清零 | 同一地标在不同视角和遮挡条件下的观测变化 |
| 单帧编码 | 输入为身体坐标、朝向余弦与正弦、可见标记、自身环境坐标。MLP 结构 7→64→64→2，两个隐藏层用 Tanh | 朝向能否帮助把身体坐标转换为环境坐标 |
| 朝向消融 | 将两个朝向输入置零，保留其余输入和网络结构，独立训练 | 对照朝向线索的贡献 |
| 循环记忆 | GRU 输入为可见时的单帧预测及可见标记，共 3 维。遮挡时输入全零。每个地标单独保存 48 维隐藏状态，共享权重，线性输出二维坐标 | 历史信息如何支持保持与更新 |
| 对照和探针 | 解析几何、最后可见坐标 hold、固定第 6 帧 GRU 输出 frozen、在另一批 768 条轨迹上拟合的线性探针 | 区分位置保持、证据更新和隐藏状态可解码性 |

解析基准将身体坐标按观察者朝向旋转后加上自身环境位置。真实地标坐标用于生成场景、监督和评分。训练阶段以可监督位置上的坐标均方误差选择模型，测试阶段固定全部权重，仅更新循环状态。

## 实验设计与结果

默认训练和验证集分别有 1,024 和 384 条 32 帧轨迹，数据种子 101、202。每个初始化下，两个单帧模型各训练 18 轮，GRU 训练 25 轮，使用 Adam 和最低验证误差的权重。三个实验的测试种子依次为 303、304、305。每条件 512 条轨迹，初始化种子 7、19、43 共享同一批场景。

下表给出随项目保存的结果。位置误差为预测与真值间的欧氏距离，单位为模拟环境坐标。越小表示定位越准确。

### 实验一 · 有朝向信息时，位置更准吗？

| 模型 | 原地旋转误差 | 原地离散度 | 边走边转误差 | 移动离散度 |
|---|---:|---:|---:|---:|
| 含朝向 MLP | 0.089 | 0.063 | 0.157 | 0.110 |
| 去朝向 MLP | 1.325 | 0.052 | 1.187 | 0.243 |
| 解析变换 | 0.050 | 0.048 | 0.050 | 0.048 |

含朝向模型定位更准，原地旋转的跨视角离散度却略高。离散度衡量预测点偏离自身均值的程度，即使始终预测在错误位置，也能得到低离散度。[实验图](results_fov5/experiment1_rotation/rotation.png)

### 实验二 · 看不见地标时，还能保持多久？

前 6 帧观察静止地标，随后持续可见或遮挡 5、10、26 帧。

| 时点 | 单帧 | 最近观察 | GRU | 独立线性探针 |
|---|---:|---:|---:|---:|
| 长遮挡第 10 帧 | 1.074 | 0.090 | 0.056 | 0.037 |
| 持续缺失第 26 帧 | 0.820 | 0.090 | 0.086 | 0.049 |

GRU 在长遮挡第 10 帧比最近观察误差低 0.034，至持续缺失第 26 帧，两者表现接近。线性探针显示隐藏状态仍携带可读出的位置线索。[遮挡图](results_fov5/experiment2_occlusion/occlusion.png) · [探针图](results_fov5/probe.png)

### 实验三 · 新位置能否取代旧记忆？

先观察旧位置 A 六帧，遮挡四帧。移位组在遮挡期移到 B，静止组保持 A。第 11 帧起提供连续的新观测，随后再次遮挡八帧。下表为移位组获得五次新观测后的结果。

| 模型 | 再遮挡八帧平均误差 | 保持达标率 |
|---|---:|---:|
| 单帧 | 0.988 | 0.00% |
| 最近观察 | 0.107 | 79.23% |
| 冻结 A 的读出值 | 0.864 | 0.00% |
| 可更新 GRU | 0.357 | 2.47% |

GRU 能修正旧估计，但不及直接保存最近的可见坐标。同样五次观察后，静止组 GRU 保持达标率为 93.75%。移位组即使获得 32 次观察，GRU 可见达标率为 55.79%，保持达标率为 27.34%，仍低于预设的 80% 群体门槛。

![扩展 1–32 次观察后的定位误差和保持达标率](results_fov5/strict_protocol/cue_sweep.png)

- **可见达标**要求最近三次可见误差都小于 0.15，前两次因证据不足记为未达标。
- **保持达标**要求随后的八个空白帧误差都小于 0.15。首次达标后可能再次失效。表中 `>32` 表示在观察范围内未达到相关标准。
- **解释限制**包括最长 50 帧的外推，以及训练中移位后重新见到目标的轨迹通道仅 116 条。要判定训练分布是否导致更新困难，还需要单独操纵移位比例。

### 如何读统计表

主实验先在每种初始化内对轨迹取均值，再对三个种子等权平均。标准差按三个种子均值计算。配对区间先把相同轨迹的三个模型差值取平均，再以种子 728 重抽 512 条轨迹 4,000 次，取 2.5% 和 97.5% 分位数。区间反映场景抽样差异。三个初始化与 512 个场景形成的 1,536 个组合共享场景，不能当成 1,536 个独立样本。

## 文件索引

| 文件或目录 | 作用 |
|---|---|
| `environment.py`、`train.py` | 生成场景、校验几何、定义及训练网络 |
| `experiment_tools.py`、`overview.py` | 权重加载、推理、统计及综合图 |
| `experiment1_rotation.py`、`experiment2_occlusion.py`、`experiment3_update.py` | 三项独立实验入口 |
| `evaluate.py`、`strict_protocol.py` | 主实验汇总、扩展扫描、分组分析、配对比较 |
| `verify_results.py`、`verify_strict.py` | 核对逐试次统计、达标判据、分组和序列重放 |
| `run_protocol.py` | 从三组权重完整复现的推荐入口 |
| `demo.py`、`protocol_report.py`、`build_report.py` | 交互演示和五地标实验的两种报告排版脚本 |
| `results_fov5/seed_*/` | 权重 models.pt 和训练日志 training.csv |
| `results_fov5/experiment*/` | 每个实验的配置 run.json、分种子表、汇总表、逐试次 NPZ 和图 |
| `results_fov5/strict_protocol/` | 证据扫描、首次达标、配对差值、分地标、分视角、示例预测与协议配置 |

主实验的 `trial_curve` 使用从 1 开始的绝对帧号，遮挡和重现曲线各自从 1 计数，非时序指标多用 0。示例预测中的地标 ID 为 1–5，原始 cue 数组中为 0–4。

## 演示和报告

```bash
python demo.py --out demo_check
python demo.py --interactive
```

静态模式生成示意图和逐帧 CSV。交互模式需要本地图形界面，W/S 前后移动，A/D 侧移，左右方向键旋转，R 复位，Esc 关闭。

[八页实验报告](RSC_protocol_report.pdf) 汇总了五地标实验、记忆机制分析和八地标实验。

以下命令仅生成五地标实验的报告，输出为 `rebuilt_report.pdf`。运行时需要 ReportLab 和支持中文的 TrueType 字体，请将示例中的两个字体文件名替换为本机路径。

```bash
python -m pip install reportlab
python protocol_report.py --font "regular.ttf" --bold-font "bold.ttf" --pdf rebuilt_report.pdf
```

## 参考文献

1. Fischer LF, Mojica Soto-Albors R, Buck F, Harnett MT. Representation of visual landmarks in retrosplenial cortex. *eLife*. 2020;9:e51458. [DOI](https://doi.org/10.7554/eLife.51458)
2. Alexander AS, Nitz DA. Retrosplenial cortex maps the conjunction of internal and external spaces. *Nature Neuroscience*. 2015;18:1143–1151. [DOI](https://doi.org/10.1038/nn.4058)
