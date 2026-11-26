# DSRM储备池计算复现包

[English](README.md) | 简体中文

本仓库配套论文 **Dual-mode self-rectifying memristive 3D array for adaptive edge intelligence**，用于复现图5、补充说明5–6及补充表2中的石头剪刀布图像识别（RPS）与人体活动识别（HAR）结果。

每个任务包括储备池计算（RC）、单层感知机（SLP）及维度匹配的无储备池对照，共六组配置。仓库提供代码、器件实测输入、处理后的数据、18个模型检查点，以及训练、交叉验证和器件波动评估的核验记录。

## 环境与快速开始

已验证的环境：Python 3.12.14、NumPy 2.3.5、Pillow 13.0.0、openpyxl 3.1.5，使用CPU和两个BLAS线程。使用附带输入运行时不需要GPU、网络、私有Python模块或本地绝对路径；依赖库需预先安装。

在Python 3.12环境中，进入仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python reproduce.py verify --output verification/checkpoints
```

该命令使用附带的18个检查点重新计算预测，并对每个种子执行100次器件波动抽样。计算结果会与存档数值比较，不一致时报告错误；程序不会利用参考准确率构造预测结果。

## 从头训练

```bash
python reproduce.py train --output verification/retrained
```

按照论文所用的正则化参数重新完成18次最终训练，每次100个epoch，然后评估基准结果及器件波动。已执行的核验在验证环境中完全复现了保存的权重、映射权重、归一化均值和尺度。

可用 `--models RPS_RC HAR_RC` 只运行指定模型；`--no-variability` 可跳过器件波动评估。

## 重复超参数选择

```bash
python reproduce.py cv --output verification/cross_validation
```

共运行六组模型 × 五折 × 四个正则化参数，即120次拟合，包括432维RPS及72维HAR的确定性对照。选择过程只使用官方训练集：RPS先划分原始图像，再做数据增强；HAR各折的受试者互不重叠。特征、阈值和归一化参数均在各折训练子集中确定。

参数先按映射后平均macro-F1选择，再比较平均准确率，仍相同时优先较小的正则化参数。官方测试集不参与超参数选择。最终使用完整官方训练集及三个种子（20261102、20261103、20261104）训练。

## 从官方原始数据重建输入

```bash
python prepare.py --download
```

也可指定已有的官方压缩包：

```bash
python prepare.py --rps-dir /path/to/rps_archives --har-archive /path/to/official_uci_har.zip
```

重建结果写入 `verification/prepared_from_raw`，并与仓库附带输入逐元素比较。已执行的重建完全匹配RPS二值像素、标签和划分，以及HAR信号值、标签和受试者信息。核验通过后，如需用重建数据训练，可将生成的四个数组文件复制到 `data/prepared/`。

**RPS预处理：**以前景条件 `1−L/255 > 0.12` 确定边界，方形边界扩展为前景跨度的1.12倍并向上取整；训练增强前先按高宽比36:24中心裁剪。训练数据包括原图和四种旋转、缩放、平移视图，图像种子为730000加清单索引；使用LANCZOS缩放，二值化阈值为0.15。测试图像不做增强。不重叠的1×4和4×1编码共形成432个特征。

**HAR预处理：**每个窗口含六通道、128个采样点；步长为1、4、8并包含全部相位；Q30/Q70阈值由训练数据确定。四位编码通过两个实测时间分支（θ = 200/300 ms）并均值池化为72个特征。维度匹配对照将编码转换为无符号整数并除以15，把确定性的36维特征复制到相同的两个分支槽位，总读出维度同为72。RPS对照使用相同的两个几何编码分支及432个除以15的编码特征，不做池化。

## 器件映射与波动评估

所有有符号权重均用正、负NVM电导分别做最近邻映射；偏置由数字运算实现。基准评估使用平均器件响应和平均电导。

波动评估对各槽位和样本独立抽取实测储备池响应重复记录，对各NVM单元独立抽取实测循环；单次抽样内NVM状态对不同评估样本保持不变。模型及映射索引固定，对照组只引入NVM波动。

## 数值图与输出

```bash
python make_figures.py --results verification/checkpoints/results.json
```

该命令生成准确率、器件数量和混淆矩阵的SVG子图，以及指标CSV。复现的是图5的数值内容，手工组合的示意图排版不在生成范围内。器件计数不包括数字处理、池化、偏置、外围电路和布线，详见 `reference/resources.json`。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/` | 特征、优化器、器件映射及预处理实现 |
| `data/device/` | 器件实测响应及NVM电导输入 |
| `data/prepared/` | 论文采用的处理后输入 |
| `data/manifests/` | 图像顺序及五折划分 |
| `models/` | 18个最终检查点 |
| `reference/` | 参考数值、资源计数及源文件哈希 |
| `verification/` | 已执行核验的记录 |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | 英文复现核验说明及结果汇总 |
| [DATA_SOURCES.md](DATA_SOURCES.md) | 数据来源 |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 第三方数据署名与许可 |
| [SHA256SUMS.json](SHA256SUMS.json) | 文件完整性校验清单 |

## 核验范围

已完成官方数据重建、18次最终训练、120次交叉验证、各模型每种子100次波动评估，以及新目录中的独立检查点复现。详细记录与结果见英文核验说明。

本仓库覆盖RPS/HAR应用仿真。器件制备、实验数据采集、第一性原理计算、XPS/UPS分析及阵列读裕量计算不在本仓库范围内。已验证环境之外的跨平台运行尚未测试。

第三方数据保留各自许可，详见上方数据来源与许可说明。未附带第三方原始数据压缩包，可通过 `prepare.py` 从官方来源获取。
