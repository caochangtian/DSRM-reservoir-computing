# 基于三维忆阻器阵列的自适应储备池计算

[English](README.md) · [查看结果](verification/figures/) · [复现方法](REPRODUCIBILITY.md)

论文 **Unifying Reconfigurability and Self-Rectification in 3D Charge-Trap Memristor Arrays for Adaptive Reservoir Computing** 的配套代码与数据。

## 复现结果

使用 Python 3.12，在仓库根目录运行

```bash
python -m pip install -r requirements.txt
python reproduce.py all
```

程序使用 18 组训练权重评估手势识别和人体活动识别模型，对四条实测脉冲波形积分，并将 CSV 表格和 SVG 图保存到 `outputs/all/`。安装依赖后可在 CPU 上离线运行。

| 论文图号 | 复现内容 | 数据 |
|---|---|---|
| 图 5d、e 和图 S32、S34 | 分类准确率、混淆矩阵和活跃器件数 | [表 S3](verification/figures/S3_accuracy.csv) |
| 图 5f 和图 S33 | 单脉冲能量和推理能耗 | [表 S4](verification/figures/S4_inference.csv) |
| 图 5g | 权重写入能耗 | [表 S5](verification/figures/S5_programming.csv) |
| 图 5h、i 和图 S35、S36 | 阵列容量、面积和准确率加权能量–面积效率 | [表 S6](verification/figures/S6_architectures.csv) |

[训练、交叉验证与补充说明 S6–S9](REPRODUCIBILITY.md) · [数据来源](DATA_SOURCES.md) · [数据集许可](THIRD_PARTY_NOTICES.md)
