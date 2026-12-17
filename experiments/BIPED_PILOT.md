# EDMFF：可训练的弱边缘细节分支（云端 CPU 预实验）

本分支不对应已发表的权重。公开仓库历史、发布页和公开搜索未找到可核验的原始 checkpoint，因此在同一批数据、相同训练预算和共享层相同初始权重的条件下，比较重新训练的两版。未替换论文，也未触碰 main。

## 改动

- 恢复基准网络运行：浅层调用改为实际存在的 `block_0`；去掉仓库未提供、且未在前向执行的 CoT 依赖。对不规则图像补齐后裁回原尺寸，保持像素位置。这个版本是公开代码的可运行重建，不主张复现论文配方。
- 新版在原融合输出上加一个零初始化的高分辨率残差头。它看细粒度的 BGR 方向差分和局部高频残差，以及原来的三路侧输出。局部对比归一化带下限，避免一味放大弱噪声。输出还是单通道；初始化时与基准完全一致。
- 提供权重到 PNG 的独立命令，以及奇数尺寸、初始化等价、梯度可达的测试。

## 复现

下载 [BIPED 的作者发布页](https://www.kaggle.com/datasets/xavysp/biped) 上的数据包，选择 **BIPEDv2** 内包含 `imgs` 和 `edge_maps` 的 `edges` 目录。此次下载 ZIP SHA-256：`b7ef54944793208b3c08d952e2c577fef1396c4b1aa79e8fc749638fe625367e`。不把数据复制到本仓库。

实测环境 Python 3.12，PyTorch 2.5.1+cpu，NumPy 2.3.5，SciPy 1.17.0，Pillow 13.0.0。

```bash
python -m pip install numpy scipy pillow
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
python -m unittest discover -s experiments -v
for seed in 41 73 109; do
  python -m experiments.train_biped /path/to/BIPEDv2/edges \
      --steps 400 --seed "$seed" --weights ./pilot-weights
done
python -m experiments.predict image.png ./pilot-weights/detail-seed41.pth \
    predicted.png --model detail
```

180 张训练原图随机裁 112×112，20 张训练集原图留作开发，官方测试集 50 张只用于评估。每个种子 400 步，使用相同裁片、翻转及合成低照度增强。测试用原尺寸中心 256×256 窗口，分别评估原图及同窗模拟低照（Gamma 压暗、增益衰减、小幅读出噪声）；两版各自在开发集最大化这两个条件的平均 F1 选一个阈值测试。评估采用 2 像素 Chebyshev 邻域，不是官方一对一匹配，也不是论文 ODS/OIS/AP。JSON 的 `faint_recall` 在这一轮未单独划弱梯度区域，与召回相同；不是独立证据。

## 结果（测试集中心裁片，容差 F1）

| 种子 | 正常 / 重训基准 | 正常 / 细节版 | 模拟低光 / 重训基准 | 模拟低光 / 细节版 |
|---|---:|---:|---:|---:|
| 41 | 72.19% | 79.92% | 70.12% | 77.38% |
| 73 | 66.70% | 79.61% | 59.22% | 76.33% |
| 109 | 71.52% | 80.25% | 67.69% | 77.72% |
| 等权均值 | 70.14% | 79.93% | 65.68% | 77.14% |

实例化参数：75,568 → 76,889，增加 1,321（约 1.75%）。三次小规模训练都提高了容差 F1，但它们共享同一测试集，不是三个独立数据集。可视化中仍能看到路面纹理、墙面和门上的多余回波。没有测真实低光拍摄、完整图像的官方指标或与原已发表权重的差距。下一步加同参数量、不做局部归一化的残差头对照，区分新增输出支路的收益和对比度线索本身的收益，并检查整图与不同退化。
