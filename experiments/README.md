# EDMFF 弱边缘增强实验（CPU，无需重训）

这是可选的输出精修，不修改模型、训练流程或主分支。先从原图提取两种尺度都有支持的 RGB 梯度，再只在 EDMFF 已有响应附近补强；平坦区域和完全没有模型支持的位置不补边。这样也保留了灰度对比小、但颜色确实不同的边缘。输入必须是与原图空间对齐的 8 位灰度边缘图，黑色表示边缘。

```bash
python -m pip install numpy scipy pillow
python -m unittest discover -s experiments -v
python experiments/edge_refine.py original.png generated-edge.png refined.png
```

原仓库的 `SOTA image(UDED)` 输出以 143 为白场，需要显式加 `--white-level 143`；通常的 0–255 黑边白底输出不加。输出始终是标准 0–255 PNG，拒绝覆盖。增强系数默认 0.35，`--strength 0` 关闭增强（仍统一输出到 0–255）。

## 云端复测

基准代码 sixgod696/EDMFF `c35b4d8`，标签 xavysp/UDED `392e215`。以完整文件名去掉编号后匹配，不按顺序猜图：29 张可匹配，跳过 `10-196062.png`，不拿 `10-lena.png` 充数。进入 UDED 原始列表的奇数行用来选择增强系数和阈值（15 张），偶数行中匹配到的 14 张仅用于评估；原图和增强图分别在开发组定阈值。增强图按实际导出 PNG 量化。

| 对照组（14 张） | 原边缘图 | 增强 |
|---|---:|---:|
| F1（2 像素邻域） | 88.16% | 88.41% |
| 精确率 | 88.52% | 88.73% |
| 召回率 | 87.80% | 88.10% |
| 弱梯度标注边缘召回 | 78.06% | 78.49% |
| 相对暗部标注边缘召回 | 84.24% | 84.50% |

弱梯度指每图标注边缘上的梯度后 50%；相对暗部指每图标注边缘上的亮度最低 25%。它们不是独立的暗光拍摄测试集。按图配对 bootstrap 的 F1 差值区间约 +0.10 至 +0.47 个百分点，仅反映这 14 张图内的差异，不代表不同数据集上的置信范围。该评估不是官方一对一边缘匹配，也不是 MATLAB ODS/OIS/AP。没有公开可用的 EDMFF 权重，因此只验证了归档输出后处理；未重新跑网络推理，也不能判断新权重是否更好。

```bash
git clone https://github.com/xavysp/UDED.git ../UDED
git -C ../UDED checkout 392e215
python experiments/check_uded.py ../UDED 'SOTA image(UDED)'
```
