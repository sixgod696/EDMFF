# EDMFF：在开发集用严格误检门槛筛选阈值

上一轮微调可以提高整图容差分数，但会新增严格匹配下未配对的预测像素。这回不再按论文外推，也不在测试集或轮胎图上选阈值。先在 BIPEDv2 的 20 张固定开发原图用旧重训基线的既有阈值建立参考；模拟暗光与上轮同配方。每个候选扫 0.01 至 0.99，在正常和模拟暗光两种条件下都要求整图容差的精确率、召回、F1 和低梯度子集召回不降。对通过这些预筛的阈值，再在每两张取一张的 10 个中心窗口上要求一对一精确率、召回、F1 不降，且未匹配预测数不上升。通过者按两种光照严格 F1 和排序。此处的严格匹配是 2 像素一对一，不是官方 ODS/OIS/AP。

候选不改变 EDMFF 推理图。附带比较真正的默认 CLI 与 `--cpu-fast` 的 CPU 布局/重排组合；这与先前只隔离重排的时延消融不同。只量前向 + sigmoid，不含预处理、读写和启动；输出相等性另算。

## 复现
以上轮 500 步基线和 650 步微调的权重为输入，数据拆分见 [整图实验](BIPED_FULL.md)。
```bash
python -m unittest discover -s experiments -q
for s in 41 73 109; do
  python -m experiments.strict_calibration "$BIPED_EDGES" ./full-weights ./weak-weights \
    experiments/biped_full_metrics.json "dev-$s.json" --seed "$s"
done
python -m experiments.bench_cpu_flag "$BIPED_EDGES" ./full-weights/baseline-seed41.pth \
  cli-timing.json --threshold .59
```

## 候选筛选和锁定后的复验

| 种子 | 普通微调：通过预筛 / 通过全部 | 弱边缘微调：通过预筛 / 通过全部 |
|---:|---:|---:|
| 41 | 3 / 0 | 2 / 0 |
| 73 | 11 / 0 | 10 / 0 |
| 109 | 17 / 5 | 11 / 3 |

仅种子 109 的两个候选得到开发阈值（普通 0.69、弱边缘 0.62）。复验只用这些冻结值；没有在测试集或轮胎上搜阈值，不把这个单种子当作三种子结果。

| 109 严格复验 | 旧重训基线 | 普通微调 0.69 | 弱边缘微调 0.62 |
|---|---:|---:|---:|
| 常光 BIPED 一对一 F1 | 36.39% | 45.05% | 43.35% |
| 暗光 BIPED 一对一 F1 | 37.29% | 43.88% | 41.68% |
| 暗光 BIPED 未匹配预测数 | 83,067 | 62,194 | 71,413 |
| 常光 BIPED 一对一召回 | 78.53% | 77.20% | 78.13% |
| 常光 BIPED 低梯度子集召回（整图） | 67.32% | 66.27% | 66.93% |
| 原光轮胎固定窗口一对一 F1 | 25.71% | 2.78% | 9.72% |
| 原光轮胎连贯度代理 | 13.34% | 2.03% | 3.72% |

轮胎放大目视对照能看到：较严格的阈值保住部分车身和轮廓，但两个候选的浅纹更稀、缺口更多。未匹配的预测像素下降不等于结构保留；该图是冻结的诊断样例，不是独立泛化证据。低梯度子集是按标注像素的局部梯度中位值划定，不能直接替代低对比胎纹验收。

训练侧也筛过一个不改推理结构的版本（seed 41、400 追加步）：在原损失上加入排序项，要求标注边缘比分布在 2 像素邻域内最强的背景预测分数高。该模型在 99 个开发阈值里没有一个同时满足常光和暗光整图预筛，因此不碰测试集。它是单种子筛查，不是对任何细线损失的普遍否定。

```bash
for model in ordinary weak; do
  python -m experiments.strict_holdout "$BIPED_EDGES" "$UDED_ROOT" ./full-weights ./weak-weights \
    experiments/biped_full_metrics.json dev-109.json "holdout-$model.json" --model "$model"
done
python -m experiments.train_thin "$BIPED_EDGES" ./full-weights ./thin-weights --seed 41
python -m experiments.strict_calibration "$BIPED_EDGES" ./full-weights ./thin-weights \
  experiments/biped_full_metrics.json thin-dev-41.json --seed 41 --candidates thin
```

**处置：不替换任何模型权重。** 更严格的开发筛选仍没得到满足速度与效果门槛的浅纹模型。保留上一轮可选 CPU 快速路径；主分支、默认推理和论文不变。

## 实际 CLI 快速模式补测

同一 cloud CPU、同一 seed 41 权重、2 线程，对 10 张整图及对应 10 张模拟暗光逐张交错实测。默认布局/重排组合的前向中位 **511 ms**、P90 **562 ms**；`--cpu-fast` 的中位 **262 ms**、P90 **287 ms**。这是这台机器上的实际两种路径对比，不是先前固定 channels-last 的恒等重排消融。锁定阈值 0.59 的二值边缘均未改变；浮点 logits 最大绝对差 3.22e-6，量化灰度图有 50 个像素值不同（共 18,432,000 个像素）。因此不能把正式 CLI 路径描述为逐位相同；只在这 20 张输入和锁定阈值验证了二值图一致。

对通过开发筛选的 seed 109 也单独计时：固定 channels-last，两线程交错，21 次/版。重训基线/普通微调/弱边缘微调的中位为 **253 / 242 / 239 ms**，P90 为 **277 / 268 / 259 ms**，本次未测到新权重造成减速。两种微调最终是效果门槛没过，不能用这组速度结果抵消。16 个单元测试通过。详细数据见 [复验 JSON](biped_strict_dev_metrics.json)。
