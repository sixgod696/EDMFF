# EDMFF：不增加推理层的弱边缘微调

本轮对照上一轮可运行的重训基线（非论文原版）。重新使用各随机种子的 500 步基线权重，另做 650 步微调。两组新模型使用相同起点、同一批次、同一增强；普通组沿用原损失，弱边缘组在训练损失中相对提高弱边缘权重（总正样本权重不变），并惩罚标注线附近高置信的背景响应。两组部署都使用原 EDMFF 前向，参数量均为 75,568，无细节分支或新增推理计算。训练低光噪声在三通道共享；BIPED 评估保留上一轮低光构造，以便对比。

## 验收口径

- BIPEDv2：180 训练 / 20 开发 / 50 官方测试，三种子 41、73、109；正常光和模拟低光整图，开发集锁阈值。候选优先在开发集满足两个光照条件均不低于旧基线的容差精确率，再在满足者中最大化两种 F1 的平均；如无满足者明确标记。整图是 2 像素容差；固定 10 图窗口另做一对一匹配。均不是论文原榜的 ODS/OIS/AP。
- UDED 轮胎是固定 512×512 灰度诊断图，使用 BIPED 开发阈值，不在轮胎上调参；整图推理再取两个预定窗口。匹配与未匹配预测分开。连贯度代理是每个足够长的标注连通分量附近，可被单个预测连通分量覆盖的比例；相邻重复线仍可能影响它，必须与同尺度预览和误检一起判断。未核实 UDED 源图是否与 BIPED 重叠，不把此图当作独立泛化证据。
- CPU 单独计时，2 线程、batch 1、1280×720、前向加 sigmoid，不含读图、预处理和写文件；各版本交错计时，包含中位与 P90。不从参数量推断时延。额外试验去掉融合里倍率为 1 的 PixelShuffle，此操作只有在配对输出检查通过后才计时。
- 把常光、模拟低光、弱边缘召回、窗口严格 F1、精确率与误检及速度都当成升级门槛。没有全部过关不替换默认模型。

## 复现

按 [整图实验](BIPED_FULL.md) 取得 500 步配对权重，使用原实验记录 `experiments/biped_full_metrics.json`。安装依赖和数据见 [预实验](BIPED_PILOT.md)。

```bash
python -m unittest discover -s experiments -v
mkdir -p weak-results
for s in 41 73 109; do
  python -m experiments.weak_train "$BIPED_EDGES" ./full-weights ./weak-weights --seed "$s"
  args=(--root "$BIPED_EDGES" --weights ./weak-weights --start ./full-weights \
        --prior experiments/biped_full_metrics.json --renew ./weak-results)
  python -m experiments.weak_eval evaluate "${args[@]}" --seed "$s" \
    --output "weak-results/ed-weak-metrics-$s.json"
  python -m experiments.weak_eval tire "${args[@]}" --seed "$s" --uded "$UDED_ROOT" \
    --output "weak-results/ed-weak-tire-$s.json"
done
python -m experiments.weak_eval benchmark "${args[@]}" --seed 41 --output weak-results/timing.json
```

## 结果（三种子；速度单独测 seed 41）

| 评估项 | 旧重训基线 | 普通微调 | 弱边缘微调 |
|---|---:|---:|---:|
| 正常光整图容差 F1 | 67.86% | 74.66% | 73.99% |
| 模拟低光整图容差 F1 | 67.72% | 73.47% | 73.09% |
| 模拟低光整图弱梯度召回 | 59.05% | 66.50% | 66.56% |
| 正常光窗口一对一 F1 | 40.23% | 39.25% | 39.53% |
| 模拟低光窗口一对一 F1 | 40.70% | 37.59% | 37.80% |
| 模拟低光窗口未匹配预测数，均值 | 66,348 | 85,770 | 83,822 |
| 原光轮胎固定窗口一对一 F1，合计 | 31.65% | 19.89% | 23.09% |
| 原光轮胎连贯度代理，合计 | 9.23% | 4.67% | 6.81% |

前一轮的较慢 detail 版在原光轮胎上严格 F1 63.39%，但连贯度代理 8.95%，并没有超过基线的 9.23%；放大预览仍有较多断点。弱边缘微调在暗光轮胎上的连贯度代理略高（3.21%→4.67%），但严格 F1 更低（26.02%→18.39%）。旧存档预测图的数值与本表不同源，不混用阈值或指标。原光轮胎未匹配预测数平均 73→18，但别把更少的输出误当成更好的浅纹恢复。

| seed 41 前向变体 | CPU 中位 | CPU P90 |
|---|---:|---:|
| 旧基线 | 289 ms | 367 ms |
| 旧基线去除恒等重排 | 264 ms | 356 ms |
| 普通微调 | 271 ms | 348 ms |
| 弱边缘微调 | 298 ms | 411 ms |
| 弱边缘微调去除恒等重排 | 284 ms | 348 ms |

**结论：** 两个微调版都没有通过一对一和轮胎门槛，不替换权重。单独保留不改预测的可选 CPU 快速模式。在本机本次交错测量，基线中位延时下降约 8.7%；这是实测结果，不是各平台的速度保证。单独启用 `experiments.predict ... --model baseline --threads 2 --cpu-fast`；默认行为不变。CLI 默认/快速输出在原光轮胎上逐字节相同，13 个单元测试通过。原始对照见 [指标 JSON](biped_weak_metrics.json)。

等价性补测：原基线 seed 41 的 50 张常光整图及其中 10 张的模拟低光，去掉恒等重排前后 60/60 张最终 logits 逐位相同，锁定阈值 0.59 下没有任何边缘像素变化。可用
`python -m experiments.verify_shuffle "$BIPED_EDGES" ./full-weights experiments/biped_full_metrics.json shuffle-parity.json`
复测（两条路径均使用 channels-last，隔离重排差异）。
