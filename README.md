# RoboRefer RGB-D 空间指代复现

给定 RGB 图像和空间指令，预测目标物体或放置区域的二维点。本项目在单张 RTX 4060 Laptop GPU（8 GB）上复现 RoboRefer-2B-SFT，比较纯 RGB 与单目相对深度输入，并验证只训练深度投影层的适配和固定遮挡下的表现。

## 官方评分

RefSpatial-Bench 的官方脚本计算每题预测点的掩膜命中率，再对题求平均。Location 与 Placement 合计 200 道主基准题，Unseen 的 77 道题作为子集单列。以下差值均为同题比较，单位为百分点。

| 条件 | Location（100） | Placement（100） | Unseen（77） |
| --- | ---: | ---: | ---: |
| R03 · SFT，RGB | 51.00% | 49.00% | 38.96% |
| R04 · SFT，RGB + 相对深度 | 50.00% | 51.00% | 42.86% |
| R04 − R03 | −1.00 | +2.00 | +3.90 |
| R06 · 投影层适配，RGB + 相对深度 | 50.00% | 51.00% | 42.86% |
| R06 − R04（RGB + 深度） | 0.00 | 0.00 | 0.00 |
| R06 · 投影层适配，纯 RGB | 51.00% | 49.00% | 38.96% |

加入相对深度后，Location 的逐题变化为 2 升、3 降、95 持平，Placement 为 4 升、2 降、94 持平，Unseen 为 4 升、1 降、72 持平。R06 适配后三组共有 17 道题的预测像素变化，逐题掩膜得分全部一致。纯 RGB 的 277 条输出在文本和像素坐标上均与 R03 一致。 [R06 同题记录](results/comparisons/R06) · [预测与官方评分](results/predictions)

### 固定深度遮挡

R07 的干净组和噪声组以同一 SFT 权重初始化，各训练 50 步，200 个微批次的样本及顺序一致。扰动为固定种子 2407 的矩形深度置零，覆盖 25% 像素。噪声组从 336 张训练图预先选定 168 张，对应本次训练中 96 个微批次。64 张验证图使用原始 Simulator 深度。

| 条件 | Location | Placement | Unseen |
| --- | ---: | ---: | ---: |
| 干净训练 · 原深度 | 50.00% | 50.00% | 42.86% |
| 干净训练 · 扰动深度 | 48.00% | 50.00% | 44.16% |
| 噪声训练 · 原深度 | 50.00% | 51.00% | 42.86% |
| 噪声训练 · 扰动深度 | 49.00% | 50.00% | 44.16% |
| 噪声 − 干净（原深度） | 0.00 | +1.00 | 0.00 |
| 噪声 − 干净（扰动深度） | +1.00 | 0.00 | 0.00 |

扰动深度下，噪声训练挽回了 1 道 Location 题，Placement 和 Unseen 逐题得分一致。各组由原深度换为扰动深度的差值及分组结果可查阅原始记录。 [R07 同题记录](results/comparisons/R07) · [对比统计](results/R07.json) · [遮挡参数与缓存校验值](configs/r07-depth.json)

## 典型失效样本

| 样本 | 同题观察 |
| --- | --- |
| Location 17 · 铲子右侧的物体 | R03 命中 `(174, 239)`，加入深度后偏到掩膜外的 `(405, 245)`。 |
| Location 1 · 带人形标志的盒子 | 遮挡覆盖目标掩膜的 73.1%，两组均由命中变为未命中。 |
| Location 15 · 蓝瓶右侧悬挂物 | 同一遮挡缓存下，干净组 `(407, 174)` 未命中，噪声组 `(409, 174)` 命中。 |
| Placement 18 · 最近的锅内空位 | 两组在原深度下均命中 `(132, 376)`，遮挡后均指到掩膜外的 `(122, 254)`。 |
| Unseen 2 · 木架第二层的蓝色物体 | R07 的四种条件均给出 `(226, 204)`，均未命中。 |

## 在 CPU 上复算评分

在仓库根目录执行以下命令。只需下载基准的掩膜文件，评分脚本会先校验官方 scorer、掩膜和预测文件，再逐项核对 26 份存档结果。

~~~bash
python -m pip install -r requirements-replay.txt
mkdir -p .upstream
git clone https://github.com/Zhoues/RoboRefer.git .upstream/RoboRefer
git -C .upstream/RoboRefer checkout --detach d97a995ad28376720a4c8beb64915c58ed16c844
python scripts/fetch_assets.py masks
python scripts/replay_scores.py
~~~

预期最后一行是 `Verified 26 official results.`。全部评分和对应的 2,226 条预测按实验条件与任务归档，其中包括五题试跑和不同条件下的同题记录。 [评分索引和预测哈希](results/official-scores.json)

## 实验记录

| 实验 | 已完成的验证 |
| --- | --- |
| R01 | WSL2 下通过模型导入、CUDA BF16 FlashAttention 前向和 `pip check`。 |
| R02 | Location 前五题 RGB 试跑，官方得分 `0.4000`。 |
| R03 | Location、Placement、Unseen 的 RGB 基线。CUDA 分配器保留峰值 6.21 GiB。 |
| R04 | Depth Anything V2 Large 为 97 张字节不同的图像估计相对深度，写出 277 份同名同尺寸的 PNG。 |
| R05 | 用 24 对 Simulator RGB-D 样本更新投影层 5 步，核对有限 loss、参数变动及 checkpoint 重载。R04 与 R05 的 RGB + 深度 Location 前五题均为 `0.6000`。 |
| R06 | 按图像 ID 固定 336/64 训练验证划分，比较 50 步与 75 步方案。实测最终验证 NLL 为 `0.171284` 和 `0.171447`，选定 50 步。第 28 步保存状态，恢复后从第 29 步续跑。 |
| R07 | 在相同训练预算下对照干净深度与固定遮挡，交叉评测两种模型和两种深度缓存。 |

R05–R07 只更新 `depth_projector` 的 43,533,696 个参数。R05 五步 loss 为 `0.1163、0.0954、0.1541、0.1264、0.1812`，CUDA 已分配峰值 6.535 GiB。R07 两组训练的已分配峰值均为 6.556 GiB。 [R05 训练数据](results/R05.json) · [各 checkpoint 与训练记录](results/checkpoints.json)

[GPU 环境、固定数据版本与复现命令](docs/REPRODUCE.md) · [上游项目及许可](NOTICE.md)
