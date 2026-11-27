# 上游项目与数据

- RoboRefer 的模型、原始代码与官方评测由上游项目发布。`patches/roborefer-compatibility.patch` 包含对其代码的兼容修改。上游许可证见仓库存档。 [RoboRefer](https://github.com/Zhoues/RoboRefer) · [Apache 2.0](third_party/RoboRefer-LICENSE.txt)
- 运行需要原发布方的模型权重、评测数据和仿真数据。仓库保留下载与校验清单，使用时遵循各发布方的条款。 [RoboRefer-2B-SFT](https://huggingface.co/Zhoues/RoboRefer-2B-SFT) · [RefSpatial-Bench](https://huggingface.co/datasets/BAAI/RefSpatial-Bench) · [RefSpatial](https://huggingface.co/datasets/JingkunAn/RefSpatial) · [Depth Anything V2 Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large)
- 本仓库的 `results/` 记录此次实验的预测、评分和核验数据。
