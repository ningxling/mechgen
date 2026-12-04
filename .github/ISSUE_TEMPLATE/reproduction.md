---
name: "复现问题 / Reproducibility"
about: "报告环境、依赖、hash、原始命令与复现结果之间的差异"
title: "[复现] "
---

<!-- 请不要把“日志里历史数值不同”直接等同于“模型错误”。请帮助区分环境、数据口径、缓存/模型版本、评测协议或代码问题。 -->

## 问题发生在哪个层次？

- [ ] 环境/依赖
- [ ] 原始输入缓存或 vocab/checkpoint 资产
- [ ] 数据 split 或 cache-index 对齐
- [ ] 候选生成、合法化、signature 去重
- [ ] mean / Ranker / tail 或其他选择的数值差异
- [ ] 文档/数据口径不清楚
- [ ] 其它（请说明）

## 执行了什么？

请给出完整命令、工作目录、入口脚本、参数。

```text
命令：
```

## 环境与版本

| 项目 | 信息 |
|---|---|
| 操作系统 |  |
| Python 版本 |  |
| PyTorch / CUDA 可用性 |  |
| RDKit 版本 |  |
| CPU/GPU 与内存 |  |
| 代码 commit / repo URL |  |
| checkpoint / vocab hash |  |

## 输入与对照协议

请标出（如适用）：

- 数据 split、全局 `cache_index`、`chain_id + step`；
- 固定 clean-cache 还是新的 raw-prefix/completed 生成源；
- beam/top-edits/max_actions/pool cap；
- `prefix_mode`、`complete_mode`、`tail_quota` 等；
- 使用了哪些原始 gold 或历史记录 JSONL，它们是否覆盖同一批样本；
- 是单步 pool coverage、hit@k，还是路径/箭头评价。

## 期望结果

<!-- 原报告或原始 hash 中哪一个值？请附可定位文件或链接，而不要只给一个confidence分数。 -->

## 实际结果

<!-- 数值、轨迹、错误日志、异常类型和终止位置。 -->

## 已排除/尚不确定的因素

- [ ] 相同输入记录、相同 cache-index
- [ ] 相同模型/vocab 与生成预算
- [ ] 没有使用 gold 注入来代替真实候选入口
- [ ] 没有用 canonical SMILES 合并不同的 next-state signature
- [ ] 没有把不同评估协议或历史小样本当作单次全量结果
- [ ] worker resume 连续，输出 hash/manifest 与源一致

## 能否提供一个最小案例？

<!-- 如果方便，请附一个 cache-index、短命令、最小依赖或 hash。大文件不全上传也可以标明。 -->

参考：[复现说明](https://github.com/ningxling/mechgen/blob/main/docs/REPRODUCIBILITY.md)。
