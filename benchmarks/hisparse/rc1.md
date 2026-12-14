# GLM-5.2 HiSparse 在 v0.34.0rc1 上的迁移

**11 层 MTP=7 的 B8、B16 已恢复性能。** 单卡默认 eager 草稿增加了捕图前预热。
进一步降低时延可加 `--draft-graph`。下文保留了最初草稿 eager 路径慢约 51% 的数据。
[原生基线、单变量对照和修复后的数据](mtp7-rc1.md)单独记录。
18 层关闭 MTP 的 B16 时延增加 6.45%，不在这次草稿优化的范围内。

分支 `br_wzj_hisparse-034rc1` 直接从 vllm-ascend 标签 `v0.34.0rc1`
（`f76408ca5`）创建。迁移范围为原开发线 `5856681b9..b68ad2a59`
的 29 个提交，包含有序 FP8 QLI V2、SparseKvPlan、Resident 当前行、
MTP 专用 embedding、逐层 CPU gather 与 H2D 流水、严格等待、Packed SFA、
SFA 融合回填和 QKV A 投影或拆分回填。各个 `-exp` 实验分支独有的代码不在此范围。

## 配套版本与适配

- 验证使用 vLLM Core `v0.34.0`、Python 3.12、PyTorch `2.10.0+cpu`、
  torch-npu `2.10.0.post7`、triton-ascend `3.6.0.post2`、
  MemFabric Hybrid 和 MemCache Hybrid `1.3.1`，CANN 9.2.1，950DT 单卡。
- 保留 RC1 的四参数 prefill plan、KV 分组接口、MXFP8 缓存处理和 310P 链接分支。
  清零交错存储的 indexer 时只清当前层的逻辑页。另单独移植原 main 基线已有的
  [上游预填充优化](https://github.com/vllm-project/vllm-ascend/commit/e1201f5d97a878bcfe97f7a04a3c0a000b597dd2)，
  使不同上下文长度共用 gather 内核，避免 125 Ki-token 分块预填充反复触发 JIT。
- Core 0.34 未提供 `num_verified_tokens`。部分接受审计检查实际提议数、接受数和
  逐步输出，若运行时提供独立验证计数，还会校验该计数。
- 插件内的有序 QLI V2 仍走独立 metadata，保留原有阈值并列项和恢复顺序的逻辑。
  950 的相关 QLI、SFA 和 QKV 内核源文件与 `b68ad2a59` 一致。
  测试复用相同源码的 QLI 与 SFA 自定义 ACLNN 包，使用本分支的 CMake 配置
  在 PyTorch 2.10 上重编 C++ 扩展和 QKV 内核。部署时需同时准备
  [SparseKvPlan 和匹配的自定义算子](README.md#算子与模型接入)，重编绑定和 MemFabric 扩展。

## Decode 配置

保留默认关闭策略。使用 V2 runner、BF16 KV、FP8 indexer、128 token 页和
HiSparseConnector 的 memfabric 后端。复现独立回填时，可在启用 HiSparse 的配置上设置
以下 `additional_config`。

```json
{
  "hisparse_ordered_plan": true,
  "hisparse_cpu_prefetch": true,
  "hisparse_packed_sfa": true,
  "hisparse_fused_refill": false,
  "hisparse_qkv_refill": "off"
}
```

SFA 融合回填需要打开 `hisparse_fused_refill` 并保持 QKV 为 `"off"`。
测试 QKV 回填时保持 `hisparse_fused_refill=false`，把 `hisparse_qkv_refill`
改成 `"projection"` 或 `"split"`。完整引擎参数见
[`engine_options`](benchmark_glm52.py)。MTP=7 草稿图使用 `FULL_DECODE_ONLY`，
目标和草稿两处的 `enforce_eager` 都设为 `false`。下方命令仍使用 eager 草稿，
原始数据采集于预热修复之前。MTP=4–7 的验证宽度是 5–8，
每个请求的 Hot 区设置为 16,384 行。

## 验证口径

在 950DT 单卡租约内运行，按当前提交与 RC1 标签之间的差异选取单测。
在完整仓库根目录执行，保留测试目录的 `__init__.py`，以免测试目录名
`triton` 遮蔽已安装的 Python 包。

```bash
python -m pytest -q $(git diff --name-only v0.34.0rc1 HEAD -- tests/ut)
python -m pytest -q --noconftest \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse{,_ordered_plan,_sparse_copy}.py
python benchmarks/hisparse/benchmark_ordered_qli.py --heads 32 --batch 5 \
  --lengths 511 2048 2049 128000 --widths 1 4 8 --calls-per-graph 8 --rounds 9 --iterations 50
for mode in projection split; do
  python benchmarks/hisparse/check_qkv_refill.py --mode "$mode" --stride-rows 128 --rows {2..16}
  python benchmarks/hisparse/check_qkv_refill.py --mode "$mode" --stride-rows 512 --rows 2 3 4 7 8 13 15 16
done
for extra in "" "--fused"; do
  python benchmarks/hisparse/check_attention_replay.py --rows 1 2 4 8 16 32 33 \
    --replays 6 --flat --packed --unmeasured $extra
done
```

真实输入取 Open-SWE 的 `03_128K-256K_20.jsonl` 第 20 行，截取前 128,000 个 token。
B4、B8、B16 使用相同上下文，第二次探针必须命中 127,872 个 token 才能扩批。
先检查可用容量，再逐批检查空闲显存，任一门槛不满足时终止。

| 模型与场景 | 设备 KV 池 | B16 所需页数 / 预算 | 加载前最低空闲 | 扩批前最低空闲 |
| --- | ---: | ---: | ---: | ---: |
| 11 层加 MTP，4–7 枚草稿 | 10 GiB | 13,720 / 18,204 | 90 GiB | 14 GiB |
| 18 层无 MTP，三组各三个跟随层 | 3 GiB | 4,520 / 5,461 | 90.5 GiB | 3.5 GiB |

11 层测试使用 `benchmark_shared_mtp.py` 的 `s3` 路径，每档生成 96 个 token，
重复两轮。使用实际输出数计算 TPOT，排除 prefill、首 token、热身和非满批步骤。
在新建的空输出目录运行，`MODEL` 指向带独立 MTP embedding 的 11 层验证模型，
`DATA` 指向上述 JSONL 文件。

```bash
export PYTHONPATH="$PWD:$PWD/benchmarks/hisparse:$PYTHONPATH"
for m in 7 4 5 6; do
  python benchmarks/hisparse/benchmark_shared_mtp.py "$MODEL" "$DATA" "$OUT" \
    --line 20 --mtp "$m" --stage s3
done
```

## 950DT 实测

2026-12-14。11 个相关单测文件共 475 项通过，三个 HiSparse 设备测试文件
共 100 项通过。独立回填和 SFA 融合回填各通过 7 组图回放，覆盖 1、2、4、8、
16、32、33 行。投影和拆分各通过 23 组 Q、KV、Hot 逐字节校验，覆盖
128 和 512 行两种页跨度。

有序 QLI V2 的 12 组形状均通过 CPU 参照、原生 V2 对比和时延门槛。
使用 32 个头、B5，长度 128,000 时的图回放单次中位时延如下，单位为微秒。

| 查询宽度 | 原生 V2 | 有序 V2 |
| --- | ---: | ---: |
| 1 | 47.030 | 42.005 |
| 4 | 60.888 | 58.213 |
| 8 | 105.808 | 101.508 |

### 18 层，MTP 关闭

三个回填模式在同一张卡上依次执行。各请求输出 192 个 token，满批后热身
48 步，独立计时 96 步。下表为每步平均毫秒数。H2D 列是每种模式的计时窗口内
9 个跟随层累计行数，三种模式完全相同。

| 批量 | 独立回填 | 投影融合 | 拆分融合 | H2D 行数 |
| --- | ---: | ---: | ---: | ---: |
| B4 | 15.77 | 15.24 | 15.69 | 72,297 |
| B8 | 17.61 | 17.38 | 17.54 | 264,978 |
| B16 | 21.28 | 20.83 | 21.46 | 948,294 |

各请求完整输出的哈希与原开发线相同，7,776 次跟随层预取无失败。
采样点最低空闲显存 6.17 GiB。每种模式只有一轮，不能据此确定最优配置。

### 11 层，MTP=4–7

用修复独立 embedding 后的原开发线运行记录逐请求比对。12 个组合的两轮测试
共输出 21,504 个 token，逐个相同。6,840 次跟随层任务无失败，采样点最低空闲
显存 24.80 GiB。10 GiB KV 池在 B4、B8 无需从 Host 取历史行，B16 合计
传输 2,041,665 行。表中 TPOT 单位为 ms/token。

| 草稿数 | B4 | B8 | B16 | B16 两轮 H2D 行数 |
| --- | ---: | ---: | ---: | ---: |
| 4 | 73.19 | 75.05 | 73.99 | 492,156 |
| 5 | 56.24 | 56.91 | 50.99 | 507,069 |
| 6 | 67.94 | 69.44 | 63.91 | 516,618 |
| 7 | 91.76 | 112.15 | 97.44 | 525,822 |

这组数据来自共享主机，负载波动较大。11 层截断模型在该请求上自然接受
0 / 117,040 个提议 token，与原开发线的零接受结果一致。此处只验证回归，
不能用来估计完整 78 层权重的接受率或推测解码收益。

另在空目录下用 `--mtp 4 --stage s3 --pressure-batch 4 --measure-consumption`
把设备 KV 池缩到 2.75 GiB。B4 两轮发送 259,440 行，设备实际消费 259,440 行，
跟随层 MTE 回退为 0。570 次预取全部完成，输出与相同请求的原开发线记录一致。

### 受控部分接受与 KV 审计

取同一请求的前 32,768 个 token，B1、MTP=7，打开 `--verify-copy` 和
`--audit-accepted-drafts 6`，生成 85 个 token。将前六个草稿位置设为接受、
最后一个设为拒绝。引擎报告 12 轮提议 84 个，接受 72 个。每轮实际发出
7 个 token，含 6 个接受的草稿和 1 个替代 token。逐字节检查了 18,882,432
字节，8 个位置都有当前行命中。这个测试验证部分接受之后的槽位复用和拒绝回滚，
接受比例由测试指定。

### 原开发线与 RC1 同卡复测

在第二台 950DT 同一张卡、同一租约内，顺序运行原开发线 `b68ad2a59` 与
RC1 迁移分支。两侧分别使用对应版本的 Core 和 PyTorch，模型、输入、批量、
核数绑定和计时口径一致。该对照反映整套推理环境的变化，无法单独归因到某个算子。

18 层独立回填、MTP 关闭的每步平均时延如下。三档输出逐 token 一致，
每档 96 步。负值表示 RC1 时延更低。

| 批量 | 原开发线 ms | RC1 ms | 时延变化 |
| --- | ---: | ---: | ---: |
| B4 | 15.1541 | 15.1187 | −0.23% |
| B8 | 17.1591 | 16.9961 | −0.95% |
| B16 | 19.3818 | 20.6313 | +6.45% |

B16 在此复测中存在时延回退。

在同一个租约内继续用 11 层模型、MTP=7 测试。两侧均捕获目标验证图，
草稿模型使用 eager。每个批量两轮，首个输出的调度步和 5,376 个输出 token
逐一匹配。TPOT 如下。

| 批量 | 原开发线 ms/token | RC1 ms/token | 时延变化 |
| --- | ---: | ---: | ---: |
| B4 | 79.64 | 80.60 | +1.21% |
| B8 | 54.57 | 82.42 | +51.03% |
| B16 | 50.11 | 75.90 | +51.46% |

在这一组配对中，B8 两侧跟随层的 H2D 都是 0 行，B16 分别为 526,896 行和
525,822 行。仅凭 H2D 行数无法解释 B8、B16 的时延变化。
后续的[同卡拆分验证](mtp7-rc1.md)将主要差距定位到了插件的多步草稿路径。

### 固定 RC1 软件栈，切换有序 Plan 和 CPU 预取

两台机器分别在同一张卡上先跑 `--stage native`，再跑 `--stage s3`，
均使用迁移分支、11 层、MTP=7。前者关闭有序 Plan 和 CPU 预取，后者开启
两项，均未打开 Packed SFA 和融合回填。这里的 native 指迁移分支内的原生
HiSparse 路径，保留共同的 MTP embedding 修复。两组都逐请求、逐 token
检查了输出与首步调度。

| 主机 | 批量 | native ms/token | s3 ms/token | 时延变化 |
| --- | --- | ---: | ---: | ---: |
| 第一台 | B4 | 75.20 | 94.97 | +26.28% |
| 第一台 | B8 | 122.34 | 116.51 | −4.77% |
| 第一台 | B16 | 90.61 | 101.40 | +11.91% |
| 第二台 | B4 | 78.58 | 79.13 | +0.70% |
| 第二台 | B8 | 81.77 | 79.30 | −3.02% |
| 第二台 | B16 | 73.38 | 70.61 | −3.77% |

第一台主机的 CPU 负载波动明显，例如 B8 native 两轮的单步中位数分别为
142.60 和 101.01 ms。第二台主机负载较稳定，各组为顺序运行，不能推断
所有场景下有固定收益。以上结果适用于单卡截断模型，未覆盖多卡、
完整 78 层模型或其他芯片。
