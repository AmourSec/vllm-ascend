# GLM-5.2 HiSparse 在 RC1 上的 MTP=7 时延

原生 main 和 RC1 已有差距。影响最大的是 RC1 插件缺少捕图前的 V2 预热。
单卡默认的 eager 草稿补上这段预热即可恢复 B8、B16 的性能。需要更低时延时
可加 `--draft-graph`，B4、B8 额外受益最大。两项改动均沿用 RC1 的配套依赖。

以下为交付代码的同卡复测。950DT 单卡、TP1、11 层、128,000 token 共享前缀，
各档两轮，每请求生成 96 个 token。TPOT 单位为 ms/token，两列降幅均相对修复前。

| 批量 | 修复前 `c46c3c7f5` | 默认预热 | 默认降幅 | 草稿图 | 草稿图降幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B4 | 77.09 | 75.84 | 1.62% | 24.48 | 68.24% |
| B8 | 78.35 | 50.67 | 35.32% | 31.03 | 60.39% |
| B16 | 70.56 | 45.06 | 36.14% | 43.92 | 37.76% |

三组的 5,376 个输出、首步调度和 18,620 枚单独审计的草稿一致。预热会改变
请求槽位编号。先在每个槽位内核对连续 95 步的提议、验证输入和实际输出，
再移除编号，按完整请求轨迹排序比对。B4、B8 跟随层 H2D 均为 0 行，
B16 均为 525,822 行。采样到的最低空闲显存为 24.78 GiB。

## 复现配置

沿用 [RC1 迁移记录](rc1.md) 的模型、依赖和算子。这里采用 S3 配置，开启有序
Plan、CPU 逐层预取，关闭 Packed SFA、SFA 融合回填和 QKV 回填。目标模型使用
V2 runner 和 `FULL_DECODE_ONLY`。下面的引擎参数启用延迟更低的草稿图回放。

```json
{
  "enforce_eager": false,
  "speculative_config": {
    "method": "mtp",
    "num_speculative_tokens": 7,
    "quantization": "ascend",
    "enforce_eager": false
  },
  "compilation_config": {
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "cudagraph_capture_sizes": [32, 64, 128]
  }
}
```

两个基准脚本都保留默认的 eager 草稿，即 `speculative_config.enforce_eager=true`。
单卡 GLM HiSparse MTP 在捕获目标图前会先预热 V2 的预填充和解码路径。
该步骤需要 Triton、启用 JIT 预热且当时至少有 16 GiB 空闲显存。日志中应有
`Warming up V2 prefill/decode Triton kernels for HiSparse MTP`。低于门槛时跳过，
沿用 RC1 的延迟编译。多卡和纯 eager 目标模型也跳过该步骤。

加 `--draft-graph` 时，跳过这次额外的 eager 预热，
引擎在首轮草稿和后续六步分别回放 ACL 图。可在日志中检查
`ACL graph replay is active for the V2 draft model` 的 `prefill` 和 `decode` 两项。
对于 `glm_moe_dsa`、HiSparse、MTP 和 `FULL_DECODE_ONLY` 这个组合，插件在
独立的草稿配置中关闭 `torch.compile`，直接捕获原来逐个执行的算子。
目标模型的编译配置和图尺寸保持不变。

每组在单卡上顺序运行，使用不同的空输出目录。以下命令要求
`MODEL` 指向带独立 MTP embedding 的 11 层模型，`DATA` 指向
Open-SWE 的 `03_128K-256K_20.jsonl`。

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 TASK_QUEUE_ENABLE=1
export PYTHONPATH="$PWD:$PWD/benchmarks/hisparse:$PYTHONPATH"
for mode in eager graph; do
  extra=()
  if [[ "$mode" == graph ]]; then extra+=(--draft-graph); fi
  taskset -c 0-95 python benchmarks/hisparse/benchmark_shared_mtp.py \
    "$MODEL" "$DATA" "$OUT/$mode" --line 20 --mtp 7 --stage s3 "${extra[@]}"
done
```

## 原生基线和版本拆分

2026-12-14，950DT 单卡，TP1，CANN 9.2.1。所有版本使用同一组权重和第 20 行
的前 128,000 个 token。每档共享同一上下文，两轮各输出 96 个 token。计时排除
预填充、首 token、四步热身、非满批和结束步，单位均为 ms/token，越低越好。
下表各行都用原生 HiSparse 和 eager 草稿。比较的是特性开发起点
`5856681b9` 和标签 `v0.34.0rc1`（`f76408ca5`）的插件源码，均未应用特性补丁。

| vLLM-Ascend | vLLM Core | PyTorch | MemFabric | B4 | B8 | B16 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| main | `9d86a6a39` | 2.13 | 1.5 | 77.14 | 52.39 | 68.79 |
| main | 0.34.0 | 2.13 | 1.5 | 78.31 | 51.87 | 63.04 |
| RC1 | 0.34.0 | 2.13 | 1.5 | 76.38 | 78.25 | 74.20 |
| RC1 | 0.34.0 | 2.10 | 1.3.1 | 82.03 | 81.51 | 72.11 |

四组在同一张卡运行，5,376 个输出位置和首步调度一致。原生配套版本间
B8 增加 55.57%，B16 增加 4.82%。只换 Core 后 B8 变化 −1.00%，只换插件后
B8 增加 50.87%、B16 增加 17.70%。最后两行同时变更了 PyTorch 和 MemFabric。
PyTorch 2.13.0 配 torch-npu 2.13.0.post1，2.10.0 配 2.10.0.post7。
1.5 指 MemFabric Hybrid 1.5.0.dev20261112。RC1 配 2.13 仅用于归因，
修改了实验目录的 CMake 版本检查，并按各自的 PyTorch 版本重编扩展。
发布分支仍使用 RC1 配套依赖。

计时后另跑诊断，采集主机时间和同流 NPU 事件。原生 B8 固定 Core 0.34.0、
PyTorch 2.13 和 MemFabric 1.5，只换插件时，目标验证的 NPU 区间约
28.58 → 28.74 ms，首轮草稿约 4.05 → 4.07 ms。后六步草稿的主机时间从
36.68 增到 59.10 ms，同流事件区间从 22.18 增到 44.32 ms。事件区间包含
设备等候主机下发的空档。主机与设备会重叠执行，不能将两列相加。

### 捕图前的 V2 预热

main 的 [上游改动 d4083dcc1](https://github.com/vllm-project/vllm-ascend/commit/d4083dcc160c34babf3787787ad61b13bbcda90e)
在 Ascend 的 JIT 注册表预热之后、目标图捕获之前，调用 Core 的
`warmup_kernels`，运行模拟预填充和解码。这能覆盖注册表未收录的采样和草稿
内核。RC1 缺少该调用。以下两组均保持草稿 eager，运行时只切换这段预热。
每一行的前后版本在同一张卡顺序运行。

| 插件与改动 | B4 | B8 | B16 |
| --- | ---: | ---: | ---: |
| 原生 main 只关闭 V2 预热 | 73.62 → 78.35 | 49.95 → 79.10 | 63.02 → 73.69 |
| RC1 特性分支只补入上游预热 | 77.95 → 74.37 | 79.73 → 47.99 | 69.39 → 44.59 |

原生 main 固定 Core 0.34.0、PyTorch 2.13、MemFabric 1.5。只将
`worker.py` 中调用 V2 预热的条件置为假，保留已有的 `kernel_warmup(self)`。
B8、B16 分别慢 58.36%、16.92%。B8 目标验证 NPU 区间为 28.65 → 29.00 ms，
后六步草稿主机时间为 36.50 → 67.36 ms。两组输出都与各自的基线逐个相同。

反过来，RC1 保持 Core 0.34.0、PyTorch 2.10、MemFabric 1.3.1。
B8 和 B16 后六步草稿的主机耗时从 62.99、53.80 降到 38.45、32.65 ms。
两轮计时均有改善，B8 第二轮从 77.18 降到 47.17 ms，B16 从 69.70 降到
45.18 ms。这里测量的是稳定解码阶段，无法据此把收益归给某个内核的首次编译。

## 特性分支的同卡对照

原生基线四组所在的租约还复测了原开发线 `b68ad2a59` 和迁移分支 `c46c3c7f5`，都开
有序 Plan 和 CPU 逐层预取，关闭 Packed SFA 与融合回填。两组的 B4、B8、B16
分别为 76.28、52.04、49.80 和 77.37、81.76、68.89。B8 两侧跟随层 H2D
均为 0 行。B16 目标验证的事件区间为 30.24、31.53 ms，后六步主机时间为
36.57、49.74 ms。相比原生 B16，目标验证耗时缩短，草稿下发时间对整步的
影响更明显。原生与特性分支包含不同的混合量化和 MTP 权重处理，生成序列
也有差异，不能用两表相减估算单个特性的收益。

## 草稿回放与 PyTorch 版本拆分

另申请单卡，在同一张卡上重跑原开发线、RC1、只换 PyTorch 栈的 RC1，以及
只改草稿执行方式的 RC1。最后一组关闭 MTP 头的编译，保留 ACL 图。
最后两列为图回放相对于两条 eager 基线的时延变化。

| 批量 | main 特性分支 | RC1 | RC1 配 2.13 | RC1 草稿图 | 相对 main | 相对 RC1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B4 | 77.71 | 72.72 | 78.50 | 24.44 | −68.55% | −66.39% |
| B8 | 52.76 | 74.14 | 80.74 | 30.97 | −41.30% | −58.24% |
| B16 | 50.48 | 72.86 | 71.00 | 43.86 | −13.10% | −39.79% |

三组 RC1 均固定 Core 0.34.0 和 MemFabric 1.3.1。只切换 PyTorch 与 torch-npu
时，B8 增加 8.89%，B16 降低 2.55%，未恢复原开发线的性能。图回放保留
PyTorch 2.10，B8、B16 后六步合计的主机耗时分别从 57.82、49.75 ms
降至 0.41、0.45 ms，设备仍实际执行六轮。B16 跟随层 H2D 在这三组均为
525,822 行。图回放组采样点最低空闲 24.75 GiB。

在另一台 950DT 上用限定范围的草稿图逻辑再做同卡对照。只在 GLM MoE DSA
启用 HiSparse、MTP 且使用 `FULL_DECODE_ONLY` 时跳过草稿编译。

| 批量 | RC1 eager | RC1 草稿图 | 时延变化 |
| --- | ---: | ---: | ---: |
| B4 | 77.95 | 24.51 | −68.56% |
| B8 | 79.73 | 31.04 | −61.06% |
| B16 | 69.39 | 43.94 | −36.68% |

## 正确性检查

两台机器各自的 RC1 对照都逐项匹配了 5,376 个输出、首步调度、每步发出数量
和 H2D 行数。减层模型在这条请求上自然接受率为零。额外单独重放一轮，用
V2 的 `propose` 和拒绝采样器的 `_verify` 核对每个活跃请求的位置、提议内容
和验证输入。每台机器均对齐了 18,620 枚草稿（28 个请求 × 95 步 × 7 枚）。
这些探针放在正式计时之后。B4、B8、B16 分别观察到 97、99、105 次多步图回放，
含各批次逐步进入时的调用。

跨版本只保证此处实测的自然贪心输出相同。main 已包含
[MoE 乘加融合](https://github.com/vllm-project/vllm-ascend/commit/13ac68180890b44bab0ccc04a437a3416c4c4abe)，
与原配 RC1 的后续草稿有差异。在 RC1 上仅对 eager 草稿使用该融合，
B8、48 个输出的短测中，47 个位置的七枚草稿按位置排序后的摘要与 main 一致。
此时整步仍为 77.66 ms。另单独跳过 TP1 无需执行的归约、设置 FP32
`KEEP_DTYPE`，也没有复现 main 的低时延。短测用于排查，未合入这些改动。

### 受控接受

使用同一条请求的前 32,768 个 token 和 B1。将草稿验证设成每轮接受前六枚、
拒绝第七枚，让草稿实际进入后续上下文。修改前只设置
`speculative_config.enforce_eager=false` 会同时启用草稿编译和回放，85 个
输出中有 59 个与 RC1 eager 不同。保留回放、关闭草稿编译后，85 个输出
全部恢复一致。两组均完成 12 次验证，每次发出 7 个 token，累计接受 72/84。
独立审计逐字节检查了 18,882,432 字节的历史回填和 1,115,136 字节的当前
目标 KV 写回，八个位置的命中数依次为 176、154、132、110、88、66、44、22。
这是受控功能验证，不能据此估计自然接受率。

在已有单卡租约和空输出目录下执行。脚本从真实输入提取 token，临时文件只在
测试目录中存在。每轮单独加载模型，加载前要求 90 GiB 可用显存。

```bash
export MODEL DATA OUT
for mode in eager graph; do
  MODE="$mode" python - <<'PY'
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch_npu

import benchmark_glm52
from benchmark_shared_mtp import GIB, TORCH_LIMIT, memory_check, trace_input

model, data, out = (Path(os.environ[key]) for key in ("MODEL", "DATA", "OUT"))
mode = os.environ["MODE"]
ids, _ = trace_input(model, data, 20)
memory = memory_check(torch, "before_load", 90)
torch.npu.set_per_process_memory_fraction(TORCH_LIMIT * GIB / memory["total"], 0)
with tempfile.TemporaryDirectory(dir=out) as tmp:
    prompts = Path(tmp) / "input.json"
    prompts.write_text(json.dumps([ids[:32768]]))
    sys.argv = [
        "benchmark_glm52", "run", str(model), str(out / f"check-{mode}.json"),
        "--prompts", str(prompts), "--in-process", "--batch", "1",
        "--input-len", "32768", "--output-len", "85", "--mtp", "7",
        "--kv-cache-gib", "0.875", "--ordered", "--cpu-prefetch",
        "--verify-copy", "--audit-accepted-drafts", "6",
    ]
    if mode == "graph":
        sys.argv.append("--draft-graph")
    benchmark_glm52.main()
PY
done
python - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["OUT"])
eager, graph = [json.loads((out / f"check-{mode}.json").read_bytes()) for mode in ("eager", "graph")]
assert eager["workload"] == graph["workload"]
assert eager["runs"][0]["token_ids"] == graph["runs"][0]["token_ids"]
for report in (eager, graph):
    row = report["runs"][0]
    assert row["decode_emitted_tokens"] == [7] * 12
    assert min(row["current_hits_by_lane"]) > 0
    assert report["counters"]["vllm:spec_decode_num_accepted_tokens"] == 72
PY
```

以上结论限于 11 层目标模型、单 MTP 层、TP1 和共享长前缀。未测量完整模型、
多卡部署或自然高接受率请求的吞吐。
