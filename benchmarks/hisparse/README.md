# 在 Ascend 950DT 上复现 GLM-5.2 HiSparse

## 第一阶段

本次基于 vllm-ascend `5856681b9`，vLLM Core 使用
`9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`。Core 版本由
`.github/vllm-main-verified.commit` 指定。验证机是 950DT，单进程只使用租约内的逻辑卡 0。
服务器通过 `npu-run status` 确认没有现存租约，再用
`npu-run submit 1 --minutes 20 -- bash job.sh` 运行测试。以下设备命令都在作业中执行。

### 环境和权重

- 使用 Python 3.12、CANN 9.2.1、ATB、torch 2.13.0+cpu、
  torch_npu 2.13.0.post1、torchvision 0.28.0+cpu、MemFabric Hybrid 和
  MemCache 1.5.0.dev20261112。使用个人目录下的 Python 环境。
- 在池内用 `/home/w00693971/env/kv1211` 保存私有依赖、编译缓存、临时文件和 vendor，
  无需写系统目录。加载 CANN、ATB、虚拟环境，设置 `SOC_VERSION=ascend950dt_9582`、
  `VLLM_USE_V2_MODEL_RUNNER=1`、`VLLM_WORKER_MULTIPROC_METHOD=spawn`、
  `HF_HUB_OFFLINE=1`、`OMP_NUM_THREADS=4`。使 Core 和插件源码在 PYTHONPATH
  中优先于预装 wheel，Core 使用 `VLLM_TARGET_DEVICE=empty python setup.py build_py`。
- 用下列脚本直接筛选量化分片。默认保留前 11 层，将原第 78 层 MTP 及量化描述一起重编号为 11。
  未改动的整分片用符号链接，需持续挂载原模型。原始权重只读。选中的 tensor 共
  59,303,414,784 字节。不得对已存在的输出目录覆盖执行。

```bash
export MODEL=/home/w00693971/glm52-11-mtp
python benchmarks/hisparse/prepare_glm52.py /data/weight/GLM-5.2-w4a4c8-mxfp4 "$MODEL"
```

### 算子与模型接入

[有序 QLI](https://gitcode.com/sparse/ops-transformer/tree/wzj_qli_order/attention/quant_lightning_indexer_ordered)
固定在 `490834c374f7985d5d8a18f1e25d9a9795f5b9b5`。
[Plan](https://gitcode.com/lingyuehjh/ops-transformer/tree/hjh_sparse_offload/attention/sparse_kv_plan)
固定在 `6996a6d90c0a3c97a45d78da91f20ae14ee48bc0`。将前者的
`attention/quant_lightning_indexer_ordered` 放入后者的 attention 目录，在 Plan 仓库运行：

```bash
export KVENV=/home/w00693971/env/kv1211
bash build.sh --pkg --soc=ascend950 --ops=sparse_kv_plan,quant_lightning_indexer_ordered --vendor_name=sparsekvplan -j16
bash build_out/cann-ops-transformer-sparsekvplan*.run --install-path="$KVENV/vendor"
source "$KVENV/vendor/vendors/sparsekvplan_transformer/bin/set_env.bash"
bash build.sh --torch_extension --ops=quant_lightning_indexer_ordered,sparse_kv_plan --vendor_name=sparsekvplan
python -m pip install --no-deps --target="$KVENV/python" build_out/cann_ops_transformer_sparsekvplan-*.whl
export PYTHONPATH="$KVENV/python:$PYTHONPATH"
python attention/sparse_kv_plan/tests/check_sparse_kv_plan.py --device 0 --package cann_ops_transformer_sparsekvplan \
  --opapi "$KVENV/vendor/vendors/sparsekvplan_transformer/op_api/lib/libcust_opapi.so"
python attention/sparse_kv_plan/tests/check_ordered_to_plan.py --device 0 --package cann_ops_transformer_sparsekvplan
```

平台上的 `gmm_swiglu_oai_mx_quant` 与 Blaze 头文件不匹配，全量构建失败。
此次仅构建所需的 ACLNN 算子和独立的 PyTorch 插件绑定。插件目录下
`csrc/third_party/catlass` 使用 submodule 固定的 `41bf90da655bba3c66d0acd7e00abe33960ecfd6`。
确认工作区没有旧的构建产物后，在插件根目录执行下列步骤。若常规插件构建已通过可省略。

```bash
export PLUGIN=$PWD
export CPATH="$PLUGIN/csrc/third_party/catlass/include:${CPATH:-}"
export SOC_VERSION=ascend950dt_9582 MAX_JOBS=16
(
    cd csrc
    bash build.sh --pkg --ops='hisparse_resolve_residency;quant_lightning_indexer_v2;quant_lightning_indexer_v2_metadata;sparse_flash_attention_vllm;kv_quant_sparse_flash_attention_vllm;scatter_nd_update_sk;add_rms_norm_bias;moe_gating_top_k_hash;inplace_partial_rotary_mul' --soc=ascend950 -j16
    bash build_out/cann-ops-transformer*.run --install-path="$PLUGIN/vllm_ascend/_cann_ops_custom"
)
sed 's/self.run_command("build_aclnn")/pass  # built separately/' setup.py > build_binding.py
python build_binding.py build_ext --inplace
```

MemFabric 私有扩展在 `$KVENV/overlay/memfabric_hybrid/lib` 安装。
从 `memfabric_hybrid._acc_offload_build` 导入 `ensure_acc_offload_ext`，
使用 `ensure_acc_offload_ext("A5", install_dir=...)` 绑定私有路径，加载环境后再启动 Worker。

原有保序算子按位置输出，直接交给 SFA 会改变浮点归约顺序。在 8192 输入下第 6 个输出
token 已分叉。针对本仓库原生 V2 采用相同的有序阈值选择，在 V2 中保留现有的长序列
分核，增加独立的 `candidate_mode=4`。末轮只给恰好等于阈值的位置打 bit 30 标记。
Plan 输入去掉标记、剔除 Resident 和空页，再按位置处理请求并集。发布时在一次前缀
扫描中分别累计大于、等于阈值的数量，把两段恢复到原生顺序，无效项压到末尾。
每步校验物理 Host 标签，防止请求换位、页回收和草稿改写产生错误的命中。
原生和插件的 V2 元数据分别有 2048 和 1024 个 int32，图回放使用各自固定的输出地址。

HiSparse 对显式标为 `FP8_DYNAMIC` 的 Indexer 使用 FP8 方案，其余回退层保留 BF16。
第 6–9 层共用一次选择和一份计划。原有 BF16 Indexer 清零逻辑在 HMA 下误把层间空隙
当成逻辑页，现按传输视图的步长清理。混合批、预填充和草稿层沿用原始解析逻辑。
DDR 读使用 MemFabric 注册的映射，按每行有效的 miss 数均衡分配向量核，
直接写入每层有物理步长的 Hot 页。参考
[MemFabric 调用方式](https://github.com/liser0019/vllmascend_sep_fif/tree/fix/simtv3-cann92-build)。
本仓库的拷贝内核与页表转换见
[拷贝](../../vllm_ascend/ops/triton/docs/hisparse_sparse_copy.md)和
[计划](../../vllm_ascend/ops/triton/docs/hisparse_plan.md)。

### 核验

以下命令从插件根目录运行。完整基线和候选必须使用各自独立的进程与全新结果文件。
不要将逐字节核验环节的设备同步计入性能。常规 metrics 可能为 0，回填覆盖以
`--verify-copy` 从 Worker 实际读取的 miss 描述符和数据为准。

```bash
source vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash
python benchmarks/hisparse/benchmark_ordered_qli.py --heads 32 --calls-per-graph 8 --iterations 50
python benchmarks/hisparse/benchmark_ordered_qli.py --heads 32 --calls-per-graph 8 --iterations 50 --no-ties
python benchmarks/hisparse/benchmark_ordered_qli.py --heads 32 --calls-per-graph 8 --iterations 50 --batch 1
python benchmarks/hisparse/benchmark_ordered_qli.py --no-ties --rounds 11 --iterations 250 --lengths 511 2048 4097 16385 65536 140000
python benchmarks/hisparse/benchmark_sparse_copy.py
python -m pytest -q --noconftest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse_{ordered_plan,sparse_copy}.py
python benchmarks/hisparse/benchmark_plan.py
B=benchmarks/hisparse/benchmark_glm52.py
args=(--tp 1 --input-len 16384 --batch 1 --kv-cache-gib 0.34375)
python "$B" run "$MODEL" audit.json "${args[@]}" --output-len 12 --ordered --verify-copy
python "$B" run "$MODEL" baseline.json "${args[@]}" --output-len 96 --repeats 2
python "$B" run "$MODEL" ordered.json "${args[@]}" --output-len 96 --repeats 2 --ordered
python "$B" compare baseline.json ordered.json --max-tpot-ratio 1
```

初次恢复列顺序后的结果为 192/192 个 token 一致，第 6–9 层各校验 1,198,080 字节，
第 10 层校验 946,944 字节。TPOT 从 8.351 ms 增至 9.551 ms，此轮未通过性能检查。

### 第一轮性能定位

初版每个查询对两项 int64 计数器作原子加。把同一计划的命中统计改为单个程序
读各行引用数和 miss 前缀，对两项累加器各写一次。统计和状态更新同属一个组的
copy stream。三请求图回放、每轮 200 次、5 轮中位数如下，单位为微秒。

| 每请求查询数 | 原子加版本发布 | 单次归约发布 | 有序解析全程（含 Plan） | 原生解析 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 518.72 | 16.77 | 45.72 | 37.14 |
| 4 | 681.29 | 17.65 | 77.84 | 89.82 |

单行独立解析仍需额外的页表转换。四行共享并集时已有收益。MTP3 的 16K 试验中
两轮 192 个输出一致，TPOT 为 22.113 和 21.788 ms。此轮用 FP32 投影权重，
570 个草稿均未接受。真实多草稿边界还需检查带部分有效行的独立设备测试。

### 设备测试与排错

- 950DT 的预装 Core 与本分支接口不同，启动前核对 `vllm.__file__` 和
  `vllm_ascend.__file__`，确认二者分别指向上述源码树。设置
  `TORCH_EXTENSIONS_DIR` 到私有缓存，切换 torch 版本时使用新目录。
- CANN 的算子输入类型变化后要使用干净的构建目录。仅重编 tiling 不会刷新旧的
  `csrc/build/autogen/aic-ascend950-ops-info.ini`。请核对
  `[VllmAscendQuantLightningIndexerV2]` 的 `input2.dtype` 包含 `bfloat16`。
  `[K | W]` 投影共享底层存储，设备只读取每行 W 对应的尾部，省去单独的权重类型转换。
- 单机 TP4 的 Gloo 建组若报告两端地址族不同，作业内使用
  `export GLOO_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1`，再执行 `--tp 4`。
- 在 32K 单请求时，BF16 KV 的 `--kv-cache-gib 0.5` 与 C8 的
  `--kv-cache-dtype fp8 --kv-cache-gib 0.875` 分别用于测压。
  HMA 的实际可用块数依赖共享页的物理布局。C8 设置成 0.375 GiB 只能提供
  298 块，无法通过 32K 的引擎准入检查。

首轮设备测试涵盖 58 项原始 Plan 检查和两轮原始保序 QLI 接 Plan，后两轮分别
生成 5378 和 6 个描述符。适配器的 12 项真机测试包含重排、回收、掩码页、
非满行、标记和无标记的输入，查询宽度为 1、4、8，均覆盖 eager 和图回放。
拷贝的 3 项真机测试分别使用 656、1024、1152 字节行宽。单独测量 DDR 直读时，
8 行、每行 1/64/256/2048 个 miss 的中位数加速比为 1.28/1.25/1.28/1.29。
单行 64 个 miss 为 0.98，8 行全空为 0.96。极少量拷贝主要受启动成本影响。

### 第一阶段验收记录

在 950DT 上测试 32 个 Indexer 头、128 维、128 token 页、K=2048。
B5 有同分、B5 无阈值同分、B1 有同分各跑 14 档。每档将 8 次相同调用
捕获到同一张图，两边各回放 50 次，交替顺序做 9 轮，按每次调用的中位数比较。
共 42 档，全部逐列通过 CPU 参考、阈值标志、原生还原顺序和中位耗时门槛。
表格给出 B5 有同分的设备微秒数。

| 最大上下文 | 每请求行数 | 原生 V2 | 有序实现 | 加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 511 | 1 | 10.356 | 1.798 | 5.758 |
| 511 | 4 | 10.463 | 2.001 | 5.229 |
| 2048 | 1 | 14.881 | 12.746 | 1.167 |
| 2048 | 4 | 15.590 | 13.548 | 1.151 |
| 2049 | 1 | 14.943 | 13.364 | 1.118 |
| 2049 | 4 | 15.597 | 14.169 | 1.101 |
| 4097 | 1 | 15.319 | 13.772 | 1.112 |
| 4097 | 4 | 16.187 | 14.830 | 1.092 |
| 16385 | 1 | 17.698 | 15.982 | 1.107 |
| 16385 | 4 | 20.722 | 19.141 | 1.083 |
| 65536 | 1 | 27.413 | 25.384 | 1.080 |
| 65536 | 4 | 37.399 | 35.443 | 1.055 |
| 140000 | 1 | 52.048 | 45.843 | 1.135 |
| 140000 | 4 | 65.591 | 61.625 | 1.064 |

早期使用单次回放时，511 的无同分四行曾有 1.7% 回退。现在页表容量
严格小于 K 时可直接按设备上的因果长度生成 ID，不需要算分。恰好 K 仍走完整
有序算子，保留阈值同分信息。保留单调用回放方式，对 B5 无同分 6 种长度、
两种行数各测 11 轮、每轮 250 次，12/12 通过，最小加速比为 1.010。
单次回放的短任务耗时受主机发射开销影响。

完整 CPU 回归通过 674 项和 373 个子测试。真机合并测试共 16 项，
包括短行图回放时动态改变请求边界、空请求与尾部填充。独立 `--verify-copy`
复测共核对 5,739,264 字节，五层完全一致。

以下均使用 11 层减层权重，固定种子 42、贪心采样、128 token 页、整图 decode，
关闭异步调度，按完整批次 `engine.step()` 墙钟时间除以实际每请求产出 token 数。
每轮略过预填充、4 个预热步和结束步，逐 token 比较包括这些步的完整输出。
独立进程的时延变化也含系统抖动。以下额外报告整网 TPOT，单位 ms。
原生和候选的原始 JSON 以表中编号保存在服务器工作目录的 `results/` 下。

| 文件编号（base / ord） | TP | 批量 | 输入 | 输出 × 轮次 | MTP | KV 格式 / GiB | 相同 token | 原生 | 保序 | 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 4 / 4b | 1 | 1 | 16384 | 96 × 2 | 0 | BF16 / 0.34375 | 192 | 8.351 | 8.301 | −0.61% |
| 5 / 5c | 1 | 1 | 16384 | 96 × 2 | 3 | BF16 / 0.5 | 192 | 22.113 | 22.009 | −0.47% |
| 8 / 8 | 1 | 1 | 32768 | 160 × 3 | 0 | C8 / 0.875 | 480 | 7.816 | 7.702 | −1.46% |
| 6 / 6b | 1 | 1 | 32768 | 160 × 3 | 0 | BF16 / 0.5 | 480 | 8.519 | 8.673 | +1.81% |
| 10 / 10 | 4 | 1 | 32768 | 128 × 2 | 0 | BF16 / 0.5 | 256 | 7.898 | 7.946 | +0.60% |

第二次调整只给当前批次生成所需的元数据，避免同时调用原生和插件两套生产器。
此前 32K BF16 相对基线 6 曾慢 3.33%，MTP3 慢 1.55%。表中时延上升的行
未通过额外的整网 `--max-tpot-ratio 1` 检查。QLI 单算子的逐形状耗时门槛另行验证。

### 多请求与对照口径

后台 EngineCore 会在客户端逐条提交请求时开始调度。五请求实验 11 的原生输出在
两轮间出现变化，最早一次出现在请求 1 的第一个 token。重建后的原生实验 13
两轮相同，但与实验 11 的候选输出存在差异。这两次跨进程对比未通过。为控制输入，
增加 `--in-process`，先提交全部请求再让引擎执行第一步。同时记录每个请求的
首个输出所在步，比较器先核验两次调度，再比较所有输出，不删除任何轮次。
参数不同的轮次之间不做速度比值。

```bash
B=benchmarks/hisparse/benchmark_glm52.py
args=(--tp 1 --input-len 16384 --output-len 160 --batch 5 --kv-cache-gib 1.5 --repeats 2 --in-process)
python "$B" run "$MODEL" base14.json "${args[@]}"
python "$B" run "$MODEL" ord14.json "${args[@]}" --ordered
python "$B" compare base14.json ord14.json --max-tpot-ratio 1
```

实验 14 首轮两侧首次产出步均为 `[0,0,0,0,2]`，次轮均为 `[0,0,0,0,0]`。
同轮的 1600 个输出 token 全部相同。306 个满批稳态步骤的 TPOT 从
11.7075 ms 到 11.6969 ms，约 −0.09%。两轮之间的调度和输出仍然有差异。
32K BF16 使用相同插件构建重新测原生进程时，实验 12 的 8.5055 ms 对
6b 的 8.6734 ms，480 个 token 相同，额外的整网耗时检查仍高出 1.97%。

同样使用 `--in-process` 核对单请求，实验 15 将上面参数替换为
`--tp 1 --input-len 32768 --output-len 160 --batch 1 --kv-cache-gib 0.5 --repeats 3 --in-process`。
480 个 token 一致，原生 8.4129 ms，候选 8.5594 ms，+1.74%。
第一阶段要求的 QLI 逐形状无回退已通过，单请求 BF16 整网仍有上述开销。
预取改造应继续用相同调度核验这一点。验证目录为
`/home/w00693971/kv-hisparse-1211`，环境入口为其中的 `runenv.sh`。
本地未安装 pre-commit，`bash format.sh ci` 未能启动，在服务器对 26 个改动
的 Python 文件执行了 Ruff 检查与格式检查，均通过。

## 第二阶段

分支 `codex/stage2-hisparse-current-kv` 从 `d820f0d3c` 创建。继续使用第一阶段
的权重、CANN 算子和环境。保序开关同时启用当前步直接寻址。

### 新 KV 的地址和生命周期

Core 为每个索引组提供独立于 Hot LRU 的 Resident 尾页。复用这些页作为当前步空间，
没有增加每层的 KV 分配。BF16 写入、C8 scatter 和融合 Prolog 都从
`hisparse_write_target` 取目标，使用同一份 `cache.slot_mapping`。组内各层共享行号，
各自的 KV 存储起点不同。后续层在运行自己的 SFA 前完成本层写入。

对请求的有效查询区间 `[a,b)`，首个新 KV 的逻辑位置为
`p = seq_lens[r] - (b - a)`。第 `j` 行只能看到 `p` 到 `p + j`。
准备算子从设备张量读取边界和实际长度，将可见的新位置 `t` 直接映射到
`slot_mapping[a + t - p]`。跨页时必须逐行查槽位。后续步按新的实际边界重新计算，
支持部分接受后的回滚重写。未来行、空槽和填充均无效。当前步整段都从交给
SparseKvPlan 的候选中去除，避免访问可能尚未回写或已失效的 Host 行。
历史 token 仍按 Resident 页表和 Hot 缓存状态解析。发布时统一处理 HMA 页间隔和同分顺序。

原始 D2H 使用同一 Resident 源页和每层偏移，目标是 Host 的
`mirror_slot_mapping`。保持 Core 的提交、等待和重写失效顺序。开启 MTP 时，
目标网络一次验证多行，独立草稿网络仍按 Core 的时序在下一步提交镜像。
混合预填充和草稿网络本身保留原生解析器。

### 复现和核对

在同一环境中分别加载第一、二阶段插件，使用第二阶段的同一份基准脚本。
先关闭诊断计时，使用相同参数、种子、输入和引擎调度方式。再单独开启
`--verify-copy` 采集图中的设备输入，校验每行实际选中的槽位、冷候选、
miss 描述符、最终 SFA 地址以及每层镜像的原始字节。该模式不产生计时数据。

```bash
B=benchmarks/hisparse/benchmark_glm52.py
python -m pytest -q --noconftest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse_ordered_plan.py
python benchmarks/hisparse/benchmark_plan.py
python "$B" run "$MODEL" s2d4.json --ordered --verify-copy --in-process --tp 1 --batch 1 \
  --input-len 16384 --output-len 12 --kv-cache-gib 0.34375
python "$B" run "$MODEL" s2d5.json --ordered --verify-copy --in-process --tp 1 --batch 1 \
  --input-len 16384 --output-len 20 --kv-cache-gib 0.5 --mtp 3
python "$B" compare ord15.json s2a15.json --ordered-baseline
```

### 950DT 实测

下表分别统计两个有序组的选择次数之和、11 个目标层的 D2H 字节数之和、
有序组五层的历史回填字节数之和。多行验证中的一条新 KV 可能被多条后续查询选择。
每个检查步都比对从实际 DMA 描述符还原的源槽位和目标槽位。所有字节一致，
每行完整 SFA 索引一致。没有一次新 KV 选择进入冷候选、miss 列表或回填目的地。

| 数据文件 | 检查步数 | 按位置统计的当前 KV 选择次数 | 当前 KV miss | D2H 字节 | 历史回填字节 |
| --- | ---: | --- | ---: | ---: | ---: |
| s2d4 | 10 | 20 | 0 | 126,720 | 6,650,496 |
| s2d5 | 18 | 144、108、72、36 | 0 | 912,384 | 9,251,712 |

普通解码的第 6、10 层组分别有 1,252 和 765 个历史 miss。MTP3 对应
1,736 和 1,087 个。时延跑分不启用上述诊断。真实减层模型在 MTP3 的
两轮 96 token 中验证了 570 个草稿，接受 0 个。部分接受、跨页后回到低地址、
拒绝后的槽位重写由独立设备用例构造。

三请求的热缓存微基准在同一进程使用相同物理 KV 地址，五轮各回放 200 次取中位数。
历史页表也持有本步有效页时，第一阶段已能命中 Resident，显式直达提供页表滞后时的
保护。此场景没有额外可省去的回填。解析全程的开销变化如下，单位为微秒。

| 每请求行数 | 原页表解析 | 使用真实写入槽位 | 其中准备算子变化 |
| ---: | ---: | ---: | ---: |
| 1 | 47.872 | 48.235 | 14.157 → 14.418 |
| 4 | 78.619 | 79.431 | 14.485 → 15.475 |

第一次编译时，查询和状态分支复用了同一局部变量名，Triton 无法合并
2048 和 1024 元素的向量，20 个新增用例全部编译失败。拆开两个变量后，
`logs/planS2b.test` 中 33 个用例全部通过。覆盖 1、2、3、4、8 行，int32
和 int64 槽位，Eager 和图回放。CPU 回归 678 项、379 个子测试通过，
26 个 Python 文件的 Ruff 检查和格式检查通过。

两份插件使用同一个编译产物，第一阶段使用 `git archive d820f0d3c -- vllm_ascend`
还原 Python 源码。分别在对应源码根目录运行，保持它位于 PYTHONPATH 首位。
整网参数沿用第一阶段对应编号，比较器要求两侧 `--ordered`、工作负载、
首次产出步和全部输出完全匹配。旧的 5、8 报告未包含调度字段，另跑了
`s1a5` 和 `s1a8` 作为同卡对照。以下为完整批次每请求 TPOT，单位 ms。

| 第一阶段 | 第二阶段 | 相同 token | 第一阶段 TPOT | 第二阶段 TPOT | 变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| ord15 | s2a15 | 480 | 8.5594 | 8.6199 | +0.71% |
| ord14 | s2a14 | 1,600 | 11.6969 | 11.7153 | +0.16% |
| s1a5 | s2a5 | 192 | 22.3491 | 21.2066 | −5.11% |
| s1a8 | s2a8 | 480 | 7.7268 | 7.7561 | +0.38% |
| s1b15 | s2b15 | 480 | 8.6853 | 8.5008 | −2.12% |
| s1b14 | s2b14 | 1,600 | 11.8005 | 11.7910 | −0.08% |

复测在一个租约的同一张卡上依次运行 s1b15、s1b14、s2b14、s2b15。
两轮 BF16 时延变化方向不同，无法据此推断整网稳定提速。第二阶段的直接目标是
新 KV 零 miss、SFA 直读和原有 D2H 逐字节正确，这三项在设备上均已通过。
