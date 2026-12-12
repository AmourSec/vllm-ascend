# Ascend 950DT 上的 GLM-5.2 HiSparse MTP=4–7 补测

每次生成 `m` 个草稿 token，目标模型以 `W=m+1` 行验证。四组实验的验证宽度依次为 5、6、7、8。使用保留前 11 个目标层和 1 个 MTP 层的 GLM-5.2 权重，TP1、B1、BF16 KV、FP8 indexer、每页 128 个 token。四个宽度都分配 16,384 行 Hot 缓存，以 32,768 个输入 token 运行，具体是否发生历史回填由逐步字节审计确认。

## 自然贪心的整网结果

TPOT 单位为 ms/token，越低越好。括号内给出相对上一列的变化，以时延不升为门槛。每一行的四种配置在同一个单卡租约中运行，按各自两轮共 180 个稳态步重算 TPOT。表中保留每档的首轮测量。

| MTP | 原生 HiSparse | 第一阶段 | 第二阶段 | 第三阶段 | 接受 / 验证草稿数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 25.6289 | 26.2131（+2.28%） | 26.3241（+0.42%） | 26.8546（+2.02%） | 0 / 760 |
| 5 | 30.8808 | 34.7854（+12.64%） | 31.3301（−9.93%） | 32.6253（+4.13%） | 0 / 950 |
| 6 | 36.8498 | 36.0617（−2.14%） | 38.6087（+7.06%） | 36.1335（−6.41%） | 0 / 1,140 |
| 7 | 38.6213 | 41.5418（+7.56%） | 39.7565（−4.30%） | 41.9966（+5.63%） | 0 / 1,330 |

每档 192 个自然输出 token、首次产出步、后续逐步发出数量和草稿计数在四条路径上都一致。各阶段分别对齐了原生的 768 个输出位置。第三阶段相对第二阶段仅在 MTP=6 通过首轮时延门槛。减层模型在本提示上自然接受率为零，这些 TPOT 适用于全拒绝路径。

MTP=5 首轮按第三阶段到原生的顺序运行，第一阶段比原生慢 12.64%。因此在新租约中按原生到第三阶段的顺序复测全部四条路径。复测 TPOT 依次为 **31.6007、30.4006、32.6164、32.0590 ms/token**，相对上一列的变化依次为 **−3.80%、+7.29%、−1.71%**。各阶段的 192 个输出仍与首轮原生完全相同。两轮相邻阶段的性能变化方向均相反，MTP=5 未显示可重复的端到端收益。四档首轮共 12 个相邻阶段对照，4 个通过时延不升门槛。MTP=5 复测的 3 个对照中有 2 个通过。

自然审计中的 24 个 token 也都与同深度原生输出的前缀一致。以下统计取自每档 22 个保留 KV 的非终止解码步。历史回填覆盖层 6–10，当前 KV 写回覆盖全部 11 个目标层，暂存与 MTE 行数取自层 7–9 的实际消费。

| MTP | 历史回填核对字节 | 当前 KV 写回核对字节 | 从预取暂存区消费的行 | MTE 回退行 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 15,619,968 | 1,393,920 | 5,525 | 3,190 |
| 5 | 16,003,584 | 1,672,704 | 7,388 | 1,549 |
| 6 | 16,381,440 | 1,951,488 | 7,537 | 1,601 |
| 7 | 16,727,040 | 2,230,272 | 7,672 | 1,661 |

## 受控部分接受结果

每档实际经过 12 次完整的草稿验证，每步接受前 `m−1` 个草稿并拒绝最后一个。四档共接受 216 个、拒绝 48 个。独立运行的原生 HiSparse 使用同一策略，四档合计 268 个输出 token 与第三阶段逐个一致，草稿计数也一致。每档前 11 个解码步均完成目标 KV 字节核对，结束步核对实际输出和计数。

| MTP | 输出一致数 | 接受 / 验证 | 历史回填核对字节 | 当前 KV 写回核对字节 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 49 / 49 | 36 / 48 | 16,670,592 | 696,960 |
| 5 | 61 / 61 | 48 / 60 | 18,316,800 | 836,352 |
| 6 | 73 / 73 | 60 / 72 | 19,434,240 | 975,744 |
| 7 | 85 / 85 | 72 / 84 | 20,808,576 | 1,115,136 |

## 阶段快照和运行环境

四组对照共用 vLLM Core `9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`、CANN 和权重。每个阶段在自己的快照目录启动独立 Python 进程，从该目录加载插件和自定义算子。用同一个绝对路径调用支持 MTP=4–7 的整网基准。权重裁剪和运行环境的构建步骤见[环境和权重](README.md#环境和权重)。

| 对照 | 插件目录 | 源码提交 | 整网开关 |
| --- | --- | --- | --- |
| Native | `stage1` | `d820f0d3c` | 默认 HiSparse，原生 QLI |
| 第一阶段 | `stage1` | `d820f0d3c` | `--ordered` |
| 第二阶段 | `stage2ref` | `6177594b9` | `--ordered`，当前 KV 使用真实写入槽位 |
| 第三阶段 | `stage3final` | `ab8eaaab7` | `--ordered --cpu-prefetch` |

在单卡租约的 Bash 环境中执行下面的命令。实测使用 `mtp47/driver` 的冻结版基准完成自然计时和自然审计，使用 `mtp47/accepted` 的基准完成受控审计。后者对应本分支的 `benchmark_glm52.py`，也支持相同参数的自然生成。每次复现新建结果目录，跨租约运行时沿用该目录。

```bash
cd /home/w00693971/kv-hisparse-1211
source runenv.sh
ROOT=$PWD
BENCH="$ROOT/mtp47/accepted/benchmarks/hisparse"
MODEL=/home/w00693971/glm52-11-mtp
OUT=$(mktemp -d "$ROOT/mtp47/reproduction.XXXXXX")
export HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn

plugin_python() (
    set -e
    cd "$ROOT/$1"
    shift
    export PYTHONPATH="$PWD:$BENCH:${PYTHONPATH:-}"
    source vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash
    python "$@"
)

common=(--in-process --tp 1 --batch 1 --input-len 32768 --seed 42
        --max-num-batched-tokens 2048 --host-pool-gib 4 --kv-cache-gib 0.875
        --kv-cache-dtype bfloat16)
run_glm() {
    local snapshot=$1 report=$2 m=$3
    shift 3
    plugin_python "$snapshot" "$BENCH/benchmark_glm52.py" run "$MODEL" \
        "$OUT/mtp${m}_${report}.json" "${common[@]}" --mtp "$m" "$@"
}
```

## 自然生成和整网计时

使用固定种子生成相同的提示 token，温度为 0，每轮完整生成 96 个 token，重复两轮。目标模型捕获 `FULL_DECODE_ONLY` 图，捕获大小为 `B×W`，草稿模型采用 eager。计时前先用同一提示生成一个 token 预热前缀缓存。每轮在请求产出首个 token 后跳过 4 个满批解码步，记录后续满批且尚未结束的同步 `engine.step()`。TPOT 为这些步的总毫秒数乘以批量，再除以实发 token 总数。预填充、首个输出和结束步均在计时窗口之外。

```bash
timed=(--output-len 96 --repeats 2 --warmup-steps 4)
for m in 4 5 6 7; do
    if (( m % 2 == 0 )); then
        run_glm stage1      native "$m" "${timed[@]}"
        run_glm stage1      s1     "$m" "${timed[@]}" --ordered
        run_glm stage2ref   s2     "$m" "${timed[@]}" --ordered
        run_glm stage3final s3     "$m" "${timed[@]}" --ordered --cpu-prefetch
    else
        run_glm stage3final s3     "$m" "${timed[@]}" --ordered --cpu-prefetch
        run_glm stage2ref   s2     "$m" "${timed[@]}" --ordered
        run_glm stage1      s1     "$m" "${timed[@]}" --ordered
        run_glm stage1      native "$m" "${timed[@]}"
    fi
done
```

每个深度分别核对四份报告的提示 SHA-256、首个输出所在步、两轮全部输出 ID、每步发出的 token 数及草稿计数。比较相邻阶段时，以候选 TPOT / 基线 TPOT ≤ 1 为性能门槛。例如复查第二阶段应运行下列命令。

```bash
python "$BENCH/benchmark_glm52.py" compare "$OUT/mtp4_s1.json" "$OUT/mtp4_s2.json" \
    --ordered-baseline --max-tpot-ratio 1
```

## 自然与受控的 KV 审计

自然审计保留模型的草稿接受逻辑，生成 24 个 token，输出 ID 可与同深度 Native 计时报告的前 24 个逐一比较。受控审计在相同模型上把前 `m−1` 个草稿位置的接受率设为 1，最后一个设为 0。一次目标验证因此发出 `m−1` 个已接受 token 和一个替代 token。输出预算取 `1+12m`，覆盖首个 token 和 12 个完整验证步。用每步实发数量和接受、拒绝总数核验部分接受是否发生，再检查连续步骤中的实际 KV 槽位。

```bash
for m in 4 5 6 7; do
    audit=(--ordered --cpu-prefetch --verify-copy --repeats 1)
    run_glm stage3final audit   "$m" "${audit[@]}" --output-len 24
    run_glm stage3final partial "$m" "${audit[@]}" --output-len "$((1 + 12 * m))" \
        --audit-accepted-drafts "$((m - 1))"
    plugin_python stage1 "$ROOT/mtp47/native_partial.py" "$BENCH" "$MODEL" "$m" \
        "$OUT/mtp${m}_partial_native.json"
done
python "$ROOT/mtp47/compare_native_partial.py" --results "$OUT"
```

审计在各个非终止解码步读取实际张量，检查被选中的当前 KV 是否命中各自 lane 的真实写入槽位及因果边界，核对历史 Host→Hot 回填和当前 KV 写回 Host 的字节，并统计 IndexShare 跟随层消费的预取行和回退行。这两类报告只用于功能核验。模型的自然接受率和 TPOT 取自自然生成报告。

## 设备专项

Plan 用例组合四个验证宽度、int32/int64 写入槽位、eager/图回放，覆盖部分接受后的跨页重写及请求换序。QLI 在 B1、32 个索引头下对照原生 V2 和有序实现，覆盖三个上下文长度及截止分数有并列、无并列两种输入。两条路径都在 eager 和图回放中核对 TopK，有序实现另核对截止位标记，并用标记还原顺序后与原生输出逐项比较。设备事件计时每图 8 次调用，每轮 50 次回放，报告 9 轮单次调用耗时的中位数和原生/有序耗时比。

```bash
plan_test="$ROOT/mtp47/driver/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse_ordered_plan.py"
plugin_python stage3final -m pytest -q --noconftest "$plan_test" \
    -k 'test_current_kv_uses_causal_write_slots_across_partial_acceptance and 16384'

qli=(benchmarks/hisparse/benchmark_ordered_qli.py --batch 1 --heads 32
     --widths 5 6 7 8 --lengths 2048 16384 32768 --rounds 9 --iterations 50 --calls-per-graph 8)
plugin_python stage3final "${qli[@]}" > "$OUT/qli_ties.log"
plugin_python stage3final "${qli[@]}" --no-ties > "$OUT/qli_distinct.log"
```

950DT 上的 16 项 Plan 用例均通过。整网基准的服务器单元测试通过 18 项及 37 个子测试。
QLI 共 24 个组合，eager 和图回放的还原顺序均与原生逐列一致。所有组合的有序实现均通过九轮中位耗时不高于原生的门槛。

| 上下文长度 | 验证宽度 | 有阈值并列的加速比范围 | 无阈值并列的加速比范围 |
| ---: | --- | ---: | ---: |
| 2,048 | 5–8 | 1.171–1.198× | 1.172–1.194× |
| 16,384 | 5–8 | 1.099–1.101× | 1.096–1.099× |
| 32,768 | 5–8 | 1.090–1.096× | 1.087–1.094× |
