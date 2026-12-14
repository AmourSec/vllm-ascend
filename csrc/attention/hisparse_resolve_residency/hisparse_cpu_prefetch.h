// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include <torch/custom_class.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>

namespace vllm_ascend::hisparse {

// Older CANN runtimes can still load the extension and use the original MTE path.
struct PrefetchValueOps {
    using Op = aclError (*)(void*, uint64_t, uint32_t, aclrtStream);
    Op wait, write;
    static const PrefetchValueOps& get()
    {
        static void* lib = dlopen("libascendcl.so", RTLD_LAZY | RTLD_LOCAL);
        TORCH_CHECK(lib, "HiSparse prefetch worker requires libascendcl.so");
        static const PrefetchValueOps ops{reinterpret_cast<Op>(dlsym(lib, "aclrtValueWait")),
                                          reinterpret_cast<Op>(dlsym(lib, "aclrtValueWrite"))};
        TORCH_CHECK(ops.wait && ops.write, "HiSparse prefetch worker requires aclrtValueWait and aclrtValueWrite");
        return ops;
    }
};

// One object per bound follower and graph shape. All objects using the
// same staging buffers run on a single ordered stream. The binding retains
// the objects and their storage through the last graph replay.
class CpuPrefetch final : public torch::CustomClassHolder {
    friend class PrefetchWorker;
    using WriteBatch = int (*)(uint64_t*, uint64_t*, size_t*, size_t);
    static constexpr size_t HEADER = 64;
    static constexpr size_t READY_OFFSET = 32;

    static WriteBatch get_writer()
    {
        // Do not require the 950 driver at plugin import or on other SoCs.
        static void* library = dlopen("libascend_hal.so", RTLD_LAZY | RTLD_LOCAL);
        TORCH_CHECK(library, "HiSparse CPU prefetch requires libascend_hal.so");
        static auto writer = reinterpret_cast<WriteBatch>(dlsym(library, "halMemcpyBatch"));
        TORCH_CHECK(writer, "HiSparse CPU prefetch requires halMemcpyBatch");
        return writer;
    }

    at::Tensor host_, source_, counts_, packed_, staging_;
    WriteBatch writer_;
    const bool cpu_mapped_;
    std::atomic<int64_t> calls_{0}, rows_{0}, fallbacks_{0};

    // No Python, framework calls, stream waits or allocation inside the
    // replayed host function. Only the live compact prefixes are gathered.
    static void callback(void* opaque) noexcept
    {
        auto& task = *static_cast<CpuPrefetch*>(opaque);
        task.calls_.fetch_add(1, std::memory_order_relaxed);
        int32_t status = task.gather_and_write() ? 0 : 1;
        if (status) {
            task.fallbacks_.fetch_add(1, std::memory_order_relaxed);
        }
        // A separate, stream-ordered H2D publishes success only after the
        // payload write returns. Even a partial write falls back to MTE.
        std::memcpy(task.header_, &status, sizeof(status));
    }

    uint8_t* header_;
    const uint8_t* cache_;
    int32_t* src_;
    int32_t* sizes_;
    uint64_t destination_;
    size_t bytes_, capacity_, host_rows_, queries_, topk_;

    bool gather_and_write(bool publish_status = false, bool* payload_written = nullptr) noexcept
    {
        size_t used = 0;
        for (size_t q = 0; q < queries_; ++q) {
            const size_t count = sizes_[q];
            if (count > topk_ || count > capacity_ - used) {
                return false;
            }
            for (size_t col = 0; col < count; ++col) {
                const size_t index = src_[q * topk_ + col];
                if (index >= host_rows_) {
                    return false;
                }
                std::memcpy(header_ + HEADER + used * bytes_, cache_ + index * bytes_, bytes_);
                ++used;
            }
        }
        if (!used) {
            return true;
        }
        size_t bytes = used * bytes_;
        uint64_t from = reinterpret_cast<uint64_t>(header_ + HEADER);
        uint64_t to = destination_ + HEADER;
        if (publish_status) {
            // A successful transfer must publish status=0 before the separate ready
            // write becomes visible. The first payload DMA also resets the header.
            std::memset(header_, 0, HEADER);
            from -= HEADER;
            to -= HEADER;
            bytes += HEADER;
        }
        if (writer_(&to, &from, &bytes, 1) != 0) {
            return false;
        }
        rows_.fetch_add(used, std::memory_order_relaxed);
        if (payload_written) *payload_written = true;
        return true;
    }

    void* ready_address() const { return reinterpret_cast<void*>(destination_ + READY_OFFSET); }

public:
    // Weak registry entries can outlive a binding. c10 leaves an intrusive
    // object's allocation alive until its last weak reference is released.
    void release_resources() override
    {
        host_.reset();
        source_.reset();
        counts_.reset();
        packed_.reset();
        staging_.reset();
    }

public:
    CpuPrefetch(at::Tensor host, at::Tensor source, at::Tensor counts, at::Tensor packed, at::Tensor staging,
                bool is_cpu_mapped = false)
        : host_(host), source_(source), counts_(counts), packed_(packed), staging_(staging), writer_(get_writer()),
          cpu_mapped_(is_cpu_mapped)
    {
        TORCH_CHECK(host.device().is_cpu() && host.is_contiguous() && host.dim() == 2 &&
                    host.scalar_type() == at::kByte && host.size(1) > 0, "Invalid HiSparse Host byte rows");
        TORCH_CHECK(source.device().is_cpu() && counts.device().is_cpu() && source.is_contiguous() &&
                    counts.is_contiguous() && source.scalar_type() == at::kInt && counts.scalar_type() == at::kInt &&
                    source.dim() == 2 && counts.dim() == 1 && counts.size(0) == source.size(0) &&
                    (cpu_mapped_ || (source.is_pinned() && counts.is_pinned())), "Invalid HiSparse source rows or counts");
        TORCH_CHECK(packed.device().is_cpu() && packed.is_pinned() && packed.scalar_type() == at::kByte &&
                    packed.is_contiguous() && staging.device().type() == c10::DeviceType::PrivateUse1 &&
                    staging.scalar_type() == at::kByte && staging.is_contiguous() &&
                    packed.numel() == staging.numel() && packed.numel() > static_cast<int64_t>(HEADER),
                    "Invalid HiSparse prefetch staging storage");
        header_ = packed.data_ptr<uint8_t>();
        cache_ = host.data_ptr<uint8_t>();
        src_ = source.data_ptr<int32_t>();
        sizes_ = counts.data_ptr<int32_t>();
        destination_ = reinterpret_cast<uint64_t>(staging.data_ptr());
        bytes_ = host.size(1);
        capacity_ = (packed.numel() - HEADER) / bytes_;
        host_rows_ = host.size(0);
        queries_ = counts.numel();
        topk_ = source.size(1);
    }

    void submit()
    {
        TORCH_CHECK(!cpu_mapped_, "Mapped HiSparse jobs require the epoch mailbox");
        TORCH_CHECK(c10_npu::getCurrentNPUStream().device_index() == staging_.device().index(),
                    "HiSparse prefetch is bound to another NPU");
        aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
        // Submit through torch-npu's task queue so preceding nonblocking
        // descriptor copies are ordered before this host function.
        auto enqueue = [this, stream]() -> int {
            aclError rc = aclrtLaunchHostFunc(stream, callback, this);
            TORCH_CHECK(rc == ACL_SUCCESS, "HiSparse host function launch failed: ", rc);
            rc = aclrtMemcpyAsync(reinterpret_cast<void*>(destination_), HEADER, header_, HEADER,
                                  ACL_MEMCPY_HOST_TO_DEVICE, stream);
            TORCH_CHECK(rc == ACL_SUCCESS, "HiSparse prefetch status submission failed: ", rc);
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("HiSparseCpuPrefetch", enqueue);
    }

    void wait_ready()
    {
        TORCH_CHECK(!cpu_mapped_, "Mapped HiSparse jobs publish a nonblocking status");
        wait_for_completion(true);
    }

    void wait_payload()
    {
        // An epoch ticket owns all three packets. Only the next reservation
        // can clear them, after observing completion of the third packet.
        wait_for_completion(false);
    }

private:
    void wait_for_completion(bool reset)
    {
        const auto stream = c10_npu::getCurrentNPUStream();
        TORCH_CHECK(stream.device_index() == staging_.device().index(), "HiSparse prefetch wait on the wrong NPU");
        auto* ready = ready_address();
        const auto ops = PrefetchValueOps::get();
        auto enqueue = [ready, ops, stream, reset]() -> int {
            auto s = stream.stream(false);
            constexpr uint32_t waitEqual = 1;  // ACL_STREAM_WAIT_VALUE_EQ
            auto rc = ops.wait(ready, 1, waitEqual, s);
            TORCH_CHECK(rc == ACL_SUCCESS, "HiSparse aclrtValueWait failed: ", rc);
            if (reset) {
                rc = ops.write(ready, 0, 0, s);
                TORCH_CHECK(rc == ACL_SUCCESS, "HiSparse ready reset failed: ", rc);
            }
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("HiSparsePrefetchWait", enqueue);
    }

public:
    std::vector<int64_t> stats() const
    {
        return {calls_.load(), rows_.load(), fallbacks_.load()};
    }
};

// A shared geometry owns one worker and its coherent pinned mailbox. Bindings
// retain their jobs through graph retirement; the worker only retains active jobs.
// The graph publishes a binding ID after its descriptors. Snapshot mode adds
// an epoch in the high 32 bits and leaves the mailbox owned by the device.
// The graph owner must retire replays before destroying or rebinding this object.
class PrefetchWorker final : public torch::CustomClassHolder {
    enum class DescriptorMode { Blocking, Snapshot, Mapped };
    using Job = c10::intrusive_ptr<CpuPrefetch>;
    using Batch = std::array<Job, 3>;
    using WeakJob = c10::weak_intrusive_ptr<CpuPrefetch>;
    enum class Transfer { Serial, Grouped, Pipelined, Required };
    struct Registration {
        std::array<WeakJob, 3> jobs;
        Transfer transfer;
    };
    using DriverCopy = int (*)(uint64_t, size_t, uint64_t, size_t);
    const at::Tensor mailbox_;
    const bool cpu_mapped_;
    int64_t* flag_;
    aclrtContext context_{};
    aclrtStream worker_stream_{};
    const PrefetchValueOps ops_;
    DriverCopy copy_;
    const int device_;
    mutable std::mutex lifecycle_lock_;
    std::mutex lock_;
    std::condition_variable initialized_;
    std::vector<Registration> jobs_;
    std::thread thread_;
    std::atomic<bool> stopping_{false};
    std::atomic<int64_t> groups_{0}, recoveries_{0};
    at::Tensor snapshot_source_, snapshot_counts_;
    uint64_t source_address_{}, counts_address_{};
    size_t snapshot_rows_{}, snapshot_topk_{};
    std::atomic<DescriptorMode> descriptor_mode_{DescriptorMode::Blocking};
    std::atomic<uint64_t> completed_ticket_{0};
    std::atomic<bool> legacy_active_{false};
    std::atomic<int64_t> snapshots_{0}, snapshot_fallbacks_{0}, snapshot_bytes_{0};
    aclError start_error_{ACL_SUCCESS};
    bool started_{false};

    static DriverCopy get_driver_copy()
    {
        static void* lib = dlopen("libascend_hal.so", RTLD_LAZY | RTLD_LOCAL);
        TORCH_CHECK(lib, "HiSparse prefetch worker requires libascend_hal.so");
        static auto copy = reinterpret_cast<DriverCopy>(dlsym(lib, "drvMemcpy"));
        TORCH_CHECK(copy, "HiSparse prefetch worker requires drvMemcpy");
        return copy;
    }

    [[noreturn]] static void fail_closed(const char* operation, int64_t status) noexcept
    {
        // An unrecoverable device or protocol error must surface to the executor.
        // Continuing here would leave the captured wait blocked or consume stale KV.
        std::fprintf(stderr, "Fatal HiSparse prefetch worker error: %s (%lld)\n", operation,
                     static_cast<long long>(status));
        std::abort();
    }

    bool read_snapshot(const Batch& batch) noexcept
    {
        const auto& first = *batch[0];
        if (first.queries_ > snapshot_rows_ || first.topk_ != snapshot_topk_) return false;
        for (const auto& job : batch) {
            if (job->src_ != first.src_ || job->sizes_ != first.sizes_ ||
                job->queries_ != first.queries_ || job->topk_ != first.topk_) return false;
        }
        const auto count_bytes = first.queries_ * sizeof(int32_t);
        if (count_bytes) {
            if (copy_(reinterpret_cast<uint64_t>(first.sizes_), count_bytes, counts_address_, count_bytes) != 0)
                return false;
            snapshot_bytes_.fetch_add(count_bytes, std::memory_order_relaxed);
        }
        // Keep the original row stride. One transfer covers the last live
        // column and all earlier rows; empty trailing rows need no transfer.
        size_t source_elements = 0;
        for (size_t row = 0; row < first.queries_; ++row) {
            const size_t count = first.sizes_[row];
            if (count > snapshot_topk_) return false;
            if (count) source_elements = row * snapshot_topk_ + count;
        }
        const size_t source_bytes = source_elements * sizeof(int32_t);
        if (source_bytes) {
            if (copy_(reinterpret_cast<uint64_t>(first.src_), source_bytes, source_address_, source_bytes) != 0)
                return false;
            snapshot_bytes_.fetch_add(source_bytes, std::memory_order_relaxed);
        }
        return true;
    }

    void complete(CpuPrefetch& job, bool descriptors_valid, bool epoch_mode, bool required) noexcept
    {
        job.calls_.fetch_add(1, std::memory_order_relaxed);
        bool payload_written = false;
        const int32_t status = descriptors_valid && job.gather_and_write(true, &payload_written) ? 0 : 1;
        if (required && status) fail_closed("required snapshot gather or DMA failed", status);
        if (status) job.fallbacks_.fetch_add(1, std::memory_order_relaxed);
        std::memset(job.header_, 0, CpuPrefetch::HEADER);
        std::memcpy(job.header_, &status, sizeof(status));
        // Snapshot consumers choose staging or MTE from this single word.
        // The blocking consumer always waits for equality with one.
        const uint64_t ready = epoch_mode && status != 0 ? 2 : 1;
        std::memcpy(job.header_ + CpuPrefetch::READY_OFFSET, &ready, sizeof(ready));
        const uint64_t src = reinterpret_cast<uint64_t>(job.header_);
        const uint64_t dst = job.destination_;
        // A payload DMA already installed status=0. Empty and failed
        // transfers must install their status before publishing ready.
        if (payload_written || copy_(dst, sizeof(status), src, sizeof(status)) == 0) {
            const size_t offset = epoch_mode ? CpuPrefetch::READY_OFFSET : 0;
            const size_t length = epoch_mode ? sizeof(ready) : CpuPrefetch::HEADER;
            auto rc = copy_(dst + offset, length, src + offset, length);
            // A nonzero result can mean the waiter already consumed a partial
            // write. Retrying would release the next replay with stale data.
            if (rc != 0) fail_closed("ambiguous ready publication", rc);
            return;
        }
        // Only the status-only copy failed. Nothing has signalled the wait,
        // so the recovery stream can safely publish status and then ready.
        recoveries_.fetch_add(1, std::memory_order_relaxed);
        auto rc = ops_.write(reinterpret_cast<void*>(dst), status, 0, worker_stream_);
        if (rc == ACL_SUCCESS) rc = ops_.write(job.ready_address(), ready, 0, worker_stream_);
        if (rc == ACL_SUCCESS) rc = aclrtSynchronizeStream(worker_stream_);
        if (rc != ACL_SUCCESS) fail_closed("could not publish completion on recovery stream", rc);
    }

    // Partition the compact stream by ordinal, including when one query
    // accounts for almost all misses. Only the polling thread submits DMA.
    static bool gather_range(const Job* jobs, size_t layers, size_t begin, size_t end) noexcept
    {
        const auto& first = *jobs[0];
        size_t host_rows = first.host_rows_;
        for (size_t i = 1; i < layers; ++i) host_rows = std::min(host_rows, jobs[i]->host_rows_);
        const size_t width = first.bytes_;
        auto* dest = first.header_ + CpuPrefetch::HEADER + begin * layers * width;
        size_t left = end - begin;
        for (size_t row = 0; left && row < first.queries_; ++row) {
            const size_t count = first.sizes_[row];
            if (begin >= count) {
                begin -= count;
                continue;
            }
            const size_t take = std::min(left, count - begin);
            const auto* ids = first.src_ + row * first.topk_ + begin;
            for (size_t col = 0; col < take; ++col) {
                const size_t index = ids[col];
                if (index >= host_rows) return false;
                const size_t offset = index * width;
                for (size_t i = 0; i < layers; ++i) {
                    std::memcpy(dest, jobs[i]->cache_ + offset, width);
                    dest += width;
                }
            }
            left -= take;
            begin = 0;
        }
        return left == 0;
    }

    // One producer per geometry. The Batch remains pinned by run() until
    // all helpers have joined the group, including malformed packets.
    class GatherPool {
        static constexpr size_t LANES = 4;
        std::array<std::thread, LANES - 1> helpers_;
        std::mutex mutex_;
        std::condition_variable work_, done_;
        const Job* jobs_{};
        size_t layers_{};
        size_t rows_{}, pending_{};
        std::atomic<size_t> generation_{0};
        bool more_layers_{false};
        bool stop_{false}, valid_{true};

        void loop(size_t lane) noexcept
        {
            size_t seen = 0;
            std::unique_lock<std::mutex> lock(mutex_);
            for (;;) {
                work_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
                lock.unlock();
                const bool ok = gather_range(jobs_, layers_, rows_ * lane / LANES, rows_ * (lane + 1) / LANES);
                lock.lock();
                valid_ &= ok;
                if (!--pending_) done_.notify_one();
                if (more_layers_) {
                    // The next layer normally follows one H2D submission later.
                    // Recheck under the mutex before sleeping or reading the job.
                    lock.unlock();
                    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(400);
                    while (generation_.load(std::memory_order_relaxed) == seen) {
                        if (std::chrono::steady_clock::now() >= until) break;
                    }
                    lock.lock();
                }
            }
        }

    public:
        void start() noexcept
        {
            try {
                for (size_t i = 0; i < helpers_.size(); ++i)
                    helpers_[i] = std::thread(&GatherPool::loop, this, i + 1);
            } catch (const std::exception&) {
                close();  // The polling thread can handle the entire packet.
            }
        }

        void close() noexcept
        {
            {
                std::lock_guard<std::mutex> guard(mutex_);
                stop_ = true;
            }
            work_.notify_all();
            for (auto& thread : helpers_)
                if (thread.joinable()) thread.join();
        }

        bool gather(const Job* jobs, size_t layers, size_t rows, bool more) noexcept
        {
            if (rows < 2048 || !helpers_[0].joinable()) return gather_range(jobs, layers, 0, rows);
            std::unique_lock<std::mutex> lock(mutex_);
            jobs_ = jobs;
            layers_ = layers;
            rows_ = rows;
            more_layers_ = more;
            pending_ = helpers_.size();
            valid_ = true;
            ++generation_;
            lock.unlock();
            work_.notify_all();
            const bool ok = gather_range(jobs, layers, 0, rows / LANES);
            lock.lock();
            done_.wait(lock, [&] { return pending_ == 0; });
            jobs_ = nullptr;
            return ok && valid_;
        }
    } gather_pool_;

    static bool count_rows(const CpuPrefetch& first, size_t capacity, size_t& used) noexcept
    {
        for (size_t row = 0; row < first.queries_; ++row) {
            const size_t count = first.sizes_[row];
            if (count > first.topk_ || count > capacity - used) return false;
            used += count;
        }
        return true;
    }

    bool enqueue_payload(const Job* jobs, size_t layers, size_t rows, bool more) noexcept
    {
        if (!rows) return true;
        if (!gather_pool_.gather(jobs, layers, rows, more)) return false;
        const auto& first = *jobs[0];
        const size_t bytes = rows * layers * first.bytes_;
        auto* dst = reinterpret_cast<void*>(first.destination_ + CpuPrefetch::HEADER);
        return aclrtMemcpyAsync(dst, bytes, first.header_ + CpuPrefetch::HEADER, bytes,
                                ACL_MEMCPY_HOST_TO_DEVICE, worker_stream_) == ACL_SUCCESS;
    }

    void complete_mapped(const Batch& batch, Transfer transfer) noexcept
    {
        // Legacy grouped registrations interleave three layers in one packet.
        // Pipelined jobs have disjoint pinned and device packets of equal size.
        const size_t layers = transfer == Transfer::Grouped ? batch.size() : 1;
        size_t rows = 0;
        const bool valid = count_rows(*batch[0], batch[0]->capacity_ / layers, rows);
        std::array<bool, 3> success{};
        for (size_t i = 0; i < batch.size(); i += layers) {
            // Queue ready immediately behind this payload. While the device
            // copies it, the CPU gathers the next layer into a different slice.
            const bool ok = valid && enqueue_payload(batch.data() + i, layers, rows, i + layers < batch.size());
            // A required consumer only proceeds on 1. Never signal success
            // for missing data or leave an unsatisfiable wait in the graph.
            if (!ok && transfer == Transfer::Required) fail_closed("required mapped gather or DMA failed", i);
            std::fill_n(success.begin() + i, layers, ok);
            auto rc = ops_.write(batch[i]->ready_address(), ok ? 1 : 2, 0, worker_stream_);
            if (rc != ACL_SUCCESS) fail_closed("mapped ready publication", rc);
        }
        // The final ready retires all earlier writes on the same stream.
        // Drain once before reusing Host storage, even after a rejected copy.
        auto rc = aclrtSynchronizeStream(worker_stream_);
        if (rc != ACL_SUCCESS) fail_closed("mapped prefetch completion", rc);
        for (size_t i = 0; i < batch.size(); ++i) {
            auto& job = *batch[i];
            job.calls_.fetch_add(1, std::memory_order_relaxed);
            if (!success[i]) job.fallbacks_.fetch_add(1, std::memory_order_relaxed);
            else if (rows) job.rows_.fetch_add(rows, std::memory_order_relaxed);
        }
    }

    void run() noexcept
    {
        auto rc = aclrtSetCurrentContext(context_);
        if (rc == ACL_SUCCESS) rc = aclrtCreateStream(&worker_stream_);
        {
            std::lock_guard<std::mutex> guard(lock_);
            start_error_ = rc;
            started_ = true;
        }
        initialized_.notify_one();
        if (rc != ACL_SUCCESS) return;
        if (cpu_mapped_) gather_pool_.start();
        uint64_t previous_ticket = 0;
        for (;;) {
            // Poll without holding a physical core for an idle binding.
            const auto ticket = static_cast<uint64_t>(__atomic_load_n(flag_, __ATOMIC_ACQUIRE));
            if (ticket == 0 || ticket == previous_ticket) {
                if (stopping_.load(std::memory_order_acquire)) break;
                std::this_thread::sleep_for(std::chrono::microseconds(20));
                continue;
            }
            const auto mode = descriptor_mode_.load(std::memory_order_acquire);
            const bool epoch_mode = mode != DescriptorMode::Blocking;
            int64_t id;
            if (epoch_mode) {
                previous_ticket = ticket;
                id = static_cast<uint32_t>(ticket);
            } else {
                legacy_active_.store(true, std::memory_order_release);
                id = __atomic_exchange_n(flag_, 0, __ATOMIC_ACQ_REL);
            }
            if (!id) {
                if (epoch_mode) completed_ticket_.store(ticket, std::memory_order_release);
                else legacy_active_.store(false, std::memory_order_release);
                continue;
            }
            Batch batch;
            Transfer transfer;
            {
                std::lock_guard<std::mutex> guard(lock_);
                if (id < 1 || static_cast<uint64_t>(id) > jobs_.size()) fail_closed("unknown mailbox ID", id);
                const auto& registered = jobs_[id - 1];
                transfer = registered.transfer;
                for (size_t i = 0; i < batch.size(); ++i) {
                    batch[i] = registered.jobs[i].lock();
                    if (!batch[i]) fail_closed("expired HiSparse group binding", id);
                }
            }
            bool valid = true;
            if (mode == DescriptorMode::Snapshot) {
                snapshots_.fetch_add(1, std::memory_order_relaxed);
                valid = read_snapshot(batch);
                if (!valid) snapshot_fallbacks_.fetch_add(1, std::memory_order_relaxed);
            }
            if (cpu_mapped_ && transfer != Transfer::Serial) {
                complete_mapped(batch, transfer);
            } else {
                for (auto& job : batch) complete(*job, valid, epoch_mode, transfer == Transfer::Required);
            }
            groups_.fetch_add(1, std::memory_order_release);
            if (epoch_mode) completed_ticket_.store(ticket, std::memory_order_release);
            else legacy_active_.store(false, std::memory_order_release);
        }
        if (cpu_mapped_) gather_pool_.close();
        (void)aclrtDestroyStream(worker_stream_);
    }

    static bool overlaps(const at::Tensor& a, const at::Tensor& b)
    {
        if (!a.numel() || !b.numel()) return false;
        const auto x = reinterpret_cast<uintptr_t>(a.data_ptr());
        const auto y = reinterpret_cast<uintptr_t>(b.data_ptr());
        return x <= y ? y - x < a.nbytes() : x - y < b.nbytes();
    }

public:
    explicit PrefetchWorker(at::Tensor mailbox, bool is_cpu_mapped = false)
        : mailbox_(std::move(mailbox)), cpu_mapped_(is_cpu_mapped), ops_(PrefetchValueOps::get()), copy_(get_driver_copy()),
          device_(c10_npu::getCurrentNPUStream().device_index())
    {
        TORCH_CHECK(mailbox_.device().is_cpu() && (cpu_mapped_ || mailbox_.is_pinned()) && mailbox_.is_contiguous() &&
                    mailbox_.scalar_type() == at::kLong && mailbox_.numel() == 1,
                    "Invalid HiSparse prefetch mailbox");
        flag_ = mailbox_.data_ptr<int64_t>();
        TORCH_CHECK(reinterpret_cast<uintptr_t>(flag_) % alignof(int64_t) == 0, "Unaligned HiSparse mailbox");
        __atomic_store_n(flag_, 0, __ATOMIC_RELEASE);
        TORCH_CHECK(aclrtGetCurrentContext(&context_) == ACL_SUCCESS && context_, "Missing HiSparse ACL context");
        thread_ = std::thread([this] { run(); });
        std::unique_lock<std::mutex> guard(lock_);
        initialized_.wait(guard, [this] { return started_; });
        if (start_error_ != ACL_SUCCESS) {
            guard.unlock();
            thread_.join();
            TORCH_CHECK(false, "HiSparse prefetch worker startup failed: ", start_error_);
        }
    }

    ~PrefetchWorker() override
    {
        if (thread_.joinable()) stop_and_join();
    }

    void configure_snapshot(at::Tensor source, at::Tensor counts)
    {
        TORCH_CHECK(source.device().type() == c10::DeviceType::PrivateUse1 &&
                    source.device().index() == device_ && counts.device() == source.device() &&
                    source.scalar_type() == at::kInt && counts.scalar_type() == at::kInt &&
                    source.is_contiguous() && counts.is_contiguous() &&
                    source.dim() == 2 && counts.dim() == 1 &&
                    source.size(0) == counts.size(0) && source.size(1) > 0,
                    "HiSparse descriptor snapshot requires contiguous NPU int32 [rows, topk] and [rows]");
        std::lock_guard<std::mutex> guard(lock_);
        TORCH_CHECK(!stopping_.load(std::memory_order_acquire), "HiSparse prefetch worker is closed");
        TORCH_CHECK(!cpu_mapped_ && descriptor_mode_.load(std::memory_order_relaxed) == DescriptorMode::Blocking,
                    "HiSparse snapshot requires a worker with an unconfigured pinned mailbox");
        snapshot_source_ = std::move(source);
        snapshot_counts_ = std::move(counts);
        source_address_ = reinterpret_cast<uint64_t>(snapshot_source_.data_ptr());
        counts_address_ = reinterpret_cast<uint64_t>(snapshot_counts_.data_ptr());
        snapshot_rows_ = snapshot_source_.size(0);
        snapshot_topk_ = snapshot_source_.size(1);
        descriptor_mode_.store(DescriptorMode::Snapshot, std::memory_order_release);
    }

    // Python retains the SDK registration that maps this CPU allocation into
    // the device. All three Host views are checked together in add().
    void configure_mapped()
    {
        std::lock_guard<std::mutex> guard(lock_);
        TORCH_CHECK(!stopping_.load(std::memory_order_acquire), "HiSparse prefetch worker is closed");
        TORCH_CHECK(cpu_mapped_ && descriptor_mode_.load(std::memory_order_relaxed) == DescriptorMode::Blocking,
                    "HiSparse mapped mode requires an unconfigured MemFabric mailbox");
        descriptor_mode_.store(DescriptorMode::Mapped, std::memory_order_release);
    }

private:
    void drain_until_idle() const
    {
        const bool epoch_mode = descriptor_mode_.load(std::memory_order_acquire) != DescriptorMode::Blocking;
        const auto target = static_cast<uint64_t>(__atomic_load_n(flag_, __ATOMIC_ACQUIRE));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        for (;;) {
            if (epoch_mode) {
                if (completed_ticket_.load(std::memory_order_acquire) == target) return;
            } else if (__atomic_load_n(flag_, __ATOMIC_ACQUIRE) == 0 &&
                       !legacy_active_.load(std::memory_order_acquire)) {
                return;
            }
            TORCH_CHECK(std::chrono::steady_clock::now() < deadline,
                        "Timed out draining HiSparse prefetch ticket ", target,
                        ", last completed ", completed_ticket_.load());
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    void stop_and_join()
    {
        {
            std::lock_guard<std::mutex> guard(lock_);
            stopping_.store(true, std::memory_order_release);
        }
        thread_.join();
    }

public:
    // Call after the last producing graph has synchronized, with its bindings
    // still alive. A nonblocking device consumer can finish before follower 3.
    void drain() const
    {
        std::lock_guard<std::mutex> guard(lifecycle_lock_);
        if (thread_.joinable()) drain_until_idle();
    }

    // The caller may unmap the control region as soon as close returns.
    // A subsequent close or drain must not even read the mailbox.
    void close()
    {
        std::lock_guard<std::mutex> guard(lifecycle_lock_);
        if (!thread_.joinable()) return;
        drain_until_idle();
        stop_and_join();
    }

private:
    int64_t register_batch(const Batch& batch, Transfer transfer)
    {
        std::lock_guard<std::mutex> guard(lock_);
        TORCH_CHECK(!stopping_.load(std::memory_order_acquire), "HiSparse prefetch worker is closed");
        const bool required = transfer == Transfer::Required;
        const bool pipelined = transfer == Transfer::Pipelined || (required && cpu_mapped_);
        TORCH_CHECK(transfer == Transfer::Serial || required || cpu_mapped_,
                    "Asynchronous HiSparse jobs need mapped descriptors");
        TORCH_CHECK(!required || descriptor_mode_.load(std::memory_order_relaxed) != DescriptorMode::Blocking,
                    "Required HiSparse transfers need an epoch mailbox");
        TORCH_CHECK(!cpu_mapped_ || descriptor_mode_.load(std::memory_order_relaxed) == DescriptorMode::Mapped,
                    "Configure the MemFabric control region before registering jobs");
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto& j = batch[i];
            TORCH_CHECK(j && j->staging_.device().index() == device_ && j->destination_ % 32 == 0,
                        "HiSparse follower staging must be 32-byte aligned on the worker NPU");
            TORCH_CHECK(j->cpu_mapped_ == cpu_mapped_, "HiSparse job and worker descriptor modes must match");
            TORCH_CHECK(!required || j->capacity_ >= j->queries_ * j->topk_,
                        "Required HiSparse packet must fit the entire plan");
            if (transfer != Transfer::Serial) {
                TORCH_CHECK(!overlaps(j->packed_, j->host_) && !overlaps(j->packed_, mailbox_) &&
                            !overlaps(j->packed_, j->source_) && !overlaps(j->packed_, j->counts_),
                            "HiSparse gather output must not alias its inputs or mailbox");
            }
            if (cpu_mapped_) {
                TORCH_CHECK(j->source_.is_alias_of(mailbox_) && j->counts_.is_alias_of(mailbox_) &&
                            !overlaps(j->source_, mailbox_) && !overlaps(j->counts_, mailbox_) &&
                            !overlaps(j->source_, j->counts_), "Expected disjoint views in the MemFabric control region");
                TORCH_CHECK(j->src_ == batch[0]->src_ && j->sizes_ == batch[0]->sizes_ &&
                            j->queries_ == batch[0]->queries_ && j->topk_ == batch[0]->topk_,
                            "HiSparse followers must share the same mapped descriptor views");
            }
            for (size_t k = 0; k < i; ++k) {
                const auto& b = batch[k];
                if (pipelined) {
                    TORCH_CHECK(b->bytes_ == j->bytes_ && b->capacity_ == j->capacity_ &&
                                !overlaps(b->packed_, j->packed_) && !overlaps(b->packed_, j->host_) &&
                                !overlaps(j->packed_, b->host_),
                                "Pipelined HiSparse jobs require disjoint source packets and matching geometry");
                }
                if (transfer == Transfer::Grouped) {
                    TORCH_CHECK(b.get() != j.get() && b->bytes_ == j->bytes_ &&
                                b->destination_ == j->destination_ && b->header_ == j->header_ &&
                                b->staging_.numel() == j->staging_.numel() &&
                                b->packed_.is_alias_of(j->packed_) && b->staging_.is_alias_of(j->staging_),
                                "Grouped HiSparse jobs need identical packet views and row widths");
                } else {
                    TORCH_CHECK(b->destination_ + b->staging_.numel() <= j->destination_ ||
                                j->destination_ + j->staging_.numel() <= b->destination_,
                                "HiSparse followers require separate staging buffers");
                }
            }
        }
        TORCH_CHECK(jobs_.size() < UINT32_MAX, "HiSparse prefetch binding IDs exhausted");
        jobs_.push_back({{WeakJob(batch[0]), WeakJob(batch[1]), WeakJob(batch[2])}, transfer});
        return static_cast<int64_t>(jobs_.size());
    }

public:
    int64_t add(Job first, Job second, Job third)
    {
        return register_batch({std::move(first), std::move(second), std::move(third)}, Transfer::Serial);
    }

    int64_t add_grouped(Job first, Job second, Job third)
    {
        return register_batch({std::move(first), std::move(second), std::move(third)}, Transfer::Grouped);
    }

    int64_t add_pipelined(Job first, Job second, Job third)
    {
        return register_batch({std::move(first), std::move(second), std::move(third)}, Transfer::Pipelined);
    }

    int64_t add_required(Job first, Job second, Job third)
    {
        return register_batch({std::move(first), std::move(second), std::move(third)}, Transfer::Required);
    }

    std::vector<int64_t> stats() const { return {groups_.load(), recoveries_.load()}; }
    std::vector<int64_t> snapshot_stats() const
    {
        return {snapshots_.load(), snapshot_fallbacks_.load(), snapshot_bytes_.load()};
    }
};
} // namespace vllm_ascend::hisparse
