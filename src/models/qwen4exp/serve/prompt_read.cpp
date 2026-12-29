// src/models/qwen4exp/serve/prompt_read.cpp - how Flash-Next lends the prompt path its buffers: slots of the expert cache, or
// memory of its own, and gives them back.
#include "wavefire/core/gpu_mem_info.hpp"
#include "wavefire/core/host_plan.hpp"
#include "wavefire/core/loader.hpp"
#include "wavefire/models/qwen4exp/shared_names.hpp"
#include "prompt_read.hpp"
#include "slot_read.hpp"

#include <chrono>
#include <cstring>
#include <system_error>

namespace wavefire::models::qwen4exp::serve {

namespace {
// The ring depth of a read laid out for an idle card: deeper than any chunk needs, so the layout takes its own.
constexpr int kFullRing = 1 << 20;
}  // namespace

struct Engine::LoanEvents {
    LoanReturn& job;
    std::string error;
    bool copy_failed;

    // Snapshot the worker's error after acquiring done; reading its tail requires joining.
    explicit LoanEvents(LoanReturn& job)
        : job(job), copy_failed(job.done.load(std::memory_order_acquire) && !job.copy_error.empty()) {}

    bool failed() const { return copy_failed || !error.empty(); }
    void remember(cudaError_t status) {
        if (status == cudaSuccess) return;
        if (error.empty()) error = cudaGetErrorString(status);
        (void) cudaGetLastError();
    }

    serve_loans::LoanEvent query(size_t batch) {
        using serve_loans::LoanEvent;
        if (batch >= job.recorded.load(std::memory_order_acquire)) return LoanEvent::Pending;
        const cudaError_t status = cudaEventQuery(job.events[batch]);
        if (status == cudaSuccess) {
            // Retire the worker before the final batch can clear its entries.
            const size_t count = job.state.entries.size();
            if (loan_return_batch_end(batch * kLoanReturnBatch, count) == count) join();
            return LoanEvent::Landed;
        }
        if (status == cudaErrorNotReady) return LoanEvent::Pending;
        remember(status);
        return LoanEvent::Failed;
    }

    void join() {
        if (!job.worker.joinable()) return;
        job.worker.join();
        copy_failed = !job.copy_error.empty();
        if (!copy_failed || job.tail != nullptr) {
            const size_t recorded = job.recorded.load(std::memory_order_relaxed);
            cudaEvent_t last = job.tail;
            if (last == nullptr && recorded != 0) last = job.events[recorded - 1];
            if (last == nullptr) return;
            const cudaError_t status = cudaEventSynchronize(last);
            if (status == cudaSuccess) return;
            remember(status);
        }
        // A failed fence must not leave copies running against slots the next read can reuse.
        remember(cudaStreamSynchronize(job.stream));
    }
};

// The slots are lent just before the batched read. The synchronous return covers the paths that require the
// whole cache before their next window.
// Every participant gives its loan back here: the rows it lent are refilled into the same slots from the
// arena, the residency table is restored, and one upload puts it on every device.  A stage refills through
// its own cache and its own device - a slot refilled into the wrong cache would leave that stage's cache
// holding an expert it does not own, which is silent and produces plausible tokens.
// (split in two halves so a layer split can queue every stage's copies before it waits for any)
bool PromptRead::refill_issue(PfPart& p, std::string& e, bool assign) {
    const wavefire::core::OnDevice on(p.dev);
    for (const auto& [i, slot] : p.lent) {   // queued, one wait
        const uint8_t* b = rt_.srcp->blob(i / rt_.g.n_expert, i % rt_.g.n_expert);
        const int64_t nb = (int64_t) wavefire::kernels::cpu::expert_layout().blob_size(i / rt_.g.n_expert, i % rt_.g.n_expert);
        if (b == nullptr || !(p.cache->fill_slot_queued(slot, b, e, nb)))
            return false;
        if (assign) rt_.host_res[(size_t) i] = slot;
    }
    return true;
}

bool PromptRead::refill_wait(PfPart& p, std::string& e) {
    const wavefire::core::OnDevice on(p.dev);
    if (!p.cache->sync_queued(e)) return false;
    p.lent.clear();
    p.lent_chunk = 0;
    return true;
}

bool PromptRead::refill_one(PfPart& p, std::string& e) {
    if (p.lent.empty()) return true;
    if (ov_copied) {
        for (const auto& [i, slot] : p.lent) rt_.host_res[(size_t) i] = slot;
        p.lent.clear();
        p.lent_chunk = 0;
        ov_copied = false;
        return true;
    }
    // Use the parallel startup NVMe loader for non-resident lent experts (instead of serial mmap page faults).
    if (rt_.srcp == &rt_.src) {
        std::vector<std::pair<int32_t, int32_t>> pairs;
        std::vector<int32_t> slots;
        pairs.reserve(p.lent.size());
        slots.reserve(p.lent.size());
        for (const auto& [i, slot] : p.lent) {
            const int64_t layer = i / rt_.g.n_expert, ex = i % rt_.g.n_expert;
            if (rt_.src.resident_blob(layer, ex) == nullptr) {
                pairs.emplace_back((int32_t) layer, (int32_t) ex);
                slots.push_back(slot);
            }
        }
        if (!pairs.empty()) {
            const wavefire::core::OnDevice on(p.dev);
            const int dev = p.dev >= 0 ? p.dev : 0;
            const auto& lay = wavefire::kernels::cpu::expert_layout();
            std::string ferr;
            wavefire::core::LoadPlan reads;
            wavefire::core::Loader loader;
            bool ok = wavefire::core::plan_cache_slots(reads, rt_.src, *p.cache, dev, pairs.data(), slots.data(),
                                                     (int64_t) pairs.size(), ferr);
            if (ok) {
                // Rebuild with count = 0 so serving refills never inflate boot's LoadProgress total.
                wavefire::core::LoadPlan quiet;
                for (const auto& f : reads.files()) {
                    if (f.fd >= 0) (void) quiet.file_fd(f.fd);
                    else (void) quiet.file(f.path);
                }
                for (wavefire::core::LoadItem item : reads.items()) {
                    item.count = 0;
                    quiet.add(item);
                }
                ok = loader.run(quiet, ferr);
            }
            if (ok) {
                for (const auto& [i, slot] : p.lent) {
                    const int64_t layer = i / rt_.g.n_expert, ex = i % rt_.g.n_expert;
                    const uint8_t* b = rt_.src.resident_blob(layer, ex);
                    if (b != nullptr) {
                        const int64_t nb = (int64_t) lay.blob_size(layer, ex);
                        if (!p.cache->fill_slot_queued(slot, b, ferr, nb)) { ok = false; break; }
                    }
                }
                if (ok) ok = p.cache->sync_queued(ferr);
            }
            if (ok) {
                for (const auto& [i, slot] : p.lent) rt_.host_res[(size_t) i] = slot;
                p.lent.clear();
                p.lent_chunk = 0;
                return true;
            }
            e = "prompt refill loader: " + ferr;
            return false;
        }
    }
    return refill_issue(p, e) && refill_wait(p, e);
}

// the memory a read beside the decoding slots holds its buffers in, given back: Prefill exposes no wait for the
// prompt path's streams of its own, and another stream (a draft layer's K/V work during the read) may still read
// rows from the region
void PromptRead::free_own(PfPart& p) {
    if (p.own == nullptr) return;
    const wavefire::core::OnDevice on(p.dev);
    (void) cudaDeviceSynchronize();
    (void) cudaFree(p.own);
    rt_.repro_prompt_note(p.cache, 0);
    p.own = nullptr;
    p.own_bytes = 0;
    p.own_now = false;
    p.first_now = -1;   // laid out again at the next loan
}

// with several stages every stage's copies go out first (each card on its own link), then each is waited
// for - the same copies into the same slots, so the same cache; one stage: refill_one exactly.
bool PromptRead::refill(std::string& e) {
    int64_t n_lent = 0, n_parts = 0;
    for (PfPart& p : rt_.pf_parts)
        if (!p.lent.empty()) { n_lent += (int64_t) p.lent.size(); ++n_parts; }
    if (n_parts > 1) {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_issue(p, e)) return false;
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_wait(p, e)) return false;
    } else {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_one(p, e)) return false;
    }
    if (n_parts > 0) rt_.res_upload();
    ov_copied = false;
    return true;
}

bool Engine::begin_loan_return(PfPart& p, const std::vector<uint32_t>& hist) {
    // Only the single-slot doorbell path is known to send a temporarily missing expert to the CPU.
    LoanReturn& job = loan_return_;
    if (!loan_return_ready_ || !loan_part_complete_ || o.reproducible || o.adapt_swaps == 0 ||
        o.batch > 1 || o.no_pool || o.diag_fixed_experts ||
        turns || !stages.empty() || peer.valid() || !xpeers.empty() || !ver.loan_cpu_misses() ||
        d_res == nullptr || p.cache != &xcache || p.own != nullptr || p.lent.empty() ||
        srcp != &src || ba_job || xq_stage != 0 || !pending.empty() || job.state.active() || job.residency_pending)
        return false;

    auto entries = p.lent;
    order_loan_return(entries, hist, prof_rank);
    // An expert without a copy in RAM is read from the experts' file: on a PC whose RAM does not hold the whole loan the
    // first token would otherwise wait for the drive.  Until it is back, a window that needs it computes it on the CPU
    // from the mapped file, as any expert outside VRAM and RAM.
    const auto& layout = wavefire::kernels::cpu::expert_layout();
    std::vector<LoanReturn::Source> from;
    from.reserve(entries.size());
    int fd = -1;
    size_t n_file = 0, n_staged = 0;
    uint64_t largest = 0;
    for (const auto& [expert, slot] : entries) {
        const int64_t layer = expert / g.n_expert, id = expert % g.n_expert;
        if (xcache.device_slot(slot) == nullptr || host_res[(size_t) expert] != wavefire::core::kNotResident) return false;
        LoanReturn::Source s;
        s.bytes = (uint64_t) layout.blob_size(layer, id);
        s.ram = src.resident_blob(layer, id);
        s.pinned = s.ram != nullptr && src.pinned(layer, id);
        if (s.ram == nullptr) {
            int at = -1;
            if (!src.file_extent(layer, id, at, s.off) || (fd >= 0 && at != fd)) return false;
            fd = at;
            ++n_file;
        }
        if (!s.pinned) {
            ++n_staged;
            largest = std::max(largest, s.bytes);
        }
        from.push_back(s);
    }

    const wavefire::core::OnDevice on(0);
    if (job.stream == nullptr) {
        if (cudaStreamCreateWithFlags(&job.stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (n_staged > 0 && wavefire::core::RangeReader::buffer_bytes(largest) > job.staging_each) {
        if (job.staging != nullptr) (void) cudaFreeHost(job.staging);
        job.staging = nullptr;
        job.staging_each = 0;
        const uint64_t each = wavefire::core::RangeReader::buffer_bytes(largest);
        void* mem = nullptr;
        if (cudaHostAlloc(&mem, (size_t) (each * LoanReturn::kReaders + wavefire::core::RangeReader::kAlign), cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        job.staging = static_cast<uint8_t*>(mem);
        job.staging_each = each;
    }
    const size_t batches = (entries.size() + kLoanReturnBatch - 1) / kLoanReturnBatch;
    job.events.reserve(batches);
    while (job.events.size() < batches) {
        cudaEvent_t event = nullptr;
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        job.events.push_back(event);
    }
    job.t0 = std::chrono::steady_clock::now();
    job.state.begin(std::move(entries), host_res.size());
    job.recorded.store(0, std::memory_order_relaxed);
    job.done.store(false, std::memory_order_relaxed);
    job.halt.store(false, std::memory_order_relaxed);
    job.windows = 0;
    try {
        job.worker = std::thread([this, from = std::move(from), fd] {
            copy_loan_batches(from, fd);
            loan_return_.done.store(true, std::memory_order_release);
        });
    } catch (const std::system_error&) {
        job.state.clear();
        return false;
    }
    p.lent.clear();
    p.lent_chunk = 0;
    wavefire::log::info("wavefire batch", "async loan return: %zu slots, %zu of them from the file, batch %zu",
                      job.state.entries.size(), n_file, kLoanReturnBatch);
    return true;
}

// The return's worker.  Page-locked copies go out from here, a batch at a time.  The rest are read by threads that run
// ahead through the batches, each with a buffer of its own that it reuses once its copy has landed.  A batch counts as
// back when both kinds are.
void Engine::copy_loan_batches(const std::vector<LoanReturn::Source>& from, int fd) {
    LoanReturn& job = loan_return_;
    if (const cudaError_t device = cudaSetDevice(0); device != cudaSuccess) {
        job.copy_error = cudaGetErrorString(device);
        return;
    }
    const std::vector<LentEntry>& entries = job.state.entries;
    std::vector<size_t> staged;                                  // the entries the readers take, in order
    std::vector<size_t> left(job.events.size(), 0);              // per batch, those not back yet (under job.mu)
    for (size_t i = 0; i < from.size(); ++i)
        if (!from[i].pinned) {
            staged.push_back(i);
            ++left[i / kLoanReturnBatch];
        }
    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    std::mutex queue;            // the stream and the cache's counters take one thread at a time
    std::string read_error;      // the first reader's (under job.mu)
    const wavefire::core::RangeReader file(fd);
    const auto fail = [&](const std::string& what) {
        {
            const std::lock_guard<std::mutex> lock(job.mu);
            if (read_error.empty()) read_error = what;
            stop.store(true, std::memory_order_relaxed);
        }
        job.moved.notify_all();
    };
    const auto read_some = [&](int k) {
        cudaEvent_t landed = nullptr;
        cudaError_t status = cudaSetDevice(0);
        if (status == cudaSuccess) status = cudaEventCreateWithFlags(&landed, cudaEventDisableTiming | cudaEventBlockingSync);
        if (status != cudaSuccess) return fail(cudaGetErrorString(status));
        const uintptr_t base = ((uintptr_t) job.staging + wavefire::core::RangeReader::kAlign - 1) / wavefire::core::RangeReader::kAlign *
                               wavefire::core::RangeReader::kAlign;
        uint8_t* buf = reinterpret_cast<uint8_t*>(base + (uint64_t) k * job.staging_each);
        while (!stop.load(std::memory_order_relaxed) && !job.halt.load(std::memory_order_relaxed)) {
            const size_t at = next.fetch_add(1, std::memory_order_relaxed);
            if (at >= staged.size()) break;
            const size_t i = staged[at];
            const LoanReturn::Source& s = from[i];
            const uint8_t* bytes = buf;
            if (s.ram != nullptr) std::memcpy(buf, s.ram, (size_t) s.bytes);
            else bytes = file.read(buf, s.off, s.bytes);
            if (bytes == nullptr) {
                fail("an expert could not be read from the model file");
                break;
            }
            std::string error;
            {
                const std::lock_guard<std::mutex> lock(queue);
                if (xcache.fill_slot(entries[i].second, bytes, job.stream, error, (int64_t) s.bytes)) {
                    status = cudaEventRecord(landed, job.stream);
                    if (status != cudaSuccess) (void) cudaStreamSynchronize(job.stream);   // the buffer is still being read
                }
            }
            if (error.empty() && status == cudaSuccess) status = cudaEventSynchronize(landed);
            if (!error.empty() || status != cudaSuccess) {
                fail(!error.empty() ? error : std::string(cudaGetErrorString(status)));
                break;
            }
            {
                const std::lock_guard<std::mutex> lock(job.mu);
                --left[i / kLoanReturnBatch];
            }
            job.moved.notify_all();
        }
        (void) cudaEventDestroy(landed);
    };
    std::vector<std::thread> readers;
    try {
        for (int k = 0; k < LoanReturn::kReaders && (size_t) k < staged.size(); ++k) readers.emplace_back(read_some, k);
    } catch (const std::system_error&) {
        if (readers.empty()) fail("no thread to read the experts with");   // fewer readers still read them all
    }

    std::string error;
    size_t batch = 0;
    for (size_t first = 0; first < entries.size() && !job.halt.load(std::memory_order_relaxed); ++batch) {
        const size_t last = loan_return_batch_end(first, entries.size());
        cudaError_t status = cudaSuccess;
        {
            const std::lock_guard<std::mutex> lock(queue);
            for (size_t i = first; i < last && error.empty(); ++i)
                if (from[i].pinned) (void) xcache.fill_slot(entries[i].second, from[i].ram, job.stream, error, (int64_t) from[i].bytes);
            if (error.empty()) status = cudaEventRecord(job.events[batch], job.stream);
        }
        if (error.empty() && status == cudaSuccess) status = cudaEventSynchronize(job.events[batch]);
        if (error.empty() && status != cudaSuccess) error = cudaGetErrorString(status);
        if (error.empty()) {
            std::unique_lock<std::mutex> lock(job.mu);
            job.moved.wait(lock, [&] { return left[batch] == 0 || !read_error.empty() || job.halt.load(std::memory_order_relaxed); });
            if (left[batch] == 0) job.recorded.store(batch + 1, std::memory_order_release);
            else if (read_error.empty()) break;   // halted: this batch is not back
            else error = read_error;
        }
        if (!error.empty()) break;
        first = last;
    }
    stop.store(true, std::memory_order_relaxed);
    for (std::thread& t : readers) t.join();
    if (!error.empty()) {
        job.copy_error = error;
        // Fence the partial batch for draining, not for publication.
        (void) cudaGetLastError();
        const cudaEvent_t event = job.events[batch];
        if (cudaEventRecord(event, job.stream) == cudaSuccess) job.tail = event;
        else (void) cudaGetLastError();
    }
}

bool Engine::finish_loan_return(bool wait, std::string& e) {
    LoanReturn& job = loan_return_;
    if (!job.state.active() && !job.residency_pending) return true;
    const wavefire::core::OnDevice on(0);
    cudaError_t upload_error = cudaSuccess;
    auto upload = [&] {
        const cudaError_t status = res_put(d_res);
        job.residency_pending = status != cudaSuccess;
        if (job.residency_pending) {
            if (upload_error == cudaSuccess) upload_error = status;
            (void) cudaGetLastError();
        }
        return !job.residency_pending;
    };
    if (!job.state.active()) {
        if (upload()) return true;
    } else {
        LoanEvents events(job);
        const size_t total = job.state.entries.size();
        if (const auto restored = job.state.finish(wait, events, host_res, upload)) {
            const std::string& copy_error = job.copy_error.empty() ? events.error : job.copy_error;
            if (!copy_error.empty() || upload_error != cudaSuccess) {
                wavefire::log::warn("wavefire batch", "async loan return: %zu/%zu slots landed; copies: %s; residency: %s",
                                  *restored, total, copy_error.empty() ? "ok" : copy_error.c_str(),
                                  upload_error == cudaSuccess ? "ok" : cudaGetErrorString(upload_error));
            } else {
                wavefire::log::info("wavefire batch", "async loan return: restored %zu slots in %.0f ms, %zu windows before full publication",
                                  *restored, job.ms(), job.windows);
            }
            job.recorded.store(0, std::memory_order_relaxed);
            job.windows = 0;
            job.tail = nullptr;
            job.copy_error.clear();
        }
    }
    if (!job.residency_pending) return true;
    e = std::string("expert loan residency: ") + cudaGetErrorString(upload_error);
    return false;
}

bool Engine::halt_loan_return(std::string& e) {
    LoanReturn& job = loan_return_;
    if (!job.state.active() || pf_parts.size() != 1) return finish_loan_return(true, e);
    {
        const std::lock_guard<std::mutex> lock(job.mu);
        job.halt.store(true, std::memory_order_relaxed);
    }
    job.moved.notify_all();
    if (job.worker.joinable()) job.worker.join();   // with every copy it began landed
    std::vector<LentEntry>& entries = job.state.entries;
    const size_t back = std::min(job.recorded.load(std::memory_order_relaxed) * kLoanReturnBatch, entries.size());
    if (!job.copy_error.empty() || back == entries.size()) return finish_loan_return(true, e);
    PfPart& p = pf_parts[0];
    p.owed.insert(p.owed.end(), entries.begin() + (std::ptrdiff_t) back, entries.end());
    wavefire::log::info("wavefire batch", "async loan return: a new read after %.0f ms, %zu slots back, %zu owed", job.ms(), back, p.owed.size());
    if (back > job.state.published) {
        entries.resize(back);
        return finish_loan_return(true, e);
    }
    job.state.clear();   // all that landed is published already
    job.recorded.store(0, std::memory_order_relaxed);
    job.windows = 0;
    return finish_loan_return(true, e);
}

// What a read of `tokens` tokens on an idle card lacks for buffers of its own (lend's own-memory test, its chunk at the
// full ring depth): the free memory it wants beyond what the card has.  0 where lend would not take memory of its own.
uint64_t Engine::read_room_wanted(int64_t tokens) {
    if (tokens <= 0 || pf_parts.size() != 1 || !stages.empty() || pf_parts[0].first < 0) return 0;
    static const bool keep_loan = wavefire::core::exp_flag("beside_loan", 0) == 1;
    if (keep_loan) return 0;
    PfPart& p = pf_parts[0];
    const wavefire::core::OnDevice on(p.dev);
    const int64_t want = serve_loans::one_card_chunks(tokens, read_cap(), true, o.prefill_auto_fit).first;
    const uint64_t need = want > 0 ? wavefire::prefill::Prefill::bytes_needed(g, *p.ses, want) : 0;
    if (need == 0 || p.own_bytes >= need) return 0;
    size_t free_b = 0, total_b = 0;
    if (wavefire::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    // the held region goes back before a bigger one is taken (lend), so its bytes count as free
    const uint64_t free_now = (uint64_t) free_b + (p.own != nullptr ? p.own_bytes : 0);
    const uint64_t floor = ((uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20) + kOwnHeadroom;
    return own_buffers_fit(free_now, floor, need) ? 0 : floor + need - std::min<uint64_t>(free_now, floor + need);
}

// lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
// rounded up to 256), laid out in the last of the slots it may borrow - per participant, out of that
// participant's own cache, and marking only that participant's own layers
// `chunk` > 0: that chunk (a split read's), its first one `head` tokens (0: none)
bool PromptRead::lend(int64_t tokens, std::string& e, int64_t chunk, int64_t head) {
    // whether the slots decode while this part is read: it decides the layout, and read_part() reads the part alone
    // when it is false.  On a layer split the read is always exclusive so the windows wait and the loan sizes as on
    // an idle engine.
    beside_ = false;   // a read owns the card: the slots wait for it (the shared engine reads one prompt at a time)
    if (rt_.pf_parts.empty()) return true;                     // its own buffers: nothing to lend
    // the ring depth this read's layout uses; every size computed below (and the layout) follows it, and
    // the full depth is restored on the way out for the sizing done elsewhere
    wavefire::prefill::Prefill::set_ring_depth(beside_ ? rt_.kRingDecoding : kFullRing);
    struct RingReset { ~RingReset() { wavefire::prefill::Prefill::set_ring_depth(kFullRing); } } ring_reset;
    // what this segment needs, capped by the configured chunk: a request lends only what its own
    // prompt needs, so a large chunk costs a short prompt nothing
    // A bare `auto` reads a prompt in equal chunks of at most this many tokens: past a few thousand tokens
    // a chunk's cost per token stops falling (its experts stream once whatever its size) and then rises
    // with the chunk, so the rule is the fewest equal parts of at most this size, never a small tail.
    // `auto:N` and a fixed N keep the operator's number.  (Chunking changes the GEMM tiles and so the rounding of
    // a prompt's K/V; the answers can differ from another chunking by greedy near-ties.)
    int64_t cap = rt_.read_cap();
    // Loan limits beside decoding slots: the loan stays within kLendCapDecoding slots (they keep their experts in
    // the cache) and takes only slots whose expert has a RAM copy (a lent slot is refilled from RAM, never read
    // from the file, while the slots decode).  A read that runs alone, on an idle engine or while the slots wait
    // for it, lends as an idle engine does and may refill lent slots from the file: a chunk cut to the RAM copies
    // (few when RAM is short or the KV has taken the cache's tail) would stream the experts again every few
    // hundred tokens, and the waiting slots would wait for all of it.  A loan under kBesideChunkFloor is not worth
    // sharing the card for: the part reads alone, below.
    int64_t loan_lim = std::numeric_limits<int64_t>::max();
    if (beside_) {
        loan_lim = rt_.kLendCapDecoding;
        // the RAM-backed slots are the cache's last ones: those still live after the KV took its share
        if (rt_.src.complement_ready())
            loan_lim = std::min<int64_t>(loan_lim, std::max<int64_t>(0, rt_.src.resident_lent_slots() -
                                                                         (rt_.xcache.full_slots() - rt_.xcache.slots())));
    }
    if (loan_lim != std::numeric_limits<int64_t>::max() && !rt_.pf_parts.empty() && rt_.pf_parts[0].first >= 0) {
        // the loan must hold a chunk worth sharing the card: one under the floor streams a chunk's experts again for
        // fewer tokens than the slots' windows cost, so the part reads alone then, in the full ring, and they wait
        beside_ = rt_.part_slots(rt_.pf_parts[0], rt_.kBesideChunkFloor) <= loan_lim;
        if (beside_) {
            const int64_t lc = std::max<int64_t>(256, engine_local::biggest_chunk(cap, [&](int64_t t) {
                return rt_.part_slots(rt_.pf_parts[0], t) <= loan_lim;
            }));
            cap = std::min(cap, lc);
        } else {
            wavefire::prefill::Prefill::set_ring_depth(kFullRing);
        }
    }
    auto [want_full, head_tok] = serve_loans::one_card_chunks(tokens, cap, !beside_ && rt_.stages.empty(),
                                                           rt_.o.prefill_auto_fit);
    // a chunk the read must have: a split read's, or the one the read this continues had (if it fits)
    const int64_t fixed_chunk = chunk > 0 ? chunk : (resumed_chunk > 0 && resumed_chunk <= cap) ? resumed_chunk : 0;
    if (fixed_chunk > 0) {
        want_full = fixed_chunk;
        head_tok = chunk > 0 ? head : 0;
    }
    rt_.sp.set_head_chunk(head_tok);
    // the loans lie in every loaned part's cache for the shared chunk relend() chose (the least over the parts): a read
    // never asks for a bigger one
    bool loaned = false;
    for (const PfPart& p : rt_.pf_parts) loaned = loaned || p.first >= 0;
    const int64_t want = loaned && rt_.o.prefill_chunk > 0 ? std::min<int64_t>(want_full, rt_.o.prefill_chunk) : want_full;
    if (want <= 0) {
        e = "prefill: cannot lend buffers for an empty request segment";
        return false;
    }
    bool any = false;
    const int ring_now = (int) wavefire::prefill::Prefill::ring_slots_for(want);
    // `--exp beside_loan=1`: a read beside the decoding slots lends cache slots even when the card has room for its
    // buffers of its own, so the two ways are measured on one binary
    static const bool keep_loan = wavefire::core::exp_flag("beside_loan", 0) == 1;
    for (PfPart& p : rt_.pf_parts) {
        if (p.first < 0) continue;
        const int32_t first = std::max<int32_t>(p.first, (int32_t) (p.cache->slots() - rt_.part_slots(p, want)));
        // A read lends nothing when the card has room for its buffers of its own: its layout then sits outside the
        // cache, so no expert leaves its slot, nothing is refilled after the prompt and every window computes it
        // where it lies.  (The loan's guard, `move_routed_below`, needs the adaptive tier's usage table, which does not exist
        // when every expert is resident - the same case in which the card has room.)  One prompt path only: with
        // stages the read is exclusive and lends as idle.
        if (!keep_loan && (beside_ || rt_.stages.empty()) && rt_.pf_parts.size() == 1) {
            const wavefire::core::OnDevice on_own(p.dev);
            // the exact bytes of this chunk's layout at the ring depth set above (`part_slots` rounds them to slots)
            const uint64_t need = wavefire::prefill::Prefill::bytes_needed(rt_.g, *p.ses, want);
            size_t free_b = 0, total_b = 0;        // the free memory the fit test read; 0 when it did not read it
            bool mem_read = false;
            const uint64_t reserve = (uint64_t) std::max<int64_t>(0, rt_.o.vram_reserve_mib) << 20;
            // the headroom the slots' cells and any other allocation need while the read runs
            const uint64_t own_floor = reserve + rt_.kOwnHeadroom;
            // a bigger region than the part holds: the held one goes back first, so its bytes count as free below
            // (the prompt path is idle inside `lend`, and `relayout` needs nothing of an earlier layout)
            if (p.own != nullptr && p.own_bytes < need) free_own(p);
            if (p.own_bytes < need) {
                void* ptr = nullptr;
                mem_read = wavefire::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
                if (!mem_read) (void) cudaGetLastError();   // a refused read of the free memory: this code's own error
                const bool room = mem_read && own_buffers_fit((uint64_t) free_b, own_floor, need);
                bool kept = false;
                if (room) {
                    kept = cudaMalloc(&ptr, (size_t) need) == cudaSuccess;
                    if (!kept) (void) cudaGetLastError();   // a refused malloc: this code's own error
                }
                if (kept) {
                    p.own = ptr;
                    p.own_bytes = need;
                    rt_.repro_prompt_note(p.cache, (uint64_t) need);
                    wavefire::log::info("wavefire batch", "a read keeps its buffers in %.2f "
                                         "GiB of memory of its own and lends no cache slot",
                                      (double) need / 1073741824.0);
                }
            }
            if (p.own != nullptr) {   // the region holds this chunk: the layout sits on it
                // the adaptive tier's copies in flight land before the read starts, as on the loan path
                rt_.ba_join();
                if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
                // an earlier part of this prompt was read alone with a loan out: it goes back, table and all
                if (!p.lent.empty()) {
                    if (!refill_one(p, e)) return false;
                    rt_.res_upload();
                }
                if (!p.own_now || want != p.sp->chunk() || p.sp->ring_depth() != ring_now) {
                    if (!p.sp->relayout(want, p.own, need, e)) {
                        // the layout did not bind on the region: the read lends cache slots below
                        wavefire::log::warn("wavefire batch", "a read cannot lay its buffers "
                                             "out in memory of its own (%s): lending cache slots", e.c_str());
                        free_own(p);
                        e.clear();
                    } else {
                        p.own_now = true;
                        p.first_now = -1;   // no cache layout: the next loan from the cache always relayouts
                    }
                }
                if (p.own_now) {
                    p.lent_chunk = 0;
                    continue;   // nothing is lent: no table entry moves, nothing to upload, no slot to move out
                }
            }
            // the card has no room for the buffers, or their layout did not bind: the read lends cache slots below
            // the line below carries the sizes: a refused read of the free memory shows 0.00 and must leave no error
            if (!mem_read && wavefire::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
            wavefire::log::info("wavefire batch", "a read lends cache slots for a part of "
                                 "%lld tokens (chunk %lld): its buffers need %.2f GiB, %.2f GiB is free and %.2f GiB "
                                 "of it stays free",
                              (long long) tokens, (long long) want, (double) need / 1073741824.0,
                              (double) free_b / 1073741824.0, (double) own_floor / 1073741824.0);
        }
        std::vector<serve_loans::LentEntry> again;   // taken again: their slots hold no expert
        if (!p.lent.empty()) {
            // a re-plan (relend: the cache shrank or grew) leaves first_now at -1: the old layout may sit in unmapped slots
            if (want <= p.lent_chunk && p.sp->ring_depth() == ring_now && !ov_copied && p.first_now == first &&
                (fixed_chunk <= 0 || want == p.sp->chunk()))
                continue;   // its loan covers this (a fixed chunk must be the layout's)
            // the slots the new loan takes again are not refilled first (their experts would be
            // overwritten by the new layout): they join the new loan's list after the refill, and
            // their table entries stay kNotResident the whole time - an upload between here and the
            // marking loop (xq_drain's) would advertise prompt-buffer bytes as expert weights
            if (!ov_copied) {
                serve_loans::LoanSplit split = serve_loans::split_loan(p.lent, first);
                again = std::move(split.again);
                p.lent = std::move(split.back);
            }
            // only this participant's loan goes back: `refill` would return the other participants'
            // loans too, and their buffers are still laid out in their caches - marking those slots
            // resident again would hand the next window a prompt buffer in place of an expert
            if (!refill_one(p, e)) return false;
            for (const auto& t : again) p.lent.emplace_back(t);
        }
        const wavefire::core::OnDevice on(p.dev);
        if (beside_ && &p == &rt_.pf_parts[0] && p.lent.empty()) {
            rt_.ba_join();   // no adaptive copy lands in a slot it moves
            if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
            if (!rt_.move_routed_below(first, "prompt loan", e, &again)) return false;
            any = true;
        }
        if (want != p.sp->chunk() || first != p.first_now || p.sp->ring_depth() != ring_now) {
            // the layout straddles [device_slot(first), +part_bytes): the cache's mapped extent must
            // cover the whole span - a shrunk tail's slots keep their addresses but hold no segments
            const uint64_t off = (uint64_t) p.cache->bytes_of(first);
            const uint64_t span = rt_.part_bytes(p, first);
            if (off + span > (uint64_t) p.cache->mapped_bytes()) {
                e = "the prompt buffers do not fit the cache's mapped extent: slot " + std::to_string(first) +
                    " starts at " + std::to_string(off) + " bytes, the span is " + std::to_string(span) +
                    " bytes and " + std::to_string(p.cache->mapped_bytes()) + " are mapped";
                return false;
            }
            if (!p.sp->relayout(want, p.cache->device_slot(first), span, e)) return false;
            free_own(p);   // the layout has left its own memory
            p.first_now = first;
        }
        for (int64_t l = p.lb; l < p.le; ++l)              // this participant's layers only
            for (int64_t ex = 0; ex < rt_.g.n_expert; ++ex) {
                const size_t i = (size_t) (l * rt_.g.n_expert + ex);
                if (rt_.host_res[i] >= first) {
                    p.lent.emplace_back((int32_t) i, rt_.host_res[i]);
                    rt_.host_res[i] = wavefire::core::kNotResident;
                    any = true;
                }
            }
        p.lent_chunk = want;
    }
    if (any) rt_.res_upload();
    return true;
}


bool PromptRead::read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e) {
    progress_ = progress;
    // the drafter's K/V of each chunk's rows, which the prompt path hands over after the chunk
    const auto on_chunk = [this](const float* R_rows_in, int64_t T, int64_t p0, std::string& ce) -> bool {
        const float* R_rows = R_rows_in;
        std::vector<int32_t> nxt((size_t) T);
        for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = ids[(size_t) (p0 + t + 1)];
        // a layer split's rows sit on the last stage's card, maybe in its cache's elastic tail: VMM memory only that
        // card may read, and these cards have no peer access, so the drafter on CUDA0 gets them through pinned host
        // memory (the prompt path synchronised the stage's stream before this call).  The drafter reads only the rows
        // from its window on: the rows before it (cut to whole prefill groups) are never read, so they are not copied;
        // the rest go over in blocks through one pinned buffer, cut at the same group boundaries as one call would use.
        bool bounced = false;
        if (rt_.multi_gpu && rt_.mtp_on && !rt_.stages.empty()) {
            static constexpr int64_t kBounceRows = 2048;   // a multiple of the prefill group (kVerifySegMaxT at most)
            static_assert(kBounceRows % wavefire::kernels::kVerifySegMaxT == 0, "a block holds whole prefill groups");
            // the bounced prefill runs the drafter's prefill graphs too: the base table, as below
            const bool ok = drafter_prefill_at_base(rt_.vis_sel_off_,
                [&](int32_t off) { rt_.vis_table_shift(off); },
                [&] {
                    if (!rt_.mtp.use_main(ce)) return false;   // first_needed() is the main store's
                    const int64_t HCN = (int64_t) rt_.g.hc * rt_.g.n_embd;
                    const int64_t G = rt_.mtp.prefill_group();
                    const int64_t r0 = wavefire::core::split_bounce_first_row(rt_.mtp.first_needed(), p0, T, G);
                    if (r0 > 0 && !rt_.mtp.prefill(R_rows_in, nxt.data(), r0, p0, ce)) return false;   // never dereferenced, as on main
                    const int64_t blk = kBounceRows / G * G;
                    const size_t cap = (size_t) (kBounceRows * HCN) * sizeof(float);
                    if (cap > rt_.rows_host_bytes_) {
                        if (rt_.rows_host_ != nullptr) cudaFreeHost(rt_.rows_host_);
                        rt_.rows_host_ = nullptr;
                        rt_.rows_host_bytes_ = 0;
                        if (cudaHostAlloc(&rt_.rows_host_, cap, cudaHostAllocPortable) != cudaSuccess) {
                            (void) cudaGetLastError();
                            ce = "mtp prefill: pinned memory for the relayed rows refused";
                            return false;
                        }
                        rt_.rows_host_bytes_ = cap;
                    }
                    // one bounce buffer serves every block: reusing rows_host_ relies on prefill_cur's cudaStreamSynchronize(cs_),
                    // which ends each block's prefill before the next block's copy writes the buffer
                    for (int64_t off = r0; off < T; off += blk) {
                        const int64_t n = std::min<int64_t>(blk, T - off);
                        const size_t nbytes = (size_t) (n * HCN) * sizeof(float);
                        {
                            const wavefire::core::OnDevice on(rt_.stages.back()->dev);
                            if (cudaMemcpy(rt_.rows_host_, R_rows_in + (size_t) (off * HCN), nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ce = "mtp prefill: copying the rows off the last stage failed";
                                return false;
                            }
                        }
                        if (!rt_.mtp.prefill(static_cast<const float*>(rt_.rows_host_), nxt.data() + off, n, p0 + off, ce)) return false;
                    }
                    return true;
                });
            if (!ok) return false;
            bounced = true;
        }
        // batched through the prompt path when it can (one GPU: a layer split's drafter is on the last stage)
        const bool batched = rt_.mtp_on && !rt_.multi_gpu && rt_.sp.draft_kv(rt_.mtp, R_rows, nxt.data(), T, p0, ce);
        if (!ce.empty()) return false;
        if (rt_.mtp_on && !batched && !bounced) {
            // The drafter stages offset + cell (the base table's convention), while its prefill graphs bake the
            // table pointer they are given - and a picture read has moved it (see drafter_prefill_at_base).
            const bool ok = drafter_prefill_at_base(rt_.vis_sel_off_,
                [&](int32_t off) { rt_.vis_table_shift(off); },
                [&] { return rt_.mtp.prefill(R_rows, nxt.data(), T, p0, ce); });
            if (!ok) return false;
        }
        if (rt_.df_on) {   // the block drafter's context: the chunk's last rows, the ones its window can still reach
            const int64_t nt = rt_.sp.dflash2_tap_rows(T);
            const int64_t tail = p0 + T - nt;
            if (nt < T) rt_.dflash2.skip_prompt_gap(rt_.df_read_sess, tail);
            if (!rt_.dflash2.commit(1, rt_.df_read_sess, 0, (int) nt, tail, nullptr, ce)) return false;
        }
        if (rt_.dm_on) {   // the DMTP drafter's context: the same chunk rows
            const int64_t nt = rt_.sp.dflash2_tap_rows(T);
            if (!rt_.dmtp.commit(1, rt_.df_read_sess, 0, (int) nt, p0 + T - nt, nullptr, ce)) return false;
        }
        if (progress_) progress_(p0 + T);
        wavefire::core::progress_at("reading the prompt (batched), done up to token", p0 + T);
        wavefire::core::progress_beat();
        return true;
    };
    wavefire::prefill::Prefill& head = rt_.multi_gpu ? rt_.stages.back()->sp : rt_.sp;
    head.on_chunk = on_chunk;
    const SplitPlan split = split_plan(a0, b0, rt_.read_no_split_ ? "the read has pictures or the slot's own position table" : nullptr);
    bool ok = lend(b0 - a0, e, split.chunk, split.head);
    bool ran = true;
    if (ok) {
        if (split.chunk > 0) ok = read_split(a0, b0, split, ran, e);
        else ok = read_part(a0, b0, e);
        if (!ok && !ran) {   // the split could not start: the main card reads the part
            wavefire::log::warn("wavefire serve", "%s; read on CUDA0", e.c_str());
            e.clear();
            ok = read_part(a0, b0, e);
        }
    }
    head.on_chunk = nullptr;
    return ok;
}

// the whole part on the main card, in the prompt path's own chunks
bool PromptRead::read_part(int64_t a0, int64_t b0, std::string& e) {
    // no window runs meanwhile, so the CPU pool is free: it takes its share of the streamed experts
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share); }
    const bool ok = rt_.sp.run(ids + a0, b0 - a0, a0, e);
    if (lend_pool) rt_.sp.set_cpu_pool(nullptr);
    return ok;
}

void Engine::release_kept_own() {
    // a read claims its slot before it can lend a kept region, so the reclaim is ordered against the claim: swap the
    // regions out under the claim's lock - a read that claims after this finds them gone and lends fresh ones - then
    // give them back off the lock, where the device sync and the free run.
    struct Freed { void* ptr; int dev; const wavefire::core::ExpertCache* cache; };
    std::vector<Freed> freed;
    if (!reading_claims.reclaim_if_no_read([&] {
            for (PfPart& p : pf_parts) {
                if (p.own == nullptr) continue;
                freed.push_back({p.own, p.dev, p.cache});
                p.own = nullptr;
                p.own_bytes = 0;
                p.own_now = false;
                p.first_now = -1;   // laid out again at the next loan
            }
        })) return;
    for (const Freed& f : freed) {
        const wavefire::core::OnDevice on(f.dev);
        (void) cudaDeviceSynchronize();
        (void) cudaFree(f.ptr);
        repro_prompt_note(f.cache, 0);
    }
}

void PromptRead::take_owed() {
    for (PfPart& p : rt_.pf_parts) {
        p.lent.insert(p.lent.end(), p.owed.begin(), p.owed.end());
        p.owed.clear();
    }
}

bool Engine::return_owed(std::string& e) {
    // a loan still out goes back with its read, and what is owed with it
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty() || p.owed.empty()) return true;
    PromptRead back(*this, nullptr, nullptr, 0);
    back.take_owed();
    return back.refill(e);
}

bool PromptRead::finish(const std::vector<uint32_t>& hist, std::string& e, bool release_own) {
    // owed experts alone: no read has laid its buffers in their slots since the last one drained
    bool lent = false;
    for (const PfPart& p : rt_.pf_parts) lent = lent || !p.lent.empty();
    if (!lent) rt_.loan_part_complete_ = true;
    take_owed();
    if (!(rt_.pf_parts.size() == 1 && rt_.begin_loan_return(rt_.pf_parts[0], hist)) && !refill(e)) return false;
    rt_.loan_part_complete_ = false;
    // a read's own memory goes back: the elastic KV prices its ceiling on the free VRAM, so between requests it must not hold any
    if (release_own && !rt_.keep_own_)
        for (PfPart& p : rt_.pf_parts) free_own(p);
    return true;
}

}  // namespace wavefire::models::qwen4exp::serve
