#include "run.hpp"
#include "wavefire/models/qwen4exp/prefill/prefill.hpp"
#include "wavefire/models/qwen4exp/decode/mtp.hpp"
#include "wavefire/core/progress.hpp"
#include "wavefire/core/on_device.hpp"
#include "wavefire/kernels/cpu/expert_layout.hpp"
#include "wavefire/models/qwen4exp/geometry.hpp"
#include "wavefire/models/qwen4exp/decode/native_head.hpp"
#include "wavefire/core/peer_experts.hpp"
#include "wavefire/log.hpp"
#include "wavefire/platform/system.hpp"
#include <algorithm>
#include <thread>
#include <utility>
#include <vector>

namespace wavefire::prefill {
using namespace detail;

bool Prefill::Run::Chunk::publish_route(int64_t layer) {
    if (!route_snapshot.counts) return true;
    const size_t stride = (size_t) g.n_expert, offset = (size_t) layer * stride;
    if (cudaMemcpyAsync(route_snapshot.counts + offset, m.hist + offset, stride * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "prefill: could not read routing counts";
        return false;
    }
    if (cudaEventRecord(route_snapshot.ready[(size_t) layer], cs) != cudaSuccess) {
        cudaStreamSynchronize(cs);  // the copy still owns the host row until it finishes
        err = "prefill: could not record routing readiness";
        return false;
    }
    route_snapshot.recorded.store(layer, std::memory_order_release);
    return true;
}

bool Prefill::Run::Chunk::start_stream() {
    // Measured on a Windows 11 WDDM box (RTX 5060 Ti 16 GB on PCIe 3.0, CUDA 13.3): every per-layer
    // host readback of the routing counts costs ~32 ms regardless of the stream it rides on - D2H alone
    // with no events (6808 ms), events removed or not, on the compute stream or a side stream waiting
    // only the routing mark (6827 ms). 48 layers = ~1.5 s per chunk: prefill 5131 ms -> 6816 ms, and
    // the copies the snapshot saves cannot repay that. The same driver model batches submissions
    // wherever the platform layer reports that device memory pages out to system memory (Windows
    // and WSL2), so a readback in the middle of a working queue serializes it there and the
    // snapshot stays off until a cheaper host view of routing exists; elsewhere the flag is false
    // and the snapshot path runs unchanged.
    const bool readbacks_stall = wavefire::platform::gpu_memory_pages();
    if (stream_all && first_stage && single_chunk && LB == 0 && LE == g.n_layers && !ppc && m.hist_on
        && !readbacks_stall) {
        const size_t bytes = (size_t) g.n_layers * g.n_expert * sizeof(uint32_t);
        route_snapshot.stream = cs;
        uint32_t* counts = nullptr;
        if (cudaMallocHost((void**) &counts, bytes) == cudaSuccess) {
            route_snapshot.ready.resize((size_t) g.n_layers, nullptr);
            bool ready = true;
            for (cudaEvent_t& event : route_snapshot.ready) {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                    ready = false;
                    break;
                }
            }
            // A missing hint leaves the original streaming path available.
            if (ready) route_snapshot.counts = counts;
            else cudaFreeHost(counts);
        }
    }
    if (stream_all) {
        seq_start.assign((size_t) g.n_layers + 1, 0);
        std::vector<Stager::Job> js;
        for (int64_t l = LB; l < LE; ++l) {
            seq_start[(size_t) l] = seq.size();
            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                if (ppc && ppc->peer && ppc->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                int job = -1;
                const uint8_t* b = nullptr;
                if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)) {   // no host copy: from the peer
                    seq.push_back({(int32_t) l, e, nullptr, -1, m.ring_peer->slot_ptr(l, e)});
                    continue;
                }
                if (const uint8_t* rp = remote_blob(l, e)) {   // no pinned host copy: from the other card's cache
                    seq.push_back({(int32_t) l, e, nullptr, -1, rp});
                    continue;
                }
                {
                    b = m.src->blob(l, e);
                    if (!b) { err = "prefill: expert source has no blob"; return false; }
                    if (!m.src->pinned(l, e)) {
                        job = (int) js.size();
                        js.push_back(make_job(*m.src, l, e, b, (size_t) lay0.blob_size(l, e)));
                    }
                }
                seq.push_back({(int32_t) l, e, b, job, nullptr});
            }
        }
        for (int64_t l = LE; l <= g.n_layers; ++l) {
            seq_start[(size_t) l] = seq.size();
        }
        m.stager->start(std::move(js));
    }
    chunk_stager_done.st = stream_all ? m.stager.get() : nullptr;
    peer_async = remote_device >= 0 && m.peer_stage.setup(remote_device, (size_t) MAXBLOB());
    if (threaded_issue) {
        issuer = std::thread([this] {
            const core::OnDevice od(m.device);
            PinnedCopyDecision pinned_copy;
            // copies issued but not yet under an event: [run0, idx). The consumer sees an entry only once it is under one.
            size_t run0 = 0;
            int waited = -1;   // the slot whose `used` event the copy stream waited for last: one group's slots share it
            const auto close_run = [&](size_t end) {
                if (run0 == end) return;
                const int last = (int) ((end - 1) % (size_t) m.ring);
                cudaEventRecord(m.copied[last], m.copy);
                for (size_t k = run0; k < end; ++k) m.copied_of[k % (size_t) m.ring] = last;
                (void) cudaStreamQuery(m.copy);   // the copies and their event reach the card
                run0 = end;
                a_issued.store(end, std::memory_order_release);
            };
            for (size_t idx = 0; idx < seq.size(); ++idx) {
                if (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                    close_run(idx);
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                }
                const StreamEntry& en = seq[idx];
                const int sl = (int) (idx % (size_t) m.ring);
                const auto th = Clock::now();
                const bool skip = pinned_copy.skip(en, route_snapshot.counts != nullptr, m.stage_live[sl],
                    [&] { return cudaEventQuery(m.used[m.used_of[sl]]) == cudaSuccess; },
                    [&] { return route_snapshot.recorded.load(std::memory_order_acquire); },
                    [&](int32_t layer) -> const uint32_t* {
                        if (cudaEventQuery(route_snapshot.ready[(size_t) layer]) != cudaSuccess) return nullptr;
                        return route_snapshot.counts + (size_t) layer * g.n_expert;
                    });
                const size_t bytes = (size_t) lay0.blob_size(en.l, en.e);
                if (m.stage_live[sl] && m.used_of[sl] != waited) {
                    waited = m.used_of[sl];
                    cudaStreamWaitEvent(m.copy, m.used[waited], 0);
                }
                if (!skip) {
                    if (en.pdev != nullptr) {
                        if (peer_async) m.peer_stage.copy(m.stage_dev[sl], en.pdev, bytes, m.copy);
                        else cudaMemcpyPeerAsync(m.stage_dev[sl], m.device, en.pdev, remote_device, bytes, m.copy);
                        ++iss_dma;
                    } else if (en.job < 0) {
                        cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                        ++iss_dma;
                    } else {
                        close_run(idx);   // the wait below can be long
                        const uint8_t* hb = m.stager->wait(en.job);
                        cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                }
                m.stage_live[sl] = true;
                iss_ms += ms_since(th);
                if (!skip) ++iss_streamed;
                // the ring dependency holds for an entry the routing skipped too: it is under the run's event
                if (idx + 1 - run0 >= (size_t) kCopyRun || idx + 1 == seq.size() || seq[idx + 1].l != en.l || en.job >= 0)
                    close_run(idx + 1);
            }
        });
    }
    return true;
}

}  // namespace wavefire::prefill
