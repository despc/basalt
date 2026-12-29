// src/models/hy4flash/session_ring.cpp - Session expert ring and file reads, the CPU share and plan, share layers and the away staging, and the zero-copy checks.
#include "models/hy4flash/session_internal.hpp"
#ifndef _WIN32
#include <unistd.h>
#endif

namespace basalt::models::hy4flash {

// The bytes the prompt products read past the last expert of a buffer of blobs: the last row of a matrix whose rows are not a
// multiple of 256 values is read on to the next multiple (zeros there, as a stray scale could be a NaN)
bool Session::layer_zero_copy(const ExpertLayer& el) const {
    namespace mmq = basalt::prefill::mmq;
    return mmq::built() && mmq::supported(el.gu_type) && mmq::supported(el.d_type) &&
           mmq::read_past_bytes(el.gu_type, g_.n_latent) == 0 && mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
}

bool Session::all_layers_zero_copy() const {
    if (tier_n_c_ <= 0) return false;
    for (int l = tier_lo_c_; l < tier_lo_c_ + tier_n_c_; ++l)
        if (!layer_zero_copy(m_.pack().experts[(size_t) l])) return false;
    return true;
}

bool Session::all_card_layers_exl3() const {
    if (tier_n_c_ <= 0) return false;
    for (int l = tier_lo_c_; l < tier_lo_c_ + tier_n_c_; ++l)
        if (!layer_is_exl3(m_.pack().experts[(size_t) l])) return false;
    return true;
}

size_t Session::expert_past() const {
    namespace mmq = basalt::prefill::mmq;
    size_t past = 16;
    for (const ExpertLayer& el : m_.pack().experts) {
        if (mmq::supported(el.gu_type)) past = std::max(past, mmq::read_past_bytes(el.gu_type, g_.n_latent));
        if (mmq::supported(el.d_type)) past = std::max(past, mmq::read_past_bytes(el.d_type, g_.n_ff_exp));
    }
    return past;
}

int Session::ring_target_cap(int R) const {
    if (!tier_ || !tier_->share_for(0)) return g_.n_expert;
    const std::vector<uint8_t> away = away_of(0, std::vector<int64_t>((size_t) g_.n_expert, std::max<int64_t>(1, (int64_t) R * g_.n_used / g_.n_expert)), R);
    int local = 0;
    for (uint8_t a : away) local += !a;
    return std::clamp(local + kStageExperts, kRingMinExperts, g_.n_expert);
}

bool Session::ring_open(int want_cap, bool allow_shrink) {
    const size_t past = expert_past();
    int cap = std::clamp(want_cap > 0 ? want_cap : g_.n_expert, kRingMinExperts, g_.n_expert);
    // a paging driver grants a ring the card cannot hold, so its room is read first (vram_fits)
    if (!vram_fits(expert_ring_bytes(cap)) || cudaMalloc((void**) &ring_, expert_ring_bytes(cap)) != cudaSuccess) {
        cudaGetLastError();
        ring_ = nullptr;
        if (!allow_shrink) return false;
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return false;
        const uint64_t floor = (tier_ ? tier_->free_floor() : 0) + (64ull << 20);
        if (free_b <= floor + past || stride_ == 0) return false;
        int fit = (int) ((free_b - floor - past) / (2 * stride_));
        fit = std::min(fit, cap) / kStageExperts * kStageExperts;
        while (fit >= kRingMinExperts) {
            if (vram_fits(expert_ring_bytes(fit)) && cudaMalloc((void**) &ring_, expert_ring_bytes(fit)) == cudaSuccess) {
                cap = fit;
                break;
            }
            cudaGetLastError();
            ring_ = nullptr;
            fit -= kStageExperts;
        }
        if (!ring_) return false;
    }
    if (cudaMemset((uint8_t*) ring_ + 2 * (size_t) cap * stride_, 0, past) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(ring_);
        ring_ = nullptr;
        return false;
    }
    ring_cap_ = cap;
    for (int i = 0; i < 2; ++i) {
        if (cudaEventCreateWithFlags(&ring_copied_[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ring_done_[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventRecord(ring_done_[i], stream_) != cudaSuccess) {
            cudaGetLastError();
            ring_close();
            return false;
        }
    }
    ring_layer_[0] = ring_layer_[1] = -1;
    ring_done_flag_[0] = ring_done_flag_[1] = true;
    ring_ok_[0] = ring_ok_[1] = false;
    away_.assign((size_t) (g_.n_layers - g_.n_dense), {});
    if (ring_cap_ < g_.n_expert)
        basalt::log::info("basalt hy4flash", "expert ring: %d of %d experts per layer (%.2f GiB)",
                          ring_cap_, g_.n_expert, (double) expert_ring_bytes(ring_cap_) / 1073741824.0);
    return true;
}

void Session::ring_worker(int dev) {
    int cur_dev = dev;
    cudaSetDevice(cur_dev);
    for (;;) {
        int tl = -1, job_dev = cur_dev;
        {
            std::unique_lock<std::mutex> lk(ring_m_);
            ring_cv_.wait(lk, [this] { return !ring_q_.empty() || ring_stop_; });
            if (ring_q_.empty() && ring_stop_) return;
            tl = ring_q_.front().first;
            job_dev = ring_q_.front().second;
            ring_q_.pop_front();
            ring_busy_ = true;
        }
        if (job_dev != cur_dev) {
            cudaSetDevice(job_dev);
            cur_dev = job_dev;
        }
        const int slot = tl & 1;
        const double t0 = now_ms();
        const bool ok = ring_copy(tl);
        t_ring_ms_ += now_ms() - t0;
        {
            std::lock_guard<std::mutex> lk(ring_m_);
            ring_ok_[slot] = ok;
            ring_done_flag_[slot] = true;
            ring_busy_ = false;
        }
        ring_cv_.notify_all();
    }
}

void Session::ring_wait_idle() {
    if (!ring_thr_.joinable()) return;
    std::unique_lock<std::mutex> lk(ring_m_);
    ring_cv_.wait(lk, [this] { return ring_q_.empty() && !ring_busy_; });
}

void Session::ring_join() {
    if (!ring_thr_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(ring_m_);
        ring_stop_ = true;
    }
    ring_cv_.notify_all();
    ring_thr_.join();
    ring_q_.clear();
    ring_stop_ = false;
    ring_busy_ = false;
    ring_done_flag_[0] = ring_done_flag_[1] = true;
}

void Session::ring_close() {
    ring_join();
    if (!ring_) return;
    if (copy_) cudaStreamSynchronize(copy_);
    if (stream_) cudaStreamSynchronize(stream_);
    cudaFree(ring_);
    ring_ = nullptr;
    ring_cap_ = 0;
    ring_pos_[0].clear();
    ring_pos_[1].clear();
    for (int i = 0; i < 2; ++i) {
        if (ring_copied_[i]) cudaEventDestroy(ring_copied_[i]);
        if (ring_done_[i]) cudaEventDestroy(ring_done_[i]);
        ring_copied_[i] = ring_done_[i] = nullptr;
        ring_layer_[i] = -1;
    }
}

// The main card's experts of tier layer `tl` packed into its slot, on the copy stream once the layer that used the slot is done.
bool Session::ring_copy(int tl) {
    // an EXL3/STQ layer's experts run staged or fused on their own path (moe_prompt_stq): the ring never copies them
    if (layer_is_exl3(m_.pack().experts[(size_t) (tl + tier_lo_c_)])) return true;
    const int slot = tl & 1;
    const ExpertLayer& el = m_.pack().experts[(size_t) (tl + tier_lo_c_)];
    uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
    std::vector<int32_t>& pos = ring_pos_[slot];
    pos.assign((size_t) g_.n_expert, -1);
    cudaStreamWaitEvent(copy_, ring_done_[slot], 0);
    // runs of experts in RAM at an even spacing go in one strided copy
    const std::vector<uint8_t>* away = (size_t) tl < away_.size() && !away_[(size_t) tl].empty() ? &away_[(size_t) tl] : nullptr;
    auto gone = [&](int x) { return away && (*away)[(size_t) x]; };   // the second card computes it
    std::vector<std::pair<int, uint8_t*>> file;   // only the pack holds them
    const bool zc = prompt_pinned_ && layer_zero_copy(el);   // only the pinned staging reads the VRAM pointers
    int e = 0, p = 0;
    while (e < g_.n_expert && p < ring_cap_) {
        if (gone(e)) {
            ++e;
            continue;
        }
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        if (zc && src.dev) {   // VRAM-resident expert is read zero-copy via w_ptrs: never D2D-copy into the ring
            ++e;
            continue;
        }
        uint8_t* dst = base + stride_ * (size_t) p;
        const uint8_t* pin = src.pinned ? src.pinned : mirror_ptr(tl, e);
        if (pin) {
            int n = 1;
            ptrdiff_t gap = 0;
            while (e + n < g_.n_expert && p + n < ring_cap_) {
                if (gone(e + n)) break;
                const core::ExpertTier::Source nx = tier_->locate(tl, e + n);
                const uint8_t* nx_pin = nx.pinned ? nx.pinned : mirror_ptr(tl, e + n);
                if (!nx_pin) break;
                const ptrdiff_t d = (const uint8_t*) nx_pin - (const uint8_t*) pin - (ptrdiff_t) (n - 1) * gap;
                if (n == 1) gap = (const uint8_t*) nx_pin - (const uint8_t*) pin;
                else if (d != gap) break;
                if (gap < (ptrdiff_t) el.blob_bytes) break;
                ++n;
            }
            if (n > 1) {
                cudaMemcpy2DAsync(dst, stride_, pin, (size_t) gap, el.blob_bytes, (size_t) n, cudaMemcpyHostToDevice, copy_);
            } else {
                cudaMemcpyAsync(dst, pin, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
            }
            for (int j = 0; j < n; ++j) pos[(size_t) (e + j)] = p + j;
            e += n;
            p += n;
            continue;
        }
        if (src.dev) cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
        else if (src.peer) cudaMemcpyPeerAsync(dst, m_.device(), src.peer, tier_->peer_for(tl)->device(), el.blob_bytes, copy_);
        else file.emplace_back(e, dst);
        pos[(size_t) e] = p;
        ++e;
        ++p;
    }
    if (!file.empty()) {
        std::string err;
        if (!copy_from_file(tl, file, copy_, err)) {
            basalt::log::error("basalt hy4flash", "%s", err.c_str());
            return false;
        }
    }
    cudaEventRecord(ring_copied_[slot], copy_);
    return true;
}

bool Session::file_open(std::string& err) {
    if (file_host_[0] && file_host_[1]) return true;
    for (int i = 0; i < 2; ++i) {
        if (file_host_[i]) continue;
        if (cudaMallocHost((void**) &file_host_[i], (size_t) kStageExperts * stride_) != cudaSuccess) {
            cudaGetLastError();
            file_close();
            err = "cannot allocate the pinned buffers for experts read from the pack";
            return false;
        }
    }
    // The pack is also opened through the file cache on m_.fd() and in the expert tier.
    if (!file_reads_.is_open() && !file_reads_.open(m_.path(), m_.fd(), err, platform::FileCache::BypassOnLinux)) {
        file_close();
        return false;
    }
    return true;
}

void Session::file_close() {
    for (int c = 0; c < 2; ++c) {
        if (!file_copied_[c][0] && !file_copied_[c][1]) continue;
        const core::OnDevice on_c(split_ ? m_.card_device(c) : m_.device());
        for (int i = 0; i < 2; ++i) {
            if (!file_copied_[c][i]) continue;
            cudaEventSynchronize(file_copied_[c][i]);
            cudaEventDestroy(file_copied_[c][i]);
            file_copied_[c][i] = nullptr;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (file_host_[i]) cudaFreeHost(file_host_[i]);
        file_host_[i] = nullptr;
    }
}

// The card whose device is current on this thread (the ring's thread and the main one may be on different cards).
int Session::file_card() const {
    int dev = m_.device();
    cudaGetDevice(&dev);
    return split_ && dev == m_.card_device(1) ? 1 : 0;
}

// The buffer the next batch is read into, once its prior copies have landed, with `card`'s event for the new ones made; -1
// with `err`. The caller holds file_mu_ from here until the batch's copies are fenced (file_fence).
int Session::file_buffer(int card, std::string& err) {
    const int h = file_next_;
    file_next_ ^= 1;
    for (int c = 0; c < 2; ++c) {   // the buffer's prior copies have landed on either card
        if (!file_copied_[c][h]) continue;
        const cudaError_t se = cudaEventSynchronize(file_copied_[c][h]);
        if (se != cudaSuccess) {
            cudaGetLastError();
            err = std::string("waiting for pack-read copy event failed: ") + cudaGetErrorString(se);
            return -1;
        }
    }
    if (!file_copied_[card][h] &&
        cudaEventCreateWithFlags(&file_copied_[card][h], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the event for experts read from the pack";
        return -1;
    }
    return h;
}

// Buffer `h` is free again once the copies queued on `s` so far have landed.
bool Session::file_fence(int card, int h, cudaStream_t s, std::string& err) {
    const cudaError_t re = cudaEventRecord(file_copied_[card][h], s);
    if (re == cudaSuccess) return true;
    cudaGetLastError();
    err = std::string("recording pack-read copy event failed: ") + cudaGetErrorString(re);
    return false;
}

// `to` holds (expert, device destination) pairs of tier layer tl.
bool Session::copy_from_file(int tl, const std::vector<std::pair<int, uint8_t*>>& to, cudaStream_t s, std::string& err) {
    std::lock_guard<std::mutex> g(file_mu_);
    if (!file_open(err)) return false;
    const double t0 = now_ms();
    const int card = file_card();
    const int l = tl + tier_lo_c_;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const uint64_t base = m_.pack().experts_range.offset + el.offset;
    std::vector<core::FileReads::Blob> blobs;
    for (size_t b0 = 0; b0 < to.size(); b0 += kStageExperts) {
        const size_t n = std::min<size_t>(kStageExperts, to.size() - b0);
        const int h = file_buffer(card, err);
        if (h < 0) return false;
        blobs.clear();
        for (size_t i = 0; i < n; ++i)
            blobs.push_back({base + (uint64_t) to[b0 + i].first * el.blob_bytes, el.blob_bytes, file_host_[h] + stride_ * i});
        file_reads_.start(blobs);
        if (!file_reads_.wait(err)) {
            err = "reading experts of layer " + std::to_string(l) + " from the pack failed: " + err;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const cudaError_t ce = cudaMemcpyAsync(to[b0 + i].second, file_host_[h] + stride_ * i, el.blob_bytes, cudaMemcpyHostToDevice, s);
            if (ce != cudaSuccess) {
                cudaGetLastError();
                err = std::string("copying pack experts of layer ") + std::to_string(l) + " failed: " + cudaGetErrorString(ce);
                return false;
            }
        }
        if (!file_fence(card, h, s, err)) return false;
    }
    n_stage_file_ += (int64_t) to.size();
    t_file_ms_ = t_file_ms_ + (now_ms() - t0);
    return true;
}

// The copy is issued from one worker thread in layer order: hundreds of copy calls can hold the caller until the bus has taken most of them.
void Session::ring_start(int tl, int R) {
    const int slot = tl & 1;
    const int dev = m_.card_device(card_);   // bound to the card whose tier this ring copies onto
    if (!ring_thr_.joinable()) {
        ring_stop_ = false;
        ring_thr_ = std::thread([this, dev] { ring_worker(dev); });
    }
    {
        std::unique_lock<std::mutex> lk(ring_m_);
        ring_cv_.wait(lk, [this, slot] { return ring_done_flag_[slot]; });
    }
    ring_layer_[slot] = tl;
    prepare_away(tl, R);
    {
        std::lock_guard<std::mutex> lk(ring_m_);
        ring_ok_[slot] = false;
        ring_done_flag_[slot] = false;
        ring_q_.emplace_back(tl, dev);
    }
    ring_cv_.notify_all();
}

// Layer `tl`'s experts are in their slot (waits for the worker thread that issued the copy); false when they could not be.
bool Session::ring_ready(int tl, int R) {
    // an EXL3/STQ layer's experts run staged or fused on their own path: the ring's slot layout (one stride per expert)
    // does not fit their per-expert sizes
    if (!ring_ || !tier_ || R < kRingRows || tl >= tier_n_c_ ||
        layer_is_exl3(m_.pack().experts[(size_t) (tl + tier_lo_c_)]))
        return false;
    const int slot = tl & 1;
    if (ring_layer_[slot] != tl) ring_start(tl, R);
    std::unique_lock<std::mutex> lk(ring_m_);
    ring_cv_.wait(lk, [this, slot] { return ring_done_flag_[slot]; });
    return ring_ok_[slot];
}

// At the start of layer `l`: the next layer with routed experts starts its copy.
void Session::ring_ahead(int l, int R) {
    if (!ring_ || !tier_ || R < kRingRows) return;
    const int target = l < tier_lo_c_ ? 0 : l - tier_lo_c_ + 1;
    if (target >= tier_n_c_) return;
    if (layer_is_exl3(m_.pack().experts[(size_t) (target + tier_lo_c_)])) return;   // STQ layers do not ring (ring_ready)
    if (ring_layer_[target & 1] != target) ring_start(target, R);
}

prefill::CpuBusRates Session::cpu_rates() {
    if (link_bytes_ < 0) link_bytes_ = core::device_rates(m_.device()).link_bytes;
    prefill::CpuBusRates r;
    r.cpu_bytes_per_ms = kCpuWorkerBytesPerMs * tier_->pool()->workers();
    r.cpu_ms_per_row = kCpuMsPerRow;
    r.card_bytes_per_ms = link_bytes_ / 1000.0 * kCardLinkShare;
    return r;
}

// Takes out of `used` the RAM experts of tier layer tl the CPU computes, fewest rows first, while the bus would still carry as many
// experts as the CPU has rows, and starts them.
bool Session::plan_cpu(int tl, int R, const std::vector<int32_t>& by_off, const std::vector<int32_t>& by_pairs, std::vector<int>& used, CpuShare& s, std::string& err) {
    const int K = g_.n_used, L = g_.n_latent;
    if (!tier_ || !tier_->pool() || R > kRingRows) return true;
    if (layer_is_exl3(m_.pack().experts[(size_t) (tl + tier_lo_c_)])) return true;   // an STQ layer's rows run on the card (moe_prompt_stq)
    int bus = 0;
    for (int e : used) {
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        bus += src.pinned && !src.dev;
    }
    if (bus == 0) return true;
    if (!cpu_rows_) {
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        float *rows = nullptr, *d_rows = nullptr, *x = nullptr;
        uint8_t* act = nullptr;
        if (cudaHostAlloc((void**) &rows, (size_t) kCpuMaxRows * L * 4, kMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_rows, rows, 0) != cudaSuccess ||
            cudaMallocHost((void**) &x, (size_t) kRingRows * L * 4) != cudaSuccess ||
            !(act = (uint8_t*) platform::alloc_aligned((size_t) kRingRows * kernels::cpu::kNativeActBytes, 64))) {
            cudaGetLastError();
            if (rows) cudaFreeHost(rows);
            if (x) cudaFreeHost(x);
            if (act) platform::free_aligned(act);
            err = "cannot allocate the CPU share's rows";
            return false;
        }
        cpu_rows_ = rows;
        d_cpu_rows_ = d_rows;
        cpu_x_ = x;
        cpu_act_ = act;
        pinned_.push_back(cpu_rows_);
        pinned_.push_back(cpu_x_);
    }
    // the candidates, fewest rows first, and how many of them the priced times give the CPU
    std::vector<int> cand, cand_rows;
    int crow = 0;
    for (int c = 1; c <= kCpuRows; ++c)
        for (int e : used) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int cnt = by_off[(size_t) e + 1] - by_off[(size_t) e];
            if (!src.pinned || src.dev || cnt != c || crow + c > kCpuMaxRows) continue;
            cand.push_back(e);
            cand_rows.push_back(c);
            crow += c;
        }
    // one card: the priced split; with a second card reading its share from the same memory, DeepSeek's rule (the CPU's rows stay
    // below the experts the bus still carries), which the priced split did not beat there
    int take = 0;
    if (tier_->peer_share()) {
        int r = 0;
        while (take < (int) cand.size() && r + cand_rows[(size_t) take] <= bus - take - 1) r += cand_rows[(size_t) take++];
    } else {
        take = prefill::cpu_take(cpu_rates(), (double) m_.pack().experts[(size_t) (tl + tier_lo_c_)].blob_bytes, bus, cand_rows);
    }
    std::vector<uint8_t> takes((size_t) g_.n_expert, 0);
    std::vector<int32_t> tok_row((size_t) R, -1);
    int rows = 0;
    for (int ci = 0; ci < take; ++ci) {
        const int e = cand[(size_t) ci], c = cand_rows[(size_t) ci];
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        kernels::cpu::ExpertJobMulti j;
        j.blob = src.pinned;
        j.nt = c;
        const int32_t off0 = by_off[(size_t) e];
        for (int i = 0; i < c; ++i) {
            const int32_t p = by_pairs[(size_t) (off0 + i)], t = p / K;
            if (tok_row[(size_t) t] < 0) {
                tok_row[(size_t) t] = (int32_t) s.act_tokens.size();
                s.act_tokens.push_back(t);
            }
            j.nact[i] = cpu_act_ + (size_t) tok_row[(size_t) t] * kernels::cpu::kNativeActBytes;
            j.out[i] = cpu_rows_ + (size_t) rows * L;
            s.pair.push_back(p);
            ++rows;
        }
        s.jobs.push_back(j);
        takes[(size_t) e] = 1;
    }
    if (s.jobs.empty()) return true;
    used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return takes[(size_t) e] != 0; }), used.end());
    cudaStreamSynchronize(stream_);
    if (basalt::core::device_copy(cpu_x_, xlat_, (size_t) R * L * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "reading the chunk's latent rows for the CPU failed";
        return false;
    }
    n_cpu_exp_ += (int64_t) s.jobs.size();
    s.th = std::thread([this, tl, &s, L, tc = now_ms()] {
        const kernels::cpu::NativeFmt& f = tier_->fmt(tl);
        for (size_t i = 0; i < s.act_tokens.size(); ++i)
            kernels::cpu::native_quant_act(f, cpu_x_ + (size_t) s.act_tokens[i] * L, cpu_act_ + i * kernels::cpu::kNativeActBytes);
        tier_->pool()->run_split_multi_native(f, s.jobs.data(), (int) s.jobs.size());
        s.ms = now_ms() - tc;
        t_cpu_run_ms_ += s.ms;
    });
    return true;
}

// The second card's share of tier layer `tl` (prefill::PeerShare): its formats and the clamped SwiGLU with an NVFP4 blob's scales.
prefill::PeerShare::Layer Session::share_layer(int tl) const {
    const int l = tl + tier_lo_c_;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const kernels::NativeExpertLayout lay = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_latent, g_.n_ff_exp);
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = sl.gu_stride = sl.d_stride = stride_;
    sl.down_off = lay.down_off;
    const int F = g_.n_ff_exp;
    const float limit = g_.clamp_exp[(size_t) l];
    const bool fp4 = el.gu_type == kTypeNvfp4;
    const int d_type = el.d_type;
    const size_t stride = stride_, tail = (size_t) el.blob_bytes - 16;
    if ((F % 4) == 0) {
        sl.act_quant = [F, limit, fp4, d_type, stride, tail](
                           const float* gu, void* hq, const prefill::PeerShare::Launch& x, void* stream) {
            basalt::prefill::mmq::ClampedTails t;
            if (fp4) {
                t.blobs = x.stage + stride * (size_t) x.q0;
                t.stride = stride;
                t.tail_off = tail;
                t.bounds = x.bounds;
                t.n = x.n;
            }
            basalt::prefill::mmq::swiglu_clamped_quantize(gu, nullptr, hq, d_type, x.rows, F, limit, stream,
                                                          fp4 ? &t : nullptr, /*exact_exp=*/true);
        };
    } else {
        sl.act = [=](const float* gu, float* h, const prefill::PeerShare::Launch& x, void* stream) {
            const ExpertTails t{x.stage + stride * (size_t) x.q0, stride, tail, x.bounds, x.n};
            swiglu_split_clamped(gu, h, x.rows, F, limit, stream, fp4 ? &t : nullptr);
        };
    }
    return sl;
}

// Mirrors a slice of slow-peer (Volta sm_70) experts into pinned RAM so Blackwell GPUs (main + fast peer)
// share their prefill load while decode keeps 100% VRAM residency on the peer cards.
void Session::open_prefill_mirror() {
    if (mirror_tried_ || !tier_ || !tier_->peer_split().on() || m_.fd() < 0) return;
    mirror_tried_ = true;
    const auto& ps = tier_->peers();
    if (ps.size() < 2) return;
    int fast_peer = -1;
    std::vector<int> slow_peers;
    for (size_t c = 0; c < ps.size(); ++c) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, ps[c]->device()) != cudaSuccess) continue;
        if (major >= 10 && fast_peer < 0) fast_peer = (int) c;
        else if (major < 10) slow_peers.push_back((int) c);
    }
    if (slow_peers.empty()) return;
    // Check MemAvailable in /proc/meminfo; leave 14 GiB headroom for OS + conversation cache.
    uint64_t avail_bytes = 0;
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                avail_bytes = kb * 1024ull;
                break;
            }
        }
        std::fclose(f);
    }
    constexpr uint64_t kHeadroom = 14ull << 30;
    if (avail_bytes <= kHeadroom + (2ull << 30)) return;
    const uint64_t budget = avail_bytes - kHeadroom;
    const int NL = tier_n_c_, NE = g_.n_expert;
    uint64_t per_exp_all_layers = 0;
    for (int tl = 0; tl < NL; ++tl) per_exp_all_layers += m_.pack().experts[(size_t) (tl + tier_lo_c_)].blob_bytes;
    if (per_exp_all_layers == 0) return;
    // Target ~half of each slow peer's experts (up to 105 per slow peer) so all 4 GPUs finish prefill together.
    int max_per_layer = (int) (budget / per_exp_all_layers);
    const int target_cap = (int) slow_peers.size() * 105;
    max_per_layer = std::min(max_per_layer, target_cap);
    if (max_per_layer < 16) return;

    // Pick experts from slow peers evenly across each slow peer, alternating destination between main (0) and fast_peer (1).
    struct Pick { int tl, e; int8_t dest; uint64_t off, bytes; };
    std::vector<Pick> picks;
    picks.reserve((size_t) NL * (size_t) max_per_layer);
    uint64_t total_bytes = 0;
    for (int tl = 0; tl < NL; ++tl) {
        const ExpertLayer& el = m_.pack().experts[(size_t) (tl + tier_lo_c_)];
        const uint64_t base = m_.pack().experts_range.offset + el.offset;
        const int per_slow = max_per_layer / (int) slow_peers.size();
        std::vector<int> taken(ps.size(), 0);
        int dest_toggle = 0;
        for (int e = 0; e < NE; ++e) {
            const int hc = tier_->home_card(tl, e);
            if (hc < 0) continue;
            bool is_slow = false;
            for (int sc : slow_peers) if (sc == hc) { is_slow = true; break; }
            if (!is_slow || taken[(size_t) hc] >= per_slow) continue;
            ++taken[(size_t) hc];
            const int8_t d = (fast_peer >= 0 && (dest_toggle++ & 1)) ? (int8_t) 1 : (int8_t) 0;
            picks.push_back({tl, e, d, base + (uint64_t) e * el.blob_bytes, el.blob_bytes});
            total_bytes += el.blob_bytes;
        }
    }
    if (picks.empty()) return;
    const int dev = m_.device();
    const int fd = m_.fd();
    mirror_fast_peer_ = fast_peer;
    mirror_thr_ = std::thread([this, dev, fd, NL, NE, total_bytes, picks = std::move(picks)]() mutable {
        cudaSetDevice(dev);
        const double t0 = now_ms();
        void* buf = nullptr;
        if (cudaHostAlloc(&buf, total_bytes, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        uint8_t* dst = static_cast<uint8_t*>(buf);
        std::vector<uint64_t> offs(picks.size(), 0);
        uint64_t pos = 0;
        for (size_t i = 0; i < picks.size(); ++i) {
            offs[i] = pos;
            pos += picks[i].bytes;
        }
        std::atomic<bool> ok{true};
        std::atomic<size_t> next{0};
        const int n_thr = 4;
        std::vector<std::thread> readers;
        readers.reserve((size_t) n_thr);
        for (int ti = 0; ti < n_thr; ++ti) {
            readers.emplace_back([&] {
                for (;;) {
                    if (mirror_stop_.load(std::memory_order_relaxed) || !ok.load(std::memory_order_relaxed)) return;
                    const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= picks.size()) return;
                    const Pick& pk = picks[i];
#ifndef _WIN32
                    uint64_t done = 0;
                    while (done < pk.bytes) {
                        if (mirror_stop_.load(std::memory_order_relaxed)) { ok.store(false, std::memory_order_relaxed); return; }
                        const ssize_t r = ::pread(fd, dst + offs[i] + done, pk.bytes - done, (off_t) (pk.off + done));
                        if (r <= 0) { ok.store(false, std::memory_order_relaxed); return; }
                        done += (uint64_t) r;
                    }
#else
                    ok.store(false, std::memory_order_relaxed);
                    return;
#endif
                }
            });
        }
        for (auto& th : readers) th.join();
        if (!ok.load(std::memory_order_relaxed) || mirror_stop_.load(std::memory_order_relaxed)) {
            cudaFreeHost(buf);
            return;
        }
        mirror_ptr_.assign((size_t) NL * (size_t) NE, nullptr);
        mirror_dest_.assign((size_t) NL * (size_t) NE, (int8_t) -1);
        for (size_t i = 0; i < picks.size(); ++i) {
            const size_t idx = (size_t) picks[i].tl * (size_t) NE + (size_t) picks[i].e;
            mirror_ptr_[idx] = dst + offs[i];
            mirror_dest_[idx] = picks[i].dest;
        }
        mirror_buf_ = dst;
        mirror_ready_.store(true, std::memory_order_release);
        basalt::log::info("basalt hy4flash", "prefill RAM mirror: %d slow-peer experts/layer (%.2f GiB pinned) ready in %.0f ms (bg)",
                          (int) (picks.size() / (size_t) NL), (double) total_bytes / 1073741824.0, now_ms() - t0);
    });
}

std::vector<uint8_t> Session::away_of(int tl, const std::vector<int64_t>& rows, int tokens) const {
    const int NE = g_.n_expert;
    std::vector<uint8_t> away((size_t) NE, 0);
    const ExpertLayer& el = m_.pack().experts[(size_t) (tl + tier_lo_c_)];
    std::vector<int> ram;
    std::vector<int64_t> ram_rows;
    int64_t main_rows = 0, peer_rows = 0;
    double main_bytes = 0;
    for (int e = NE - 1; e >= 0; --e) {
        if (rows[(size_t) e] == 0) continue;
        const int8_t md = tokens >= kRingRows ? mirror_dest(tl, e) : (int8_t) -1;
        if (md == 0) {   // mirrored to main card (RTX 5080)
            main_rows += rows[(size_t) e];
            main_bytes += (double) el.blob_bytes;
            continue;
        }
        if (md == 1) {   // mirrored to fast peer (RTX 5070 Ti)
            away[(size_t) e] = 1;
            peer_rows += rows[(size_t) e];
            continue;
        }
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        if (src.peer) {
            away[(size_t) e] = 1;
            peer_rows += rows[(size_t) e];
        } else if (src.pinned) {
            ram.push_back(e);
            ram_rows.push_back(rows[(size_t) e]);
        } else {
            main_rows += rows[(size_t) e];
            if (!src.dev) main_bytes += (double) el.blob_bytes;
        }
    }
    const int take = tier_->peer_take(tl, ram_rows, main_rows, main_bytes, peer_rows, tokens, kPreRouteCycles);
    for (int i = 0; i < take; ++i) away[(size_t) ram[(size_t) i]] = 1;
    return away;
}

// A short chunk: from its routing.
std::vector<uint8_t> Session::plan_away(int tl, const std::vector<int32_t>& by_off) const {
    std::vector<int64_t> rows((size_t) g_.n_expert);
    for (int e = 0; e < g_.n_expert; ++e) rows[(size_t) e] = (int64_t) (by_off[(size_t) e + 1] - by_off[(size_t) e]);
    return away_of(tl, rows);
}

// A ringed chunk of R rows routes to every expert: the plan takes an even share of the rows each, before the routing, so the ring
// copy leaves the second card's experts out.
void Session::prepare_away(int tl, int R) {
    if (away_.size() != (size_t) tier_n_c_) away_.assign((size_t) tier_n_c_, {});
    away_[(size_t) tl].clear();
    if (layer_is_exl3(m_.pack().experts[(size_t) (tl + tier_lo_c_)])) return;   // an STQ layer does not ring (ring_ready)
    prefill::PeerShare* share = tier_ ? tier_->share_for(tl) : nullptr;
    if (!share) return;
    away_[(size_t) tl] = away_of(tl, std::vector<int64_t>((size_t) g_.n_expert, std::max<int64_t>(1, (int64_t) R * g_.n_used / g_.n_expert)), R);
}

// The second card(s) start staging tier layer tl's planned experts (after the layer before it has run its share).
void Session::stage_away(int tl) {
    if (!tier_ || (size_t) tl >= away_.size() || away_[(size_t) tl].empty()) return;
    if (tier_->peer_split().on()) {
        const size_t nc = tier_->peers().size();
        const int def_c = tier_->peer_card_index(tl);
        std::vector<std::vector<prefill::PeerShare::Expert>> by_c(nc);
        for (int e = 0; e < g_.n_expert; ++e) {
            if (!away_[(size_t) tl][(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const bool to_fast = mirror_fast_peer_ >= 0 && mirror_dest(tl, e) == 1 && mirror_ptr(tl, e) != nullptr;
            int c = to_fast ? mirror_fast_peer_ : (src.peer ? tier_->home_card(tl, e) : def_c);
            if (c < 0 || (size_t) c >= nc) continue;
            prefill::PeerShare::Expert x1;
            x1.blob = to_fast ? mirror_ptr(tl, e) : (src.peer ? src.peer : src.pinned);
            x1.on_peer = !to_fast && src.peer != nullptr;
            by_c[(size_t) c].push_back(x1);
        }
        const prefill::PeerShare::Layer sl = share_layer(tl);
        for (size_t c = 0; c < nc; ++c) {
            prefill::PeerShare* sh = tier_->share_card(c);
            if (sh && !by_c[c].empty()) sh->prepare(sl, by_c[c]);
        }
        return;
    }
    prefill::PeerShare* share = tier_->share_for(tl);
    if (!share) return;
    std::vector<prefill::PeerShare::Expert> ex;
    for (int e = 0; e < g_.n_expert; ++e) {
        if (!away_[(size_t) tl][(size_t) e]) continue;
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        x1.on_peer = src.peer != nullptr;
        ex.push_back(x1);
    }
    if (!ex.empty()) share->prepare(share_layer(tl), ex);
}

}  // namespace basalt::models::hy4flash
