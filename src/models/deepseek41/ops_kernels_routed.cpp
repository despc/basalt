// src/models/deepseek41/ops_kernels_routed.cpp - KernelOps routed and shared experts: window lookup, id waits and the shared-expert graphs.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include <chrono>
#include <cstdlib>

namespace basalt::models::deepseek41 {

// The routed experts of a window. The tier is asked once per distinct expert of the window; each card runs what it holds
// over every row that routed to it, the CPU does the same for the rest.
bool KernelOps::routed_shared_window(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                          std::string& err) {
    static const bool kProf = std::getenv("BASALT_DECODE_PROF") != nullptr;
    struct ProfAcc {
        double prep = 0, ids = 0, lkf = 0, gpu = 0, cpu = 0, ssd = 0, pfin = 0;
        double pr[3] = {}, pf[3] = {};
        int layers = 0, n_cpu = 0, n_ssd = 0, n_peer = 0, n_fetched = 0;
    };
    static ProfAcc g_prof;
    using Clk = std::chrono::steady_clock;
    auto us = [](Clk::time_point a, Clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = kProf ? Clk::now() : Clk::time_point{};
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (T > m_.batch_rows() || T * K > kLookupK) {
        err = "deepseek41: decode window exceeds expert lookup capacity";
        return false;
    }
    const int n = g_.n_embd;
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? (const void*) staged_x_ : ex_xq_;
    if (layer_is_exl3(el) && !act_buf) {
        err = "deepseek41: routed experts called without staged activations";
        return false;
    }
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share. Flush the primary stream first so a deferred peer wait
    // overlaps the already-queued head graph of this layer.
    const bool multi_peer = tier_->peer_split().on() && tier_->peers().size() > 1;
    const auto& all_peers = tier_->peers();
    core::PeerExperts* peer = multi_peer ? nullptr : tier_->peer_for(tl);
    PeerArm armed;
    PeerArm armed_multi[8];
    const size_t n_mpeers = multi_peer ? std::min<size_t>(all_peers.size(), 8) : 0;
    if (multi_peer) {
        (void) cudaStreamQuery(st);
        for (size_t c = 0; c < n_mpeers; ++c)
            if (!all_peers[c]->prepare_for_copy_pump(err)) return false;
    } else if (peer) {
        (void) cudaStreamQuery(st);
        if (!peer->prepare_for_copy_pump(err)) return false;
    }
    tier_->pump(tl, 0);   // retire finished promotions before lookup; new copies start behind the layer's sum
    if (multi_peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        for (size_t c = 0; c < n_mpeers; ++c) {
            if (!all_peers[c]->arm(limited, h_x_, T, K, core::policy::peer_groups(T), err)) return false;
            armed_multi[c].peer = all_peers[c].get();
        }
    } else if (peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        if (!peer->arm(limited, h_x_, T, K, core::policy::peer_groups(T), err)) return false;
        armed.peer = peer;
    }
    const auto t_prep = kProf ? Clk::now() : Clk::time_point{};
    await_ids(st, T * K);
    const auto t_ids = kProf ? Clk::now() : Clk::time_point{};
    // the window's distinct experts, each with its entries in row order (start: the entries' ranges, CSR)
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0;
    int uidx[kLookupK];   // [t * K + k] -> index in uniq
    int start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int32_t e = h_ids_[t * K + k];
            int u = 0;
            while (u < nu && uniq[u] != e) ++u;
            if (u == nu) uniq[nu++] = e;
            uidx[t * K + k] = u;
            if (e != -1) ++start[u + 1];   // --route-tail-skip dropped it: no rows (a token may drop several)
        }
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < T * K; ++r) {
            if (h_ids_[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            tok[j] = r / K;
            row[j] = r;
        }
    }
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    const int n_fetched = tier_->fetch_rows(tl, lk, start);
    const auto t_lkf = kProf ? Clk::now() : Clk::time_point{};
    bool cpu = false, reading = false, on_peer = false;
    for (int i = 0; i < nu; ++i) {
        cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
        reading = reading || lk.reading[i];
        on_peer = on_peer || lk.peer[i];
    }
    const bool ssd_gpu = reading && per_expert && layer_is_exl3(el) && tier_->can_stage_ssd_gpu(tl);
    const bool p2p_direct = peer != nullptr && peer->p2p_output();
    const bool p2p_join = p2p_direct && peer->p2p_signal() && on_peer && !cpu && (!reading || ssd_gpu);
    uint32_t peer_seq = 0;
    if (p2p_join) {
        peer_seq = ++sc_->peer_join_seq;
        if (peer_seq == 0) peer_seq = ++sc_->peer_join_seq;
    }
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
    // experts it fetched over its own link are planned beside the ones it holds
    if (multi_peer) {
        // Raise slower peers (higher indices, e.g. Volta) first so their streams start earliest while
        // faster P2P peers and CPU are still launching.
        for (size_t ci = n_mpeers; ci-- > 0;) {
            const size_t c = ci;
            const auto tr0 = kProf ? Clk::now() : Clk::time_point{};
            int32_t kind[kLookupK] = {};
            for (int r = 0; r < T * K; ++r) {
                const int u = uidx[r];
                kind[r] = (lk.peer[u] && lk.peer_card[u] == (int8_t) c) ? (lk.fetched[u] ? 3 : 2) : 0;
            }
            if (!all_peers[c]->raise(tl, h_ids_, kind, err, 0)) return false;
            if (kProf && c < 3) g_prof.pr[c] += us(tr0, Clk::now());
        }
        // Queue fetched experts on fast P2P peers immediately after raise (before CPU/main GPU dispatch)
        // so their compute overlaps main-GPU plan building and execution.
        for (size_t c = 0; c < n_mpeers; ++c)
            if (!all_peers[c]->run_fetched(err)) return false;
    } else if (peer) {
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < T * K; ++r) kind[r] = !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
        if (!peer->raise(tl, h_ids_, kind, err, peer_seq)) return false;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    core::JoinWord jw;
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds; the fetched ones in a second plan, once their copies landed.
    // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne)]. ptr starts at offset 0 (8-byte
    // aligned by dev_plan's 256-byte alignment).
    const auto gpu_share_L = [&](const kernels::NativeExpertLayout& lay, const WindowPlan& pl, void* dev_plan, int ng,
                                 int ne) {
        constexpr size_t kMaxCompactWords = 3 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxCompactWords * 4 <= kPlanSlotBytes, "packed window plan fits plan slot");
        uint32_t words[kMaxCompactWords];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int total_words = off_tok + ne;
        std::memcpy(words, pl.ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, pl.start, (size_t) (ng + 1) * sizeof(int32_t));
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, pl.dst, (size_t) ne * sizeof(int32_t));
        std::memcpy(words + off_tok, pl.tok, (size_t) ne * sizeof(int32_t));
        put_words(words, dev_plan, total_words, stream);
        auto* dp = static_cast<uint32_t*>(dev_plan);
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) il],
                                               reinterpret_cast<const unsigned long long*>(dp),
                                               reinterpret_cast<const int32_t*>(dp + off_start),
                                               reinterpret_cast<const int32_t*>(dp + off_ng),
                                               reinterpret_cast<const int32_t*>(dp + off_dst),
                                               reinterpret_cast<const int32_t*>(dp + off_tok), ng, ne, act_buf, ex_scr_,
                                               ex_rows_, stream);
    };
    // Bundled v8 EXL3/PAIR1 dispatch: one compact put_words upload + one exl3_in/mid/out pass across all rates.
    const auto dispatch_v8_exl3 = [&](bool fetched, void* dev_plan_base, const bool* only_mask = nullptr) -> bool {
        unsigned long long ptr[core::ExpertTier::kMaxK];
        int32_t gstart[core::ExpertTier::kMaxK + 1];
        int32_t dst[kLookupK], tok_i[kLookupK];
        uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
        int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
        size_t up_off_of[core::ExpertTier::kMaxK];
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g_.n_ff_exp);
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i]) continue;
            if (only_mask ? !only_mask[i] : (lk.fetched[i] != fetched)) continue;
            const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev[i];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t_of[ng] = gt;
            d_t_of[ng] = dt;
            up_off_of[ng] = lb.up_off;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                dst[ne] = row[j];
                tok_i[ne] = tok[j];
                ++ne;
            }
            ++ng;
        }
        if (ng == 0) return true;
        gstart[ng] = ne;
        int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
        constexpr int kMaxRateBuckets = kernels::cpu::kExl3MaxRateBuckets;
        kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ gate/up rates in decode window";
                    return false;
                }
                const int t = gu_t_of[g0];
                const int off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ down rates in decode window";
                    return false;
                }
                const int t = d_t_of[g0];
                const int off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | vec(ng) | dn(ng) | gui(ng) | di(ng)]
        constexpr size_t kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxV8Words * 4 <= (size_t) kMaxPlanBuckets * kPlanSlotBytes, "packed v8 plan fits ex_plan");
        uint32_t words[kMaxV8Words];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int off_vec = off_tok + ne;
        const int off_dn = off_vec + ng;
        const int off_gui = off_dn + ng;
        const int off_di = off_gui + ng;
        const int total_words = off_di + ng;
        std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, dst, (size_t) ne * 4);
        std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
        put_words(words, dev_plan_base, total_words, stream);
        auto* dp = (uint32_t*) dev_plan_base;
        kernels::exl3_expert_grouped_v8(n, g_.n_ff_exp, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                        (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                        dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + off_di), d_b, n_d, ne, (const float*) act_buf,
                                        ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il]);
        return true;
    };
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) -> bool {
        if (layer_is_exl3(el)) return dispatch_v8_exl3(fetched, dev_plan_base);
        bool done[core::ExpertTier::kMaxK] = {};
        int bucket = 0;
        for (int i0 = 0; i0 < nu; ++i0) {
            if (done[i0] || !lk.dev[i0] || lk.fetched[i0] != fetched) continue;
            const int gu_t = el.gu_type_of(uniq[i0]), d_t = el.d_type_of(uniq[i0]);
            WindowPlan pl{};
            int ng = 0, ne = 0;
            for (int i = i0; i < nu; ++i) {
                if (done[i] || !lk.dev[i] || lk.fetched[i] != fetched) continue;
                if (el.gu_type_of(uniq[i]) != gu_t || el.d_type_of(uniq[i]) != d_t) continue;
                done[i] = true;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            if (bucket > 0 && bucket % kMaxPlanBuckets == 0) cudaStreamSynchronize(st);
            void* slot_dev = (uint8_t*) dev_plan_base + (size_t) (bucket % kMaxPlanBuckets) * kPlanSlotBytes;
            const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, n, g_.n_ff_exp);
            gpu_share_L(lb, pl, slot_dev, ng, ne);
            ++bucket;
        }
        return true;
    };
    if (per_expert) {
        if (!dispatch_v8(false, ex_plan_)) {
            if (n_fetched) tier_->release_fetch(st);
            return false;
        }
        if (n_fetched) {
            if (!tier_->await_fetch(st, err)) return false;
            const bool ok = dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
            if (!ok) return false;
        }
    } else {
        const auto make_plan = [&](WindowPlan& pl, bool fetched, int& entries) {
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            entries = ne;
            return ng;
        };
        WindowPlan plan;
        int entries = 0;
        const int nhits = make_plan(plan, false, entries);
        if (nhits) gpu_share_L(L, plan, ex_plan_, nhits, entries);
        if (n_fetched) {
            const int ng = make_plan(plan, true, entries);
            if (!tier_->await_fetch(st, err)) return false;
            gpu_share_L(L, plan, ex_plan2_, ng, entries);
            tier_->release_fetch(st);
        }
    }
    // the second card's fetched experts run once their copies land, long after these launches (multi_peer already queued above)
    if (!multi_peer && peer && !peer->run_fetched(err)) return false;
    // Start speculative L+1 SSD prefetch while this layer's GPU, CPU, and peer experts run.
    start_ahead(il, T);
    // Stream landed SSD experts straight onto the main GPU (fetch_scratch) in parallel with CPU and peer work,
    // avoiding CPU compute and avoiding waiting behind join.now().
    const auto t_ssd_start = kProf ? Clk::now() : Clk::time_point{};
    if (ssd_gpu) {
        bool left[core::ExpertTier::kMaxK];
        std::copy(lk.reading, lk.reading + nu, left);
        bool landed[core::ExpertTier::kMaxK] = {};
        int nl;
        while ((nl = tier_->next_landed(left, landed, nu, err)) > 0) {
            int rem = nl;
            while (rem > 0) {
                bool staged[core::ExpertTier::kMaxK] = {};
                const int stg = tier_->stage_landed_gpu(tl, lk, landed, nu, staged, st, err);
                if (stg < 0) return false;
                if (stg == 0) {
                    // Fallback to CPU if an expert exceeds fetch_scratch capacity
                    core::ExpertTier::Lookup sub = lk;
                    std::copy(landed, landed + nu, sub.reading);
                    if (cpu) { join.now(); cpu = false; }
                    tier_->start_cpu_rows(tl, h_x_, sub, start, tok, row, h_rows_);
                    tier_->finish_cpu();
                    for (int i = 0; i < nu; ++i) if (landed[i]) { lk.reading[i] = false; landed[i] = false; }
                    break;
                }
                const bool ok = dispatch_v8_exl3(true, ex_plan2_, staged);
                tier_->release_fetch(st);
                if (!ok) return false;
                for (int i = 0; i < nu; ++i) if (staged[i]) { landed[i] = false; --rem; }
            }
        }
        if (nl < 0) return false;
    }
    const auto t_ssd_gpu = kProf ? Clk::now() : Clk::time_point{};
    // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    WindowRowPtrs rp{};
    for (int r = 0; r < T * K; ++r) {
        const int u = uidx[r];
        const bool peer_p2p = lk.peer[u] && (multi_peer ? (lk.peer_card[u] >= 0 && all_peers[(size_t) lk.peer_card[u]]->p2p_output())
                                                        : p2p_direct);
        rp.p[r] = (lk.dev[u] || peer_p2p)
                      ? ex_rows_ + (size_t) r * n
                      : lk.dropped[u] ? tier_->zero_row() : d_rows_ + (size_t) r * n;
    }
    if (p2p_join) {
        kernels::wait_word(d_peer_join_, peer_seq, stream);
    } else if (cpu || (reading && !ssd_gpu) || on_peer) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
    }
    weighted_sum_window(rp, w, T, K, n, out, stream, shared_out);
    // Run any deferred host overlap work while GPU, peer, and CPU experts are all executing concurrently.
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
    }
    const auto t_gpu = kProf ? Clk::now() : Clk::time_point{};
    // the CPU's share ran while the GPU works; its rows land in their rows
    if (cpu) join.now();
    const auto t_cpu = kProf ? Clk::now() : Clk::time_point{};
    if (reading && !ssd_gpu) {
        if (!tier_->run_reading_cpu(tl, h_x_, lk, start, tok, row, h_rows_, err)) return false;
    }
    const auto t_ssd = kProf ? Clk::now() : Clk::time_point{};
    if (cpu || reading) tier_->promote(tl, lk);
    // When direct P2P signaling orders the primary weighted sum and gap event behind the peer scatter, return before
    // spinning on the peer stream so the host queues the next layer's head graph while both cards finish this layer;
    // the next layer's prepare_for_copy_pump (or end_window) drains the peer stream before reusing staging or slots.
    const bool defer_peer_finish =
        !multi_peer && p2p_join && shared_out != nullptr && il + 1 < g_.n_layers && tier_->peer_for(tl + 1) == peer;
    if (multi_peer) {
        for (size_t c = 0; c < n_mpeers; ++c) {
            const auto tf0 = kProf ? Clk::now() : Clk::time_point{};
            if (!all_peers[c]->finish(nullptr, err)) return false;
            if (kProf && c < 3) g_prof.pf[c] += us(tf0, Clk::now());
        }
    } else if (!defer_peer_finish && peer && !peer->finish(nullptr, err)) return false;
    const auto t_pfin = kProf ? Clk::now() : Clk::time_point{};
    if (kProf) {
        g_prof.prep += us(t0, t_prep);
        g_prof.ids += us(t_prep, t_ids);
        g_prof.lkf += us(t_ids, t_lkf);
        g_prof.gpu += us(t_lkf, t_ssd_start) + us(t_ssd_gpu, t_gpu);
        g_prof.cpu += us(t_gpu, t_cpu);
        g_prof.ssd += us(t_ssd_start, t_ssd_gpu) + us(t_cpu, t_ssd);
        g_prof.pfin += us(t_ssd, t_pfin);
        g_prof.layers++;
        g_prof.n_cpu += cpu ? 1 : 0;
        g_prof.n_ssd += reading ? 1 : 0;
        g_prof.n_peer += on_peer ? 1 : 0;
        g_prof.n_fetched += n_fetched;
        if (g_prof.layers % 400 == 0) {
            const double w_cnt = g_prof.layers / 40.0;
            basalt::log::info("decode-prof",
                "per-window (40L, %.0f wins): total=%.2fms | prep=%.2f ids=%.2f lkf=%.2f gpu=%.2f cpu=%.2f ssd=%.2f pfin=%.2f (p0=%.2f p1=%.2f p2=%.2f | raise=%.2f/%.2f/%.2f) | active/win: cpu=%.1f ssd=%.1f peer=%.1f fetched=%.1f",
                w_cnt, (g_prof.prep+g_prof.ids+g_prof.lkf+g_prof.gpu+g_prof.cpu+g_prof.ssd+g_prof.pfin)/w_cnt,
                g_prof.prep/w_cnt, g_prof.ids/w_cnt, g_prof.lkf/w_cnt, g_prof.gpu/w_cnt, g_prof.cpu/w_cnt,
                g_prof.ssd/w_cnt, g_prof.pfin/w_cnt,
                g_prof.pf[0]/w_cnt, g_prof.pf[1]/w_cnt, g_prof.pf[2]/w_cnt,
                g_prof.pr[0]/w_cnt, g_prof.pr[1]/w_cnt, g_prof.pr[2]/w_cnt,
                g_prof.n_cpu/w_cnt, g_prof.n_ssd/w_cnt, g_prof.n_peer/w_cnt, g_prof.n_fetched/w_cnt);
            g_prof = {};
        }
    }
    jw.raise();
    tier_->mark_gap(st);   // the promotions' copies start behind the sum, overlapping the next layer's attention/head
    tier_->pump(-1, 2 + T);
    for (int r = 0; r < T * K; ++r) h_ids_[r] = kIdPending;
    sc_->ids_read = false;
    return overlap_ok;
}

// Every id of the layer landed in the mapped ids (stage_ids writes them after the rows); the stream goes on meanwhile.
// A launch that failed never writes them.
void KernelOps::stage_ahead(int il, int T, const float* x, void* stream) {
    if (!sc_ || !sc_->ah_logits || !sc_->d_ahead || il + 1 >= g_.n_layers || m_.card_of(il + 1) != card_) return;
    const DevTensor* bias = m_.tensor(il + 1, "exp_probs_b.bias");
    if (!bias || !bias->ptr) return;
    kernels::RouterArgs ra{};
    ra.n_expert = g_.n_expert;
    ra.n_embd = g_.n_embd;
    ra.k = g_.n_used;
    ra.weight_scale = g_.weight_scale;
    route_tokens(m_, il + 1, x, (const float*) bias->ptr, T, ra, sc_->ah_logits, sc_->ah_ids, sc_->ah_w, stream);
    copy_words(sc_->ah_ids, sc_->d_ahead, T * g_.n_used, stream);
}

void KernelOps::start_ahead(int il, int T) {
    if (!sc_ || !sc_->h_ahead || il + 1 >= g_.n_layers || m_.card_of(il + 1) != card_) return;
    volatile int32_t* h = sc_->h_ahead;
    const int n = T * g_.n_used;
    for (int s = 0, i = 0; i < n;) {
        if (h[i] != kIdPending) ++i;
        else if (++s > 8192) return;
        else platform::cpu_relax();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    int32_t ids[kLookupK];
    int m = 0;
    for (int k = 0; k < g_.n_used; ++k)
        for (int t = 0; t < T; ++t) {
            const int32_t e = h[t * g_.n_used + k];
            if (e >= 0 && e < g_.n_expert && std::find(ids, ids + m, e) == ids + m) ids[m++] = e;
        }
    for (int i = 0; i < n; ++i) h[i] = kIdPending;
    if (m > 0) tier_->prefetch_next_ssd(il + 1 - tier_lo_, ids, m);
}

void KernelOps::await_ids(cudaStream_t st, int n_ids) {
    if (sc_->ids_read) {   // a layer that failed left its ids behind
        core::window_sync::host_sync(st);
        return;
    }
    sc_->ids_read = true;
    (void) cudaStreamQuery(st);   // submit the publish before polling its host word
    constexpr int kSpins = 1 << 22;
    const volatile int32_t* ids = h_ids_;
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        for (int s = 0; s < kSpins; ++s) {
            bool all = true;
            for (int k = 0; k < n_ids; ++k) all = all && ids[k] != kIdPending;
            if (all) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return;
            }
            platform::cpu_relax();
        }
    }
    core::window_sync::host_sync(st);
}

// With `shared_out` set, the head has queued the shared expert, and the weighted sum adds its result.
bool KernelOps::routed_run(int il, const float* w, float* out, float* shared_out, void* stream,
                std::string& err, const float* x) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (K > kMaxK) {
        err = "deepseek41: routed expert count exceeds single-token decode capacity";
        return false;
    }
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? (const void*) (x ? x : staged_x_) : ex_xq_;
    if (layer_is_exl3(el) && !act_buf) {
        err = "deepseek41: routed experts called without staged activations";
        return false;
    }
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{}
                   : kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share. Flush the primary stream first so a deferred peer wait
    // overlaps the already-queued head graph of this layer.
    const bool multi_peer = tier_->peer_split().on() && tier_->peers().size() > 1;
    const auto& all_peers = tier_->peers();
    core::PeerExperts* peer = multi_peer ? nullptr : tier_->peer_for(tl);
    PeerArm armed;
    PeerArm armed_multi[8];
    const size_t n_mpeers = multi_peer ? std::min<size_t>(all_peers.size(), 8) : 0;
    if (multi_peer) {
        (void) cudaStreamQuery(st);
        for (size_t c = 0; c < n_mpeers; ++c)
            if (!all_peers[c]->prepare_for_copy_pump(err)) return false;
    } else if (peer) {
        (void) cudaStreamQuery(st);
        if (!peer->prepare_for_copy_pump(err)) return false;
    }
    tier_->pump(tl, 0);
    if (multi_peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        for (size_t c = 0; c < n_mpeers; ++c) {
            if (!all_peers[c]->arm(limited, h_x_, 1, K, core::policy::peer_groups(1), err)) return false;
            armed_multi[c].peer = all_peers[c].get();
        }
    } else if (peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        if (!peer->arm(limited, h_x_, 1, K, core::policy::peer_groups(1), err)) return false;
        armed.peer = peer;
    }
    if (shared_out) await_ids(st, K);
    else core::window_sync::host_sync(st);
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, h_ids_, K, lk, err)) return false;
    const int n_fetched = tier_->fetch(tl, lk);
    bool cpu = false, reading = false, on_peer = false;
    for (int k = 0; k < K; ++k) {
        cpu = cpu || (!lk.dev[k] && !lk.peer[k] && !lk.reading[k] && !lk.dropped[k]);
        reading = reading || lk.reading[k];
        on_peer = on_peer || lk.peer[k];
    }
    const bool ssd_gpu = reading && per_expert && layer_is_exl3(el) && tier_->can_stage_ssd_gpu(tl);
    const bool p2p_direct = peer != nullptr && peer->p2p_output();
    const bool p2p_join = p2p_direct && peer->p2p_signal() && on_peer && !cpu && (!reading || ssd_gpu);
    uint32_t peer_seq = 0;
    if (p2p_join) {
        peer_seq = ++sc_->peer_join_seq;
        if (peer_seq == 0) peer_seq = ++sc_->peer_join_seq;
    }
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
    // experts it fetched over its own link are planned beside the ones it holds
    if (multi_peer) {
        for (size_t c = 0; c < n_mpeers; ++c) {
            int32_t kind[kLookupK] = {};
            for (int k = 0; k < K; ++k)
                kind[k] = (lk.peer[k] && lk.peer_card[k] == (int8_t) c) ? (lk.fetched[k] ? 3 : 2) : 0;
            if (!all_peers[c]->raise(tl, lk.experts, kind, err, 0)) return false;
        }
    } else if (peer) {
        int32_t kind[kLookupK] = {};
        for (int k = 0; k < K; ++k) kind[k] = !lk.peer[k] ? 0 : lk.fetched[k] ? 3 : 2;
        if (!peer->raise(tl, lk.experts, kind, err, peer_seq)) return false;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    core::JoinWord jw;
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu(tl, h_x_, lk, h_rows_);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds, one group each, writing the row of their router index; the
    // fetched ones in a second plan, once their copies landed, so the hits and the shared expert do not wait for them
    if (per_expert) {
        const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) {
            if (layer_is_exl3(el)) {
                unsigned long long ptr[kMaxK];
                int32_t gstart[kMaxK + 1], dst[kMaxK], tok_i[kMaxK];
                uint32_t vec_off[kMaxK], dn_off[kMaxK];
                int gu_t_of[kMaxK], d_t_of[kMaxK];
                size_t up_off_of[kMaxK];
                const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(g_.n_embd, g_.n_ff_exp);
                int ng = 0;
                for (int k = 0; k < K; ++k) {
                    if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                    const int gt = el.gu_type_of(lk.experts[k]), dt = el.d_type_of(lk.experts[k]);
                    const kernels::NativeExpertLayout lb =
                        kernels::exl3_expert_layout(gt, dt, g_.n_embd, g_.n_ff_exp);
                    ptr[ng] = (unsigned long long) lk.dev[k];
                    gstart[ng] = ng;
                    dst[ng] = k;
                    tok_i[ng] = 0;
                    vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
                    dn_off[ng] = (uint32_t) lb.down_off;
                    gu_t_of[ng] = gt;
                    d_t_of[ng] = dt;
                    up_off_of[ng] = lb.up_off;
                    ++ng;
                }
                if (ng == 0) return;
                gstart[ng] = ng;
                int32_t gu_idx[kMaxK], d_idx[kMaxK];
                kernels::Exl3RateBucket gu_b[kMaxK], d_b[kMaxK];
                int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                bool gdone[kMaxK] = {}, ddone[kMaxK] = {};
                for (int g0 = 0; g0 < ng; ++g0) {
                    if (!gdone[g0]) {
                        const int t = gu_t_of[g0], off = gpos;
                        for (int g = g0; g < ng; ++g)
                            if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                        gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                    }
                    if (!ddone[g0]) {
                        const int t = d_t_of[g0], off = dpos;
                        for (int g = g0; g < ng; ++g)
                            if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                        d_b[n_d++] = {t, off, dpos - off, 0};
                    }
                }
                uint32_t words[9 * kMaxK + 4];
                const int off_start = 2 * ng;
                const int off_ng = off_start + ng + 1;
                const int off_dst = off_ng + 1;
                const int off_tok = off_dst + ng;
                const int off_vec = off_tok + ng;
                const int off_dn = off_vec + ng;
                const int off_gui = off_dn + ng;
                const int off_di = off_gui + ng;
                const int total_words = off_di + ng;
                std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
                std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
                words[off_ng] = (uint32_t) ng;
                std::memcpy(words + off_dst, dst, (size_t) ng * 4);
                std::memcpy(words + off_tok, tok_i, (size_t) ng * 4);
                std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
                std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
                std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
                std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
                put_words(words, dev_plan_base, total_words, stream);
                auto* dp = (uint32_t*) dev_plan_base;
                kernels::exl3_expert_grouped_v8(g_.n_embd, g_.n_ff_exp, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b,
                                                n_gu, (const int32_t*) (dp + off_di), d_b, n_d, ng,
                                                (const float*) act_buf, ex_scr_, ex_rows_, stream,
                                                g_.clamp_exp[(size_t) il]);
                return;
            }
            bool done[kMaxK] = {};
            int bucket = 0;
            for (int k0 = 0; k0 < K; ++k0) {
                if (done[k0] || !lk.dev[k0] || lk.fetched[k0] != fetched) continue;
                const int gu_t = el.gu_type_of(lk.experts[k0]), d_t = el.d_type_of(lk.experts[k0]);
                ExpertPlan pl{};
                int m = 0;
                for (int k = k0; k < K; ++k) {
                    if (done[k] || !lk.dev[k] || lk.fetched[k] != fetched) continue;
                    if (el.gu_type_of(lk.experts[k]) != gu_t || el.d_type_of(lk.experts[k]) != d_t) continue;
                    done[k] = true;
                    pl.ptr[m] = (unsigned long long) lk.dev[k];
                    pl.start[m] = m;
                    pl.dst[m] = k;
                    pl.tok[m] = 0;
                    ++m;
                }
                pl.start[m] = m;
                pl.ng[0] = m;
                void* slot_dev = (uint8_t*) dev_plan_base + (size_t) bucket * kPlanSlotBytes;
                put_words(&pl, slot_dev, (int) (sizeof(ExpertPlan) / 4), stream);
                ExpertPlan* dp = (ExpertPlan*) slot_dev;
                const kernels::NativeExpertLayout lb =
                    kernels::native_expert_layout(gu_t, d_t, g_.n_embd, g_.n_ff_exp);
                kernels::native_expert_grouped_clamped(lb, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng,
                                                       dp->dst, dp->tok, m, m, act_buf, ex_scr_, ex_rows_, stream);
                ++bucket;
            }
        };
        dispatch_v8(false, ex_plan_);
        if (n_fetched) {
            if (!tier_->await_fetch(st, err)) return false;
            dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
        }
    } else {
        const auto make_plan = [&](ExpertPlan& pl, bool fetched) {
            int m = 0;
            for (int k = 0; k < K; ++k) {
                if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                pl.ptr[m] = (unsigned long long) lk.dev[k];
                pl.start[m] = m;
                pl.dst[m] = k;
                pl.tok[m] = 0;
                ++m;
            }
            pl.start[m] = m;
            pl.ng[0] = m;
            return m;
        };
        const int nhits = make_plan(*h_plan_, false);
        const auto gpu_share = [&] {
            copy_words(d_plan_host_, ex_plan_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, nhits, nhits, act_buf, ex_scr_, ex_rows_, stream);
        };
        if (shared_out && nhits) {
            cudaGraphExec_t& exec = sc_->share_g[(size_t) il * (kMaxK + 1) + (size_t) nhits];
            if (!exec) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                    err = "deepseek41: cannot capture a layer's experts";
                    return false;
                }
                gpu_share();
                const cudaError_t ce = cudaStreamEndCapture(st, &g);
                const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, g, 0) : ce;
                if (g) cudaGraphDestroy(g);
                if (ce == cudaSuccess && ci == cudaErrorMemoryAllocation) {   // only retry a successfully captured body
                    (void) cudaGetLastError();
                    exec = nullptr;
                    gpu_share();
                } else if (ci != cudaSuccess) {
                    err = std::string("deepseek41: capturing a layer's experts: ") + cudaGetErrorString(ci);
                    return false;
                }
            }
            if (exec && core::window_sync::timed_graph_launch(exec, st) != cudaSuccess) {
                err = "deepseek41: launching a layer's experts failed";
                return false;
            }
        } else if (!shared_out && nhits) {
            gpu_share();
        }
        if (n_fetched) {
            ExpertPlan plan2;
            make_plan(plan2, true);
            if (!tier_->await_fetch(st, err)) return false;
            put_words(&plan2, ex_plan2_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan2_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, n_fetched, n_fetched, act_buf, ex_scr_, ex_rows_, stream);
            tier_->release_fetch(st);
        }
    }
    // the second card's fetched experts run once their copies land, long after these launches
    if (multi_peer) {
        for (size_t c = 0; c < n_mpeers; ++c)
            if (!all_peers[c]->run_fetched(err)) return false;
    } else if (peer && !peer->run_fetched(err)) return false;
    // Start speculative L+1 SSD prefetch while this layer's GPU, CPU, and peer experts run.
    start_ahead(il, 1);
    // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    RowPtrs rp{};
    for (int k = 0; k < K; ++k) {
        const bool peer_p2p = lk.peer[k] && (multi_peer ? (lk.peer_card[k] >= 0 && all_peers[(size_t) lk.peer_card[k]]->p2p_output())
                                                        : p2p_direct);
        rp.p[k] = (lk.dev[k] || peer_p2p)
                      ? ex_rows_ + (size_t) k * g_.n_embd
                      : lk.dropped[k] ? tier_->zero_row() : d_rows_ + (size_t) k * g_.n_embd;
    }
    if (p2p_join) {
        kernels::wait_word(d_peer_join_, peer_seq, stream);
    } else if (cpu || reading || on_peer) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
    }
    weighted_sum_row_ptrs(rp, w, K, g_.n_embd, out, stream, shared_out);
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
    }
    // the CPU's share ran while the GPU works; its rows land in the router index's row
    if (cpu) join.now();
    if (reading) {
        if (!tier_->run_reading_cpu(tl, h_x_, lk, nullptr, nullptr, nullptr, h_rows_, err)) return false;
    }
    if (cpu || reading) tier_->promote(tl, lk);
    // When direct P2P signaling orders the primary weighted sum and gap event behind the peer scatter, return before
    // spinning on the peer stream so the host queues the next layer's head graph while both cards finish this layer;
    // the next layer's prepare_for_copy_pump (or end_window) drains the peer stream before reusing staging or slots.
    const bool defer_peer_finish =
        !multi_peer && p2p_join && shared_out != nullptr && il + 1 < g_.n_layers && tier_->peer_for(tl + 1) == peer;
    if (multi_peer) {
        for (size_t c = 0; c < n_mpeers; ++c)
            if (!all_peers[c]->finish(nullptr, err)) return false;
    } else if (!defer_peer_finish && peer && !peer->finish(nullptr, err)) return false;
    jw.raise();
    tier_->mark_gap(st);
    tier_->pump(-1, 3);
    for (int k = 0; k < K; ++k) h_ids_[k] = kIdPending;
    sc_->ids_read = false;
    return overlap_ok;
}

bool KernelOps::shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = W("ffn_gate_shexp.weight"), *up = W("ffn_up_shexp.weight"), *dn = W("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    kernels::native_quantize_q8_1(x, sh_q1_, kAttnEmbd, T, stream);
    if (gt->type == 46 && up->type == 46) {
        kernels::native_mxfp8_mmvq_pair(gt->ptr, up->ptr, sh_q1_, sh_g_, sh_u_, kAttnEmbd, nf, T, stream);
    } else {
        kernels::native_mmvq(gt->type, gt->ptr, sh_q1_, sh_g_, kAttnEmbd, nf, T, stream);
        kernels::native_mmvq(up->type, up->ptr, sh_q1_, sh_u_, kAttnEmbd, nf, T, stream);
    }
    adapt(il, {{At::Gate, sh_g_}, {At::Up, sh_u_}}, x, T, 0, stream);
    kernels::swiglu_clamped_q8_1(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_q2_, (int64_t) nf * T, stream);
    kernels::native_mmvq(dn->type, dn->ptr, sh_q2_, out, nf, kAttnEmbd, T, stream);
    if (touched(il, At::Down)) {
        kernels::swiglu_clamped(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_h_, T, nf, nf, stream);
        adapt(il, {{At::Down, out}}, sh_h_, T, 0, stream);
    }
    adapt(il, {{At::DownAfter, out}}, out, T, 0, stream);
    return true;
}

// the card's decode indexer workspace, one for every session (DsModel::decode_iws)
bool KernelOps::shared_iws(size_t bytes) {
    std::shared_ptr<void>& w = m_.decode_iws(card_);
    if (!w) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        const int dev = dev_;
        w = std::shared_ptr<void>(v, [dev](void* q) {
            core::OnDevice here(dev);
            cudaFree(q);
        });
    }
    iws_hold_ = w;
    iws_ = w.get();
    return true;
}

bool KernelOps::alloc(void** p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemset(v, 0, bytes);
    allocs_.push_back(v);
    *p = v;
    return true;
}

bool KernelOps::oom(std::string& err) {
    err = "out of device memory for the attention state";
    return false;
}

}  // namespace basalt::models::deepseek41
