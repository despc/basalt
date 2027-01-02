// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 512u << 10;  // 512 KiB pieces halve io_uring SQE/CQE overhead per 9.5 MiB expert
constexpr int kDepth = 32;               // 32 * 512 KiB = 16 MiB in flight on NVMe
constexpr int kStageBufs = 48;           // 16 extra staging buffers let refill() submit next SQEs BEFORE staged memcpy
constexpr int kReaders = 8;              // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr size_t kStage = kPiece + kAlign;   // a piece and the alignment its ends round out to

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string e;
        wait(e);
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    direct_.close();
    platform::free_aligned(stage_);
}

bool FileReads::open(const std::string& path, int fd, std::string& err, platform::FileCache cache) {
    fd_ = fd;
    std::string why;
    if (direct_.open(path, why, kReaders, cache, fd)) {
        if (direct_.needs_alignment()) {   // otherwise every piece lands in its place
            stage_ = (uint8_t*) platform::alloc_aligned(kStage * kStageBufs, kAlign);
            if (stage_ == nullptr) {
                err = "cannot allocate the file read buffers";
                return false;
            }
        }
    } else {
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    }
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    {
        std::lock_guard<std::mutex> g(mu_);
        batch_ = blobs;
        for (const Blob& blob : batch_)
            if (blob.state) blob.state->store(State::Pending, std::memory_order_relaxed);
        ready_ = true;
        done_ = false;
    }
    cv_.notify_all();
    started_ = true;
}

bool FileReads::wait(std::string& err) {
    if (!started_) return true;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_; });
    started_ = false;
    if (ok_) return true;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

bool FileReads::wait_one(const ReadState& state, std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_ || state.load(std::memory_order_acquire) != State::Pending; });
    if (state.load(std::memory_order_acquire) == State::Ready) return true;
    err = "cannot read an expert from the pack";
    return false;
}

int FileReads::next_landed(const ReadState* states, const int* index, bool* reading, bool* landed, int n) {
    for (;;) {
        const ReadState* first_pending = nullptr;
        int count = 0;
        for (int i = 0; i < n; ++i) {
            landed[i] = false;
            if (!reading[i]) continue;
            const ReadState& state = states[index[i]];
            switch (state.load(std::memory_order_acquire)) {
                case State::Pending:
                    if (!first_pending) first_pending = &state;
                    break;
                case State::Ready:
                    reading[i] = false;
                    landed[i] = true;
                    ++count;
                    break;
                case State::Failed:
                    return -1;
            }
        }
        if (count > 0 || !first_pending) return count;
        if (std::string err; !wait_one(*first_pending, err)) return -1;
    }
}

void FileReads::complete(const Blob& blob, bool ok) {
    if (!blob.state) return;
    {
        std::lock_guard<std::mutex> lock(mu_);
        blob.state->store(ok ? State::Ready : State::Failed, std::memory_order_release);
    }
    cv_.notify_all();
}

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || ready_; });
        if (quit_) return;
        ready_ = false;
        lk.unlock();
        const bool ok = direct_.is_open() ? read_direct(batch_) : read_buffered(batch_);
        lk.lock();
        ok_ = ok;
        done_ = true;
        cv_.notify_all();
    }
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    bool ok = true;
    for (const Blob& b : blobs) {
        const bool landed = b.bytes == 0 || platform::pread_all(fd_, b.dst, b.bytes, b.off);
        complete(b, landed);
        ok = ok && landed;
    }
    return ok;
}

// Each blob in pieces split at page boundaries. If the file needs no alignment, a piece's exact bytes land in their place.
// Otherwise a piece rounds out to whole pages: one that cannot land in place goes to a staging buffer, its wanted bytes
// are copied to their place and the buffer takes the next piece.
// A blob is ready only if all its pieces land.
// A piece the direct read fails goes through the file cache.
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    struct Progress {
        size_t pending = 0;
        bool ok = true;
    };
    std::vector<Progress> progress(blobs.size());
    const bool aligned = direct_.needs_alignment();
    pieces_.clear();
    for (size_t i = 0; i < blobs.size(); ++i) {
        const Blob& b = blobs[i];
        if (b.bytes == 0) { complete(b, true); continue; }
        const uint64_t end = b.off + b.bytes;
        for (uint64_t at = b.off / kAlign * kAlign; at < end; at += kPiece) {
            const uint64_t lo = std::max(at, b.off), hi = std::min(at + kPiece, end);
            const uint64_t from = aligned ? at : lo;
            const uint64_t stop = aligned ? (hi + kAlign - 1) / kAlign * kAlign : hi;
            uint8_t* dst = b.dst + (lo - b.off);
            // the read is exactly the wanted bytes and dst may take it: land the piece in its slot, no staging copy
            const bool direct = from == lo && stop == hi &&
                                (!aligned || (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0);
            pieces_.push_back({from, (uint32_t) (stop - from), (uint32_t) (lo - from), (uint32_t) (hi - lo), dst, direct, i});
            ++progress[i].pending;
        }
    }
    bool ok = true;
    const auto landed = [&](const Piece& p, bool success) {
        Progress& b = progress[p.blob];
        b.ok = b.ok && success;
        ok = ok && success;
        if (--b.pending == 0) complete(blobs[p.blob], b.ok);
    };
    const auto by_cache = [&](const Piece& p) { landed(p, platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip)); };
    size_t next = 0;
    int in_flight = 0;
    int piece_of[kStageBufs] = {};
    bool active[kStageBufs] = {};
    std::string err;
    // Extra staging buffers beyond kDepth let us refill io_uring BEFORE running staged memcpy,
    // overlapping NVMe DMA with host copy into pinned CUDA RAM.
    int free_buf[kStageBufs];
    int available = kStageBufs;
    for (int i = 0; i < kStageBufs; ++i) free_buf[i] = i;
    const auto refill = [&]() {
        while (available > 0 && in_flight < kDepth && next < pieces_.size()) {
            platform::ReadRequest requests[kDepth];
            const size_t cap = (size_t) std::min(available, kDepth - in_flight);
            const size_t count = std::min(cap, pieces_.size() - next);
            for (size_t j = 0; j < count; ++j) {
                const int buf = free_buf[available - 1 - (int) j];
                const Piece& pc = pieces_[next + j];
                uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * kStage;
                requests[j] = {pc.at, into, pc.length, (uint64_t) buf};
            }
            const size_t queued = direct_.submit_batch(requests, count, err);
            for (size_t j = 0; j < queued; ++j) {
                const int buf = free_buf[--available];
                piece_of[buf] = (int) next++;
                active[buf] = true;
                ++in_flight;
            }
            if (queued < count) by_cache(pieces_[next++]);
        }
    };
    refill();
    platform::Completion done[kDepth];
    struct PendingCopy {
        int buf;
        int piece;
    };
    PendingCopy to_copy[kDepth];
    static const bool kSsdProf = std::getenv("BASALT_SSD_PROF") != nullptr;
    static std::atomic<int64_t> g_blobs{0}, g_direct{0}, g_staged{0}, g_wait_us{0}, g_copy_us{0};
    if (kSsdProf) g_blobs.fetch_add((int64_t) blobs.size(), std::memory_order_relaxed);
    while (in_flight > 0) {
        const auto tw0 = kSsdProf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int n = direct_.wait(done, kDepth, -1);
        if (kSsdProf) {
            const auto tw1 = std::chrono::steady_clock::now();
            g_wait_us.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(tw1 - tw0).count(), std::memory_order_relaxed);
        }
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < kStageBufs; ++buf) {
                if (active[buf]) {
                    by_cache(pieces_[(size_t) piece_of[buf]]);
                    active[buf] = false;
                }
            }
            while (next < pieces_.size()) by_cache(pieces_[next++]);
            break;
        }
        int n_copy = 0;
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) kStageBufs) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const int pi = piece_of[buf];
            const Piece& p = pieces_[(size_t) pi];
            active[buf] = false;
            --in_flight;
            if (done[c].ok && p.direct && done[c].bytes == p.length) {
                if (kSsdProf) g_direct.fetch_add(1, std::memory_order_relaxed);
                landed(p, true);
                free_buf[available++] = buf;
            } else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                to_copy[n_copy++] = {buf, pi};
            } else {
                by_cache(p);
                free_buf[available++] = buf;
            }
        }
        // Submit next io_uring batch immediately using spare staging buffers BEFORE running staged memcpy.
        refill();
        if (n_copy > 0) {
            const auto tc0 = kSsdProf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (int i = 0; i < n_copy; ++i) {
                const int buf = to_copy[i].buf;
                const Piece& p = pieces_[(size_t) to_copy[i].piece];
                std::memcpy(p.dst, stage_ + (size_t) buf * kStage + p.skip, p.copy);
                landed(p, true);
                free_buf[available++] = buf;
            }
            if (kSsdProf) {
                const auto tc1 = std::chrono::steady_clock::now();
                g_copy_us.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(tc1 - tc0).count(), std::memory_order_relaxed);
                g_staged.fetch_add(n_copy, std::memory_order_relaxed);
            }
            refill();
        }
    }
    if (kSsdProf) {
        const int64_t nb = g_blobs.load(std::memory_order_relaxed);
        static std::atomic<int64_t> g_last_log{0};
        if (nb - g_last_log.load(std::memory_order_relaxed) >= 100) {
            g_last_log.store(nb, std::memory_order_relaxed);
            basalt::log::info("ssd-prof", "FileReads: blobs=%lld direct_pcs=%lld staged_pcs=%lld wait=%.1fms memcpy=%.1fms",
                              (long long) nb, (long long) g_direct.load(), (long long) g_staged.load(),
                              (double) g_wait_us.load() / 1000.0, (double) g_copy_us.load() / 1000.0);
        }
    }
    return ok;
}

}  // namespace basalt::core
