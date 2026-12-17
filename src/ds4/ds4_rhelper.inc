    // ---- MAYA_MIXED_HELPER: a helper in another engine (two GPUs of two vendors on one PC, Linux) ----
    // The lead (DS4_RHELPER=<name>: a CUDA engine holding every layer, its VRAM the most-routed experts) hands each
    // decode window's picks of the experts its VRAM leaves over to a second engine (DS4_RHELPER_SERVE=<name>: a HIP
    // engine holding every expert), as DS4_HELPER's helper GPU takes them in one engine: the same requests (reqs), the
    // same take / sum kernels on the helper's side, the same flags and sums (helper_flags, helper_res) - all in one
    // shared memory block both engines map, and the window's jobs (layer, seq, T) through a ring in it in place of hq.
    // The lead's service thread waits for the helper's flag and adds its sums (helper_answer); no answer in
    // kHelperWaitMs: its CPU lane takes the picks from then on (helper_dead), as with DS4_HELPER.
    struct RhHdr {
        unsigned magic, nl, n_exp, dim;
        volatile unsigned lead_ready, helper_ready, quit, dead, bits_ready, pdone, pad_[2];   // (pdone: a prompt job's seq)
        volatile unsigned long long head, tail;   // jobs written by the lead / taken by the helper
    };
    struct RhJob {
        int il, T;
        unsigned seq, pad;
    };
    static constexpr unsigned kRhMagic = 0x4d524831u;   // "MRH1"
    static constexpr size_t kRhJobs = 4096;
    bool rh_lead = false, rh_serve = false;
    bool rh_tcp = false;          // DS4_RHELPER=tcp://host:port or DS4_RHELPER_SERVE=tcp://bind:port (cross-PC LAN)
    std::string rh_host;
    int rh_port = 0;
    bool rh_wire_bf16 = true;     // DS4_RHELPER_BF16=0 disables BF16 compression on TCP rhelper frames
    bool rh_tcp_ram = true;       // DS4_RHELPER_TCP_RAM=0: helper advertises VRAM experts only (not Linux RAM store)
    bool rh_tcp_steal_vram = true; // DS4_RHELPER_TCP_STEAL_VRAM=0: only offload lead disk misses, not lead RAM -> helper VRAM
    bool rh_tcp_prefetch = true;   // DS4_RHELPER_PREFETCH=0: disable predictive next-layer RAM->VRAM prefetch hints
    std::unique_ptr<part::Conn> rh_conn;
    bool rh_inflight = false;
    unsigned rh_inflight_seq = 0;
    std::vector<float> rh_tx_buf;
    std::vector<uint16_t> rh_bf16_buf;
    // DS4_RHELPER_COLD=1 (the lead, with a helper that lists its VRAM experts - DS4_RHELPER_HOT=1 there): a lead whose
    // VRAM does not hold every expert leaves the helper the experts of the helper's VRAM that are NOT in its own - picks
    // its CPU lane would compute.  The lead runs as alone (its requests in the block, its GPU waits for the service
    // thread's answer), the service thread sends the helper's picks out and adds its sums to the CPU lane's part.
    bool rh_cold = std::getenv("DS4_RHELPER_COLD") != nullptr && std::atoi(std::getenv("DS4_RHELPER_COLD")) != 0;
    bool rh_mir() const { return rh_lead && !rh_cold && !rh_tcp; }   // (the request's mirror and the answers by DMA: not a cold/TCP lead's)
    static bool rh_parse_tcp(const std::string& spec, std::string& host, int& port) {
        if (spec.rfind("tcp://", 0) != 0) return false;
        const std::string rest = spec.substr(6);
        const size_t col = rest.rfind(':');
        if (col == std::string::npos || col + 1 >= rest.size()) return false;
        host = rest.substr(0, col);
        port = std::atoi(rest.substr(col + 1).c_str());
        return port > 0 && port <= 65535;
    }
    // (DS4_RHELPER_SKIP_FILE, the helper engine: "layer count" lines, written by the lead of the same start -
    //  DS4_RHELPER_SKIP_OUT - and closed by its "-1 0" line; the helper waits for that line, the lead writes it before
    //  it waits for the helper's list)
    int rh_skip(int il) const {
        static const int skip_n = [] {
            const char* v = ds4_env("DS4_RHELPER_SKIP_N");
            return v != nullptr && *v ? std::max(0, std::atoi(v)) : -1;
        }();
        if (skip_n >= 0 && rh_serve) return skip_n;
        static const std::vector<int> sk = [] {
            std::vector<int> v;
            const char* f = std::getenv("DS4_RHELPER_SKIP_FILE");
            if (f == nullptr || !*f || std::getenv("DS4_RHELPER_SERVE") == nullptr) return v;
            const auto t0 = std::chrono::steady_clock::now();
            for (bool end = false; !end;) {
                v.clear();
                if (std::FILE* in = std::fopen(f, "r")) {
                    int a = 0, b = 0;
                    while (std::fscanf(in, "%d %d", &a, &b) == 2) {
                        if (a < 0) { end = true; break; }
                        if (a < 4096) {
                            if ((int) v.size() <= a) v.resize((size_t) a + 1, 0);
                            v[(size_t) a] = b;
                        }
                    }
                    std::fclose(in);
                }
                if (end) break;
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(600)) {
                    std::fprintf(stderr, "ds4: helper engine: %s has no end line after 600 s - the lead's first experts are "
                                         "not skipped\n", f);
                    v.clear();
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            return v;
        }();
        return il >= 0 && il < (int) sk.size() ? sk[(size_t) il] : 0;
    }
    // DS4_RHELPER_HOT=1 (both engines): the helper's own VRAM experts are its share (the lead keeps every expert and
    // leaves those to it in decode) - a lead that holds the whole model, a helper with the fastest memory
    bool rh_hot = std::getenv("DS4_RHELPER_HOT") != nullptr && std::atoi(std::getenv("DS4_RHELPER_HOT")) != 0;
    // DS4_RHELPER_ONLY=1 (the hot helper): its GPU holds experts only - no layer's dense weights, no head - so its
    // VRAM takes about twice the hottest experts (it never runs a layer itself)
    bool rh_only() const {
        static const bool on = ds4_env("DS4_RHELPER_ONLY") != nullptr && std::atoi(ds4_env("DS4_RHELPER_ONLY")) != 0;
        return on && rh_serve && rh_hot;
    }
    float* rh_dout = nullptr;   // (the hot helper: its sums on its GPU, copied out by DMA to rh_hres)
    float* rh_hres = nullptr;
    uint8_t* rh_base = nullptr;
    size_t rh_bytes = 0;
    RhHdr* rh_hdr = nullptr;
    RhJob* rh_jobs = nullptr;
    uint8_t* rh_bits = nullptr;   // [nl][n_exp]: 1 the helper's
    size_t rh_off_flags = 0, rh_off_res = 0, rh_off_reqs = 0;
    std::string rh_name;

    // DS4_RHELPER_PROMPT=1 (the hot helper, both engines): a prompt chunk's experts of the helper's VRAM go to it too -
    // the chunk's rows and picks out, its sums of the experts the lead leaves to it back, added before the layer's end
    static constexpr int kRhPRows = 4096;   // (a chunk of more rows: the lead alone)
    size_t rh_off_px = 0, rh_off_pidx = 0, rh_off_pw = 0, rh_off_ptake = 0, rh_off_pout = 0, rh_off_end = 0;
    size_t rh_size() const {
        rh_layout();
        return rh_off_end;
    }
    void rh_layout() const {
        auto* self = const_cast<Impl*>(this);
        auto al = [](size_t b) { return (b + 4095) & ~(size_t) 4095; };
        size_t off = 4096 + al(sizeof(RhJob) * kRhJobs);
        off += al((size_t) g.nl * (size_t) g.n_exp);
        self->rh_off_flags = off;
        off += 4096;
        self->rh_off_res = off;
        off += al((size_t) kRing * kWin * (size_t) g.dim * 4);
        self->rh_off_reqs = off;
        off += al(sizeof(Req) * kRing);
        const size_t R = (size_t) kRhPRows;
        self->rh_off_px = off;
        off += al(R * (size_t) g.dim * 4);
        self->rh_off_pidx = off;
        off += al(R * kPicks * 4);
        self->rh_off_pw = off;
        off += al(R * kPicks * 4);
        self->rh_off_ptake = off;
        off += al((size_t) g.n_exp);
        self->rh_off_pout = off;
        off += al(R * (size_t) g.dim * 4);
        self->rh_off_end = off;
    }
    bool rh_map(bool make, std::string& err) {
#ifdef _WIN32
        (void) make;
        err = "a helper in another engine: Linux only";
        return false;
#else
        rh_bytes = rh_size();
        if (make) ::shm_unlink(rh_name.c_str());   // (a stale block of an engine that ended)
        int fd = -1;
        const double t0 = now_ms();
        while ((fd = ::shm_open(rh_name.c_str(), make ? O_CREAT | O_EXCL | O_RDWR : O_RDWR, 0600)) < 0) {
            if (make || now_ms() - t0 > 900000.0) {
                err = "a helper in another engine: shm_open " + rh_name + ": errno " + std::to_string(errno);
                return false;
            }
            ::usleep(200000);   // (the lead waits for the helper engine, which makes the block once it is loaded)
        }
        if (make && ::ftruncate(fd, (off_t) rh_bytes) != 0) {
            ::close(fd);
            err = "a helper in another engine: shared memory of " + std::to_string(rh_bytes >> 20) + " MiB";
            return false;
        }
        struct stat sb{};
        if (!make) {   // (the helper sizes it before its magic: wait for both)
            for (;;) {
                if (::fstat(fd, &sb) == 0 && (size_t) sb.st_size >= rh_bytes) break;
                if (now_ms() - t0 > 900000.0) {
                    ::close(fd);
                    err = "a helper in another engine: its block is smaller than this model's";
                    return false;
                }
                ::usleep(100000);
            }
        }
        void* v = ::mmap(nullptr, rh_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
        ::close(fd);
        if (v == MAP_FAILED) {
            err = "a helper in another engine: mmap errno " + std::to_string(errno);
            return false;
        }
        rh_base = (uint8_t*) v;
        rh_hdr = (RhHdr*) rh_base;
        rh_jobs = (RhJob*) (rh_base + 4096);
        rh_bits = rh_base + 4096 + ((sizeof(RhJob) * kRhJobs + 4095) & ~(size_t) 4095);
        if (cudaHostRegister(rh_base, rh_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "a helper in another engine: registering its shared memory with the GPU";
            return false;
        }
        if (make) {
            std::memset(rh_base, 0, rh_off_reqs);
            rh_hdr->nl = (unsigned) g.nl;
            rh_hdr->n_exp = (unsigned) g.n_exp;
            rh_hdr->dim = (unsigned) g.dim;
            std::atomic_thread_fence(std::memory_order_release);
            rh_hdr->magic = kRhMagic;
        } else {
            while (*(volatile unsigned*) &rh_hdr->magic != kRhMagic) {
                if (now_ms() - t0 > 900000.0) {
                    err = "a helper in another engine: no helper";
                    return false;
                }
                ::usleep(100000);
            }
            if (rh_hdr->nl != (unsigned) g.nl || rh_hdr->n_exp != (unsigned) g.n_exp || rh_hdr->dim != (unsigned) g.dim) {
                err = "a helper in another engine: it loaded another model";
                return false;
            }
        }
        return true;
#endif
    }
    template <class P>
    P* rh_dev(size_t off) {   // (the block's device address of offset off, on the current GPU)
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, rh_base + off, 0) != cudaSuccess) return nullptr;
        return (P*) d;
    }

    // (the lead, in place of helper_select) the helper takes every expert of a trunk layer this GPU's VRAM leaves over
    bool rh_lead_select(std::string& err) {
        if (rh_tcp) return rh_tcp_lead_select(err);
        // (a cold lead: this GPU's experts are placed, so the list of its first ones is whole - its end line, which
        //  the helper waits for before it places its own and makes the block this engine maps next)
        if (rh_cold)
            if (const char* f = std::getenv("DS4_RHELPER_SKIP_OUT"); f != nullptr && *f)
                if (std::FILE* out = std::fopen(f, "a")) std::fprintf(out, "-1 0\n"), std::fclose(out);
        if (!rh_map(false, err)) return false;
        helper_flags = (unsigned*) (rh_base + rh_off_flags);
        helper_res = (float*) (rh_base + rh_off_res);
        unsigned long long left = 0;
        if (rh_hot) return rh_lead_hot(err);
        if (rh_cold) {
            const double t0 = now_ms();
            while (rh_hdr->bits_ready == 0) {
                if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                    err = "a helper in another engine: no list of its experts";
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(20000));
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            unsigned long long both = 0;
            for (Layer& l : L) {
                uint8_t* bits = rh_bits + (size_t) l.il * (size_t) g.n_exp;
                for (int e = 0; e < l.n_exp; ++e) {
                    if (!bits[e]) continue;
                    if (l.mtp || l.nm != 1 || l.slot[(size_t) e] >= 0) {   // (this GPU's own: struck from the helper's list)
                        bits[e] = 0;
                        ++both;
                        continue;
                    }
                    if (l.helper.empty()) l.helper.assign((size_t) l.n_exp, nullptr);
                    l.helper[(size_t) e] = (uint8_t*) rh_base;
                    ++helper_n;
                    ++left;
                }
                if (!l.helper.empty()) l.helper_tab = (unsigned long long*) rh_base;
            }
            st.helper_held = helper_n;
            std::atomic_thread_fence(std::memory_order_release);
            rh_hdr->lead_ready = 1;
            while (rh_hdr->helper_ready == 0) {
                if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                    err = "a helper in another engine: it did not get ready";
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(20000));
            }
            std::fprintf(stderr, "ds4: helper engine %s: it computes %llu experts this GPU's VRAM leaves over (its own "
                                 "VRAM's; %llu more of its are this GPU's too, kept here; DS4_RHELPER_COLD)\n",
                         rh_name.c_str(), left, both);
            return true;
        }
        for (Layer& l : L) {
            if (l.mtp || l.nm != 1) continue;
            uint8_t* bits = rh_bits + (size_t) l.il * (size_t) g.n_exp;
            for (int e = 0; e < l.n_exp; ++e) {
                if (l.slot[(size_t) e] >= 0) continue;
                if (l.helper.empty()) l.helper.assign((size_t) l.n_exp, nullptr);
                l.helper[(size_t) e] = (uint8_t*) rh_base;   // (a marker: the helper's, its blob in the other engine)
                bits[e] = 1;
                ++helper_n;
                ++left;
            }
            if (!l.helper.empty()) l.helper_tab = (unsigned long long*) rh_base;   // (a marker: the layer has its jobs)
        }
        st.helper_held = helper_n;
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->lead_ready = 1;
        const double t0 = now_ms();
        while (rh_hdr->helper_ready == 0) {
            if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                err = "a helper in another engine: it did not get ready";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20000));
        }
        std::fprintf(stderr, "ds4: helper engine %s: it computes %llu experts this GPU's VRAM leaves over (every "
                             "trunk layer's), in %.0f ms ready\n", rh_name.c_str(), left, now_ms() - t0);
        return true;
    }
    Req* rh_dreq = nullptr;     // (the lead: this GPU's mirror of the request a layer publishes, copied out by DMA)
    Resp* rh_dresp = nullptr;   // (... and of its answer, copied in by DMA)
    bool rh_req_out(int slot, int T, cudaStream_t s, std::string& err) {   // the body, then the rows, then seq: seq lands last
        Req* h = reqs + slot;
        const size_t x0 = offsetof(Req, x);
        CK(cudaMemcpyAsync((uint8_t*) h + 4, (const uint8_t*) rh_dreq + 4, x0 - 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpy2DAsync(&h->x[0][0], kMaxDim * 4, &rh_dreq->x[0][0], kMaxDim * 4, (size_t) g.dim * 4, (size_t) T,
                             cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(&h->seq, &rh_dreq->seq, 4, cudaMemcpyDeviceToHost, s));
        return true;
    }
    bool rh_resp_in(int slot, int T, cudaStream_t s, std::string& err) {   // (after the wait for its seq) the flags, the rows
        const Resp* h = resps + slot;
        CK(cudaMemcpyAsync(rh_dresp->cpu, h->cpu, sizeof(h->cpu) + sizeof(h->pmask), cudaMemcpyHostToDevice, s));
        CK(cudaMemcpy2DAsync(&rh_dresp->part[0][0], kMaxDim * 4, &h->part[0][0], kMaxDim * 4, (size_t) g.dim * 4,
                             (size_t) T, cudaMemcpyHostToDevice, s));
        return true;
    }
    // DS4_RHELPER_DIRECT (default on; 0 off): on a layer the helper takes every non-VRAM expert of, the lead's GPU
    // waits on the helper's own answered flag and copies its sums in, without the service thread's hop
    bool rh_direct = true;
    int* rh_ones = nullptr;   // (device: kWin ones - every token's part counted; a token with no helper pick has 0s)
    bool rh_direct_on(const Layer& l) const {
        // A hot helper only takes experts already resident on the lead. If the lead
        // spills other experts to RAM/SSD, its CPU/streaming lane's sums must also
        // be read from the combined service-thread response.
        return rh_direct && l.helper_tab != nullptr && (!rh_hot || l.n_vram >= l.n_exp) &&
               !helper_dead.load(std::memory_order_relaxed);
    }
    // DS4_RHELPER_LATE=1 (a hot helper's lead, verify windows): the helper's sums read in place by the experts' combine,
    // which waits for its flag on this GPU after this GPU's own experts (not before them) - the same sums, in the
    // same order; the lead's memory must reach the block at full speed (an integrated GPU's host memory)
    // (decode's routing) the helper's experts left out of this GPU's table while it answers; gone: the whole table again
    // rh_tab is this GPU's VRAM table as it was at the start with the helper's experts struck out; this GPU's experts
    // move afterwards (swaps, landings in recent slots, a prompt's borrowed room given back), so every change of
    // vram_tab[e] is made in rh_tab[e] too - but for an expert the helper computes, which stays 0 there.  (Left as the
    // start's copy, decode routed to slots that held other experts by then, or to freed memory.)
    bool rh_follows(const Layer& x, int e) const {
        return x.rh_tab != nullptr && !(e < (int) x.helper.size() && x.helper[(size_t) e] != nullptr);
    }
    unsigned long long* rh_vtab(const Layer& l) const {
        return l.rh_tab != nullptr && !helper_dead.load(std::memory_order_relaxed) ? l.rh_tab : l.vram_tab;
    }
    bool rh_late_on() const {
        static const bool on = std::getenv("DS4_RHELPER_LATE") != nullptr && std::atoi(std::getenv("DS4_RHELPER_LATE")) != 0;
        return on && rh_hot;
    }
    bool rh_help_in(int slot, unsigned sq, int T, cudaStream_t s, std::string& err) {
        wait_seq(helper_flags + kRing + slot, sq, s);
        const float* y = helper_res + (size_t) slot * kWin * (size_t) g.dim;
        CK(cudaMemcpy2DAsync(&rh_dresp->part[0][0], kMaxDim * 4, y, (size_t) g.dim * 4, (size_t) g.dim * 4, (size_t) T,
                             cudaMemcpyHostToDevice, s));
        return true;
    }
    // (the service thread: the helper gave no answer, the CPU lane computed its picks into rp) - its sums where the
    // helper's go, then its flag, so a GPU that waits on that flag goes on
    void rh_fallback_flag(const Resp& rp, int slot, unsigned seq, int T) {
        const size_t D = (size_t) g.dim;
        for (int t = 0; t < T; ++t) {
            float* y = helper_res + ((size_t) slot * kWin + (size_t) t) * D;
            if (rp.cpu[t]) std::memcpy(y, rp.part[t], D * 4);
            else std::memset(y, 0, D * 4);
        }
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile unsigned*) (helper_flags + kRing + slot) = seq;
    }
    bool rh_lead_hot(std::string& err) {   // (DS4_RHELPER_HOT) the helper's VRAM experts, left to it in decode
        const double t0 = now_ms();
        while (rh_hdr->bits_ready == 0) {
            if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                err = "a helper in another engine: no list of its experts";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20000));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        long long took = 0;
        long long left = 0;
        for (Layer& l : L) {
            // (an expert of the helper's this GPU does not take from it - not in this GPU's VRAM, so its own lane computes
            //  it, or a layer it leaves alone - is struck from the list the helper reads back after lead_ready: left on
            //  it, both engines computed that pick and its output was added twice)
            uint8_t* const wbits = rh_bits + (size_t) l.il * (size_t) g.n_exp;
            if (l.mtp || l.nm != 1 || l.vram_tab == nullptr) {
                for (int e = 0; e < l.n_exp; ++e) left += wbits[e] != 0, wbits[e] = 0;
                continue;
            }
            for (int e = 0; e < l.n_exp; ++e)
                if (wbits[e] && l.slot[(size_t) e] < 0) wbits[e] = 0, ++left;
            const uint8_t* bits = wbits;
            std::vector<unsigned long long> tb((size_t) l.n_exp, 0ull);
            if (cudaMemcpy(tb.data(), l.vram_tab, tb.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "a helper in another engine: layer " + std::to_string(l.il) + "'s VRAM table";
                return false;
            }
            int n = 0;
            for (int e = 0; e < l.n_exp; ++e) {
                if (!bits[e] || l.slot[(size_t) e] < 0) continue;
                if (l.helper.empty()) l.helper.assign((size_t) l.n_exp, nullptr);
                l.helper[(size_t) e] = (uint8_t*) rh_base;
                tb[(size_t) e] = 0ull;
                ++n;
            }
            if (n == 0) continue;
            void* p = nullptr;
            if (cudaMalloc(&p, tb.size() * 8) != cudaSuccess ||
                cudaMemcpy(p, tb.data(), tb.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "a helper in another engine: a decode table";
                return false;
            }
            devs[(size_t) l.dev].allocs.push_back(p);
            l.rh_tab = (unsigned long long*) p;
            l.helper_tab = (unsigned long long*) rh_base;
            helper_n += n;
            took += n;
        }
        st.helper_held = helper_n;
        if (left > 0)
            std::fprintf(stderr, "ds4: helper engine: %lld of its experts are not in this GPU's VRAM - left to this GPU's own "
                                 "lane, not to the helper\n", left);
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->lead_ready = 1;
        while (rh_hdr->helper_ready == 0) {
            if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                err = "a helper in another engine: it did not get ready";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20000));
        }
        std::fprintf(stderr, "ds4: helper engine %s: it computes %lld of this GPU's experts in decode (its own VRAM's; "
                             "DS4_RHELPER_HOT)\n", rh_name.c_str(), took);
        return true;
    }
    bool rh_reqs(std::string& err) {   // (the lead: the requests in the block, where the helper's takes read them)
        if (devs.size() != 1 || lane_par) {
            err = "a helper in another engine: a lead of one GPU (and no MAYA_DS4_LANE_PARITY)";
            return false;
        }
        cudaSetDevice(devs[0].id);
        if (cudaMalloc((void**) &rh_dreq, sizeof(Req)) != cudaSuccess ||
            cudaMalloc((void**) &rh_dresp, sizeof(Resp)) != cudaSuccess ||
            cudaMemset(rh_dreq, 0, sizeof(Req)) != cudaSuccess || cudaMemset(rh_dresp, 0, sizeof(Resp)) != cudaSuccess) {
            err = "a helper in another engine: its request mirrors";
            return false;
        }
        {
            const int ones[kWin] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
            if (cudaMalloc((void**) &rh_ones, sizeof ones) != cudaSuccess ||
                cudaMemcpy(rh_ones, ones, sizeof ones, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "a helper in another engine: its flags";
                return false;
            }
            devs[0].allocs.push_back(rh_ones);
        }
        if (const char* v = std::getenv("DS4_RHELPER_DIRECT")) rh_direct = std::atoi(v) != 0;
        if (rh_cmp != 0) rh_direct = false;   // (DS4_RHELPER_CMP: the service thread reads every answer)
        if (rh_cold) rh_direct = false;       // (a cold lead's GPU waits for the service thread, as alone)
        if (rh_hot && !rh_p_alloc(err)) return false;
        devs[0].allocs.push_back(rh_dreq);
        devs[0].allocs.push_back(rh_dresp);
        reqs = (Req*) (rh_base + rh_off_reqs);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, reqs, 0) != cudaSuccess || d != (void*) reqs) {
            err = "a helper in another engine: the requests' device address is not the host's";
            return false;
        }
        return true;
    }
    void rh_push(int T, const WinPlan& wp) {
        if (rh_tcp) return;
        unsigned long long h = rh_hdr->head;
        for (int il = 0; il < g.nl; ++il) {
            if (L[(size_t) il].helper_tab == nullptr) continue;
            while (h - rh_hdr->tail >= kRhJobs) cpu_relax();
            RhJob& j = rh_jobs[h % kRhJobs];
            j.il = il;
            j.T = T;
            j.seq = wp.seq[il];
            j.pad = 0;   // (a decode job)
            ++h;
        }
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->head = h;
    }
    // ---- DS4_RHELPER_PROMPT: a prompt chunk's helper experts (the lead's side) ----
    bool rh_pon = std::getenv("DS4_RHELPER_PROMPT") != nullptr && std::atoi(std::getenv("DS4_RHELPER_PROMPT")) != 0;
    bool rh_pdead = false;
    unsigned rh_pseq = 0;
    int* rh_ppos = nullptr;     // (device: row t's one "pick" is row t - pout added to acc through moe_combine)
    float* rh_pone = nullptr;   // (device: weight 1)
    double rh_pwait_ms = 0, rh_phelp_ms = 0;
    long long rh_pjobs = 0, rh_prows = 0, rh_pall = 0, rh_plate = 0;
    // DS4_RHELPER_PSHARE (0.45): the share of a chunk's routed rows the helper takes at most (its experts, busiest
    // first); DS4_RHELPER_PMIN (512): fewer rows a chunk - the lead alone
    double rh_pshare = std::getenv("DS4_RHELPER_PSHARE") ? std::atof(std::getenv("DS4_RHELPER_PSHARE")) : 0.45;
    int rh_pmin = std::getenv("DS4_RHELPER_PMIN") ? std::atoi(std::getenv("DS4_RHELPER_PMIN")) : 512;
    bool rh_p_ok(const Layer& L0, const Chunk& c, int T) const {
        static std::atomic<bool> said{false};
        if (rh_pon && L0.il == 10 && T >= 512 && !said.exchange(true))
            std::fprintf(stderr, "ds4: helper engine: a prompt chunk (layer %d, %d rows): lead %d hot %d dead %d rows %d "
                                 "tab %d own %zu members %d acc64 %d host %zu helper_dead %d\n", L0.il, T, (int) rh_lead,
                         (int) rh_hot, (int) rh_pdead, (int) (rh_ppos != nullptr), (int) (L0.helper_tab != nullptr),
                         L0.helper.size(), L0.nm, (int) (c.acc64 != nullptr), L0.host_list.size(),
                         (int) helper_dead.load());
        return rh_lead && rh_hot && rh_pon && !rh_pdead && rh_ppos != nullptr && L0.helper_tab != nullptr &&
               !L0.helper.empty() && L0.nm == 1 && !(c.acc64 != nullptr && chunk_par()) && (c.flow || L0.host_list.empty()) &&
               T >= rh_pmin && T <= kRhPRows && !helper_dead.load(std::memory_order_relaxed);
    }
    bool rh_p_alloc(std::string& err) {   // (the lead, rh_reqs: its add's rows and weights)
        if (!rh_pon) return true;
        std::vector<int> p((size_t) kRhPRows * kPicks, -1);
        std::vector<float> w((size_t) kRhPRows * kPicks, 0.0f);
        for (int t = 0; t < kRhPRows; ++t) p[(size_t) t * kPicks] = t, w[(size_t) t * kPicks] = 1.0f;
        if (cudaMalloc((void**) &rh_ppos, p.size() * 4) != cudaSuccess ||
            cudaMalloc((void**) &rh_pone, w.size() * 4) != cudaSuccess ||
            cudaMemcpy(rh_ppos, p.data(), p.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(rh_pone, w.data(), w.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "a helper in another engine: its prompt rows";
            return false;
        }
        devs[0].allocs.push_back(rh_ppos);
        devs[0].allocs.push_back(rh_pone);
        std::fprintf(stderr, "ds4: helper engine: prompt chunks of %d-%d rows give it its experts (at most %.0f %% of "
                             "the rows; DS4_RHELPER_PROMPT)\n", rh_pmin, kRhPRows, rh_pshare * 100.0);
        return true;
    }
    // (before the routing's sync) the chunk's rows and picks into the block
    bool rh_p_out(const Chunk& c, int T, cudaStream_t s, std::string& err) {
        CK(cudaMemcpyAsync(rh_base + rh_off_px, c.x, (size_t) T * g.dim * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rh_base + rh_off_pidx, c.ridx, (size_t) T * kPicks * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rh_base + rh_off_pw, c.rw, (size_t) T * kPicks * 4, cudaMemcpyDeviceToHost, s));
        return true;
    }
    // (after it, the bounds b known) the helper's experts, busiest first, up to its share; vt[v] = 1: its slot v
    unsigned rh_p_push(const Layer& L0, int T, const std::vector<int>& b, std::vector<char>& vt) {
        const int ne = L0.n_exp;
        vt.assign(b.size(), 0);
        std::vector<std::pair<int, int>> own;   // (rows, expert)
        for (int e = 0; e < ne; ++e)
            if (L0.helper[(size_t) e] != nullptr && L0.vs_pin[e] < L0.pv_n) {   // (a streamed one: the lead's flow)
                const int v = L0.vs_pin[e];
                own.push_back({b[(size_t) v + 1] - b[(size_t) v], e});
            }
        std::sort(own.begin(), own.end(), [](const std::pair<int, int>& a, const std::pair<int, int>& c) {
            return a.first != c.first ? a.first > c.first : a.second < c.second;
        });
        uint8_t* take = rh_base + rh_off_ptake;
        std::memset(take, 0, (size_t) ne);
        const long long cap = (long long) (rh_pshare * (double) T * (double) L0.k_exp);
        long long rows = 0;
        for (const auto& o : own) {
            if (o.first == 0 || rows + o.first > cap) continue;
            rows += o.first;
            take[o.second] = 1;
            vt[(size_t) L0.vs_pin[o.second]] = 1;
        }
        rh_prows += rows;
        rh_pall += (long long) T * L0.k_exp;
        const unsigned sq = ++rh_pseq;
        unsigned long long h = rh_hdr->head;
        while (h - rh_hdr->tail >= kRhJobs) cpu_relax();
        RhJob& j = rh_jobs[h % kRhJobs];
        j.il = L0.il;
        j.T = T;
        j.seq = sq;
        j.pad = 1;   // (a prompt job)
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->head = h + 1;
        ++rh_pjobs;
        return sq;
    }
    // (the lead, right after the routing's sort) the rows, picks and bounds out; the job pushed once they landed - the
    // shared expert still running here
    cudaEvent_t rh_pev = nullptr;
    bool rh_p_early(const Chunk& c, const Layer& L0, int T, int n_vs, cudaStream_t s, std::vector<char>& vt,
                    unsigned& sq, std::string& err) {
        if (!rh_p_out(c, T, s, err)) return false;
        if (rh_pev == nullptr) CK(cudaEventCreateWithFlags(&rh_pev, cudaEventDisableTiming));
        CK(cudaEventRecord(rh_pev, s));
        CK(cudaEventSynchronize(rh_pev));
        const std::vector<int> b(c.bounds_pin, c.bounds_pin + n_vs + 1);
        sq = rh_p_push(L0, T, b, vt);
        return true;
    }
    // the lead's own experts of the chunk: the runs of slots the helper does not take
    bool rh_p_lead(Dev& d, Chunk& c, const Layer& L0, const Layer& l, const std::vector<int>& b,
                   const std::vector<char>& vt, int v0, int n, int T, std::string& err) {
        int v = v0;
        while (v < n) {
            while (v < n && vt[(size_t) v]) ++v;
            int w = v;
            while (w < n && !vt[(size_t) w]) ++w;
            if (w > v && !run_vram(d, c, L0, l, l, b.data(), v, w, T, err)) return false;
            v = w;
        }
        return true;
    }
    // its sums waited for (the host: no answer in kHelperWaitMs - the lead computes those experts itself from then on)
    bool rh_p_join(Dev& d, Chunk& c, const Layer& L0, const Layer& l, const std::vector<int>& b,
                   const std::vector<char>& vt, unsigned sq, int T, std::string& err) {
        const double t0 = now_ms();
        bool late = false;
        while ((int) (*(volatile unsigned*) &rh_hdr->pdone - sq) < 0) {
            if (!late && cudaStreamQuery(d.st) == cudaSuccess) late = true;   // (this GPU done first: the helper late)
            if (rh_hdr->dead != 0 || now_ms() - t0 > (double) kHelperWaitMs) {
                std::fprintf(stderr, "ds4: helper engine: no answer to a prompt chunk in %.0f ms - prompts on this GPU "
                                     "alone from now on\n", now_ms() - t0);
                rh_pdead = true;
                std::vector<char> rest(vt.size(), 0);
                for (size_t i = 0; i < vt.size(); ++i) rest[i] = !vt[i];
                return rh_p_lead(d, c, L0, l, b, rest, 0, L0.pv_n, T, err);
            }
            cpu_relax();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        rh_pwait_ms += now_ms() - t0;
        rh_plate += late;
        float* y = rh_dev<float>(rh_off_pout);
        if (y == nullptr) {
            err = "a helper in another engine: its prompt sums' device address";
            return false;
        }
        moe_combine(c.acc, y, rh_ppos, rh_pone, T, 1, 0, T, g.dim, d.st);
        return true;
    }
    // ---- (the helper's side) a prompt job: its experts the lead left to it, over the chunk's rows ----
    std::vector<int> rh_pvs_h;
    int* rh_pvs = nullptr;
    bool rh_p_serve(const RhJob& j, std::string& err) {
        Layer& l = L[(size_t) j.il];
        Dev& d = devs[0];
        if (chunks.empty() || chunks[0] == nullptr || j.T > chunks[0]->C) {
            err = "DS4_RHELPER_SERVE: a prompt job of " + std::to_string(j.T) + " rows (its chunks: --prefill-chunk " +
                  std::to_string(chunks.empty() || chunks[0] == nullptr ? 0 : chunks[0]->C) + ")";
            return false;
        }
        Chunk& c = *chunks[0];
        cudaStream_t s = d.st;
        const int T = j.T, D = g.dim, ne = l.n_exp, nv = l.pv_n + 1;
        if (rh_pvs == nullptr && cudaMalloc((void**) &rh_pvs, (size_t) ne * 4) != cudaSuccess) {
            err = "DS4_RHELPER_SERVE: its prompt slots";
            return false;
        }
        const uint8_t* take = rh_base + rh_off_ptake;
        rh_pvs_h.assign((size_t) ne, l.pv_n);   // (not its: the last slot, never run)
        for (int e = 0; e < ne; ++e)
            if (take[e] && l.slot[(size_t) e] >= 0 && l.slot[(size_t) e] < l.pv_n) rh_pvs_h[(size_t) e] = l.slot[(size_t) e];
        const double t0 = now_ms();
        CK(cudaMemcpyAsync(rh_pvs, rh_pvs_h.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, s));
        // DS4_RHELPER_PPIECE=N: the rows in pieces of N, each piece's copy in (stream ci) and its sums out (co) beside
        // the compute of the others (the same sums: a row's experts are summed in one piece in slot order)
        static const int piece = std::getenv("DS4_RHELPER_PPIECE") ? std::max(0, std::atoi(std::getenv("DS4_RHELPER_PPIECE"))) : 0;
        const int P = piece > 0 ? piece : T;
        if (rh_pci == nullptr) {
            CK(cudaStreamCreateWithFlags(&rh_pci, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&rh_pco, cudaStreamNonBlocking));
            for (auto& e : rh_pev_in) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            for (auto& e : rh_pev_done) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
        const int np = (T + P - 1) / P;
        if (np > (int) rh_pev_in.size()) {
            err = "DS4_RHELPER_PPIECE: more than " + std::to_string(rh_pev_in.size()) + " pieces a chunk";
            return false;
        }
        for (int p = 0; p < np; ++p) {   // (every piece's rows in at once, in order: the link streams them)
            const size_t r0 = (size_t) p * P, n = (size_t) std::min(P, T - (int) r0);
            CK(cudaMemcpyAsync(c.x + r0 * D, rh_base + rh_off_px + r0 * D * 4, n * D * 4, cudaMemcpyHostToDevice, rh_pci));
            CK(cudaMemcpyAsync(c.ridx + r0 * kPicks, rh_base + rh_off_pidx + r0 * kPicks * 4, n * kPicks * 4,
                               cudaMemcpyHostToDevice, rh_pci));
            CK(cudaMemcpyAsync(c.rw + r0 * kPicks, rh_base + rh_off_pw + r0 * kPicks * 4, n * kPicks * 4,
                               cudaMemcpyHostToDevice, rh_pci));
            CK(cudaEventRecord(rh_pev_in[(size_t) p], rh_pci));
        }
        CK(cudaMemsetAsync(c.acc, 0, (size_t) T * D * 4, s));
        float *x0 = c.x, *a0 = c.acc, *w0 = c.rw;
        int* i0 = c.ridx;
        bool ok = true;
        for (int p = 0; p < np && ok; ++p) {
            const size_t r0 = (size_t) p * P;
            const int n = std::min(P, T - (int) r0);
            CK(cudaStreamWaitEvent(s, rh_pev_in[(size_t) p], 0));
            c.x = x0 + r0 * D, c.acc = a0 + r0 * D, c.rw = w0 + r0 * kPicks, c.ridx = i0 + r0 * kPicks;
            x3::rows_f16(c.x, D, nullptr, n, D, c.x16, s);
            moe_sort(c.ridx, n, l.k_exp, rh_pvs, nv, c.bounds, c.row_tok, c.pos, s);
            ok = cudaMemcpyAsync(c.bounds_pin, c.bounds, (size_t) (nv + 1) * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            std::vector<int> b(c.bounds_pin, c.bounds_pin + nv + 1);
            ok = ok && run_vram(d, c, l, l, l, b.data(), 0, l.pv_n, n, err) &&
                 cudaEventRecord(rh_pev_done[(size_t) p], s) == cudaSuccess &&
                 cudaStreamWaitEvent(rh_pco, rh_pev_done[(size_t) p], 0) == cudaSuccess &&
                 cudaMemcpyAsync(rh_base + rh_off_pout + r0 * D * 4, c.acc, (size_t) n * D * 4, cudaMemcpyDeviceToHost,
                                 rh_pco) == cudaSuccess;
            c.x = x0, c.acc = a0, c.rw = w0, c.ridx = i0;
        }
        if (!ok || cudaStreamSynchronize(rh_pco) != cudaSuccess) {
            if (err.empty()) err = "DS4_RHELPER_SERVE: a prompt job's copies or kernels";
            return false;
        }
        rh_pserve_ms += now_ms() - t0;
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->pdone = j.seq;
        return true;
    }
    cudaStream_t rh_pci = nullptr, rh_pco = nullptr;
    std::array<cudaEvent_t, 16> rh_pev_in{}, rh_pev_done{};
    double rh_pserve_ms = 0;
    void rh_lead_end() {
        if (rh_tcp) {
            if (rh_conn && rh_conn->ok()) {
                std::fprintf(stderr, "ds4: TCP helper %s:%d: waited %.1f ms, %lld experts remote, %lld local CPU lane, %lld fallback\n",
                             rh_host.c_str(), rh_port, st.helper_ms, (long long) st.helper_experts,
                             (long long) st.cpu_experts, (long long) st.helper_fallback);
                rh_conn->send_frame(part::kRhBye, nullptr, 0);
                rh_conn->close();
            }
            return;
        }
        if (rh_hdr == nullptr) return;
        helper_cmp_end();
        std::fprintf(stderr, "ds4: helper engine: the service thread waited %.1f ms for its answers, %lld experts "
                             "theirs, %lld of its own (CPU lane)\n", st.helper_ms, (long long) st.helper_experts,
                     (long long) st.cpu_experts);
        if (rh_pjobs > 0)
            std::fprintf(stderr, "ds4: helper engine: %lld prompt jobs, it took %.1f %% of their routed rows, the lead "
                                 "waited %.1f ms for it (%lld chunks its sums came after this GPU's own)\n", rh_pjobs,
                         rh_pall > 0 ? 100.0 * (double) rh_prows / (double) rh_pall : 0.0, rh_pwait_ms, rh_plate);
        rh_hdr->quit = 1;
        if (helper_flags != nullptr) *(volatile unsigned*) (helper_flags + 2 * kRing) = 1u;
    }

    // (the helper engine, DS4_RHELPER_TIME) its GPU's time a job: after the take (the request in), after the sums
    std::vector<cudaEvent_t> rh_ev;
    size_t rh_evn = 0;
    double rh_comp_ms = 0, rh_gap_ms = 0;
    long long rh_timed = 0;
    void rh_mark(int) {
        if (rh_ev.empty() || rh_evn + 1 >= rh_ev.size()) return;   // (full: the rest of this window untimed)
        cudaEventRecord(rh_ev[rh_evn++], helper_st);
    }
    void rh_ev_sum() {   // (idle: the window's events read)
        if (rh_evn >= 2) {
            cudaStreamSynchronize(helper_st);
            for (size_t i = 0; i + 1 < rh_evn; i += 2) {
                float ms = 0;
                if (cudaEventElapsedTime(&ms, rh_ev[i], rh_ev[i + 1]) == cudaSuccess) rh_comp_ms += ms, ++rh_timed;
                if (i >= 2 && cudaEventElapsedTime(&ms, rh_ev[i - 1], rh_ev[i]) == cudaSuccess) rh_gap_ms += ms;
            }
        }
        rh_evn = 0;
    }
    // (the helper engine, after its load: every expert in its VRAM) answers one lead until it ends
    bool rhelper_serve(std::string& err) {
        if (rh_tcp) return rh_tcp_serve(err);
        if (devs.size() != 1) {
            err = "DS4_RHELPER_SERVE: one GPU";
            return false;
        }
        cudaSetDevice(devs[0].id);
        if (!rh_map(true, err)) return false;
        helper_id = devs[0].id;
        bool ok = cudaStreamCreateWithFlags(&helper_st, cudaStreamNonBlocking) == cudaSuccess &&
                  (pk.gguf ? gg::prepare(helper_st) : x3::prepare(helper_st));
        auto dev = [&](size_t b) -> void* {
            void* p = nullptr;
            if (!ok || cudaMalloc(&p, align256(b)) != cudaSuccess) {
                ok = false;
                return nullptr;
            }
            helper_allocs.push_back(p);
            return p;
        };
        const size_t D = (size_t) g.dim, FF = (size_t) g.ff, WE = (size_t) kWin * kPicks;
        helper_plan = (unsigned long long*) dev(WE * 8);
        helper_w = (float*) dev(WE * 4);
        helper_x = (float*) dev((size_t) kWin * D * 4);
        helper_h = (float*) dev((size_t) kPicks * FF * 4);
        ok = ok && cudaMemset(helper_h, 0, (size_t) kPicks * FF * 4) == cudaSuccess;
        helper_hw = (float*) dev(WE * FF * 4);
        helper_part = (float*) dev(WE * D * 4);
        helper_grp_ptr = (unsigned long long*) dev(WE * 8);
        helper_grp_start = (int*) dev((WE + 1) * 4);
        helper_grp_ent = (int*) dev(WE * 4);
        helper_n_groups = (int*) dev(4);
        // (its kernels go by the block's device addresses)
        reqs = rh_dev<Req>(rh_off_reqs);
        helper_flags = rh_dev<unsigned>(rh_off_flags);
        helper_res = rh_dev<float>(rh_off_res);
        if (!ok || reqs == nullptr || helper_flags == nullptr || helper_res == nullptr) {
            err = "DS4_RHELPER_SERVE: its scratch or the block's device addresses";
            rh_hdr->dead = 1;
            return false;
        }
        if (rh_hot) {   // (its own VRAM experts are its share: listed for the lead)
            rh_hres = (float*) (rh_base + rh_off_res);
            rh_dout = (float*) dev((size_t) kWin * D * 4);
            for (Layer& l : L) {
                if (l.mtp || l.nm != 1 || l.vram_tab == nullptr) {
                    if (l.n_vram > 0)
                        std::fprintf(stderr, "ds4: helper engine: layer %d's %d VRAM experts not the lead's (drafter %d, "
                                             "members %d)\n", l.il, l.n_vram, (int) l.mtp, l.nm);
                    continue;
                }
                std::vector<unsigned long long> tb((size_t) l.n_exp, 0ull);
                if (cudaMemcpy(tb.data(), l.vram_tab, tb.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) ok = false;
                uint8_t* bits = rh_bits + (size_t) l.il * (size_t) g.n_exp;
                for (int e = 0; e < l.n_exp; ++e) bits[e] = tb[(size_t) e] != 0ull;
            }
            if (!ok) {
                err = "DS4_RHELPER_SERVE: its VRAM tables";
                rh_hdr->dead = 1;
                return false;
            }
            std::atomic_thread_fence(std::memory_order_release);
            rh_hdr->bits_ready = 1;
        }
        std::fprintf(stderr, "ds4: helper engine %s: %.1f MiB block, waiting for a lead\n", rh_name.c_str(),
                     rh_bytes / 1048576.0);
        while (rh_hdr->lead_ready == 0) {
            if (rh_hdr->quit) return true;
            std::this_thread::sleep_for(std::chrono::microseconds(20000));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        long long took = 0;
        for (Layer& l : L) {   // each layer's table: its own VRAM experts the lead left to it, 0 the rest
            const uint8_t* bits = rh_bits + (size_t) l.il * (size_t) g.n_exp;
            bool any = false;
            for (int e = 0; e < l.n_exp && !any; ++e) any = bits[e] != 0;
            if (!any || l.mtp) continue;
            std::vector<unsigned long long> t((size_t) l.n_exp, 0ull);
            if (l.vram_tab == nullptr ||
                cudaMemcpy(t.data(), l.vram_tab, t.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "DS4_RHELPER_SERVE: layer " + std::to_string(l.il) + "'s VRAM table";
                rh_hdr->dead = 1;
                return false;
            }
            for (int e = 0; e < l.n_exp; ++e) {
                if (!bits[e]) t[(size_t) e] = 0ull;
                else if (t[(size_t) e] == 0ull) {
                    err = "DS4_RHELPER_SERVE: layer " + std::to_string(l.il) + " expert " + std::to_string(e) +
                          " is not in this GPU's VRAM";
                    rh_hdr->dead = 1;
                    return false;
                }
                took += bits[e] != 0;
            }
            void* p = dev(t.size() * 8);
            if (!ok || cudaMemcpy(p, t.data(), t.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "DS4_RHELPER_SERVE: a layer's table";
                rh_hdr->dead = 1;
                return false;
            }
            l.helper_tab = (unsigned long long*) p;
        }
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->helper_ready = 1;
        std::fprintf(stderr, "ds4: helper engine: %lld experts for the lead\n", took);
        if (std::getenv("DS4_RHELPER_TIME") != nullptr) {
            rh_ev.resize(1024);
            for (auto& e : rh_ev) cudaEventCreate(&e);
        }
        unsigned long long t = rh_hdr->tail;
        double idle0 = now_ms();
        long long jobs = 0, pjobs = 0;
        while (!rh_hdr->quit) {
            const unsigned long long h = rh_hdr->head;
            if (t == h) {
                if (now_ms() - idle0 > 2.0) {
                    if (rh_evn > 0) rh_ev_sum();
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                } else cpu_relax();
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            for (; t < h; ++t) {
                const RhJob j = rh_jobs[t % kRhJobs];
                if (j.il < 0 || j.il >= g.nl || L[(size_t) j.il].helper_tab == nullptr) continue;
                if (j.pad == 1) {   // (a prompt chunk's experts: answered before the next job)
                    if (!rh_p_serve(j, err)) {
                        rh_hdr->dead = 1;
                        return false;
                    }
                    ++pjobs;
                    continue;
                }
                helper_enqueue(L[(size_t) j.il], (int) (j.seq % kRing), j.seq, j.T);
                ++jobs;
            }
            rh_hdr->tail = t;
            idle0 = now_ms();
            if (helper_dead.load()) {
                rh_hdr->dead = 1;
                err = "DS4_RHELPER_SERVE: a launch failed";
                return false;
            }
        }
        std::fprintf(stderr, "ds4: helper engine: the lead ended after %lld jobs (%lld prompt chunks', %.1f ms a chunk)\n", jobs, pjobs,
                     pjobs > 0 ? rh_pserve_ms / (double) pjobs : 0.0);
        if (rh_timed > 0)
            std::fprintf(stderr, "ds4: helper engine: a job %.3f ms on its GPU (the sums), %.3f ms between jobs (the next "
                                 "request's wait and take), %lld timed\n", rh_comp_ms / rh_timed, rh_gap_ms / rh_timed,
                         rh_timed);
        cudaStreamSynchronize(helper_st);
#ifndef _WIN32
        ::shm_unlink(rh_name.c_str());
#endif
        return true;
    }

    // ---- TCP Remote Expert Helper (Windows Lead <-> Linux Helper over LAN) ----
    bool rh_tcp_lead_select(std::string& err) {
        rh_conn = std::make_unique<part::Conn>();
        const int timeout_ms = [] {
            if (const char* v = ds4_env("DS4_RHELPER_TIMEOUT_MS")) return std::max(1000, std::atoi(v));
            if (const char* v = std::getenv("MAYA_POOL_TIMEOUT_MS")) return std::max(1000, std::atoi(v));
            return 30000;
        }();
        if (const char* v = ds4_env("DS4_RHELPER_BF16")) rh_wire_bf16 = std::atoi(v) != 0;
        if (const char* v = ds4_env("DS4_RHELPER_TCP_STEAL_VRAM")) rh_tcp_steal_vram = std::atoi(v) != 0;
        if (const char* v = ds4_env("DS4_RHELPER_PREFETCH")) rh_tcp_prefetch = std::atoi(v) != 0;
        const double t0 = now_ms();
        while (!rh_conn->connect(rh_host, rh_port, 5000, err)) {
            if (now_ms() - t0 > (double) timeout_ms) {
                err = "TCP helper " + rh_host + ":" + std::to_string(rh_port) + ": " + err;
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        rh_conn->set_timeout(timeout_ms);
        part::Writer w;
        w.put<int32_t>(g.nl);
        w.put<int32_t>(g.n_exp);
        w.put<int32_t>(g.dim);
        w.put<uint8_t>(rh_wire_bf16 ? 1 : 0);
        const double trtt0 = now_ms();
        if (!rh_conn->send_frame(part::kRhHello, w.b.data(), w.b.size())) {
            err = "TCP helper hello send: " + rh_conn->last_error();
            return false;
        }
        uint32_t op = 0;
        std::vector<uint8_t> rep;
        if (!rh_conn->recv_frame(op, rep) || op != part::kRhHello) {
            err = "TCP helper hello recv: " + rh_conn->last_error();
            return false;
        }
        const double rtt_ms = now_ms() - trtt0;
        part::Reader r(rep);
        const int32_t status = r.get<int32_t>();
        const std::string msg = r.str();
        const uint8_t h_bf16 = r.get<uint8_t>();
        const uint32_t nbits = r.get<uint32_t>();
        const size_t expect = (size_t) g.nl * (size_t) g.n_exp;
        const uint8_t* hbits = (nbits == expect) ? r.bytes(expect) : nullptr;
        if (r.bad || status != 0 || hbits == nullptr) {
            err = "TCP helper refused: " + (msg.empty() ? "bad hello reply" : msg);
            return false;
        }
        rh_wire_bf16 = rh_wire_bf16 && (h_bf16 != 0);
        unsigned long long from_vram_cold = 0, from_vram_steal = 0, from_ram_cold = 0, skipped_lead = 0;
        for (Layer& l : L) {
            if (l.mtp || l.il < 0 || l.il >= g.nl || l.nm != 1) continue;
            const uint8_t* row = hbits + (size_t) l.il * (size_t) g.n_exp;
            for (int e = 0; e < l.n_exp; ++e) {
                const uint8_t hkind = row[e];
                if (hkind == 0) continue;
                if (l.slot[(size_t) e] >= 0) {   // never delegate experts already in lead's VRAM
                    ++skipped_lead;
                    continue;
                }
                const bool lead_in_ram = in_ram(l, e);
                bool take = false;
                if (!lead_in_ram) {
                    // Lead would hit NVMe/SSD (4-6 ms): offload to helper VRAM or helper RAM!
                    take = true;
                    if (hkind >= 2) ++from_vram_cold;
                    else ++from_ram_cold;
                } else if (hkind >= 2 && rh_tcp_steal_vram) {
                    // Lead only has it in RAM, helper has it in GPU VRAM: parallel offload!
                    take = true;
                    ++from_vram_steal;
                } else {
                    ++skipped_lead;
                }
                if (take) {
                    if (l.helper.empty()) l.helper.assign((size_t) l.n_exp, nullptr);
                    l.helper[(size_t) e] = (uint8_t*) (uintptr_t) hkind;
                    ++helper_n;
                }
            }
            if (!l.helper.empty()) l.helper_tab = (unsigned long long*) (uintptr_t) 1;
        }
        st.helper_held = helper_n;
        rh_tx_buf.resize((size_t) kWin * (size_t) g.dim);
        rh_bf16_buf.resize((size_t) kWin * (size_t) g.dim);
        std::fprintf(stderr,
                     "ds4: TCP helper %s:%d ready (%s wire, RTT %.2f ms): %lld experts delegated "
                     "(%llu helper-VRAM cold, %llu helper-VRAM parallel, %llu helper-RAM cold; %llu kept on lead)\n",
                     rh_host.c_str(), rh_port, rh_wire_bf16 ? "BF16" : "F32", rtt_ms, (long long) helper_n,
                     from_vram_cold, from_vram_steal, from_ram_cold, skipped_lead);
        return true;
    }

    void rh_tcp_send_job(int li, int T, unsigned seq, const Req& r, const std::vector<std::pair<int, int>>& hp) {
        rh_inflight = false;
        if (!rh_conn || !rh_conn->ok() || helper_dead.load(std::memory_order_relaxed) || hp.empty()) return;
        uint32_t tmask = 0;
        for (const auto& pk_ : hp) tmask |= 1u << (pk_.second / kPicks);
        part::Writer w;
        w.put<int32_t>(li);
        w.put<int32_t>(T);
        w.put<uint32_t>(seq);
        w.put<uint32_t>((uint32_t) hp.size());
        w.put<uint32_t>(tmask);
        for (const auto& pk_ : hp) {
            const int t = pk_.second / kPicks;
            const int i = pk_.second % kPicks;
            w.put<int32_t>(pk_.first);
            w.put<int32_t>(t);
            w.put<float>(r.w[t][i]);
        }
        const size_t D = (size_t) g.dim;
        size_t n_active = 0;
        for (int t = 0; t < T; ++t) {
            if (!((tmask >> t) & 1u)) continue;
            if (rh_wire_bf16) {
                part::f32_to_bf16(&r.x[t][0], rh_bf16_buf.data() + n_active * D, D);
            } else {
                std::memcpy(rh_tx_buf.data() + n_active * D, &r.x[t][0], D * sizeof(float));
            }
            ++n_active;
        }
        const void* payload = rh_wire_bf16 ? (const void*) rh_bf16_buf.data() : (const void*) rh_tx_buf.data();
        const size_t pbytes = n_active * D * (rh_wire_bf16 ? sizeof(uint16_t) : sizeof(float));
        if (!rh_conn->send_frame(part::kRhJob, w.b.data(), w.b.size(), payload, pbytes)) {
            if (!helper_dead.exchange(true))
                std::fprintf(stderr, "ds4: TCP helper send failed (%s) - falling back to local CPU lane\n",
                             rh_conn->last_error().c_str());
            st.helper_dead = 1;
            return;
        }
        rh_inflight = true;
        rh_inflight_seq = seq;
    }

    void rh_tcp_send_prefetch(int li, const Req& r, int T) {
        if (!rh_tcp_prefetch || !rh_conn || !rh_conn->ok() || helper_dead.load(std::memory_order_relaxed)) return;
        int32_t ebuf[8];
        for (int a = 1; a <= 2; ++a) {   // L+1 (up to 6) + L+2 (up to 3) predictive RAM->GPU prefetch
            const int j = li + a;
            const int m = std::min(r.na[a - 1], a == 1 ? kAhead1 : kPicks);
            if (m <= 0 || j < 0 || j >= g.nl || j >= (int) L.size()) continue;
            const Layer& n = L[(size_t) j];
            if (n.helper.empty() || n.mtp || n.nm != 1) continue;
            const uint32_t max_cnt = a == 1 ? 6u : 3u;
            uint32_t cnt = 0;
            for (int t = 0; t < T && cnt < max_cnt; ++t) {
                for (int i = 0; i < m && cnt < max_cnt; ++i) {
                    const int e = r.ahead[t][(a - 1) * kAhead1 + i];
                    if (e < 0 || e >= n.n_exp) continue;
                    // Only prefetch experts in helper's RAM store (hkind == 1); permanent VRAM (== 2) needs no DMA
                    if ((uintptr_t) n.helper[(size_t) e] != 1u) continue;
                    bool dup = false;
                    for (uint32_t k = 0; k < cnt; ++k) if (ebuf[k] == e) { dup = true; break; }
                    if (!dup) ebuf[cnt++] = e;
                }
            }
            if (cnt == 0) continue;
            part::Writer w;
            w.put<int32_t>(j);
            w.put<uint32_t>(cnt);
            for (uint32_t k = 0; k < cnt; ++k) w.put<int32_t>(ebuf[k]);
            if (!rh_conn->send_frame(part::kRhPrefetch, w.b.data(), w.b.size())) {
                if (!helper_dead.exchange(true))
                    std::fprintf(stderr, "ds4: TCP helper prefetch send failed (%s) - falling back to local CPU lane\n",
                                 rh_conn->last_error().c_str());
                st.helper_dead = 1;
                return;
            }
        }
    }

    bool rh_tcp_recv_ans(unsigned seq, int T, Resp& rp, const std::vector<std::pair<int, int>>& hp) {
        if (!rh_inflight || rh_inflight_seq != seq || !rh_conn || !rh_conn->ok() ||
            helper_dead.load(std::memory_order_relaxed))
            return false;
        rh_inflight = false;
        const double t0 = now_ms();
        uint32_t op = 0;
        std::vector<uint8_t> rep;
        rh_conn->quickack();
        const bool got = rh_conn->recv_frame(op, rep) && op == part::kRhAns;
        st.helper_ms += now_ms() - t0;
        if (!got) {
            if (!helper_dead.exchange(true))
                std::fprintf(stderr, "ds4: TCP helper recv failed (%s) - falling back to local CPU lane\n",
                             rh_conn->last_error().c_str());
            st.helper_dead = 1;
            return false;
        }
        part::Reader rd(rep);
        const uint32_t rseq = rd.get<uint32_t>();
        const uint32_t tmask = rd.get<uint32_t>();
        if (rd.bad || rseq != seq) {
            if (!helper_dead.exchange(true))
                std::fprintf(stderr, "ds4: TCP helper seq mismatch (got %u, want %u) - falling back to local CPU lane\n",
                             rseq, seq);
            st.helper_dead = 1;
            return false;
        }
        const size_t D = (size_t) g.dim;
        size_t n_active = 0;
        for (int t = 0; t < T; ++t)
            if ((tmask >> t) & 1u) ++n_active;
        const size_t row_bytes = D * (rh_wire_bf16 ? sizeof(uint16_t) : sizeof(float));
        const uint8_t* raw = rd.bytes(n_active * row_bytes);
        if (rd.bad || raw == nullptr) {
            if (!helper_dead.exchange(true))
                std::fprintf(stderr, "ds4: TCP helper short answer - falling back to local CPU lane\n");
            st.helper_dead = 1;
            return false;
        }
        size_t idx = 0;
        for (int t = 0; t < T; ++t) {
            if (!((tmask >> t) & 1u)) continue;
            const float* y = nullptr;
            if (rh_wire_bf16) {
                part::bf16_to_f32((const uint16_t*) (raw + idx * row_bytes), rh_tx_buf.data(), D);
                y = rh_tx_buf.data();
            } else {
                y = (const float*) (raw + idx * row_bytes);
            }
            float* o = rp.part[t];
            if (rp.cpu[t]) {
                for (size_t e = 0; e < D; ++e) o[e] += y[e];
            } else {
                std::memcpy(o, y, D * sizeof(float));
            }
            rp.cpu[t] = 1;
            ++idx;
        }
        st.helper_experts += (int64_t) hp.size();
        return true;
    }

    bool rh_tcp_serve(std::string& err) {
        if (devs.size() != 1) {
            err = "DS4_RHELPER_SERVE (TCP): one GPU";
            return false;
        }
        if (const char* v = ds4_env("DS4_RHELPER_TCP_RAM")) rh_tcp_ram = std::atoi(v) != 0;
        if (const char* v = ds4_env("DS4_RHELPER_BF16")) rh_wire_bf16 = std::atoi(v) != 0;
        bool rh_gpu_stream = true;
        if (const char* v = ds4_env("DS4_RHELPER_GPU_STREAM")) rh_gpu_stream = std::atoi(v) != 0;
        cudaSetDevice(devs[0].id);
        helper_id = devs[0].id;
        bool ok = cudaStreamCreateWithFlags(&helper_st, cudaStreamNonBlocking) == cudaSuccess &&
                  (pk.gguf ? gg::prepare(helper_st) : x3::prepare(helper_st));
        auto dev = [&](size_t b) -> void* {
            void* p = nullptr;
            if (!ok || cudaMalloc(&p, align256(b)) != cudaSuccess) {
                ok = false;
                return nullptr;
            }
            helper_allocs.push_back(p);
            return p;
        };
        const size_t D = (size_t) g.dim, FF = (size_t) g.ff, WE = (size_t) kWin * kPicks;
        helper_plan = (unsigned long long*) dev(WE * 8);
        helper_w = (float*) dev(WE * 4);
        helper_x = (float*) dev((size_t) kWin * D * 4);
        helper_h = (float*) dev((size_t) kPicks * FF * 4);
        ok = ok && cudaMemset(helper_h, 0, (size_t) kPicks * FF * 4) == cudaSuccess;
        helper_hw = (float*) dev(WE * FF * 4);
        helper_part = (float*) dev(WE * D * 4);
        helper_grp_ptr = (unsigned long long*) dev(WE * 8);
        helper_grp_start = (int*) dev((WE + 1) * 4);
        helper_grp_ent = (int*) dev(WE * 4);
        helper_n_groups = (int*) dev(4);
        rh_dout = (float*) dev((size_t) kWin * D * 4);
        if (!ok || rh_dout == nullptr) {
            err = "DS4_RHELPER_SERVE (TCP): GPU scratch allocation failed";
            return false;
        }
        // Snapshot each layer's VRAM expert pointer table on host + build residency map (2=VRAM, 1=RAM, 0=none)
        std::vector<std::vector<unsigned long long>> vtabs((size_t) g.nl);
        std::vector<uint8_t> hbits((size_t) g.nl * (size_t) g.n_exp, 0);
        unsigned long long n_vram_tot = 0, n_ram_tot = 0;
        for (Layer& l : L) {
            if (l.mtp || l.il < 0 || l.il >= g.nl || l.nm != 1) continue;
            uint8_t* row = hbits.data() + (size_t) l.il * (size_t) g.n_exp;
            if (l.vram_tab != nullptr) {
                vtabs[(size_t) l.il].assign((size_t) l.n_exp, 0ull);
                if (cudaMemcpy(vtabs[(size_t) l.il].data(), l.vram_tab, (size_t) l.n_exp * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = "DS4_RHELPER_SERVE (TCP): failed reading VRAM table for layer " + std::to_string(l.il);
                    return false;
                }
                for (int e = 0; e < l.n_exp; ++e) {
                    if (vtabs[(size_t) l.il][(size_t) e] != 0ull) {
                        row[e] = 2;
                        ++n_vram_tot;
                    }
                }
            }
            if (rh_tcp_ram) {
                for (int e = 0; e < l.n_exp; ++e) {
                    if (row[e] != 0) continue;
                    const bool has_ram = (!l.ram.empty() && l.ram[(size_t) e] >= 0) ||
                                         (store && store->has(l.il, e));
                    if (has_ram) {
                        row[e] = 1;
                        ++n_ram_tot;
                    }
                }
            }
        }
        // True GPU-pinned host buffers (cudaHostAlloc) for zero-copy async H2D/D2H DMA
        struct PinCleanup {
            std::vector<void*> ptrs;
            cudaStream_t copy_st = nullptr;
            std::vector<cudaEvent_t> evs;
            ~PinCleanup() {
                for (cudaEvent_t ev : evs) if (ev) cudaEventDestroy(ev);
                if (copy_st) cudaStreamDestroy(copy_st);
                for (void* p : ptrs) if (p) cudaFreeHost(p);
            }
        } pc;
        auto pin_alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (cudaHostAlloc(&p, std::max<size_t>(bytes, 64), cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
                pc.ptrs.push_back(p);
                return p;
            }
            cudaGetLastError();
            return nullptr;
        };
        std::vector<unsigned long long> h_plan_fb;
        std::vector<float> h_w_fb, h_x_fb, h_vout_fb;
        unsigned long long* h_plan_p = (unsigned long long*) pin_alloc(WE * sizeof(unsigned long long));
        if (!h_plan_p) { h_plan_fb.resize(WE, 0ull); h_plan_p = h_plan_fb.data(); }
        float* h_w_p = (float*) pin_alloc(WE * sizeof(float));
        if (!h_w_p) { h_w_fb.resize(WE, 0.0f); h_w_p = h_w_fb.data(); }
        float* h_x_p = (float*) pin_alloc((size_t) kWin * (size_t) kMaxDim * sizeof(float));
        if (!h_x_p) { h_x_fb.resize((size_t) kWin * (size_t) kMaxDim, 0.0f); h_x_p = h_x_fb.data(); }
        float* h_vout_p = (float*) pin_alloc((size_t) kWin * D * sizeof(float));
        if (!h_vout_p) { h_vout_fb.resize((size_t) kWin * D, 0.0f); h_vout_p = h_vout_fb.data(); }
        const bool host_pinned_ok = !pc.ptrs.empty();
        std::vector<float> h_yout((size_t) kWin * D, 0.0f);
        std::vector<uint16_t> h_bf16((size_t) kWin * D, 0);
        std::vector<Ent> ents;
        struct RecvPick { int e, t; float w; };
        std::vector<RecvPick> vpicks, cpicks;

        // Allocate VRAM staging cache + dedicated async PCIe copy stream for RAM->GPU streaming & predictive prefetch
        uint8_t* rh_stage = nullptr;
        size_t stage_blob = 0;
        int rh_stage_n = 0;
        if (rh_gpu_stream && rh_tcp_ram && store) {
            for (const Layer& l : L) {
                if (l.mtp || l.il < 0 || l.il >= g.nl || l.nm != 1) continue;
                if (l.lay.fmt == gg::kFmtMXFP4 && l.n_cls == 1) stage_blob = std::max(stage_blob, align256(l.blob));
            }
            if (stage_blob > 0) {
                for (int try_n : {64, 48, 32, 24, 16, 12, 8, 4, 2, 1}) {
                    void* p = nullptr;
                    if (cudaMalloc(&p, (size_t) try_n * stage_blob) == cudaSuccess && p != nullptr) {
                        rh_stage = (uint8_t*) p;
                        rh_stage_n = try_n;
                        helper_allocs.push_back(p);
                        break;
                    }
                    cudaGetLastError();
                }
            }
        }
        cudaStream_t copy_st = helper_st;
        if (rh_stage_n > 0) {
            if (cudaStreamCreateWithFlags(&pc.copy_st, cudaStreamNonBlocking) == cudaSuccess && pc.copy_st != nullptr)
                copy_st = pc.copy_st;
        }
        struct StageSlot {
            int layer = -1;
            int e = -1;
            int sto = -1;
            uint64_t stamp = 0;
            cudaEvent_t ev = nullptr;
            bool in_use = false;
        };
        std::vector<StageSlot> sslots((size_t) rh_stage_n);
        for (int s = 0; s < rh_stage_n; ++s) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess && ev != nullptr) {
                sslots[(size_t) s].ev = ev;
                pc.evs.push_back(ev);
            }
        }
        uint64_t stage_clock = 0;
        auto unpin_done_slots = [&]() {
            if (!store) return;
            for (auto& sl : sslots) {
                if (sl.sto >= 0 && (sl.ev == nullptr || cudaEventQuery(sl.ev) == cudaSuccess)) {
                    store->unpin(sl.sto);
                    sl.sto = -1;
                }
            }
        };
        auto find_slot = [&](int layer, int e) -> int {
            for (int s = 0; s < rh_stage_n; ++s)
                if (sslots[(size_t) s].layer == layer && sslots[(size_t) s].e == e) return s;
            return -1;
        };
        auto pick_victim_slot = [&](int protect_layer, int protect_layer2 = -1) -> int {
            int best = -1;
            for (int pass = 0; pass < 2 && best < 0; ++pass) {
                for (int s = 0; s < rh_stage_n; ++s) {
                    const auto& sl = sslots[(size_t) s];
                    if (sl.in_use) continue;
                    if (pass == 0 && (sl.layer == protect_layer || (protect_layer2 >= 0 && sl.layer == protect_layer2)))
                        continue;
                    if (best < 0 || sl.stamp < sslots[(size_t) best].stamp) best = s;
                }
            }
            return best;
        };
        auto start_slot_dma = [&](int s, int layer, int e, int sto) {
            auto& sl = sslots[(size_t) s];
            if (sl.sto >= 0) {
                if (sl.ev) cudaEventSynchronize(sl.ev);
                if (store) store->unpin(sl.sto);
                sl.sto = -1;
            }
            const Layer& l = L[(size_t) layer];
            uint8_t* dst_slot = rh_stage + (size_t) s * stage_blob;
            for (int r = 0; r < 3; ++r) {
                cudaMemcpyAsync(dst_slot + l.lay.trellis[r], store->mat_of(sto, r),
                                mx_part_bytes(l, r), cudaMemcpyHostToDevice, copy_st);
            }
            if (sl.ev) cudaEventRecord(sl.ev, copy_st);
            sl.layer = layer;
            sl.e = e;
            sl.sto = sto;
            sl.stamp = ++stage_clock;
        };

        rh_conn = std::make_unique<part::Conn>();
        if (!rh_conn->listen(rh_host, rh_port, err)) return false;
        std::fprintf(stderr,
                     "ds4: TCP helper server on %s:%d ready (%llu VRAM experts + %llu RAM experts, "
                     "RAM->GPU prefetch cache %d slots / %.0f MB, %s host, %s wire)\n",
                     rh_host.empty() ? "0.0.0.0" : rh_host.c_str(), rh_port, n_vram_tot, n_ram_tot,
                     rh_stage_n, (double) rh_stage_n * (double) stage_blob / (1024.0 * 1024.0),
                     host_pinned_ok ? "pinned" : "pageable", rh_wire_bf16 ? "BF16" : "F32");
        std::fflush(stderr);

        for (;;) {
            if (!rh_conn->accept(err)) return false;
            std::fprintf(stderr, "ds4: TCP helper: lead %s connected\n", rh_conn->peer().c_str());
            std::fflush(stderr);
            rh_conn->set_timeout(0);   // idle wait between requests
            bool session_bf16 = rh_wire_bf16;
            long long jobs = 0, v_tot = 0, pf_hit = 0, s_miss = 0, c_tot = 0, last_log_jobs = 0;
            double busy_ms = 0.0, last_log_ms = now_ms();
            uint32_t op = 0;
            std::vector<uint8_t> in;
            while (rh_conn->recv_frame(op, in)) {
                rh_conn->quickack();
                if (op == part::kRhBye) break;
                if (op == part::kRhHello) {
                    part::Reader rd(in);
                    const int32_t nl = rd.get<int32_t>();
                    const int32_t nexp = rd.get<int32_t>();
                    const int32_t dim = rd.get<int32_t>();
                    const uint8_t l_bf16 = rd.get<uint8_t>();
                    part::Writer w;
                    if (rd.bad || nl != g.nl || nexp != g.n_exp || dim != g.dim) {
                        w.put<int32_t>(1);
                        w.put_str("model mismatch (nl/n_exp/dim)");
                        w.put<uint8_t>(0);
                        w.put<uint32_t>(0);
                        rh_conn->send_frame(part::kRhHello, w.b.data(), w.b.size());
                        break;
                    }
                    session_bf16 = rh_wire_bf16 && (l_bf16 != 0);
                    w.put<int32_t>(0);
                    w.put_str("ok");
                    w.put<uint8_t>(session_bf16 ? 1 : 0);
                    w.put<uint32_t>((uint32_t) hbits.size());
                    if (!rh_conn->send_frame(part::kRhHello, w.b.data(), w.b.size(), hbits.data(), hbits.size())) break;
                    continue;
                }
                if (op == part::kRhPrefetch) {
                    if (rh_stage != nullptr && rh_stage_n > 0 && store) {
                        unpin_done_slots();
                        part::Reader rd(in);
                        const int32_t pl = rd.get<int32_t>();
                        const uint32_t cnt = rd.get<uint32_t>();
                        if (!rd.bad && pl >= 0 && pl < g.nl && store->covers(pl) &&
                            L[(size_t) pl].lay.fmt == gg::kFmtMXFP4 && L[(size_t) pl].n_cls == 1) {
                            const uint32_t lim = std::min<uint32_t>(cnt, (uint32_t) std::min(8, rh_stage_n));
                            for (uint32_t k = 0; k < lim; ++k) {
                                const int32_t pe = rd.get<int32_t>();
                                if (rd.bad || pe < 0 || pe >= L[(size_t) pl].n_exp) break;
                                const int ex = find_slot(pl, pe);
                                if (ex >= 0) {
                                    sslots[(size_t) ex].stamp = ++stage_clock;
                                    continue;
                                }
                                const int vic = pick_victim_slot(pl, pl > 0 ? pl - 1 : -1);
                                if (vic < 0) continue;
                                const int sto = store->acquire(pl, pe);
                                if (sto < 0) continue;
                                start_slot_dma(vic, pl, pe, sto);
                            }
                        }
                    }
                    continue;
                }
                if (op != part::kRhJob) break;
                const double tj0 = now_ms();
                part::Reader rd(in);
                const int32_t il = rd.get<int32_t>();
                const int32_t T = std::max(1, std::min(kWin, (int) rd.get<int32_t>()));
                const uint32_t seq = rd.get<uint32_t>();
                const uint32_t np = rd.get<uint32_t>();
                const uint32_t tmask = rd.get<uint32_t>();
                if (rd.bad || il < 0 || il >= g.nl || np > (uint32_t) WE) break;
                Layer& l = L[(size_t) il];
                vpicks.clear();
                cpicks.clear();
                const auto& vt = vtabs[(size_t) il];
                for (uint32_t k = 0; k < np; ++k) {
                    const int32_t e = rd.get<int32_t>();
                    const int32_t t = rd.get<int32_t>();
                    const float wt = rd.get<float>();
                    if (e < 0 || e >= l.n_exp || t < 0 || t >= T) continue;
                    if (!vt.empty() && vt[(size_t) e] != 0ull) vpicks.push_back({e, t, wt});
                    else cpicks.push_back({e, t, wt});
                }
                size_t n_active = 0;
                for (int t = 0; t < T; ++t)
                    if ((tmask >> t) & 1u) ++n_active;
                const size_t row_bytes = D * (session_bf16 ? sizeof(uint16_t) : sizeof(float));
                const uint8_t* raw = rd.bytes(n_active * row_bytes);
                if (rd.bad || raw == nullptr) break;
                size_t aidx = 0;
                for (int t = 0; t < T; ++t) {
                    if (!((tmask >> t) & 1u)) continue;
                    float* dst = h_x_p + (size_t) t * (size_t) kMaxDim;
                    if (session_bf16) part::bf16_to_f32((const uint16_t*) (raw + aidx * row_bytes), dst, D);
                    else std::memcpy(dst, raw + aidx * row_bytes, D * sizeof(float));
                    ++aidx;
                }
                for (int t = 0; t < T; ++t) {
                    if ((tmask >> t) & 1u) std::memset(h_yout.data() + (size_t) t * D, 0, D * sizeof(float));
                }

                struct GpuPick { unsigned long long addr; int t; float w; };
                std::vector<GpuPick> gbatch;
                bool x_uploaded = false;
                auto run_gpu_batch = [&](const std::vector<GpuPick>& gp) {
                    if (gp.empty()) return;
                    std::memset(h_plan_p, 0, (size_t) T * kPicks * sizeof(unsigned long long));
                    std::memset(h_w_p, 0, (size_t) T * kPicks * sizeof(float));
                    int cnt[kWin] = {};
                    for (const auto& p : gp) {
                        const int slot_i = cnt[p.t]++;
                        if (slot_i < l.k_exp) {
                            h_plan_p[(size_t) p.t * kPicks + (size_t) slot_i] = p.addr;
                            h_w_p[(size_t) p.t * kPicks + (size_t) slot_i] = p.w;
                        }
                    }
                    cudaMemcpyAsync(helper_plan, h_plan_p, (size_t) T * kPicks * 8, cudaMemcpyHostToDevice, helper_st);
                    cudaMemcpyAsync(helper_w, h_w_p, (size_t) T * kPicks * 4, cudaMemcpyHostToDevice, helper_st);
                    if (!x_uploaded) {
                        for (int t = 0; t < T; ++t) {
                            if (!((tmask >> t) & 1u)) continue;
                            cudaMemcpyAsync(helper_x + (size_t) t * D, h_x_p + (size_t) t * (size_t) kMaxDim,
                                            D * sizeof(float), cudaMemcpyHostToDevice, helper_st);
                        }
                        x_uploaded = true;
                    }
                    cudaMemsetAsync(rh_dout, 0, (size_t) T * D * sizeof(float), helper_st);
                    if (T > 1) {
                        gf::MoeWin mw;
                        mw.plan_ptr = helper_plan;
                        mw.T = T;
                        mw.k = l.k_exp;
                        mw.grp_ptr = helper_grp_ptr;
                        mw.grp_start = helper_grp_start;
                        mw.grp_ent = helper_grp_ent;
                        mw.n_groups = helper_n_groups;
                        gf::moe_win_group(mw, helper_st);
                        x3::WinArgs wa;
                        wa.grp_ptr = helper_grp_ptr;
                        wa.grp_start = helper_grp_start;
                        wa.grp_ent = helper_grp_ent;
                        wa.n_groups = helper_n_groups;
                        wa.plan_ptr = helper_plan;
                        wa.plan_w = helper_w;
                        wa.x = helper_x;
                        wa.x_stride = D;
                        wa.h = helper_hw;
                        wa.part = helper_part;
                        wa.out = rh_dout;
                        wa.out_stride = D;
                        wa.lay = l.lay;
                        if (l.n_cls > 1) wa.mix = l.mix;
                        wa.T = T;
                        wa.k = l.k_exp;
                        wa.n_embd = g.dim;
                        wa.n_ff = g.ff;
                        wa.limit = g.lim;
                        if (l.lay.fmt == gg::kFmtMXFP4) gg::win_experts(wa, helper_st);
                        else x3::win_experts(wa, helper_st);
                    } else {
                        x3::MoeArgs ma;
                        ma.plan_ptr = helper_plan;
                        ma.plan_w = helper_w;
                        ma.lay = l.lay;
                        if (l.n_cls > 1) ma.mix = l.mix;
                        ma.k = l.k_exp;
                        ma.n_embd = g.dim;
                        ma.n_ff = g.ff;
                        ma.limit = g.lim;
                        if (l.lay.fmt == gg::kFmtMXFP4) {
                            gg::moe_gate_up(ma, helper_x, helper_h, helper_st);
                            gg::moe_down(ma, helper_h, nullptr, rh_dout, helper_st);
                        } else {
                            x3::moe_gate_up(ma, helper_x, helper_h, helper_st);
                            x3::moe_down(ma, helper_h, nullptr, rh_dout, helper_st);
                        }
                    }
                    cudaMemcpyAsync(h_vout_p, rh_dout, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost, helper_st);
                    cudaStreamSynchronize(helper_st);
                    for (int t = 0; t < T; ++t) {
                        if (!((tmask >> t) & 1u)) continue;
                        float* o = h_yout.data() + (size_t) t * D;
                        const float* vy = h_vout_p + (size_t) t * D;
                        for (size_t e = 0; e < D; ++e) o[e] += vy[e];
                    }
                };

                unpin_done_slots();
                for (auto& sl : sslots) sl.in_use = false;

                // 1) Resolve cpicks against VRAM prefetch cache first (zero PCIe copy on hit!), then stream misses
                std::vector<RecvPick> cpu_fb;
                std::vector<int> miss_exps;
                std::vector<RecvPick> miss_picks;
                gbatch.clear();
                for (const auto& vp : vpicks) gbatch.push_back({vt[(size_t) vp.e], vp.t, vp.w});
                v_tot += (long long) vpicks.size();

                if (!cpicks.empty() && rh_stage != nullptr && rh_stage_n > 0 && store && store->covers(l.il) &&
                    l.lay.fmt == gg::kFmtMXFP4 && l.n_cls == 1) {
                    std::sort(cpicks.begin(), cpicks.end(), [](const RecvPick& a, const RecvPick& b) {
                        return a.e != b.e ? a.e < b.e : a.t < b.t;
                    });
                    for (size_t a = 0; a < cpicks.size();) {
                        const int e = cpicks[a].e;
                        const int hit_s = find_slot(l.il, e);
                        if (hit_s >= 0) {
                            auto& sl = sslots[(size_t) hit_s];
                            sl.in_use = true;
                            sl.stamp = ++stage_clock;
                            if (sl.ev && copy_st != helper_st) cudaStreamWaitEvent(helper_st, sl.ev, 0);
                            const unsigned long long saddr = (unsigned long long) (uintptr_t) (rh_stage + (size_t) hit_s * stage_blob);
                            while (a < cpicks.size() && cpicks[a].e == e) {
                                gbatch.push_back({saddr, cpicks[a].t, cpicks[a].w});
                                ++pf_hit;
                                ++a;
                            }
                        } else {
                            miss_exps.push_back(e);
                            while (a < cpicks.size() && cpicks[a].e == e) miss_picks.push_back(cpicks[a++]);
                        }
                    }
                } else {
                    cpu_fb = std::move(cpicks);
                }

                // 2) Stream any prefetch misses on copy_st and execute fused GPU batches
                if (miss_exps.empty()) {
                    run_gpu_batch(gbatch);
                } else {
                    size_t mi = 0;
                    while (mi < miss_exps.size()) {
                        while (mi < miss_exps.size()) {
                            const int vic = pick_victim_slot(l.il);
                            if (vic < 0) break;
                            const int e = miss_exps[mi];
                            const int sto = store->acquire(l.il, e);
                            if (sto < 0) {
                                for (const auto& mp : miss_picks) if (mp.e == e) cpu_fb.push_back(mp);
                                ++mi;
                                continue;
                            }
                            sslots[(size_t) vic].in_use = true;
                            start_slot_dma(vic, l.il, e, sto);
                            if (sslots[(size_t) vic].ev && copy_st != helper_st)
                                cudaStreamWaitEvent(helper_st, sslots[(size_t) vic].ev, 0);
                            const unsigned long long saddr = (unsigned long long) (uintptr_t) (rh_stage + (size_t) vic * stage_blob);
                            for (const auto& mp : miss_picks) {
                                if (mp.e == e) {
                                    gbatch.push_back({saddr, mp.t, mp.w});
                                    ++s_miss;
                                }
                            }
                            ++mi;
                        }
                        if (gbatch.empty()) {
                            for (auto& sl : sslots) sl.in_use = false;
                            continue;
                        }
                        run_gpu_batch(gbatch);
                        gbatch.clear();
                        for (auto& sl : sslots) {
                            sl.in_use = false;
                            if (sl.sto >= 0 && (sl.ev == nullptr || cudaEventQuery(sl.ev) == cudaSuccess)) {
                                store->unpin(sl.sto);
                                sl.sto = -1;
                            }
                        }
                    }
                }
                for (auto& sl : sslots) sl.in_use = false;

                // 3) Rare CPU fallback only if an expert was evicted from RAM store or GPU-stream disabled
                if (!cpu_fb.empty()) {
                    std::sort(cpu_fb.begin(), cpu_fb.end(), [](const RecvPick& a, const RecvPick& b) {
                        return a.e != b.e ? a.e < b.e : a.t < b.t;
                    });
                    float wv[kWin * kPicks];
                    int tok_of[kWin * kPicks];
                    int nslots = 0;
                    ents.clear();
                    for (size_t a = 0; a < cpu_fb.size();) {
                        Ent en;
                        en.e = cpu_fb[a].e;
                        en.slot0 = nslots;
                        en.n = 0;
                        while (a < cpu_fb.size() && cpu_fb[a].e == en.e && en.n < kc::kExl3CpuMaxN) {
                            en.tok[en.n++] = cpu_fb[a].t;
                            tok_of[nslots] = cpu_fb[a].t;
                            wv[nslots] = cpu_fb[a].w;
                            ++nslots;
                            ++a;
                        }
                        ents.push_back(en);
                    }
                    if (store && store->covers(l.il)) cpu_experts_store(l, h_x_p, ents, (size_t) kMaxDim, nullptr);
                    else cpu_experts(l, h_x_p, ents, (size_t) kMaxDim);
                    for (int sl = 0; sl < nslots; ++sl) {
                        float* o = h_yout.data() + (size_t) tok_of[sl] * D;
                        const float* y = c_yd.data() + (size_t) sl * D;
                        const float wt = wv[sl];
                        for (size_t e = 0; e < D; ++e) o[e] += wt * y[e];
                    }
                    c_tot += (long long) cpu_fb.size();
                }

                // 4) Pack active rows (BF16 or F32) and send kRhAns
                part::Writer aw;
                aw.put<uint32_t>(seq);
                aw.put<uint32_t>(tmask);
                size_t out_idx = 0;
                for (int t = 0; t < T; ++t) {
                    if (!((tmask >> t) & 1u)) continue;
                    const float* src = h_yout.data() + (size_t) t * D;
                    if (session_bf16) part::f32_to_bf16(src, h_bf16.data() + out_idx * D, D);
                    else std::memcpy(h_vout_p + out_idx * D, src, D * sizeof(float));
                    ++out_idx;
                }
                const void* apay = session_bf16 ? (const void*) h_bf16.data() : (const void*) h_vout_p;
                const size_t abytes = out_idx * D * (session_bf16 ? sizeof(uint16_t) : sizeof(float));
                if (!rh_conn->send_frame(part::kRhAns, aw.b.data(), aw.b.size(), apay, abytes)) break;
                busy_ms += now_ms() - tj0;
                ++jobs;
                const double tnow = now_ms();
                if (tnow - last_log_ms >= 5000.0 && jobs > last_log_jobs) {
                    const long long stot = pf_hit + s_miss;
                    const double hr = stot > 0 ? 100.0 * (double) pf_hit / (double) stot : 0.0;
                    std::fprintf(stderr,
                                 "ds4: TCP helper live: %lld jobs (%lld VRAM, %lld pf-HIT / %lld miss [%.0f%%], %lld CPU), %.2f ms/job\n",
                                 jobs, v_tot, pf_hit, s_miss, hr, c_tot, busy_ms / (double) jobs);
                    std::fflush(stderr);
                    last_log_ms = tnow;
                    last_log_jobs = jobs;
                }
            }
            if (copy_st) cudaStreamSynchronize(copy_st);
            if (store) {
                for (auto& sl : sslots) {
                    if (sl.sto >= 0) { store->unpin(sl.sto); sl.sto = -1; }
                }
            }
            const long long stot = pf_hit + s_miss;
            const double hr = stot > 0 ? 100.0 * (double) pf_hit / (double) stot : 0.0;
            std::fprintf(stderr,
                         "ds4: TCP helper: lead disconnected after %lld jobs (%lld VRAM, %lld pf-HIT / %lld miss [%.0f%%], %lld CPU, %.1f ms busy)\n",
                         jobs, v_tot, pf_hit, s_miss, hr, c_tot, busy_ms);
            std::fflush(stderr);
            rh_conn->close();
        }
        return true;
    }
