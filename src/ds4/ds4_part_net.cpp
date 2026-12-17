// src/ds4/ds4_part_net.cpp - the pool's TCP link (ds4_part_net.hpp)
#include "ds4_part_net.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mstcpip.h>
#pragma comment(lib, "ws2_32.lib")
using sock_t = SOCKET;
#define PART_BAD INVALID_SOCKET
static int part_errno() { return WSAGetLastError(); }
static void part_close(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
using sock_t = int;
#define PART_BAD (-1)
static int part_errno() { return errno; }
static void part_close(sock_t s) { ::close(s); }
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace maya::ds4::part {

void f32_to_bf16(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) {   // NaN -> quiet NaN
            dst[i] = (uint16_t) ((u >> 16) | 0x0040u);
        } else {
            const uint32_t lsb = (u >> 16) & 1u;
            u += 0x7fffu + lsb;                  // round-to-nearest-even
            dst[i] = (uint16_t) (u >> 16);
        }
    }
}

void bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) src[i] << 16;
        std::memcpy(dst + i, &u, 4);
    }
}

namespace {
bool net_init() {
#if defined(_WIN32)
    static const bool ok = [] {
        WSADATA w;
        return WSAStartup(MAKEWORD(2, 2), &w) == 0;
    }();
    return ok;
#else
    return true;
#endif
}
void tune(sock_t s) {
    int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*) &one, sizeof one);
#if defined(TCP_QUICKACK)
    setsockopt(s, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof one);
#endif
    int buf_mb = 8;
    if (const char* v = std::getenv("MAYA_POOL_SOCKBUF_MB"))
        buf_mb = (std::max)(1, (std::min)(64, std::atoi(v)));
    int buf = buf_mb << 20;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char*) &buf, sizeof buf);
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char*) &buf, sizeof buf);
    setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, (const char*) &one, sizeof one);
#if defined(_WIN32)
    tcp_keepalive ka{};
    ka.onoff = 1;
    ka.keepalivetime = 10000;      // 10 s idle before first probe
    ka.keepaliveinterval = 3000;   // 3 s between probes
    DWORD bytes = 0;
    WSAIoctl(s, SIO_KEEPALIVE_VALS, &ka, sizeof ka, nullptr, 0, &bytes, nullptr, nullptr);
#else
#if defined(TCP_KEEPIDLE)
    int idle = 10;
    setsockopt(s, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof idle);
#endif
#if defined(TCP_KEEPINTVL)
    int intvl = 3;
    setsockopt(s, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof intvl);
#endif
#if defined(TCP_KEEPCNT)
    int cnt = 3;
    setsockopt(s, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof cnt);
#endif
#endif
}
std::string addr_str(const sockaddr_in& a) {
    char b[64];
    const unsigned char* q = (const unsigned char*) &a.sin_addr;
    std::snprintf(b, sizeof b, "%u.%u.%u.%u:%u", q[0], q[1], q[2], q[3], (unsigned) ntohs(a.sin_port));
    return b;
}
}  // namespace

Conn::~Conn() {
    close();
    if (lfd_ >= 0) part_close((sock_t) lfd_);
}

void Conn::close() {
#if defined(_WIN32)
    if (fd_ >= 0) shutdown((sock_t) fd_, SD_BOTH);
#else
    if (fd_ >= 0) shutdown((sock_t) fd_, SHUT_RDWR);
#endif
    if (fd_ >= 0) part_close((sock_t) fd_);
    fd_ = -1;
}

void Conn::quickack() {
#if defined(TCP_QUICKACK)
    if (fd_ >= 0) {
        int one = 1;
        setsockopt((sock_t) fd_, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof one);
    }
#endif
}

bool Conn::connect(const std::string& host, int port, int timeout_ms, std::string& err) {
    if (!net_init()) {
        err = "network start-up failed";
        return false;
    }
    close();
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || res == nullptr) {
        err = "cannot resolve " + host;
        return false;
    }
    sock_t s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == PART_BAD) {
        freeaddrinfo(res);
        err = "socket() failed";
        return false;
    }
    tune(s);
    // non-blocking connect with a timeout
#if defined(_WIN32)
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
#else
    fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) | O_NONBLOCK);
#endif
    int rc = ::connect(s, res->ai_addr, (int) res->ai_addrlen);
    freeaddrinfo(res);
    if (rc != 0) {
        fd_set w, ex;
        FD_ZERO(&w);
        FD_ZERO(&ex);
        FD_SET(s, &w);
        FD_SET(s, &ex);
        timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        // On Windows Winsock2, a failed non-blocking connect() reports in exceptfds rather than writefds.
        rc = select((int) s + 1, nullptr, &w, &ex, &tv);
        int soerr = 0;
        socklen_t sl = sizeof soerr;
        if (rc <= 0 || FD_ISSET(s, &ex) || getsockopt(s, SOL_SOCKET, SO_ERROR, (char*) &soerr, &sl) != 0 || soerr != 0) {
            part_close(s);
            err = "cannot connect to " + host + ":" + std::to_string(port) + (rc == 0 ? " (timeout)" : "");
            return false;
        }
    }
#if defined(_WIN32)
    nb = 0;
    ioctlsocket(s, FIONBIO, &nb);
#else
    fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) & ~O_NONBLOCK);
#endif
    fd_ = (long long) s;
    peer_ = host + ":" + std::to_string(port);
    return true;
}

bool Conn::listen(const std::string& bind_host, int port, std::string& err) {
    if (!net_init()) {
        err = "network start-up failed";
        return false;
    }
    sock_t s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == PART_BAD) {
        err = "socket() failed";
        return false;
    }
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char*) &one, sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((unsigned short) port);
    if (bind_host.empty() || bind_host == "0.0.0.0" || bind_host == "*") {
        a.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, bind_host.c_str(), &a.sin_addr) != 1) {
        part_close(s);
        err = "invalid bind address " + bind_host;
        return false;
    }
    if (bind(s, (sockaddr*) &a, sizeof a) != 0 || ::listen(s, 4) != 0) {
        part_close(s);
        err = "cannot listen on " + (bind_host.empty() ? std::string("0.0.0.0") : bind_host) + ":" + std::to_string(port);
        return false;
    }
    lfd_ = (long long) s;
    return true;
}

bool Conn::accept(std::string& err) {
    close();
    sockaddr_in a{};
    socklen_t al = sizeof a;
    sock_t s = ::accept((sock_t) lfd_, (sockaddr*) &a, &al);
    if (s == PART_BAD) {
        err = "accept() failed";
        return false;
    }
    tune(s);
    fd_ = (long long) s;
    peer_ = addr_str(a);
    return true;
}

void Conn::set_timeout(int ms) {
    if (fd_ < 0) return;
#if defined(_WIN32)
    DWORD t = (DWORD) ms;
    setsockopt((sock_t) fd_, SOL_SOCKET, SO_RCVTIMEO, (const char*) &t, sizeof t);
    setsockopt((sock_t) fd_, SOL_SOCKET, SO_SNDTIMEO, (const char*) &t, sizeof t);
#else
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    setsockopt((sock_t) fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt((sock_t) fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
}

bool Conn::send_all(const void* p, size_t n) {
    const char* c = (const char*) p;
    while (n > 0) {
        const int k = (int) std::min<size_t>(n, (size_t) 1 << 24);
#if defined(MSG_NOSIGNAL)
        const int r = (int) ::send((sock_t) fd_, c, k, MSG_NOSIGNAL);   // (a peer gone: an error here, no SIGPIPE)
#else
        const int r = (int) ::send((sock_t) fd_, c, k, 0);
#endif
        if (r <= 0) {
            err_ = "send failed (" + std::to_string(part_errno()) + ")";
            close();
            return false;
        }
        c += r;
        n -= (size_t) r;
    }
    return true;
}

bool Conn::recv_all(void* p, size_t n) {
    char* c = (char*) p;
    while (n > 0) {
        const int k = (int) std::min<size_t>(n, (size_t) 1 << 24);
        const int r = (int) ::recv((sock_t) fd_, c, k, 0);
        if (r <= 0) {
            err_ = r == 0 ? "the link closed" : "receive failed or timed out (" + std::to_string(part_errno()) + ")";
            close();
            return false;
        }
        c += r;
        n -= (size_t) r;
    }
    return true;
}

bool Conn::send_frame(uint32_t op, const void* a, size_t na, const void* b, size_t nb, const void* c, size_t nc) {
    if (fd_ < 0) {
        err_ = "no link";
        return false;
    }
    const uint64_t len = (uint64_t) na + nb + nc;
    // the header and a small first part in one send (no packet of its own for the header)
    std::vector<uint8_t> head(16 + (na <= 65536 ? na : 0));
    const uint32_t h[2] = {op, 0};
    std::memcpy(head.data(), h, 8);
    std::memcpy(head.data() + 8, &len, 8);
    if (na <= 65536 && na) std::memcpy(head.data() + 16, a, na);
    if (!send_all(head.data(), head.size())) return false;
    if (na > 65536 && !send_all(a, na)) return false;
    if (nb && !send_all(b, nb)) return false;
    if (nc && !send_all(c, nc)) return false;
    return true;
}

bool Conn::recv_frame(uint32_t& op, std::vector<uint8_t>& out) {
    if (fd_ < 0) {
        err_ = "no link";
        return false;
    }
    uint8_t h[16];
    if (!recv_all(h, 16)) return false;
    uint64_t len = 0;
    std::memcpy(&op, h, 4);
    std::memcpy(&len, h + 8, 8);
    if (len > ((uint64_t) 8 << 30)) {
        err_ = "a frame of " + std::to_string(len) + " bytes";
        close();
        return false;
    }
    out.resize((size_t) len);
    const bool ok = len == 0 || recv_all(out.data(), (size_t) len);
    if (ok) quickack();
    return ok;
}

// ---- Shm
#if defined(_WIN32)
bool Shm::create(size_t, std::string& err) {
    err = "shared memory between a front and a part: not on Windows yet";
    return false;
}
bool Shm::open(const std::string&, size_t, std::string& err) {
    err = "shared memory between a front and a part: not on Windows yet";
    return false;
}
void Shm::unlink() {}
void Shm::close() {}
#else
static bool shm_map(const std::string& name, size_t bytes, bool make, uint8_t*& p, std::string& err) {
    const int fd = ::shm_open(name.c_str(), make ? O_CREAT | O_EXCL | O_RDWR : O_RDWR, 0600);
    if (fd < 0) {
        err = "shm_open " + name + ": errno " + std::to_string(errno);
        return false;
    }
    if (make && ::ftruncate(fd, (off_t) bytes) != 0) {
        err = "shared memory of " + std::to_string(bytes >> 20) + " MiB: errno " + std::to_string(errno);
        ::close(fd);
        ::shm_unlink(name.c_str());
        return false;
    }
    void* v = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | (make ? MAP_POPULATE : 0), fd, 0);
    ::close(fd);
    if (v == MAP_FAILED) {
        err = "mapping the shared memory: errno " + std::to_string(errno);
        if (make) ::shm_unlink(name.c_str());
        return false;
    }
    p = (uint8_t*) v;
    return true;
}
bool Shm::create(size_t cap, std::string& err) {
    close();
    static std::atomic<unsigned> seq{0};
    cap = (cap + 4095) & ~(size_t) 4095;
    const std::string name = "/maya-mixed-" + std::to_string((long long) ::getpid()) + "-" + std::to_string(seq.fetch_add(1));
    if (!shm_map(name, kHdr + 2 * cap, true, p_, err)) return false;
    bytes_ = kHdr + 2 * cap;
    cap_ = cap;
    name_ = name;
    owner_ = true;
    std::memset(p_, 0, kHdr);
    return true;
}
bool Shm::open(const std::string& name, size_t cap, std::string& err) {
    close();
    if (name.empty() || name[0] != '/' || name.find('/', 1) != std::string::npos || (cap & 4095) != 0) {
        err = "a bad shared-memory name or size";
        return false;
    }
    if (!shm_map(name, kHdr + 2 * cap, false, p_, err)) return false;
    bytes_ = kHdr + 2 * cap;
    cap_ = cap;
    name_ = name;
    return true;
}
void Shm::unlink() {
    if (owner_ && !name_.empty()) ::shm_unlink(name_.c_str());
    owner_ = false;
}
void Shm::close() {
    unlink();
    if (p_ != nullptr) ::munmap(p_, bytes_);
    p_ = nullptr;
    bytes_ = cap_ = 0;
    name_.clear();
}
#endif
static std::atomic<uint32_t>* shm_word(uint8_t* p, int i) { return reinterpret_cast<std::atomic<uint32_t>*>(p + (size_t) i * 64); }
bool Shm::full(int i) const { return shm_word(p_, i)->load(std::memory_order_acquire) != 0; }
void Shm::set_full(int i, bool f) { shm_word(p_, i)->store(f ? 1u : 0u, std::memory_order_release); }

}  // namespace maya::ds4::part
