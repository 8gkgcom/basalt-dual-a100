// Standalone SM80 decode regression. Uses generated weights and no model files.
#include "basalt/kernels/stq_sm80.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace basalt::kernels;
using std::vector;
constexpr int M = 5120, F = 2304, N = 48, entries = 64;

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t count) { check(cudaMalloc(&p, count * sizeof(T))); }
    explicit Device(const vector<T>& v) : Device(v.size()) {
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(p); }
};

struct Groups {
    vector<int> order;
    vector<Exl3RateBucket> buckets;

    Groups(const vector<Exl3RateBucket>& weights, int n) {
        for (int rate = 192; rate <= 212; ++rate) {
            int base = int(order.size());
            size_t up = 0;
            for (int i = n - 1; i >= 0; --i) {
                if (weights[i].type != rate) continue;
                order.push_back(i);
                up = weights[i].up_off;
            }
            if (int(order.size()) > base)
                buckets.push_back({rate, base, int(order.size()) - base, up});
        }
    }
};

int main() {
    uint32_t rng = 38;
    auto next = [&]() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    vector<unsigned long long> addresses;
    vector<uint32_t> vec, down;
    vector<Exl3RateBucket> gate_rates, down_rates;
    for (int i = 0; i < N; ++i) {
        int g = 192 + (i * 13 + 2) % 21, d = 192 + (i * 5 + 1) % 21;
        auto layout = exl3_expert_layout(g, d, M, F);
        const size_t v = layout.bytes - cpu::exl3_vec_bytes(M, F);
        vector<uint16_t> w(layout.bytes / 2);
        for (size_t j = 0; j < w.size(); ++j)
            w[j] = j * 2 < v ? next() : ((next() & 0x8000) | 0x3000 | (next() & 0x3ff));
        uint16_t* p = nullptr;
        check(cudaMalloc(&p, layout.bytes));
        check(cudaMemcpy(p, w.data(), layout.bytes, cudaMemcpyHostToDevice));
        addresses.push_back(reinterpret_cast<unsigned long long>(p));
        vec.push_back(v);
        down.push_back(layout.down_off);
        gate_rates.push_back({g, i, 1, layout.up_off});
        down_rates.push_back({d, i, 1, 0});
    }
    vector<float> input(M * 8);
    for (auto& e : input) e = (int(next() & 65535) - 32768) / 16384.f;
    Device<unsigned long long> gp(addresses);
    Device<uint32_t> gv(vec), gd(down);
    Device<uint8_t> scratch(exl3_expert_scratch_bytes(entries, M, F));
    Device<float> x(input), out(entries * M);
    const int counts[] = {2, 3, 4, 5, 6, 7, 10, 15, 16, 20, 21, 24, 36, 48};
    int cases = 0;
    for (int n : counts) for (int width : {1, 2, 3, 4, 5, 6, 7, 8}) {
        if (n + width - 1 > entries) continue;
        vector<int> start, tok, dst;
        for (int i = 0; i < n; ++i) {
            start.push_back(int(tok.size()));
            int len = std::min(width, int(entries - tok.size()) - (n - i - 1));
            for (int j = 0; j < len; ++j) tok.push_back(j);
        }
        const int cap = int(tok.size());
        start.push_back(cap);
        for (int i = cap - 1; i >= 0; --i) dst.push_back(i);
        Groups gu(gate_rates, n), dn(down_rates, n);
        Device<int> gs(start), gn(vector<int>{n}), to(tok), dest(dst), gi(gu.order), di(dn.order);
        StqSm80Host h{addresses.data(), start.data(), down.data(), gu.order.data(), dn.order.data()};
        vector<float> ref(cap * M), y(cap * M);
        for (int k : {0, 2, 3}) {
            check(cudaMemset(out.p, 255, y.size() * sizeof(float)));
#define STQ_ARGS M, F, gp.p, gs.p, gn.p, dest.p, to.p, gv.p, gd.p, gi.p, gu.buckets.data(), \
                 int(gu.buckets.size()), di.p, dn.buckets.data(), int(dn.buckets.size()), \
                 cap, x.p, scratch.p, out.p, nullptr, 6.f, width
            if (k == 0) exl3_expert_grouped_v8(STQ_ARGS);
            else stq_sm80_grouped(h, k, STQ_ARGS);
#undef STQ_ARGS
            check(cudaDeviceSynchronize());
            check(cudaMemcpy(y.data(), out.p, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (!k) ref = y;
            if (std::memcmp(y.data(), ref.data(), y.size() * sizeof(float)) ||
                !std::all_of(y.begin(), y.end(), [](float v) {return std::isfinite(v);})) {
                std::fprintf(stderr, "Mismatch: groups=%d width=%d variant=%d\n", n, width, k);
                return 1;
            }
        }
        ++cases;
    }
    for (auto p : addresses) check(cudaFree(reinterpret_cast<void*>(p)));
    std::printf("STQ parity OK: %d shapes, two variants, bitwise identical\n", cases);
}
