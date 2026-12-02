#include <cstdint>

extern "C" void exact_crossings(const uint8_t* a, const uint8_t* b, int n, const int64_t* assignment,
                                const int64_t* u, const int64_t* v, int32_t* first) {
    constexpr int pixels = 64 * 64;
    for (int i = 0; i < n; ++i) {
        const auto* x = a + int64_t(i) * pixels;
        for (int j = 0; j < n; ++j) {
            const int64_t threshold = u[i] + v[j];
            auto& hit = first[int64_t(i) * n + j];
            hit = 0;
            if (assignment[i] == j || threshold <= 0) continue;
            const auto* y = b + int64_t(j) * pixels;
            int sse = 0;
            for (int k = 0; k < pixels; ++k) {
                const auto difference = int(x[k]) - int(y[k]);
                sse += difference * difference;
                if (sse >= threshold) {
                    hit = k + 1;
                    break;
                }
            }
        }
    }
}

