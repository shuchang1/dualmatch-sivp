#include <immintrin.h>
#include <cstdint>

namespace {
constexpr int width = 4096;
constexpr int stripe = 256;

inline int sum_lanes(__m256i partial) {
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), partial);
    int result = 0;
    for (auto lane : lanes) result += lane;
    return result;
}

inline int stripe_sse(const uint8_t* x, const uint8_t* y, int first) {
    __m256i acc = _mm256_setzero_si256();
    for (int j = first; j < first + stripe; j += 16) {
        const auto xx = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + j)));
        const auto yy = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + j)));
        const auto delta = _mm256_sub_epi16(xx, yy);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(delta, delta));
    }
    return sum_lanes(acc);
}
}

extern "C" int64_t check_thresholds(const uint8_t* a, const uint8_t* b, int n,
                                    const int64_t* assignment, const int64_t* u,
                                    const int64_t* v, int allow_partial) {
    int64_t comparisons = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const bool selected = assignment[i] == j;
            const int64_t threshold = u[i] + v[j] + int(allow_partial == 2 && !selected);
            if (!selected && allow_partial && threshold <= 0) continue;
            int sse = 0;
            for (int offset = 0; offset < width; offset += stripe) {
                sse += stripe_sse(a + int64_t(i)*width, b + int64_t(j)*width, offset);
                comparisons += stripe;
                if (!selected && allow_partial && sse >= threshold) break;
            }
            if ((selected && sse != threshold) || (!selected && sse < threshold)) return -1;
        }
    }
    return comparisons;
}
