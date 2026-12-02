#include <cstdint>
#include <immintrin.h>
#include <limits>

namespace {

constexpr int pixels = 64 * 64;
constexpr int max_edge_cost = pixels * 255 * 255;
static_assert(max_edge_cost == 266342400);
static_assert(max_edge_cost <= std::numeric_limits<int32_t>::max());

inline int sum_lanes(__m256i partial) {
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), partial);
    int result = 0;
    for (auto lane : lanes) result += lane;
    return result;
}

inline __m256i square_pairs_16(const uint8_t* x, const uint8_t* y) {
    const auto xx = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x)));
    const auto yy = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y)));
    const auto delta = _mm256_sub_epi16(xx, yy);
    return _mm256_madd_epi16(delta, delta);
}

// Same widened 16-byte block computation as the frozen threshold checker.
template <int Block>
inline int block_sse(const uint8_t* x, const uint8_t* y, int first) {
    __m256i acc = _mm256_setzero_si256();
    for (int j = first; j < first + Block; j += 16) {
        acc = _mm256_add_epi32(acc, square_pairs_16(x + j, y + j));
    }
    return sum_lanes(acc);
}

// Each signed difference lies in [-255, 255]. Even after combining the
// accumulators, a lane holds at most (4096 / 8) * 255^2 = 33,292,800.
inline int full_sse(const uint8_t* x, const uint8_t* y) {
    auto first = _mm256_setzero_si256();
    auto second = _mm256_setzero_si256();
    auto third = _mm256_setzero_si256();
    auto fourth = _mm256_setzero_si256();
    for (int j = 0; j < pixels; j += 64) {
        first = _mm256_add_epi32(first, square_pairs_16(x + j, y + j));
        second = _mm256_add_epi32(second, square_pairs_16(x + j + 16, y + j + 16));
        third = _mm256_add_epi32(third, square_pairs_16(x + j + 32, y + j + 32));
        fourth = _mm256_add_epi32(fourth, square_pairs_16(x + j + 48, y + j + 48));
    }
    const auto low = _mm256_add_epi32(first, second);
    const auto high = _mm256_add_epi32(third, fourth);
    return sum_lanes(_mm256_add_epi32(low, high));
}

enum class Method { threshold, optimized, historical };

template <Method method, int Block, bool Trace = false>
int64_t check(const uint8_t* a, const uint8_t* b, int n, const int64_t* assignment,
              const int64_t* u, const int64_t* v, int allow_partial, int32_t* reads = nullptr) {
    static_assert(Block % 16 == 0 && pixels % Block == 0);
    int64_t comparisons = 0;
    for (int i = 0; i < n; ++i) {
        const auto* x = a + int64_t(i) * pixels;
        for (int j = 0; j < n; ++j) {
            const bool selected = assignment[i] == j;
            const int64_t threshold = u[i] + v[j] + int(allow_partial == 2 && !selected);
            if (!selected && method != Method::historical && allow_partial && threshold <= 0) {
                if constexpr (Trace) reads[int64_t(i) * n + j] = 0;
                continue;
            }
            const auto* y = b + int64_t(j) * pixels;
            int cost = 0;
            int read = 0;
            if constexpr (method == Method::optimized) {
                cost = full_sse(x, y);
                read = pixels;
            } else {
                while (read < pixels) {
                    cost += block_sse<Block>(x, y, read);
                    read += Block;
                    if (method == Method::threshold && !selected && allow_partial && cost >= threshold) break;
                }
            }
            comparisons += read;
            if constexpr (Trace) reads[int64_t(i) * n + j] = read;
            if ((selected && cost != threshold) || (!selected && cost < threshold)) return -1;
        }
    }
    return comparisons;
}

}  // namespace

extern "C" int optimized_sse(const uint8_t* a, const uint8_t* b) {
    return full_sse(a, b);
}

extern "C" void optimized_costs(const uint8_t* a, const uint8_t* b, int n, int64_t* costs) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            costs[int64_t(i) * n + j] = full_sse(a + int64_t(i) * pixels, b + int64_t(j) * pixels);
        }
    }
}

extern "C" int64_t check_optimized(const uint8_t* a, const uint8_t* b, int n, const int64_t* assignment,
                                   const int64_t* u, const int64_t* v, int allow_partial) {
    return check<Method::optimized, 256>(a, b, n, assignment, u, v, allow_partial);
}

extern "C" int64_t check_historical(const uint8_t* a, const uint8_t* b, int n, const int64_t* assignment,
                                    const int64_t* u, const int64_t* v, int allow_partial) {
    return check<Method::historical, 256>(a, b, n, assignment, u, v, allow_partial);
}

#define THRESHOLD_ENTRY_POINTS(Block) \
extern "C" int64_t check_threshold_##Block(const uint8_t* a, const uint8_t* b, int n, const int64_t* assignment, \
                                           const int64_t* u, const int64_t* v, int allow_partial) { \
    return check<Method::threshold, Block>(a, b, n, assignment, u, v, allow_partial); \
} \
extern "C" int64_t trace_threshold_##Block(const uint8_t* a, const uint8_t* b, int n, const int64_t* assignment, \
                                           const int64_t* u, const int64_t* v, int allow_partial, int32_t* reads) { \
    return check<Method::threshold, Block, true>(a, b, n, assignment, u, v, allow_partial, reads); \
}

THRESHOLD_ENTRY_POINTS(128)
THRESHOLD_ENTRY_POINTS(256)
THRESHOLD_ENTRY_POINTS(512)
THRESHOLD_ENTRY_POINTS(1024)

