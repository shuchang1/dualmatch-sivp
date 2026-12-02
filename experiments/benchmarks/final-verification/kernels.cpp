// Reuse the archived full-SSE kernel and the published baseline entry points.
#include "../optimized-full-sse/checker.cpp"

#include <array>
#include <memory>
#include <new>

namespace {

constexpr int side = 64;
constexpr int tile_side = 8;
constexpr int tile_area = tile_side * tile_side;
constexpr int tile_count = pixels / tile_area;
constexpr int max_tile_sum = tile_area * 255;
static_assert(max_tile_sum <= std::numeric_limits<int16_t>::max());
static_assert(int64_t(max_tile_sum) * max_tile_sum * (tile_count / 8)
              <= std::numeric_limits<int32_t>::max());
using Projection = std::array<int16_t, tile_count>;

void project(const uint8_t* patch, Projection& result) {
    const auto zero = _mm256_setzero_si256();
    for (int block_row = 0; block_row < side; block_row += tile_side) {
        auto left = zero;
        auto right = zero;
        for (int row = block_row; row < block_row + tile_side; ++row) {
            const auto* source = patch + row * side;
            const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source));
            const auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source + 32));
            left = _mm256_add_epi64(left, _mm256_sad_epu8(lo, zero));
            right = _mm256_add_epi64(right, _mm256_sad_epu8(hi, zero));
        }
        alignas(32) int64_t sums[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(sums), left);
        _mm256_store_si256(reinterpret_cast<__m256i*>(sums + 4), right);
        for (int col = 0; col < 8; ++col) {
            result[block_row + col] = static_cast<int16_t>(sums[col]);
        }
    }
}

int grouped_bound(const Projection& x, const Projection& y) {
    auto acc = _mm256_setzero_si256();
    for (int i = 0; i < tile_count; i += 16) {
        const auto xx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.data() + i));
        const auto yy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.data() + i));
        const auto difference = _mm256_sub_epi16(xx, yy);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(difference, difference));
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    int64_t scaled_sum = 0;
    for (auto lane : lanes) scaled_sum += lane;
    return static_cast<int>((scaled_sum + tile_area - 1) / tile_area);
}

struct Prefix {
    __m256i a = _mm256_setzero_si256();
    __m256i b = _mm256_setzero_si256();
    __m256i c = _mm256_setzero_si256();
    __m256i d = _mm256_setzero_si256();

    void extend(const uint8_t* x, const uint8_t* y, int lo, int hi) {
        for (int j = lo; j < hi; j += 64) {
            a = _mm256_add_epi32(a, square_pairs_16(x + j, y + j));
            b = _mm256_add_epi32(b, square_pairs_16(x + j + 16, y + j + 16));
            c = _mm256_add_epi32(c, square_pairs_16(x + j + 32, y + j + 32));
            d = _mm256_add_epi32(d, square_pairs_16(x + j + 48, y + j + 48));
        }
    }

    int cost() const {
        return sum_lanes(_mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d)));
    }
};

enum class Schedule { fixed256, fixed512, group, staged };
constexpr std::array<int, 6> staged_endpoints{256, 512, 1024, 2048, 3072, 4096};

template <Schedule schedule>
int next_limit(int step, int through) {
    if constexpr (schedule == Schedule::staged) {
        return staged_endpoints[step];
    } else {
        return through + (schedule == Schedule::fixed512 ? 512 : 256);
    }
}

// stats is an optional untimed measurement of zero skips, successful
// grouped bounds, full-read off-edges and reductions on positive off-edges.
template <Schedule schedule, bool Trace>
int64_t verify(const uint8_t* a, const uint8_t* b, int n, const int64_t* assignment,
               const int64_t* u, const int64_t* v, int mode, int64_t* stats = nullptr) {
    std::unique_ptr<Projection[]> projections;
    if constexpr (schedule == Schedule::group) {
        static_assert(sizeof(Projection) == 128);
        if (mode) {
            projections.reset(new (std::nothrow) Projection[2 * int64_t(n)]);
            if (projections) {
                for (int i = 0; i < n; ++i) {
                    project(a + int64_t(i) * pixels, projections[i]);
                    project(b + int64_t(i) * pixels, projections[n + i]);
                }
            }
        }
    }

    int64_t pairs = 0;
    for (int i = 0; i < n; ++i) {
        const auto* x = a + int64_t(i) * pixels;
        for (int j = 0; j < n; ++j) {
            const auto* y = b + int64_t(j) * pixels;
            const bool selected = assignment[i] == j;
            const int64_t threshold = u[i] + v[j] + int(mode == 2 && !selected);
            if (selected || !mode) {
                const int cost = full_sse(x, y);
                if (selected ? cost != threshold : cost < threshold) return -1;
                pairs += pixels;
                continue;
            }
            if (threshold <= 0) {
                if constexpr (Trace) ++stats[0];
                continue;
            }
            if constexpr (schedule == Schedule::group) {
                if (projections && grouped_bound(projections[i], projections[n + j]) >= threshold) {
                    if constexpr (Trace) ++stats[1];
                    continue;
                }
            }

            Prefix prefix;
            int through = 0;
            int cost = 0;
            for (int step = 0; through < pixels; ++step) {
                const int next = next_limit<schedule>(step, through);
                prefix.extend(x, y, through, next);
                through = next;
                cost = prefix.cost();
                if constexpr (Trace) ++stats[3];
                if (cost >= threshold) break;
            }
            if (cost < threshold) return -1;
            if constexpr (Trace) stats[2] += int(through == pixels);
            pairs += through;
        }
    }
    return pairs;
}

}  // namespace

#define ENTRY_POINT(name) \
extern "C" int64_t check_final_##name(const uint8_t* a, const uint8_t* b, int n, const int64_t* p, \
                                      const int64_t* u, const int64_t* v, int mode) { \
    return verify<Schedule::name, false>(a, b, n, p, u, v, mode); \
} \
extern "C" int64_t trace_final_##name(const uint8_t* a, const uint8_t* b, int n, const int64_t* p, \
                                      const int64_t* u, const int64_t* v, int mode, int64_t* stats) { \
    return verify<Schedule::name, true>(a, b, n, p, u, v, mode, stats); \
}

ENTRY_POINT(fixed256)
ENTRY_POINT(fixed512)
ENTRY_POINT(group)
ENTRY_POINT(staged)

extern "C" int check_group_bound(const uint8_t* x, const uint8_t* y) {
    Projection px, py;
    project(x, px);
    project(y, py);
    return grouped_bound(px, py);
}
