#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void integer_costs(const uint8_t* a, const uint8_t* b, int n,
                              int32_t* prefixes, int64_t* costs) {
    constexpr int pixels = 4096;
    constexpr int step = 64;
    constexpr int blocks = pixels / step;
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            const auto edge = int64_t(row) * n + col;
            const auto* x = a + int64_t(row) * pixels;
            const auto* y = b + int64_t(col) * pixels;
            int32_t total = 0;
            for (int block = 0; block < blocks; ++block) {
                int32_t subtotal = 0;
                for (int k = 0; k < step; ++k) {
                    const int offset = block * step + k;
                    const int32_t difference = int32_t(x[offset]) - int32_t(y[offset]);
                    subtotal += difference * difference;
                }
                total += subtotal;
                if (prefixes != nullptr) {
                    prefixes[edge * blocks + block] = total;
                }
            }
            costs[edge] = total;
        }
    }
}

// Shortest augmenting paths on the integer cost matrix, with primal and dual output.
extern "C" void integer_assignment(const int64_t* costs, int n, int64_t* assignment,
                                   int64_t* row_potentials, int64_t* col_potentials) {
    constexpr int64_t infinity = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int> owner(n + 1), predecessor(n + 1);
    std::vector<int64_t> u(n + 1), v(n + 1), distance(n + 1);
    std::vector<bool> used(n + 1);

    for (int insertion = 1; insertion <= n; ++insertion) {
        owner[0] = insertion;
        std::fill(distance.begin(), distance.end(), infinity);
        std::fill(used.begin(), used.end(), false);
        int col = 0;
        do {
            used[col] = true;
            const int row = owner[col];
            int next_col = 0;
            int64_t increment = infinity;
            for (int j = 1; j <= n; ++j) {
                if (used[j]) continue;
                const int64_t reduced = costs[int64_t(row - 1) * n + j - 1] - u[row] - v[j];
                if (reduced < distance[j]) {
                    distance[j] = reduced;
                    predecessor[j] = col;
                }
                if (distance[j] < increment) {
                    increment = distance[j];
                    next_col = j;
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[owner[j]] += increment;
                    v[j] -= increment;
                } else {
                    distance[j] -= increment;
                }
            }
            col = next_col;
        } while (owner[col] != 0);

        do {
            const int parent = predecessor[col];
            owner[col] = owner[parent];
            col = parent;
        } while (col != 0);
    }
    for (int col = 1; col <= n; ++col) {
        assignment[owner[col] - 1] = col - 1;
        col_potentials[col - 1] = v[col];
    }
    std::copy(u.begin() + 1, u.end(), row_potentials);
}
