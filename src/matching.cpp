/* C++ Matrix Market CSC reader, Duff-Koster MC64 weighted matching + dual scaling,
 * and iterative Tarjan SCC Block Triangular Form (BTF). */
#include "bbdlu_csc.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

/* ---------- Fast Matrix Market coordinate reader ---------- */

static inline bool is_space_byte(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

static inline const char *skip_ws(const char *p, const char *end) {
    while (p < end && is_space_byte(*p))
        ++p;
    return p;
}

static inline const char *skip_line(const char *p, const char *end) {
    while (p < end && *p != '\n')
        ++p;
    if (p < end)
        ++p;
    return p;
}

static bool parse_int(const char *&p, const char *end, int &out) {
    p = skip_ws(p, end);
    if (p >= end)
        return false;
    bool neg = false;
    if (*p == '-') {
        neg = true;
        ++p;
    } else if (*p == '+') {
        ++p;
    }
    if (p >= end || *p < '0' || *p > '9')
        return false;
    long long val = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        val = val * 10 + (*p - '0');
        if (val > 2147483648LL)
            return false;
        ++p;
    }
    if (neg)
        val = -val;
    if (val < std::numeric_limits<int>::min() || val > std::numeric_limits<int>::max())
        return false;
    out = static_cast<int>(val);
    return true;
}

static bool parse_double(const char *&p, const char *end, double &out) {
    p = skip_ws(p, end);
    if (p >= end)
        return false;
    char *next = nullptr;
    double val = std::strtod(p, &next);
    if (next == p || next > end || !std::isfinite(val))
        return false;
    p = next;
    out = val;
    return true;
}

static std::string to_lower_token(const char *&p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r'))
        ++p;
    std::string tok;
    while (p < end && !is_space_byte(*p)) {
        tok.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        ++p;
    }
    return tok;
}

/* ---------- Duff-Koster MC64 maximum-product weighted matching ---------- */

struct CsrView {
    unsigned n;
    unsigned nnz;
    const unsigned *row_ptr;
    const unsigned *col_indices;
    const double *values;
};

struct Assignment {
    std::vector<int> row_edge;
    std::vector<int> column_row;
    std::vector<double> row_dual;
    std::vector<double> column_dual;

    explicit Assignment(unsigned n)
        : row_edge(n, -1), column_row(n, -1), row_dual(n, 0.0),
          column_dual(n, std::numeric_limits<double>::infinity()) {}
};

class ColumnHeap {
    std::vector<unsigned> columns, position;
    const double *distance;

    bool before(unsigned a, unsigned b) const { return distance[a] < distance[b]; }
    void exchange(unsigned a, unsigned b) {
        std::swap(columns[a], columns[b]);
        position[columns[a]] = a;
        position[columns[b]] = b;
    }
    void up(unsigned index) {
        while (index && before(columns[index], columns[(index - 1) / 2])) {
            exchange(index, (index - 1) / 2);
            index = (index - 1) / 2;
        }
    }
    void down(unsigned index) {
        while (static_cast<size_t>(index) * 2 + 1 < columns.size()) {
            unsigned child = index * 2 + 1;
            if (child + 1 < columns.size() && before(columns[child + 1], columns[child]))
                ++child;
            if (!before(columns[child], columns[index]))
                break;
            exchange(index, child);
            index = child;
        }
    }

  public:
    ColumnHeap(unsigned n, const double *d) : position(n, n), distance(d) {
        columns.reserve(128);
    }
    bool empty() const { return columns.empty(); }
    unsigned top() const { return columns.front(); }
    void clear() {
        for (unsigned col : columns)
            position[col] = static_cast<unsigned>(position.size());
        columns.clear();
    }
    void decrease(unsigned col) {
        unsigned index = position[col];
        if (index == position.size()) {
            index = static_cast<unsigned>(columns.size());
            columns.push_back(col);
            position[col] = index;
        }
        up(index);
    }
    void erase(unsigned col) {
        const unsigned index = position[col];
        if (index == position.size())
            return;
        const unsigned last = columns.back();
        columns.pop_back();
        position[col] = static_cast<unsigned>(position.size());
        if (index < columns.size()) {
            columns[index] = last;
            position[last] = index;
            if (index && before(last, columns[(index - 1) / 2]))
                up(index);
            else
                down(index);
        }
    }
    unsigned pop() {
        unsigned result = top();
        erase(result);
        return result;
    }
};

static bool weighted_assignment(CsrView a, const double *cost, Assignment &result) {
    const unsigned n = a.n;
    auto &row_edge = result.row_edge;
    auto &column_row = result.column_row;
    auto &row_dual = result.row_dual;
    auto &column_dual = result.column_dual;

    std::vector<unsigned> cheapest_row(n, n);
    std::vector<unsigned> cheapest_edge(n, 0);

    /* 1. Feasible column reduction with diagonal tie preference, then greedy tight matching. */
    for (unsigned row = 0; row < n; ++row) {
        for (unsigned q = a.row_ptr[row]; q < a.row_ptr[row + 1]; ++q) {
            const unsigned col = a.col_indices[q];
            if (!std::isfinite(cost[q]))
                continue;
            if (cost[q] < column_dual[col] ||
                (cost[q] == column_dual[col] && cheapest_row[col] != col)) {
                column_dual[col] = cost[q];
                cheapest_row[col] = row;
                cheapest_edge[col] = q;
            }
        }
    }
    unsigned matched = 0;
    for (unsigned col = 0; col < n; ++col) {
        const unsigned row = cheapest_row[col];
        if (row == n)
            return false;
        if (row_edge[row] < 0) {
            row_edge[row] = static_cast<int>(cheapest_edge[col]);
            column_row[col] = static_cast<int>(row);
            ++matched;
        }
    }
    if (matched == n) {
        for (unsigned row = 0; row < n; ++row) {
            const unsigned edge = static_cast<unsigned>(row_edge[row]);
            row_dual[row] = cost[edge] - column_dual[a.col_indices[edge]];
        }
        return true;
    }
    std::vector<unsigned>().swap(cheapest_row);
    std::vector<unsigned>().swap(cheapest_edge);

    /* 2. Resolve direct and two-edge tight paths before shortest-path search. */
    std::vector<unsigned> cursor(a.row_ptr, a.row_ptr + n);
    std::vector<unsigned> unmatched;
    unmatched.reserve(n - matched);
    for (unsigned root = 0; root < n; ++root) {
        if (row_edge[root] >= 0)
            continue;
        double minimum = std::numeric_limits<double>::infinity();
        int free_column = -1;
        unsigned free_edge = 0;
        for (unsigned q = a.row_ptr[root]; q < a.row_ptr[root + 1]; ++q) {
            if (!std::isfinite(cost[q]))
                continue;
            const unsigned col = a.col_indices[q];
            const double value = cost[q] - column_dual[col];
            if (value < minimum) {
                minimum = value;
                free_column = column_row[col] < 0 ? static_cast<int>(col) : -1;
                free_edge = q;
            } else if (value == minimum && free_column < 0 && column_row[col] < 0) {
                free_column = static_cast<int>(col);
                free_edge = q;
            }
        }
        if (!std::isfinite(minimum))
            return false;
        row_dual[root] = minimum;
        if (free_column >= 0) {
            row_edge[root] = static_cast<int>(free_edge);
            column_row[static_cast<unsigned>(free_column)] = static_cast<int>(root);
            cursor[root] = free_edge + 1;
            continue;
        }
        bool relocated = false;
        for (unsigned q = a.row_ptr[root]; q < a.row_ptr[root + 1] && !relocated; ++q) {
            const unsigned col = a.col_indices[q];
            if (!std::isfinite(cost[q]) || cost[q] - column_dual[col] != minimum)
                continue;
            const unsigned mate = static_cast<unsigned>(column_row[col]);
            unsigned &next = cursor[mate];
            for (; next < a.row_ptr[mate + 1]; ++next) {
                const unsigned target = a.col_indices[next];
                if (column_row[target] >= 0 || !std::isfinite(cost[next]) ||
                    cost[next] - column_dual[target] != row_dual[mate])
                    continue;
                row_edge[mate] = static_cast<int>(next);
                column_row[target] = static_cast<int>(mate);
                row_edge[root] = static_cast<int>(q);
                column_row[col] = static_cast<int>(root);
                cursor[root] = q + 1;
                relocated = true;
                ++next;
                break;
            }
        }
        if (!relocated)
            unmatched.push_back(root);
    }

    /* 3. Complete matching with Dijkstra shortest augmenting paths. */
    if (!unmatched.empty()) {
        std::vector<double> distance(n);
        std::vector<unsigned> parent(n);
        std::vector<unsigned> seen(n, 0), settled(n, 0);
        std::vector<unsigned> visited, initial, ready;
        ColumnHeap heap(n, distance.data());
        std::copy(a.row_ptr, a.row_ptr + n, cursor.begin());
        visited.reserve(128);
        initial.reserve(128);
        ready.reserve(128);

        for (unsigned root : unmatched) {
            const unsigned generation = root + 1;
            heap.clear();
            visited.clear();
            initial.clear();
            ready.clear();
            unsigned endpoint = n;
            double length = std::numeric_limits<double>::infinity();
            double frontier = std::numeric_limits<double>::infinity();

            for (unsigned edge = a.row_ptr[root]; edge < a.row_ptr[root + 1]; ++edge) {
                if (!std::isfinite(cost[edge]))
                    continue;
                const unsigned col = a.col_indices[edge];
                const double value = cost[edge] - column_dual[col];
                if (value >= length)
                    continue;
                parent[col] = root;
                if (column_row[col] < 0) {
                    endpoint = col;
                    length = value;
                    continue;
                }
                seen[col] = generation;
                distance[col] = value;
                initial.push_back(col);
                frontier = std::min(frontier, value);
            }
            for (unsigned col : initial) {
                if (distance[col] < length) {
                    if (distance[col] <= frontier)
                        ready.push_back(col);
                    else
                        heap.decrease(col);
                }
            }
            size_t head = 0;
            while (head < ready.size() || !heap.empty()) {
                if (head == ready.size()) {
                    frontier = distance[heap.top()];
                    if (frontier >= length)
                        break;
                    do {
                        ready.push_back(heap.pop());
                    } while (!heap.empty() && distance[heap.top()] <= frontier);
                }
                const unsigned col = ready[head++];
                if (settled[col] == generation)
                    continue;
                const double base = distance[col];
                if (base >= length)
                    break;
                settled[col] = generation;
                visited.push_back(col);
                const unsigned row = static_cast<unsigned>(column_row[col]);
                const double offset = (base - cost[static_cast<unsigned>(row_edge[row])]) + column_dual[col];

                if (a.row_ptr[row + 1] - a.row_ptr[row] >= 64) {
                    unsigned &first_free = cursor[row];
                    while (first_free < a.row_ptr[row + 1] &&
                           column_row[a.col_indices[first_free]] >= 0)
                        ++first_free;
                    for (unsigned edge = first_free; edge < a.row_ptr[row + 1]; ++edge) {
                        const unsigned target = a.col_indices[edge];
                        if (column_row[target] >= 0)
                            continue;
                        const double next = std::max(base, (offset + cost[edge]) - column_dual[target]);
                        if (next >= length)
                            continue;
                        endpoint = target;
                        length = next;
                        parent[target] = row;
                        if (length == base)
                            break;
                    }
                    if (length == base)
                        continue;
                }
                for (unsigned edge = a.row_ptr[row]; edge < a.row_ptr[row + 1]; ++edge) {
                    const unsigned target = a.col_indices[edge];
                    const double next = std::max(base, (offset + cost[edge]) - column_dual[target]);
                    if (next >= length || settled[target] == generation)
                        continue;
                    if (column_row[target] < 0) {
                        endpoint = target;
                        length = next;
                        parent[target] = row;
                        if (length == base)
                            break;
                        continue;
                    }
                    if (seen[target] == generation && distance[target] <= next)
                        continue;
                    seen[target] = generation;
                    distance[target] = next;
                    parent[target] = row;
                    if (next <= frontier) {
                        heap.erase(target);
                        ready.push_back(target);
                    } else {
                        heap.decrease(target);
                    }
                }
            }
            if (endpoint == n)
                return false;
            for (unsigned col : visited)
                column_dual[col] += distance[col] - length;
            int col = static_cast<int>(endpoint);
            while (col >= 0) {
                const unsigned row = parent[static_cast<unsigned>(col)];
                const int previous = row_edge[row] < 0 ? -1 : static_cast<int>(a.col_indices[row_edge[row]]);
                const unsigned *begin = a.col_indices + a.row_ptr[row];
                const unsigned *end = a.col_indices + a.row_ptr[row + 1];
                row_edge[row] = static_cast<int>(
                    std::lower_bound(begin, end, static_cast<unsigned>(col)) - a.col_indices);
                column_row[static_cast<unsigned>(col)] = static_cast<int>(row);
                col = previous;
            }
        }
    }

    /* 4. Recover exact row duals from matched edges. */
    for (unsigned row = 0; row < n; ++row) {
        if (row_edge[row] < 0)
            return false;
        const unsigned edge = static_cast<unsigned>(row_edge[row]);
        row_dual[row] = cost[edge] - column_dual[a.col_indices[edge]];
    }
    return true;
}

/* Rebalance per-component dual gauges into symmetric safe exponent range [-600, +600]
 * so both exp(log) and exp(-log) stay finite normal doubles without overflow or underflow. */
static bool balance_scale_logs(CsrView a, Assignment &assignment, const double *row_log_max) {
    const unsigned n = a.n;
    std::vector<unsigned> parent(n);
    std::vector<unsigned char> rank(n, 0);
    for (unsigned i = 0; i < n; ++i)
        parent[i] = i;
    auto find = [&](unsigned i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (unsigned row = 0; row < n; ++row) {
        for (unsigned q = a.row_ptr[row]; q < a.row_ptr[row + 1]; ++q) {
            if (a.values[q] != 0.0) {
                unsigned x = find(row);
                unsigned y = find(static_cast<unsigned>(assignment.column_row[a.col_indices[q]]));
                if (x == y)
                    continue;
                if (rank[x] < rank[y])
                    std::swap(x, y);
                parent[y] = x;
                if (rank[x] == rank[y])
                    ++rank[x];
            }
        }
    }
    const double low = -600.0;
    const double high = 600.0;
    std::vector<double> lower(n, -std::numeric_limits<double>::infinity());
    std::vector<double> upper(n, std::numeric_limits<double>::infinity());
    std::vector<double> positive(n, -std::numeric_limits<double>::infinity());
    std::vector<double> negative(n, -std::numeric_limits<double>::infinity());

    for (unsigned row = 0; row < n; ++row) {
        double &value = assignment.row_dual[row];
        value -= row_log_max[row];
        if (!std::isfinite(value))
            return false;
        const unsigned root = find(row);
        lower[root] = std::max(lower[root], value - high);
        upper[root] = std::min(upper[root], value - low);
        positive[root] = std::max(positive[root], value);
        negative[root] = std::max(negative[root], -value);
    }
    for (unsigned col = 0; col < n; ++col) {
        const double value = assignment.column_dual[col];
        if (!std::isfinite(value))
            return false;
        const unsigned root = find(static_cast<unsigned>(assignment.column_row[col]));
        lower[root] = std::max(lower[root], low - value);
        upper[root] = std::min(upper[root], high - value);
        positive[root] = std::max(positive[root], -value);
        negative[root] = std::max(negative[root], value);
    }
    for (unsigned i = 0; i < n; ++i) {
        if (parent[i] == i) {
            if (lower[i] > upper[i])
                return false;
            const double center = (positive[i] - negative[i]) * 0.5;
            lower[i] = std::max(lower[i], std::min(center, upper[i]));
        }
    }
    for (unsigned i = 0; i < n; ++i) {
        assignment.row_dual[i] -= lower[find(i)];
        assignment.column_dual[i] += lower[find(static_cast<unsigned>(assignment.column_row[i]))];
    }
    return true;
}

static inline double pow2_scale_from_log(double neg_log) {
    /* Round exp(neg_log) to the nearest exact power of 2 (pure IEEE-754 exponent shift,
     * zero mantissa rounding loss during A / scale, b / scale, x / scale). */
    constexpr double inv_ln2 = 1.442695040888963407359924681001892137;
    int exp2 = static_cast<int>(std::llround(neg_log * inv_ln2));
    if (exp2 < -900)
        exp2 = -900;
    else if (exp2 > 900)
        exp2 = 900;
    return std::ldexp(1.0, exp2);
}

static inline double nearest_pow2(double value) {
    if (!(value > 0.0) || !std::isfinite(value))
        return 1.0;
    int exp2 = 0;
    double frac = std::frexp(value, &exp2);
    if (frac >= 0.7071067811865475)
        return std::ldexp(1.0, exp2);
    return std::ldexp(1.0, exp2 - 1);
}

static void ruiz_equilibrate(int n, const int *p, const int *rows, const double *values,
                             double *row_scale, double *col_scale, int sweeps) {
    for (int i = 0; i < n; ++i) {
        row_scale[i] = 1.0;
        col_scale[i] = 1.0;
    }
    std::vector<double> rmax(static_cast<size_t>(n));
    for (int iter = 0; iter < sweeps; ++iter) {
        std::fill(rmax.begin(), rmax.end(), 0.0);
        for (int col = 0; col < n; ++col) {
            double cs = col_scale[col];
            double cmax = 0.0;
            for (int k = p[col]; k < p[col + 1]; ++k) {
                int r = rows[k];
                double v = std::fabs(values[k]) / (row_scale[r] * cs);
                if (v > rmax[static_cast<size_t>(r)])
                    rmax[static_cast<size_t>(r)] = v;
                if (v > cmax)
                    cmax = v;
            }
            if (cmax > 0.0 && std::isfinite(cmax))
                col_scale[col] *= std::sqrt(cmax);
        }
        for (int row = 0; row < n; ++row) {
            double v = rmax[static_cast<size_t>(row)];
            if (v > 0.0 && std::isfinite(v))
                row_scale[row] *= std::sqrt(v);
        }
    }
    for (int i = 0; i < n; ++i) {
        row_scale[i] = nearest_pow2(row_scale[i]);
        col_scale[i] = nearest_pow2(col_scale[i]);
    }
}

} // namespace

extern "C" {

int bbd_mtx_read(const char *path, BbdCsc *matrix) {
    if (!path || !matrix)
        return -1;
    *matrix = BbdCsc{0, 0, nullptr, nullptr, nullptr, nullptr};

    FILE *fp = std::fopen(path, "rb");
    if (!fp)
        return -1;
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return -1;
    }
    long file_size = std::ftell(fp);
    if (file_size <= 0) {
        std::fclose(fp);
        return -1;
    }
    std::rewind(fp);

    std::vector<char> buf(static_cast<size_t>(file_size) + 1);
    if (std::fread(buf.data(), 1, static_cast<size_t>(file_size), fp) !=
        static_cast<size_t>(file_size)) {
        std::fclose(fp);
        return -1;
    }
    std::fclose(fp);
    buf[static_cast<size_t>(file_size)] = '\0';

    const char *p = buf.data();
    const char *end = buf.data() + file_size;
    const char *line_end = p;
    while (line_end < end && *line_end != '\n')
        ++line_end;

    std::string t0 = to_lower_token(p, line_end);
    std::string t1 = to_lower_token(p, line_end);
    std::string t2 = to_lower_token(p, line_end);
    std::string field = to_lower_token(p, line_end);
    std::string symmetry = to_lower_token(p, line_end);
    if (t0 != "%%matrixmarket" || t1 != "matrix" || t2 != "coordinate")
        return -1;
    bool is_pattern = (field == "pattern");
    bool is_real = (field == "real" || field == "integer");
    if (!is_pattern && !is_real)
        return -1;
    int sym_mode = 0; /* 0 = general, 1 = symmetric, -1 = skew-symmetric */
    if (symmetry == "general")
        sym_mode = 0;
    else if (symmetry == "symmetric")
        sym_mode = 1;
    else if (symmetry == "skew-symmetric")
        sym_mode = -1;
    else
        return -1;

    p = (line_end < end) ? line_end + 1 : end;
    while (p < end) {
        const char *ws = p;
        while (ws < end && (*ws == ' ' || *ws == '\t' || *ws == '\r'))
            ++ws;
        if (ws < end && (*ws == '%' || *ws == '\n')) {
            p = skip_line(ws, end);
            continue;
        }
        p = ws;
        break;
    }

    int nrows = 0, ncols = 0, expected = 0;
    if (!parse_int(p, end, nrows) || !parse_int(p, end, ncols) || !parse_int(p, end, expected))
        return -1;
    if (nrows < 1 || nrows != ncols || expected < 0)
        return -1;
    const int n = nrows;

    std::vector<int> coo_r, coo_c;
    std::vector<double> coo_v;
    const size_t reserve_est =
        static_cast<size_t>(expected) * (sym_mode == 0 ? 1u : 2u);
    coo_r.reserve(reserve_est);
    coo_c.reserve(reserve_est);
    coo_v.reserve(reserve_est);

    std::vector<int> col_count(static_cast<size_t>(n) + 1, 0);

    int seen = 0;
    while (seen < expected) {
        p = skip_ws(p, end);
        if (p >= end)
            return -1;
        if (*p == '%') {
            p = skip_line(p, end);
            continue;
        }
        int r1 = 0, c1 = 0;
        double v = 1.0;
        if (!parse_int(p, end, r1) || !parse_int(p, end, c1))
            return -1;
        if (!is_pattern && !parse_double(p, end, v))
            return -1;
        int r = r1 - 1, c = c1 - 1;
        if (r < 0 || r >= n || c < 0 || c >= n || !std::isfinite(v))
            return -1;
        if (r == c && sym_mode == -1 && v != 0.0)
            return -1;
        coo_r.push_back(r);
        coo_c.push_back(c);
        coo_v.push_back(v);
        ++col_count[static_cast<size_t>(c) + 1];
        if (r != c && sym_mode != 0) {
            coo_r.push_back(c);
            coo_c.push_back(r);
            coo_v.push_back(sym_mode > 0 ? v : -v);
            ++col_count[static_cast<size_t>(r) + 1];
        }
        ++seen;
    }
    /* Ensure no trailing non-comment data. */
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end)
            break;
        if (*p == '%') {
            p = skip_line(p, end);
            continue;
        }
        return -1;
    }
    std::vector<char>().swap(buf);

    const size_t raw_nnz = coo_r.size();
    if (raw_nnz > static_cast<size_t>(std::numeric_limits<int>::max()))
        return -1;

    for (int c = 0; c < n; ++c)
        col_count[static_cast<size_t>(c) + 1] += col_count[static_cast<size_t>(c)];

    std::vector<int> cursor(col_count.begin(), col_count.begin() + n);
    std::vector<int> tmp_r(raw_nnz);
    std::vector<double> tmp_v(raw_nnz);
    for (size_t k = 0; k < raw_nnz; ++k) {
        int pos = cursor[static_cast<size_t>(coo_c[k])]++;
        tmp_r[static_cast<size_t>(pos)] = coo_r[k];
        tmp_v[static_cast<size_t>(pos)] = coo_v[k];
    }
    std::vector<int>().swap(coo_r);
    std::vector<int>().swap(coo_c);
    std::vector<double>().swap(coo_v);

    /* Sort rows within each column, merge duplicates, drop exact zeros. */
    std::vector<int> csc_p(static_cast<size_t>(n) + 1, 0);
    std::vector<int> csc_i;
    std::vector<double> csc_a;
    csc_i.reserve(raw_nnz);
    csc_a.reserve(raw_nnz);
    std::vector<std::pair<int, double>> col_buf;

    for (int c = 0; c < n; ++c) {
        int begin = col_count[static_cast<size_t>(c)];
        int stop = col_count[static_cast<size_t>(c) + 1];
        int len = stop - begin;
        if (len > 1) {
            bool strictly_sorted = true;
            for (int k = begin + 1; k < stop; ++k) {
                if (tmp_r[static_cast<size_t>(k)] <= tmp_r[static_cast<size_t>(k - 1)]) {
                    strictly_sorted = false;
                    break;
                }
            }
            if (strictly_sorted) {
                for (int k = begin; k < stop; ++k) {
                    if (tmp_v[static_cast<size_t>(k)] != 0.0) {
                        csc_i.push_back(tmp_r[static_cast<size_t>(k)]);
                        csc_a.push_back(tmp_v[static_cast<size_t>(k)]);
                    }
                }
            } else {
                col_buf.resize(static_cast<size_t>(len));
                for (int k = 0; k < len; ++k) {
                    col_buf[static_cast<size_t>(k)] = {
                        tmp_r[static_cast<size_t>(begin + k)],
                        tmp_v[static_cast<size_t>(begin + k)]};
                }
                std::sort(col_buf.begin(), col_buf.end(),
                          [](const std::pair<int, double> &a, const std::pair<int, double> &b) {
                              return a.first < b.first;
                          });
                int idx = 0;
                while (idx < len) {
                    int row = col_buf[static_cast<size_t>(idx)].first;
                    double sum = col_buf[static_cast<size_t>(idx)].second;
                    ++idx;
                    while (idx < len && col_buf[static_cast<size_t>(idx)].first == row) {
                        sum += col_buf[static_cast<size_t>(idx)].second;
                        ++idx;
                    }
                    if (!std::isfinite(sum))
                        return -1;
                    if (sum != 0.0) {
                        csc_i.push_back(row);
                        csc_a.push_back(sum);
                    }
                }
            }
        } else if (len == 1) {
            if (tmp_v[static_cast<size_t>(begin)] != 0.0) {
                csc_i.push_back(tmp_r[static_cast<size_t>(begin)]);
                csc_a.push_back(tmp_v[static_cast<size_t>(begin)]);
            }
        }
        csc_p[static_cast<size_t>(c) + 1] = static_cast<int>(csc_i.size());
    }

    const int final_nnz = static_cast<int>(csc_i.size());
    matrix->p = static_cast<int *>(std::malloc((static_cast<size_t>(n) + 1) * sizeof(int)));
    matrix->i = static_cast<int *>(std::malloc((static_cast<size_t>(final_nnz) + 1) * sizeof(int)));
    matrix->a = static_cast<double *>(std::malloc((static_cast<size_t>(final_nnz) + 1) * sizeof(double)));
    matrix->b = static_cast<double *>(std::malloc(static_cast<size_t>(n) * sizeof(double)));
    if (!matrix->p || !matrix->i || !matrix->a || !matrix->b) {
        bbd_csc_free(matrix);
        return -1;
    }
    std::memcpy(matrix->p, csc_p.data(), (static_cast<size_t>(n) + 1) * sizeof(int));
    if (final_nnz > 0) {
        std::memcpy(matrix->i, csc_i.data(), static_cast<size_t>(final_nnz) * sizeof(int));
        std::memcpy(matrix->a, csc_a.data(), static_cast<size_t>(final_nnz) * sizeof(double));
    }

    /* Populate default exact RHS matching Python exact_problem():
     * x_exact[j] = 1.0 + (((j * 7) % 31) - 15) / 32.0. */
    std::vector<long double> rhs_acc(static_cast<size_t>(n), 0.0L);
    for (int c = 0; c < n; ++c) {
        const double xj = 1.0 + static_cast<double>(((static_cast<long long>(c) * 7LL) % 31LL) - 15LL) / 32.0;
        for (int k = matrix->p[c]; k < matrix->p[c + 1]; ++k)
            rhs_acc[static_cast<size_t>(matrix->i[k])] +=
                static_cast<long double>(matrix->a[k]) * static_cast<long double>(xj);
    }
    for (int r = 0; r < n; ++r)
        matrix->b[r] = static_cast<double>(rhs_acc[static_cast<size_t>(r)]);

    matrix->n = n;
    matrix->nnz = final_nnz;
    return 0;
}

int bbd_csc_mc64_match(int n, const int *p, const int *rows, const double *values,
                       double floor, double diag_tol, int force,
                       int *row_for_col, double *row_scale, double *col_scale,
                       int *moved_out, int *status_out) {
    if (n <= 0 || !p || !rows || !values || !row_for_col || !row_scale || !col_scale)
        return -1;
    const int nnz = p[n];
    if (nnz < n) {
        if (moved_out)
            *moved_out = 0;
        return -2;
    }

    std::vector<double> diag(static_cast<size_t>(n), 0.0);
    std::vector<double> rmax(static_cast<size_t>(n), 0.0);
    std::vector<double> cmax(static_cast<size_t>(n), 0.0);
    for (int col = 0; col < n; ++col) {
        double cm = 0.0;
        for (int k = p[col]; k < p[col + 1]; ++k) {
            int r = rows[k];
            double mag = std::fabs(values[k]);
            if (!std::isfinite(mag))
                return -1;
            if (mag > cm)
                cm = mag;
            if (mag > rmax[static_cast<size_t>(r)])
                rmax[static_cast<size_t>(r)] = mag;
            if (r == col)
                diag[static_cast<size_t>(col)] = mag;
        }
        cmax[static_cast<size_t>(col)] = cm;
    }

    bool all_strong_diag = !force;
    double min_row = std::numeric_limits<double>::infinity(), max_row = 0.0;
    double min_col = std::numeric_limits<double>::infinity(), max_col = 0.0;
    double max_rel_off = 0.0;
    for (int i = 0; i < n; ++i) {
        double rm = rmax[static_cast<size_t>(i)];
        double cm = cmax[static_cast<size_t>(i)];
        double d = diag[static_cast<size_t>(i)];
        if (rm == 0.0 || cm == 0.0) {
            if (moved_out)
                *moved_out = 0;
            return -2;
        }
        min_row = std::min(min_row, rm);
        max_row = std::max(max_row, rm);
        min_col = std::min(min_col, cm);
        max_col = std::max(max_col, cm);
        if (all_strong_diag) {
            if (d <= floor || d < diag_tol * rm || d < diag_tol * cm) {
                all_strong_diag = false;
            } else {
                double rel = std::max(rm / d, cm / d);
                if (rel > max_rel_off)
                    max_rel_off = rel;
            }
        }
    }

    if (all_strong_diag) {
        for (int i = 0; i < n; ++i)
            row_for_col[i] = i;
        if (moved_out)
            *moved_out = 0;
        bool ill_scaled = (max_row / min_row > 1e6) || (max_col / min_col > 1e6) || (max_rel_off > 1e3);
        if (!ill_scaled) {
            for (int i = 0; i < n; ++i) {
                row_scale[i] = 1.0;
                col_scale[i] = 1.0;
            }
            if (status_out)
                *status_out = 0;
            return 0;
        }
        ruiz_equilibrate(n, p, rows, values, row_scale, col_scale, 5);
        if (status_out)
            *status_out = 1;
        return 0;
    }

    /* Transpose CSC -> CSR for Duff-Koster MC64. */
    std::vector<unsigned> csr_ptr(static_cast<size_t>(n) + 1, 0);
    for (int k = 0; k < nnz; ++k)
        ++csr_ptr[static_cast<size_t>(rows[k]) + 1];
    for (int r = 0; r < n; ++r)
        csr_ptr[static_cast<size_t>(r) + 1] += csr_ptr[static_cast<size_t>(r)];
    std::vector<unsigned> csr_cursor(csr_ptr.begin(), csr_ptr.begin() + n);
    std::vector<unsigned> csr_col(static_cast<size_t>(nnz));
    std::vector<double> csr_val(static_cast<size_t>(nnz));
    for (int col = 0; col < n; ++col) {
        for (int k = p[col]; k < p[col + 1]; ++k) {
            unsigned at = csr_cursor[static_cast<size_t>(rows[k])]++;
            csr_col[at] = static_cast<unsigned>(col);
            csr_val[at] = values[k];
        }
    }
    std::vector<unsigned>().swap(csr_cursor);

    std::vector<double> cost(static_cast<size_t>(nnz));
    std::vector<double> row_log_max(static_cast<size_t>(n));
    for (int row = 0; row < n; ++row) {
        double rm = rmax[static_cast<size_t>(row)];
        double lmax = std::log(rm);
        row_log_max[static_cast<size_t>(row)] = lmax;
        for (unsigned q = csr_ptr[static_cast<size_t>(row)];
             q < csr_ptr[static_cast<size_t>(row) + 1]; ++q) {
            double v = std::fabs(csr_val[q]);
            cost[q] = v > 0.0 ? (lmax - std::log(v)) : std::numeric_limits<double>::infinity();
        }
    }

    CsrView view{static_cast<unsigned>(n), static_cast<unsigned>(nnz),
                 csr_ptr.data(), csr_col.data(), csr_val.data()};
    Assignment assignment(static_cast<unsigned>(n));
    if (!weighted_assignment(view, cost.data(), assignment)) {
        int matched = 0;
        for (int col = 0; col < n; ++col)
            if (assignment.column_row[static_cast<size_t>(col)] >= 0)
                ++matched;
        if (moved_out)
            *moved_out = matched;
        return -2;
    }

    /* Check exponent bounds for symmetric safe inversion: scale = exp(-dual). */
    const double safe_limit = 600.0;
    bool needs_balance = false;
    for (int i = 0; i < n; ++i) {
        double rlog = assignment.row_dual[static_cast<size_t>(i)] - row_log_max[static_cast<size_t>(i)];
        double clog = assignment.column_dual[static_cast<size_t>(i)];
        if (!std::isfinite(rlog) || !std::isfinite(clog) ||
            std::fabs(rlog) > safe_limit || std::fabs(clog) > safe_limit) {
            needs_balance = true;
            break;
        }
    }

    if (needs_balance) {
        if (!balance_scale_logs(view, assignment, row_log_max.data()))
            return -1;
        for (int i = 0; i < n; ++i) {
            row_scale[i] = pow2_scale_from_log(-assignment.row_dual[static_cast<size_t>(i)]);
            col_scale[i] = pow2_scale_from_log(-assignment.column_dual[static_cast<size_t>(i)]);
            if (!std::isfinite(row_scale[i]) || row_scale[i] <= 0.0 ||
                !std::isfinite(col_scale[i]) || col_scale[i] <= 0.0)
                return -1;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            double rlog = assignment.row_dual[static_cast<size_t>(i)] - row_log_max[static_cast<size_t>(i)];
            double clog = assignment.column_dual[static_cast<size_t>(i)];
            row_scale[i] = pow2_scale_from_log(-rlog);
            col_scale[i] = pow2_scale_from_log(-clog);
            if (!std::isfinite(row_scale[i]) || row_scale[i] <= 0.0 ||
                !std::isfinite(col_scale[i]) || col_scale[i] <= 0.0)
                return -1;
        }
    }

    int moved = 0;
    for (int col = 0; col < n; ++col) {
        int r = assignment.column_row[static_cast<size_t>(col)];
        row_for_col[col] = r;
        if (r != col)
            ++moved;
    }
    if (moved_out)
        *moved_out = moved;
    if (status_out)
        *status_out = 2;
    return 0;
}

int bbd_csc_btf(int n, const int *p, const int *rows, const int *row_for_col,
                int *perm, int *block_ptr, int *num_blocks) {
    if (n <= 0 || !p || !rows || !perm || !block_ptr || !num_blocks)
        return -1;
    std::vector<int> row_to_pair;
    const int *r2p = nullptr;
    if (row_for_col) {
        row_to_pair.assign(static_cast<size_t>(n), -1);
        for (int col = 0; col < n; ++col) {
            int r = row_for_col[col];
            if (r < 0 || r >= n)
                return -1;
            row_to_pair[static_cast<size_t>(r)] = col;
        }
        r2p = row_to_pair.data();
    }

    std::vector<int> disc(static_cast<size_t>(n), -1);
    std::vector<int> low(static_cast<size_t>(n), 0);
    std::vector<unsigned char> on_stack(static_cast<size_t>(n), 0);
    std::vector<int> scc_stack;
    scc_stack.reserve(static_cast<size_t>(n));
    struct Frame {
        int v;
        int pos;
    };
    std::vector<Frame> dfs_stack;
    dfs_stack.reserve(1024);

    int timer = 0;
    int out = 0;
    int nblocks = 0;
    block_ptr[0] = 0;

    for (int start = 0; start < n; ++start) {
        if (disc[static_cast<size_t>(start)] != -1)
            continue;
        disc[static_cast<size_t>(start)] = low[static_cast<size_t>(start)] = timer++;
        scc_stack.push_back(start);
        on_stack[static_cast<size_t>(start)] = 1;
        dfs_stack.push_back({start, p[start]});

        while (!dfs_stack.empty()) {
            Frame &f = dfs_stack.back();
            int v = f.v;
            if (f.pos < p[v + 1]) {
                int orig_row = rows[f.pos++];
                int u = r2p ? r2p[orig_row] : orig_row;
                if (u == v)
                    continue;
                if (disc[static_cast<size_t>(u)] == -1) {
                    disc[static_cast<size_t>(u)] = low[static_cast<size_t>(u)] = timer++;
                    scc_stack.push_back(u);
                    on_stack[static_cast<size_t>(u)] = 1;
                    dfs_stack.push_back({u, p[u]});
                } else if (on_stack[static_cast<size_t>(u)]) {
                    if (disc[static_cast<size_t>(u)] < low[static_cast<size_t>(v)])
                        low[static_cast<size_t>(v)] = disc[static_cast<size_t>(u)];
                }
            } else {
                dfs_stack.pop_back();
                if (!dfs_stack.empty()) {
                    int parent = dfs_stack.back().v;
                    if (low[static_cast<size_t>(v)] < low[static_cast<size_t>(parent)])
                        low[static_cast<size_t>(parent)] = low[static_cast<size_t>(v)];
                }
                if (low[static_cast<size_t>(v)] == disc[static_cast<size_t>(v)]) {
                    int bstart = out;
                    while (true) {
                        int w = scc_stack.back();
                        scc_stack.pop_back();
                        on_stack[static_cast<size_t>(w)] = 0;
                        perm[out++] = w;
                        if (w == v)
                            break;
                    }
                    if (out - bstart > 1)
                        std::sort(perm + bstart, perm + out);
                    block_ptr[++nblocks] = out;
                }
            }
        }
    }
    *num_blocks = nblocks;
    return 0;
}

} // extern "C"
