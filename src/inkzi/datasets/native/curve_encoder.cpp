#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define INKZI_EXPORT __declspec(dllexport)
#else
#define INKZI_EXPORT __attribute__((visibility("default")))
#endif

struct Point {
    double x, y;
    Point operator+(Point p) const { return {x + p.x, y + p.y}; }
    Point operator-(Point p) const { return {x - p.x, y - p.y}; }
    Point operator*(double scale) const { return {x * scale, y * scale}; }
    double dot(Point p) const { return x * p.x + y * p.y; }
    double squared() const { return x * x + y * y; }
};

using Tokens = std::vector<int>;
constexpr double tolerance = .012;
constexpr int grid = 96;
constexpr int spans[] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96};
static Point shapes[96][9];
alignas(32) static float transposed[14][96], norms[96];
static std::unordered_map<uint64_t, int> moves, phrases;

uint64_t move_key(int x, int y) {
    return uint64_t(uint32_t(x)) << 32 | uint32_t(y);
}

extern "C" INKZI_EXPORT void init(const double* curves, const int* deltas, const int* words, int count) {
    moves.clear();
    phrases.clear();
    for (int shape = 0; shape < 96; ++shape) {
        for (int knot = 0; knot < 9; ++knot) {
            Point value = {curves[18 * shape + 2 * knot], curves[18 * shape + 2 * knot + 1]};
            shapes[shape][knot] = value;
            if (knot > 0 && knot < 8) {
                transposed[2 * knot - 2][shape] = value.x;
                transposed[2 * knot - 1][shape] = value.y;
            }
        }
        norms[shape] = 0;
        for (const auto& column : transposed) {
            norms[shape] += column[shape] * column[shape];
        }
    }
    for (int index = 0; index < 640; ++index) {
        moves[move_key(deltas[2 * index], deltas[2 * index + 1])] = 355 + index;
    }
    for (int index = 0; index < count; ++index) {
        uint64_t key = 1;
        for (int part = 0; part < 4 && words[4 * index + part] >= 0; ++part) {
            key = key * 1024 + words[4 * index + part];
        }
        phrases[key] = 995 + index;
    }
}

int integer_tokens(int value, int* output) {
    int zigzag = value < 0 ? -2 * value - 1 : 2 * value, count = 0;
    while (zigzag >= 128) {
        output[count++] = 131 + (zigzag & 127);
        zigzag >>= 7;
    }
    output[count++] = 3 + zigzag;
    return count;
}

struct Move {
    int count, cost, ids[12];
};

Move displacement(Point start, Point end) {
    int x = int(end.x - start.x), y = int(end.y - start.y);
    auto entry = moves.find(move_key(x, y));
    if (entry != moves.end()) {
        return {1, 1, {entry->second}};
    }
    Move result{};
    result.count = integer_tokens(x, result.ids);
    result.count += integer_tokens(y, result.ids + result.count);
    result.cost = result.count + 1;
    return result;
}

struct Edge {
    int start, shape;
    Move move;
};

bool encode_stroke(const std::vector<Point>& points, Point& position, Tokens& row) {
    int size = int(points.size());
    if (size == 0) {
        return false;
    }
    constexpr double unreachable = 1e90;
    std::vector<Point> quantized(size);
    std::vector<double> arc(size), costs(size, unreachable);
    std::vector<Edge> back(size);
    costs[0] = 0;
    for (int i = 0; i < size; ++i) {
        quantized[i] = {nearbyint(points[i].x * grid), nearbyint(points[i].y * grid)};
        if (i > 0) {
            arc[i] = arc[i - 1] + sqrt((points[i] - points[i - 1]).squared());
        }
    }

    row.push_back(1);
    auto first = displacement(position, quantized[0]);
    row.insert(row.end(), first.ids, first.ids + first.count);
    position = quantized.back();
    for (int start = 0; start < size; ++start) {
        for (int span : spans) {
            int end = start + span;
            if (end >= size) {
                break;
            }
            auto move = displacement(quantized[start], quantized[end]);
            double base = costs[start] + move.cost;
            if (base >= costs[end]) {
                continue;
            }
            Point origin = quantized[start] * (1. / grid);
            Point chord = (quantized[end] - quantized[start]) * (1. / grid);
            Point perpendicular = {-chord.y, chord.x};
            double length = arc[end] - arc[start], error = 0;
            for (int j = start; j <= end; ++j) {
                double t = (arc[j] - arc[start]) / length;
                error = std::max(error, (origin + chord * t - points[j]).squared());
                if (error > tolerance * tolerance) {
                    break;
                }
            }
            if (error <= tolerance * tolerance) {
                double cost = base + .0001 * sqrt(error) / tolerance;
                if (cost < costs[end]) {
                    costs[end] = cost;
                    back[end] = {start, -1, move};
                }
                continue;
            }
            if (base + 1 >= costs[end]) {
                continue;
            }

            Point residuals[9];
            float features[14];
            int next = start;
            double magnitude = std::max(1e-12, chord.squared());
            for (int knot = 0; knot <= 8; ++knot) {
                double t = knot / 8., distance = arc[start] + t * length;
                while (next + 1 < end && arc[next + 1] < distance) {
                    ++next;
                }
                Point raw = points[next] + (points[next + 1] - points[next])
                    * ((distance - arc[next]) / (arc[next + 1] - arc[next]));
                residuals[knot] = raw - origin - chord * t;
                if (knot > 0 && knot < 8) {
                    features[2 * knot - 2] = residuals[knot].dot(chord) / magnitude;
                    features[2 * knot - 1] = residuals[knot].dot(perpendicular) / magnitude;
                }
            }
            alignas(32) float scores[96] = {};
            for (int j = 0; j < 14; ++j) {
                for (int shape = 0; shape < 96; ++shape) {
                    scores[shape] += features[j] * transposed[j][shape];
                }
            }
            int best = 0;
            for (int shape = 0; shape < 96; ++shape) {
                scores[shape] = norms[shape] - 2 * scores[shape];
                if (scores[shape] < scores[best]) {
                    best = shape;
                }
            }
            Point correction[9];
            error = 0;
            for (int knot = 0; knot <= 8; ++knot) {
                correction[knot] = chord * shapes[best][knot].x + perpendicular * shapes[best][knot].y;
                error = std::max(error, (correction[knot] - residuals[knot]).squared());
            }
            if (error > tolerance * tolerance) {
                continue;
            }
            for (int j = start; j <= end; ++j) {
                double t = (arc[j] - arc[start]) / length;
                int knot = std::min(7, int(8 * t));
                Point adjustment = correction[knot] + (correction[knot + 1] - correction[knot]) * (8 * t - knot);
                error = std::max(error, (origin + chord * t + adjustment - points[j]).squared());
                if (error > tolerance * tolerance) {
                    break;
                }
            }
            if (error <= tolerance * tolerance) {
                double cost = base + 1 + .0001 * sqrt(error) / tolerance;
                if (cost < costs[end]) {
                    costs[end] = cost;
                    back[end] = {start, 259 + best, move};
                }
            }
        }
    }

    if (costs.back() == unreachable) {
        return false;
    }
    auto offset = row.size();
    for (int end = size - 1; end > 0;) {
        const auto& edge = back[end];
        for (int j = edge.move.count - 1; j >= 0; --j) {
            row.push_back(edge.move.ids[j]);
        }
        if (edge.shape >= 0) {
            row.push_back(edge.shape);
        }
        end = edge.start;
    }
    std::reverse(row.begin() + offset, row.end());
    return true;
}

extern "C" INKZI_EXPORT int encode(int rows, const double* xy, const int* row_strokes, const int* stroke_points,
                                 const int* offsets, uint16_t* output, int* lengths, int threads) {
    int fail = 0;
    #pragma omp parallel for schedule(dynamic,16) num_threads(threads) reduction(|:fail)
    for (int row = 0; row < rows; ++row) {
        Tokens tokens;
        Point position{0, 0};
        bool valid = true;
        for (int stroke = row_strokes[row]; stroke < row_strokes[row + 1]; ++stroke) {
            std::vector<Point> points;
            for (int j = stroke_points[stroke]; j < stroke_points[stroke + 1]; ++j) {
                Point point{xy[2 * j], xy[2 * j + 1]};
                if (points.empty() || (point - points.back()).squared() != 0) {
                    points.push_back(point);
                }
            }
            if (!encode_stroke(points, position, tokens)) {
                valid = false;
                break;
            }
        }
        if (!valid || tokens.empty()) {
            fail = 1;
            continue;
        }
        tokens.push_back(0);
        int size = int(tokens.size());
        std::vector<int> costs(size + 1), jumps(size), words(size);
        for (int i = size - 1; i >= 0; --i) {
            costs[i] = costs[i + 1] + 1;
            jumps[i] = 1;
            words[i] = tokens[i];
            uint64_t key = 1024 + tokens[i];
            for (int width = 2; width <= 4 && i + width <= size; ++width) {
                key = key * 1024 + tokens[i + width - 1];
                if (costs[i + width] + 1 >= costs[i]) {
                    continue;
                }
                auto word = phrases.find(key);
                if (word != phrases.end()) {
                    costs[i] = costs[i + width] + 1;
                    jumps[i] = width;
                    words[i] = word->second;
                }
            }
        }
        lengths[row] = costs[0];
        if (costs[0] > offsets[row + 1] - offsets[row]) {
            fail = 1;
            continue;
        }
        for (int i = 0, j = offsets[row]; i < size; i += jumps[i]) {
            output[j++] = words[i];
        }
    }
    return fail;
}
