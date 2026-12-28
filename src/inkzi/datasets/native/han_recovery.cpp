#ifdef _WIN32
#define INK_EXPORT __declspec(dllexport)
#else
#define INK_EXPORT
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

static void pixel(uint8_t *buf, int x, int y) {
    int k = (y / 2) * 128 + x / 2;
    buf[k >> 3] |= uint8_t(1u << (k & 7));
}

static void segment(uint8_t *buf, int x, int y, int u, int v) {
    int dx = std::abs(u - x), dy = -std::abs(v - y);
    int sx = x < u ? 1 : -1, sy = y < v ? 1 : -1, err = dx + dy;
    for (;;) {
        pixel(buf, x, y);
        if (x == u && y == v)
            break;
        int e = 2 * err;
        if (e >= dy) {
            err += dy;
            x += sx;
        }
        if (e <= dx) {
            err += dx;
            y += sy;
        }
    }
}

extern "C" INK_EXPORT void render(int n, const int64_t *offset, const uint8_t *points, uint8_t *images) {
#pragma omp parallel for num_threads(6)
    for (int i = 0; i < n; ++i) {
        auto buf = images + i * 2048;
        auto p = points + 3 * offset[i];
        for (int64_t k = offset[i]; k < offset[i + 1]; ++k, p += 3) {
            if (p[2] || k == offset[i])
                pixel(buf, p[0], p[1]);
            else
                segment(buf, p[-3], p[-2], p[0], p[1]);
        }
    }
}

constexpr int N = 256;
struct Point {
    float x, y;
};
float dist(Point a, Point b) {
    float x = a.x - b.x, y = a.y - b.y;
    return std::sqrt(x * x + y * y);
}
using Path = std::array<Point, N>;
Path sample(const uint8_t *p, int n, float &length) {
    std::vector<float> d(n);
    std::vector<Point> pts(n);
    for (int i = 0; i < n; i++, p += 3) {
        pts[i] = {p[0] * 0.5f, p[1] * 0.5f};
        if (i)
            d[i] = d[i - 1] + (p[2] ? 0 : dist(pts[i - 1], pts[i]));
    }
    length = d.back();
    Path result;
    int j = 1;
    result[0] = pts[0];
    result[N - 1] = pts.back();
    for (int i = 1; i < N - 1; ++i) {
        float s = length * i / (N - 1);
        while (j < n && d[j] < s)
            j++;
        if (j >= n || !length) {
            result[i] = pts[0];
            continue;
        }
        float t = (s - d[j - 1]) / (d[j] - d[j - 1]);
        result[i] = {pts[j - 1].x * (1 - t) + pts[j].x * t, pts[j - 1].y * (1 - t) + pts[j].y * t};
    }
    return result;
}

float dtw(const Path &a, const Path &b) {
    float dp[N + 1];
    std::fill(dp + 1, dp + N + 1, 1e9f);
    dp[0] = 0;
    for (Point p : a) {
        float prev = dp[0];
        dp[0] = 1e9f;
        for (int j = 1; j <= N; j++) {
            float v = dist(p, b[j - 1]) + std::min({prev, dp[j], dp[j - 1]});
            prev = dp[j];
            dp[j] = v;
        }
    }
    return dp[N] / N;
}
float coverage(const uint8_t *a, const uint8_t *b, int r) {
    int hit = 0, n = 0;
    for (int i = 0; i < 2048; ++i) {
        if (!a[i])
            continue;
        for (int bit = 0; bit < 8; ++bit)
            if (a[i] >> bit & 1) {
                ++n;
                int k = i * 8 + bit, x = k % 128, y = k / 128;
                bool ok = false;
                for (int j = std::max(0, y - r); !ok && j <= std::min(y + r, 127); ++j)
                    for (int l = std::max(0, x - r); l <= std::min(x + r, 127); ++l) {
                        int u = j * 128 + l;
                        if ((l - x) * (l - x) + (j - y) * (j - y) <= r * r && (b[u >> 3] >> (u & 7) & 1)) {
                            ok = true;
                            break;
                        }
                    }
                hit += ok;
            }
    }
    return float(hit) / n;
}
extern "C" INK_EXPORT void score(int n, const int64_t *ro, const uint8_t *ref, const int64_t *po,
                                 const uint8_t *pred, float *output) {
    std::vector<uint8_t> a(n * 2048), b(n * 2048);
    render(n, ro, ref, a.data());
    render(n, po, pred, b.data());
#pragma omp parallel for num_threads(6)
    for (int i = 0; i < n; i++) {
        float *m = output + 8 * i;
        auto x = a.data() + 2048 * i, y = b.data() + 2048 * i;
        auto r = sample(ref + ro[i] * 3, ro[i + 1] - ro[i], m[6]);
        auto p = sample(pred + po[i] * 3, po[i + 1] - po[i], m[7]);
        m[0] = coverage(x, y, 2);
        m[1] = coverage(y, x, 2);
        m[2] = dtw(r, p);
        m[3] = dist(r[0], p[0]);
        m[4] = dist(r.back(), p.back());
        m[5] = coverage(x, y, 1);
    }
}

constexpr int K = 32;

float visit(Point q, const uint8_t *s, int n) {
    Point prev = {0, 0};
    for (int i = 0; i < n; i++, s += 3) {
        Point p = {s[0] * 0.5f, s[1] * 0.5f};
        if (!i || s[2]) {
            if (dist(q, p) <= 2)
                return i;
        } else {
            float dx = p.x - prev.x, dy = p.y - prev.y;
            float t = std::clamp(
                ((q.x - prev.x) * dx + (q.y - prev.y) * dy) / std::max(1e-6f, dx * dx + dy * dy), 0.f, 1.f);
            Point c = {prev.x + t * dx, prev.y + t * dy};
            if (dist(q, c) <= 2)
                return i - 1 + t;
        }
        prev = p;
    }
    return -1;
}

extern "C" INK_EXPORT void order(int n, const int64_t *ro, const uint8_t *ref, const int64_t *po,
                                 const uint8_t *pred, int *output) {
#pragma omp parallel for num_threads(6)
    for (int i = 0; i < n; i++) {
        auto a = ref + ro[i] * 3, b = pred + po[i] * 3;
        int na = ro[i + 1] - ro[i], nb = po[i + 1] - po[i];
        float l;
        Path points = sample(a, na, l);
        int *m = output + i * 4;
        float r[K], p[K];
        for (int j = 0; j < K; j++) {
            Point x = points[8 * j + 4];
            r[j] = visit(x, a, na);
            p[j] = visit(x, b, nb);
            for (int k = 0; k < j; k++) {
                if (dist(x, points[8 * k + 4]) < 8 || r[k] < 0 || r[j] < 0)
                    continue;
                m[0]++;
                if (p[k] < 0 || p[j] < 0)
                    continue;
                m[1]++;
                m[2] += (r[j] - r[k]) * (p[j] - p[k]) > 0;
            }
            m[3] += p[j] >= 0;
        }
    }
}
