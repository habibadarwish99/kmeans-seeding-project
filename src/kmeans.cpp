// kmeans.cpp -- seeding study: random vs k-means++ vs k-means|| followed by Lloyd.
// Build: see Makefile.  Usage: ./bin/kmeans --help
// Timing covers seeding and Lloyd only (no file I/O, no cost-measurement passes).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <sys/resource.h>

using namespace std;
using Clock = chrono::steady_clock;
typedef vector<double> Vec;
static unsigned long long g_dist = 0;  // operation count: point-to-center squared-distance evaluations (counted per pass over the data)

struct Data { size_t n = 0, d = 0; Vec x; };  // row-major, contiguous

static inline double sqdist(const double* a, const double* b, size_t d) {
    double s = 0;
    for (size_t j = 0; j < d; j++) { double t = a[j] - b[j]; s += t * t; }
    return s;
}

static Data load_csv(const string& path) {
    ifstream in(path);
    if (!in) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(2); }
    Data D; string line;
    while (getline(in, line)) {
        if (line.empty()) continue;
        const char* p = line.c_str(); char* e; size_t cnt = 0;
        while (*p) {
            double v = strtod(p, &e);
            if (e == p) break;
            D.x.push_back(v); cnt++; p = e;
            while (*p == ',' || *p == ' ' || *p == '\t') p++;
        }
        if (D.n == 0) D.d = cnt;
        else if (cnt != D.d) { fprintf(stderr, "ragged row %zu\n", D.n); exit(2); }
        D.n++;
    }
    return D;
}

// ---------------------------------------------------------------- seeding
// Each seeder returns k*d doubles (the chosen centers, copied from data points).

static Vec seed_random(const Data& D, size_t k, mt19937_64& rng) {
    // k distinct points uniformly at random (rejection; k << n).
    vector<size_t> idx; idx.reserve(k);
    uniform_int_distribution<size_t> U(0, D.n - 1);
    while (idx.size() < k) {
        size_t c = U(rng);
        if (find(idx.begin(), idx.end(), c) == idx.end()) idx.push_back(c);
    }
    Vec C(k * D.d);
    for (size_t c = 0; c < k; c++) memcpy(&C[c * D.d], &D.x[idx[c] * D.d], D.d * sizeof(double));
    return C;
}

// Samples index with probability proportional to w[i]*d2[i] (w may be null = all ones).
static size_t sample_prop(const double* w, const Vec& d2, double total, mt19937_64& rng) {
    size_t n = d2.size();
    if (!(total > 0)) { uniform_int_distribution<size_t> U(0, n - 1); return U(rng); }
    uniform_real_distribution<double> R(0.0, total);
    double r = R(rng), acc = 0; size_t last = 0;
    for (size_t i = 0; i < n; i++) {
        double v = (w ? w[i] : 1.0) * d2[i];
        if (v > 0) last = i;
        acc += v;
        if (acc >= r && v > 0) return i;
    }
    return last;  // floating-point guard
}

// k-means++ on (optionally weighted) points P.
static Vec kmeanspp_core(const double* P, size_t n, size_t d, const double* w, size_t k, mt19937_64& rng) {
    Vec C(k * d), d2(n, numeric_limits<double>::infinity());
    // First centre: uniform for plain k-means++; proportional to the weight w[i] for the weighted
    // recluster step of k-means|| (Bahmani et al. 2012, Alg. 2, line 1). Using uniform there was a bug.
    size_t first;
    if (w) {
        double wt = 0; for (size_t i = 0; i < n; i++) wt += w[i];
        uniform_real_distribution<double> R(0.0, wt);
        double r = R(rng), acc = 0; size_t last_pos = 0; first = n - 1; bool found = false;
        for (size_t i = 0; i < n; i++) {
            if (w[i] > 0) last_pos = i;
            acc += w[i];
            if (w[i] > 0 && acc >= r) { first = i; found = true; break; }
        }
        if (!found) first = last_pos;  // floating-point guard
    } else {
        uniform_int_distribution<size_t> U(0, n - 1);
        first = U(rng);
    }
    memcpy(&C[0], P + first * d, d * sizeof(double));
    double total = 0; g_dist += n;
    for (size_t i = 0; i < n; i++) { d2[i] = sqdist(P + i * d, &C[0], d); total += (w ? w[i] : 1.0) * d2[i]; }
    for (size_t c = 1; c < k; c++) {
        size_t pick = sample_prop(w, d2, total, rng);
        memcpy(&C[c * d], P + pick * d, d * sizeof(double));
        total = 0; g_dist += n;
        for (size_t i = 0; i < n; i++) {
            double t = sqdist(P + i * d, &C[c * d], d);
            if (t < d2[i]) d2[i] = t;
            total += (w ? w[i] : 1.0) * d2[i];
        }
    }
    return C;
}

static Vec seed_kmeanspp(const Data& D, size_t k, mt19937_64& rng) {
    return kmeanspp_core(D.x.data(), D.n, D.d, nullptr, k, rng);
}

// k-means|| (Bahmani et al., PVLDB 2012): `rounds` rounds, oversampling l = lf*k per round,
// then recluster the weighted candidates to k centers with weighted k-means++.
static Vec seed_kmeanspar(const Data& D, size_t k, double lf, int rounds, mt19937_64& rng, bool recluster_wrand = false) {
    size_t n = D.n, d = D.d;
    double l = lf * (double)k;
    uniform_int_distribution<size_t> U(0, n - 1);
    uniform_real_distribution<double> R01(0.0, 1.0);
    vector<size_t> cand; cand.push_back(U(rng));
    Vec d2(n); double phi = 0;
    g_dist += n; vector<size_t> owner(n, 0);  // index into cand of the nearest candidate (gives the weights for free)
    for (size_t i = 0; i < n; i++) { d2[i] = sqdist(&D.x[i * d], &D.x[cand[0] * d], d); phi += d2[i]; }
    for (int r = 0; r < rounds && phi > 0; r++) {
        vector<size_t> add;
        for (size_t i = 0; i < n; i++) {
            double p = min(1.0, l * d2[i] / phi);
            if (p > 0 && R01(rng) < p) add.push_back(i);
        }
        for (size_t a : add) {
            size_t ci = cand.size(); cand.push_back(a); g_dist += n;
            for (size_t i = 0; i < n; i++) {
                double t = sqdist(&D.x[i * d], &D.x[a * d], d);
                if (t < d2[i]) { d2[i] = t; owner[i] = ci; }
            }
        }
        phi = 0; for (size_t i = 0; i < n; i++) phi += d2[i];
    }
    // Pad (rare: tiny data / zero cost) so that we have at least k candidates (padded ones get weight 0 -> never sampled).
    size_t m_real = cand.size();
    while (cand.size() < k) cand.push_back(U(rng));
    size_t m = cand.size();
    Vec P(m * d);
    for (size_t c = 0; c < m; c++) memcpy(&P[c * d], &D.x[cand[c] * d], d * sizeof(double));
    // weights = number of data points whose nearest candidate is c
    Vec w(m, 0.0);
    for (size_t i = 0; i < n; i++) w[owner[i]] += 1.0;
    (void)m_real;
    if (recluster_wrand) {  // ABLATION: replace the weighted k-means++ recluster by sampling k candidates proportional to weight only (no D^2 term)
        Vec C(k * d); double tot = 0; for (double v : w) tot += v;
        for (size_t c = 0; c < k; c++) {
            uniform_real_distribution<double> R(0.0, tot); double r = R(rng), acc = 0; size_t pick = 0;
            for (size_t i = 0; i < m; i++) { if (w[i] > 0) pick = i; acc += w[i]; if (acc >= r && w[i] > 0) break; }
            memcpy(&C[c * d], &P[pick * d], d * sizeof(double)); tot -= w[pick]; w[pick] = 0;
            if (!(tot > 0)) { tot = 0; for (size_t i = 0; i < m; i++) { w[i] = 1.0; tot += 1.0; } }  // ran out of weighted candidates
        }
        return C;
    }
    return kmeanspp_core(P.data(), m, d, w.data(), k, rng);
}

// ---------------------------------------------------------------- Lloyd
struct LloydResult { int iters; double cost; };

static LloydResult lloyd(const Data& D, Vec& C, size_t k, double tol, int maxit) {
    size_t n = D.n, d = D.d;
    Vec sums(k * d); vector<size_t> cnt(k);
    vector<double> pd(n);  // distance of each point to its nearest centre (used to re-seed empty clusters)
    double prev = numeric_limits<double>::infinity(), cost = 0; int it = 0;
    for (; it < maxit; ) {
        fill(sums.begin(), sums.end(), 0.0); fill(cnt.begin(), cnt.end(), 0);
        cost = 0; g_dist += n * k;
        for (size_t i = 0; i < n; i++) {
            const double* x = &D.x[i * d];
            size_t best = 0; double bd = sqdist(x, &C[0], d);
            for (size_t c = 1; c < k; c++) { double t = sqdist(x, &C[c * d], d); if (t < bd) { bd = t; best = c; } }
            cost += bd; cnt[best]++; pd[i] = bd;
            double* s = &sums[best * d];
            for (size_t j = 0; j < d; j++) s[j] += x[j];
        }
        it++;
        // Stop BEFORE updating the centres: the returned centres are then exactly the ones that produced `cost`.
        // (Previously the centres were updated first, so the stopping pass reported a cost that did not
        // correspond to the centres returned to the caller.)
        // Never stop while a cluster is empty: an empty cluster barely changes the cost, so the tolerance test
        // would fire before the re-seeding below gets a chance to run.
        bool any_empty = false; for (size_t c = 0; c < k; c++) if (!cnt[c]) { any_empty = true; break; }
        if (!any_empty && it > 1 && prev - cost <= tol * prev) break;  // relative improvement below tol (needs a previous pass)
        prev = cost;
        for (size_t c = 0; c < k; c++) {
            if (cnt[c]) {
                for (size_t j = 0; j < d; j++) C[c * d + j] = sums[c * d + j] / (double)cnt[c];
            } else {
                // empty cluster: move its centre to the point farthest from its current centre (standard re-seeding).
                // Without this, a centre that gets no points stays put forever and Lloyd can stall at a high cost.
                size_t far = 0;
                for (size_t i = 1; i < n; i++) if (pd[i] > pd[far]) far = i;
                memcpy(&C[c * d], &D.x[far * d], d * sizeof(double));
                pd[far] = 0;  // so the next empty cluster picks a different point
            }
        }
    }
    return {it, cost};
}

// Cost of a set of centers (used outside the timed region).
static double cost_of(const Data& D, const Vec& C, size_t k) {
    double cost = 0;
    for (size_t i = 0; i < D.n; i++) {
        double bd = numeric_limits<double>::infinity();
        for (size_t c = 0; c < k; c++) bd = min(bd, sqdist(&D.x[i * D.d], &C[c * D.d], D.d));
        cost += bd;
    }
    return cost;
}

// ---------------------------------------------------------------- driver
static double median(vector<double> v) { sort(v.begin(), v.end()); size_t m = v.size(); return m % 2 ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]); }
static double quantile(vector<double> v, double q) {
    sort(v.begin(), v.end()); double pos = q * (v.size() - 1); size_t lo = (size_t)pos;
    size_t hi = min(lo + 1, v.size() - 1); return v[lo] + (pos - lo) * (v[hi] - v[lo]);
}
static double ms(Clock::time_point a, Clock::time_point b) { return chrono::duration<double, milli>(b - a).count(); }

#ifndef KMEANS_NO_MAIN
int main(int argc, char** argv) {
    string path, init = "kpp", name = "data", dump; size_t k = 10; int seeds = 1, reps = 1, rounds = 5, maxit = 300;
    int seed0 = 0; double lf = 2.0, tol = 1e-4; bool header = false, warmup = true, wrand = false;
    for (int a = 1; a < argc; a++) {
        string s = argv[a]; auto nx = [&]() { if (a + 1 >= argc) { fprintf(stderr, "missing value for %s\n", s.c_str()); exit(2); } return string(argv[++a]); };
        if (s == "--data") path = nx(); else if (s == "--name") name = nx(); else if (s == "--init") init = nx();
        else if (s == "--k") k = stoul(nx()); else if (s == "--seeds") seeds = stoi(nx()); else if (s == "--seed0") seed0 = stoi(nx());
        else if (s == "--reps") reps = stoi(nx()); else if (s == "--lf") lf = stod(nx()); else if (s == "--rounds") rounds = stoi(nx());
        else if (s == "--tol") tol = stod(nx()); else if (s == "--maxit") maxit = stoi(nx());
        else if (s == "--recluster") { string v = nx(); if (v == "wrand") wrand = true; else if (v != "wkpp") { fprintf(stderr, "bad --recluster\n"); return 2; } }
        else if (s == "--dump-prefix") dump = nx(); else if (s == "--no-warmup") warmup = false; else if (s == "--header") header = true;
        else { fprintf(stderr,
            "usage: kmeans --data F.csv --k K --init random|kpp|kpar [--name N] [--seeds S] [--seed0 S0] [--reps R]\n"
            "              [--lf 2.0 --rounds 5 --recluster wkpp|wrand] [--tol 1e-4] [--maxit 300] [--no-warmup] [--header]\n"
            "              [--dump-prefix P]   (write the seeded centres of every seed to P_s<seed>.csv; used by the FAISS baseline)\n"); return s == "--help" ? 0 : 2; }
    }
    if (path.empty()) { fprintf(stderr, "--data required\n"); return 2; }
    Data D = load_csv(path);
    if (k == 0 || k > D.n) { fprintf(stderr, "bad k\n"); return 2; }
    if (init != "random" && init != "kpp" && init != "kpar") { fprintf(stderr, "bad --init\n"); return 2; }
    if (header) printf("dataset,n,d,init,k,seed,lf,rounds,seed_cost,final_cost,iters,t_seed_ms,t_lloyd_ms,t_total_ms,t_total_iqr_ms,reps,recluster,dist_seed,dist_lloyd,maxrss_kb\n");

    unsigned long long dseed = 0, dlloyd = 0;
    auto run = [&](int seed, double& tseed, double& tlloyd, int& iters, double& scost, double& fcost, bool dumpit = false) {
        mt19937_64 rng((unsigned long long)seed * 0x9E3779B97F4A7C15ULL + 12345ULL);
        g_dist = 0; auto t0 = Clock::now();
        Vec C = init == "random" ? seed_random(D, k, rng) : init == "kpp" ? seed_kmeanspp(D, k, rng) : seed_kmeanspar(D, k, lf, rounds, rng, wrand);
        auto t1 = Clock::now(); dseed = g_dist;
        if (dumpit) { FILE* f = fopen((dump + "_s" + to_string(seed) + ".csv").c_str(), "w"); for (size_t c = 0; c < k; c++) { for (size_t j = 0; j < D.d; j++) fprintf(f, j ? ",%.17g" : "%.17g", C[c * D.d + j]); fprintf(f, "\n"); } fclose(f); }
        scost = cost_of(D, C, k);  // untimed measurement pass (timer restarts after it)
        auto t1b = Clock::now();
        g_dist = 0;
        LloydResult r = lloyd(D, C, k, tol, maxit);
        auto t2 = Clock::now();
        tseed = ms(t0, t1); tlloyd = ms(t1b, t2); iters = r.iters; dlloyd = g_dist;
        fcost = cost_of(D, C, k);  // untimed
    };

    double a, b, c1, c2; int it;
    if (warmup) run(seed0, a, b, it, c1, c2);  // untimed warm-up (caches, page faults, CPU clocks)
    for (int s = seed0; s < seed0 + seeds; s++) {
        vector<double> tt, ts, tl; int iters = 0; double sc = 0, fc = 0;
        for (int r = 0; r < reps; r++) {
            double tseed, tlloyd, scost, fcost; int itr;
            run(s, tseed, tlloyd, itr, scost, fcost, r == 0 && !dump.empty());
            if (r > 0 && (itr != iters || fabs(fcost - fc) > 1e-9 * max(1.0, fabs(fc)))) { fprintf(stderr, "non-deterministic run for seed %d\n", s); return 3; }
            iters = itr; sc = scost; fc = fcost; ts.push_back(tseed); tl.push_back(tlloyd); tt.push_back(tseed + tlloyd);
        }
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("%s,%zu,%zu,%s,%zu,%d,%g,%d,%.10g,%.10g,%d,%.4f,%.4f,%.4f,%.4f,%d,%s,%llu,%llu,%ld\n", name.c_str(), D.n, D.d, init.c_str(), k, s,
               init == "kpar" ? lf : 0.0, init == "kpar" ? rounds : 0, sc, fc, iters, median(ts), median(tl), median(tt),
               quantile(tt, 0.75) - quantile(tt, 0.25), reps, init == "kpar" ? (wrand ? "wrand" : "wkpp") : "-", dseed, dlloyd, ru.ru_maxrss);
        fflush(stdout);
    }
    return 0;
}
#endif  // KMEANS_NO_MAIN