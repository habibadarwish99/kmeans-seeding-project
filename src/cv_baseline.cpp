// cv_baseline.cpp -- library baseline: OpenCV cv::kmeans (compiled C++, single thread) vs our Lloyd / pipelines.
// Two controlled comparisons, both run to the SAME fixed point (cost stops changing; OpenCV: centre shift == 0):
//   kind=engine   : identical starting centres (our k-means++ seed s) -> Lloyd engine only; OpenCV gets them as initial labels.
//   kind=e2e_pp   : OpenCV KMEANS_PP_CENTERS  vs our k-means++ + Lloyd          (end to end)
//   kind=e2e_rand : OpenCV KMEANS_RANDOM_CENTERS vs our random seeding + Lloyd  (end to end)
// Costs of BOTH sides are recomputed by our own double-precision cost_of() so they are directly comparable.
// Note: OpenCV works in float32; our code in double. OpenCV's kmeans++ is the "greedy" variant (several trials per centre).
#define KMEANS_NO_MAIN
#include "kmeans.cpp"
#include <opencv2/core.hpp>

static mt19937_64 mkrng(int seed) { return mt19937_64((unsigned long long)seed * 0x9E3779B97F4A7C15ULL + 12345ULL); }
static Vec to_vec(const cv::Mat& C) { Vec v((size_t)C.rows * C.cols); for (int i = 0; i < C.rows; i++) for (int j = 0; j < C.cols; j++) v[(size_t)i * C.cols + j] = C.at<float>(i, j); return v; }

int main(int argc, char** argv) {
    string path, name = "data"; size_t k = 10; int seeds = 1, reps = 5, seed0 = 0, maxit = 1000; bool header = false;
    for (int a = 1; a < argc; a++) {
        string s = argv[a]; auto nx = [&]() { if (a + 1 >= argc) exit(2); return string(argv[++a]); };
        if (s == "--data") path = nx(); else if (s == "--name") name = nx(); else if (s == "--k") k = stoul(nx());
        else if (s == "--seeds") seeds = stoi(nx()); else if (s == "--seed0") seed0 = stoi(nx()); else if (s == "--reps") reps = stoi(nx());
        else if (s == "--maxit") maxit = stoi(nx()); else if (s == "--header") header = true;
        else { fprintf(stderr, "usage: cv_baseline --data F --k K [--name N] [--seeds S] [--seed0 S0] [--reps R] [--maxit 1000] [--header]\n"); return 2; }
    }
    if (path.empty()) { fprintf(stderr, "--data required\n"); return 2; }
    Data D = load_csv(path); size_t n = D.n, d = D.d;
    cv::setNumThreads(1);  // fairness: our code is single-threaded
    cv::Mat X((int)n, (int)d, CV_32F);
    for (size_t i = 0; i < n; i++) for (size_t j = 0; j < d; j++) X.at<float>((int)i, (int)j) = (float)D.x[i * d + j];
    cv::TermCriteria crit(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, maxit, 0.0);
    if (header) printf("dataset,n,d,k,seed,kind,t_ours_ms,t_ours_iqr_ms,t_cv_ms,t_cv_iqr_ms,cost_ours,cost_cv,iters_ours,cv_version\n");

    auto nearest_labels = [&](const Vec& C) {
        cv::Mat L((int)n, 1, CV_32S);
        for (size_t i = 0; i < n; i++) { size_t b = 0; double bd = sqdist(&D.x[i * d], &C[0], d);
            for (size_t c = 1; c < k; c++) { double t = sqdist(&D.x[i * d], &C[c * d], d); if (t < bd) { bd = t; b = c; } }
            L.at<int>((int)i) = (int)b; }
        return L;
    };
    auto emit = [&](int seed, const char* kind, vector<double>& to, vector<double>& tc, double co, double cc, int it) {
        printf("%s,%zu,%zu,%zu,%d,%s,%.4f,%.4f,%.4f,%.4f,%.10g,%.10g,%d,%s\n", name.c_str(), n, d, k, seed, kind, median(to),
               quantile(to, .75) - quantile(to, .25), median(tc), quantile(tc, .75) - quantile(tc, .25), co, cc, it, CV_VERSION);
        fflush(stdout);
    };
    for (int pass = 0; pass < 2; pass++) {              // pass 0 = untimed warm-up (first seed only), pass 1 = measured
        for (int s = seed0; s < seed0 + (pass ? seeds : 1); s++) {
            // ---------- engine: same start for both
            { mt19937_64 rng = mkrng(s); Vec C0 = seed_kmeanspp(D, k, rng); cv::Mat L0 = nearest_labels(C0);
              vector<double> to, tc; double co = 0, cc = 0; int it = 0;
              for (int r = 0; r < reps; r++) {
                  Vec C = C0; auto t0 = Clock::now(); LloydResult res = lloyd(D, C, k, 0.0, maxit); auto t1 = Clock::now();
                  to.push_back(ms(t0, t1)); co = cost_of(D, C, k); it = res.iters;
                  cv::Mat L = L0.clone(), cen; t0 = Clock::now(); cv::kmeans(X, (int)k, L, crit, 1, cv::KMEANS_USE_INITIAL_LABELS, cen); t1 = Clock::now();
                  tc.push_back(ms(t0, t1)); cc = cost_of(D, to_vec(cen), k);
              }
              if (pass) emit(s, "engine", to, tc, co, cc, it); }
            // ---------- end to end, k-means++ and random
            for (int v = 0; v < 2; v++) {
                vector<double> to, tc; double co = 0, cc = 0; int it = 0;
                for (int r = 0; r < reps; r++) {
                    mt19937_64 rng = mkrng(s); auto t0 = Clock::now();
                    Vec C = v == 0 ? seed_kmeanspp(D, k, rng) : seed_random(D, k, rng); LloydResult res = lloyd(D, C, k, 0.0, maxit); auto t1 = Clock::now();
                    to.push_back(ms(t0, t1)); co = cost_of(D, C, k); it = res.iters;
                    cv::setRNGSeed(s + 1); cv::Mat L, cen; t0 = Clock::now();
                    cv::kmeans(X, (int)k, L, crit, 1, v == 0 ? cv::KMEANS_PP_CENTERS : cv::KMEANS_RANDOM_CENTERS, cen); t1 = Clock::now();
                    tc.push_back(ms(t0, t1)); cc = cost_of(D, to_vec(cen), k);
                }
                if (pass) emit(s, v == 0 ? "e2e_pp" : "e2e_rand", to, tc, co, cc, it);
            }
        }
    }
    return 0;
}
