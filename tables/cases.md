# Concrete cases (auto-selected; write the explanation yourselves)

## Case A: where k-means++ helps most (lowest cost ratio vs Random)

Instance: **norm25**, k = 25  (n=10000, d=15)

| init   |   final_cost |   seed_cost |   iters |   t_seed |   t_total |   t_iqr |   dist_seed |   dist_total |   maxrss_mb |
|:-------|-------------:|------------:|--------:|---------:|----------:|--------:|------------:|-------------:|------------:|
| random |    4.126e+08 |   1.214e+09 |       4 |   0.0043 |     7.812 |  0.4248 |   0         |    1e+06     |       74.05 |
| kpp    |    1.491e+05 |   2.98e+05  |       3 |   2.189  |     7.907 |  0.4006 |   2.5e+05   |    1e+06     |       74.05 |
| kpar   |    4.16e+07  |   7.595e+07 |       3 |   3.67   |    10.22  |  0.6958 |   3.759e+05 |    1.141e+06 |       74.05 |

- cost ratio kpp/random = 0.0004; kpar/kpp = 279.1031
- iterations ratio kpp/random = 0.750
- total-time ratio kpp/random = 1.012; kpar/kpp = 1.293

- fraction of variance explained by kpp solution = 1.0000

**Why? (write 3-5 sentences, using only the numbers above: operations, iterations, cluster separation, seeds' variance.)** TODO

## Case B: where k-means++ helps least or hurts (highest cost ratio vs Random)

Instance: **mnist**, k = 10  (n=5000, d=784)

| init   |   final_cost |   seed_cost |   iters |   t_seed |   t_total |   t_iqr |   dist_seed |   dist_total |   maxrss_mb |
|:-------|-------------:|------------:|--------:|---------:|----------:|--------:|------------:|-------------:|------------:|
| random |    2.755e+06 |   3.935e+06 |    22.5 |  0.00945 |     679.9 |   23.03 |   0         |    1.125e+06 |       72.93 |
| kpp    |    2.775e+06 |   4.062e+06 |    22   | 29.94    |     695.3 |   27.13 |   5e+04     |    1.15e+06  |       73.05 |
| kpar   |    2.752e+06 |   3.89e+06  |    22.5 | 51.24    |     729   |   37.22 |   8.517e+04 |    1.223e+06 |       73.05 |

- cost ratio kpp/random = 1.0072; kpar/kpp = 0.9917
- iterations ratio kpp/random = 0.978
- total-time ratio kpp/random = 1.023; kpar/kpp = 1.048

- fraction of variance explained by kpp solution = 0.1590

**Why? (write 3-5 sentences, using only the numbers above: operations, iterations, cluster separation, seeds' variance.)** TODO

## Case C: where seeding pays for itself in TOTAL time (lowest time ratio kpp/Random)

Instance: **satimage**, k = 10  (n=6430, d=36)

| init   |   final_cost |   seed_cost |   iters |   t_seed |   t_total |   t_iqr |   dist_seed |   dist_total |   maxrss_mb |
|:-------|-------------:|------------:|--------:|---------:|----------:|--------:|------------:|-------------:|------------:|
| random |    3.89e+04  |   8.945e+04 |      27 |    0.003 |     35.34 |   2.851 |   0         |    1.736e+06 |       73.3  |
| kpp    |    3.849e+04 |   6.801e+04 |      18 |    1.174 |     23.25 |   2.136 |   6.43e+04  |    1.222e+06 |       73.43 |
| kpar   |    3.789e+04 |   6.212e+04 |      23 |    2.316 |     35.35 |   2.633 |   1.063e+05 |    1.598e+06 |       73.43 |

- cost ratio kpp/random = 0.9895; kpar/kpp = 0.9843
- iterations ratio kpp/random = 0.667
- total-time ratio kpp/random = 0.658; kpar/kpp = 1.520

- fraction of variance explained by kpp solution = 0.8337

**Why? (write 3-5 sentences, using only the numbers above: operations, iterations, cluster separation, seeds' variance.)** TODO

## Case D: where seeding does NOT pay for itself in total time (highest time ratio kpp/Random)

Instance: **norm25**, k = 50  (n=10000, d=15)

| init   |   final_cost |   seed_cost |   iters |   t_seed |   t_total |   t_iqr |   dist_seed |   dist_total |   maxrss_mb |
|:-------|-------------:|------------:|--------:|---------:|----------:|--------:|------------:|-------------:|------------:|
| random |    6.419e+07 |   3.755e+08 |       4 |   0.0051 |     18.02 |   1.802 |   0         |    2e+06     |       74.05 |
| kpp    |    1.414e+05 |   2.532e+05 |      15 |   3.804  |     58.16 |   3.874 |   5e+05     |    8e+06     |       74.18 |
| kpar   |    1.415e+05 |   2.47e+05  |      16 |   5.372  |     64.02 |   5.305 |   7.889e+05 |    8.799e+06 |       74.18 |

- cost ratio kpp/random = 0.0022; kpar/kpp = 1.0007
- iterations ratio kpp/random = 3.750
- total-time ratio kpp/random = 3.227; kpar/kpp = 1.101

- fraction of variance explained by kpp solution = 1.0000

**Why? (write 3-5 sentences, using only the numbers above: operations, iterations, cluster separation, seeds' variance.)** TODO

## Case E: largest k-means|| slowdown vs k-means++ (single core)

Instance: **satimage**, k = 10  (n=6430, d=36)  [already shown in an earlier case]

| init   |   final_cost |   seed_cost |   iters |   t_seed |   t_total |   t_iqr |   dist_seed |   dist_total |   maxrss_mb |
|:-------|-------------:|------------:|--------:|---------:|----------:|--------:|------------:|-------------:|------------:|
| random |    3.89e+04  |   8.945e+04 |      27 |    0.003 |     35.34 |   2.851 |   0         |    1.736e+06 |       73.3  |
| kpp    |    3.849e+04 |   6.801e+04 |      18 |    1.174 |     23.25 |   2.136 |   6.43e+04  |    1.222e+06 |       73.43 |
| kpar   |    3.789e+04 |   6.212e+04 |      23 |    2.316 |     35.35 |   2.633 |   1.063e+05 |    1.598e+06 |       73.43 |

- cost ratio kpp/random = 0.9895; kpar/kpp = 0.9843
- iterations ratio kpp/random = 0.667
- total-time ratio kpp/random = 0.658; kpar/kpp = 1.520

- fraction of variance explained by kpp solution = 0.8337

**Why? (write 3-5 sentences, using only the numbers above: operations, iterations, cluster separation, seeds' variance.)** TODO
