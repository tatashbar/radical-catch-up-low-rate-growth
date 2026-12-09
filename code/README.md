# Code and data for "Radical Catch-Up and the Low-Rate Growth Collapse"

This folder holds the programs and stored results behind every number, table and figure of the paper.
Each program can be rerun; its stored output sits next to it under the same name (`.txt` or `.out`).

## What you need

Python 3 with NumPy and SciPy; mpmath for the interval certificates. The outputs here were reproduced with
Python 3.11.0, NumPy 2.4.2, SciPy 1.17.1 and mpmath 1.3.0. Nothing else is used; matplotlib is not needed,
because the figures are drawn by pgfplots inside the .tex from data tables written by `make_figures.py`.
Set `OPENBLAS_NUM_THREADS=1` (and `OMP_NUM_THREADS=1`) when running the certificate programs.

## Layout

| folder | contents |
|---|---|
| this folder | `tie_floor.py`, `rho_scale.py`, `make_figures.py`, `extra_numbers.py` and their outputs |
| `second_runs/` | saved outputs of two second runs that the paper quotes (described below) |
| `project/code/` | the solver `lf_solve.py`, the programs that check each result on the stored equilibria, and their outputs |
| `project/limit/` | `limit.py`, the solver of the boundary-layer limit problem |
| `project/equilibria/` | 72 stored equilibria (`eq_*.npz`), the program that computed them (`make_equilibria.py`, with `lff.py`) and its run logs |
| `project/equilibrium_theta1/` | the stored equilibrium at k = 0, theta = 1, p = 1.5e-4 used by one shooting run |
| `project/certificates_p_positive/` | interval certificates for p > 0 (Theorem 6 and Table 1): code, results (JSON and log per p), end-point enclosures and the checker |
| `project/certificates_p0/` | interval certificates at p = 0 (Theorem 5): code, seven segments with their checkpoint files, and the checker |

Programs in `project/code/` are run from `project/code/`, except `limit_table.py`, which is run from `project/`.
Programs at the top of this folder are run from this folder; certificate programs from their own folder.

## From the paper to the programs

| paper item | command | output | time |
|---|---|---|---|
| Calibration values; Lemma 1 (tie floor); Proposition 2 (ray floor) | `python tie_floor.py` | `tie_floor.out` | 12 s |
| Theorem 2 (flux identity on 72 equilibria) | `cd project/code && python flux_identity.py` | `flux_identity.txt` | 3 s |
| Theorem 4 (G-sharp = 0.00607 and 0.00219; K in r <= K p^3) | `cd project/code && python floor_constants.py` | `floor_constants.txt` | 44 min |
| Theorem 4 floor against computed equilibria (Section 7) | `cd project/code && python floor_constants.py part2` | `floor_constants_part2.txt` | 14 min |
| Theorem 5 (p = 0 certificate) | `cd project/certificates_p0 && python check_p0.py` | `check_p0.out` | 11 s |
| Corollary 2 (ratio 0.00607 / 0.0021245 = 2.86) | arithmetic on the two outputs above | | |
| Theorem 6 and Table 1 | `cd project/certificates_p_positive && python check_cert.py cert_p0.05_N200_T64_inf cert_p0.02_N200_T64_inf cert_p0.005_N200_T64_inf cert_p0.002_N200_T64_inf` | `check_cert.out`; end points in `endpoints.json` | 1 s |
| Figure 1 | `python make_figures.py` | `../figures/cert_p*.dat`; summary in `make_figures.out` | 2 s |
| Result 1 and Figure 2(a) (g_lim table) | `cd project && python code/limit_table.py` | `code/limit_table.txt` | 11 s |
| Figure 2(b) and the 0.9788 to 0.9995 match (`make_figures.out` prints it to three digits, 0.979 to 0.999) | `cd project/code && python limit_vs_equilibria.py`; then `make_figures.py` | `limit_vs_equilibria.txt`; `../figures/eqlim.dat` | 17 s |
| Section 6 opening (sqrt(p) d_1 on the runs), Section 7 (A on the runs), Proposition 7 on the runs (0.44 to 0.46) | `cd project/code && python band_on_runs.py` (Parts B and C) | `band_on_runs.txt` | 16 s |
| Theorem 7 (racing width 64% to 83% of observed) | `cd project/code && python racing_width.py` | `racing_width.txt` | 18 s |
| Corollary 3 and Table 2 | `cd project/code && python small_p_threshold.py part2` | `small_p_threshold_part2.txt` | 29 s |
| Theorem 9, Table 3, Theorem 10 and Table 4 | `cd project/code && python band_on_boxes.py` (Parts A and D) | `band_on_boxes.txt` | 19 to 27 min |
| Lemma 4 (industry chain) and the tie share omega_0/sqrt(p) (printed as w0) | `cd project/code && python industry_chain.py` | `industry_chain.txt` | 25 min |
| Section 7, damped best-response search | `cd project/code && python best_response_search.py` | `best_response_search.txt` | 42 to 44 min |
| Section 7, Newton from 14 starts | `cd project/code && python newton_search.py` | `newton_search.txt` | 6 min |
| Lemma 5 (shooting map) and Table 5 | `cd project/code && python shooting_map.py <equilibrium> <output> <points>` (four runs, below); summary `python summary_of_shooting.py` | `shooting_*.txt`; `summary_of_shooting.txt` | see below |
| Table 5, normalised rho (last two columns) | `python rho_scale.py` | `rho_scale.out` | 10 s |
| The example with lambda = 4 (Section 3); Proposition 3 (theta g_lim); the limit against the stored equilibria; racing shares and omega_0/sqrt(p); Remark 1; iteration caps; kinks with dg/dr > 0 (Theorem 5); the shares of Table 4 | `python extra_numbers.py > extra_numbers.out` | `extra_numbers.out` | 3 min |

The four shooting runs (run from `project/code/`):

    python shooting_map.py ../equilibria/eq_c1th16k0_p0.00015.npz shooting_c1th16k0_p0.00015.txt          (3 to 6 min)
    python shooting_map.py ../equilibria/eq_c1th16k0_p1.5e-05.npz shooting_th16k0_p1.5e-05.txt 500      (41 min)
    python shooting_map.py ../equilibrium_theta1/eq_c1th1k0_p0.00015.npz shooting_th1k0_p0.00015.txt 300  (4 min)
    python shooting_map.py ../equilibria/eq_c1th16k0_p5e-06.npz shooting_c1th16k0_p5e-06.txt 900       (stopped by hand after 386 of 900 grid points: the starting equilibrium and 385 solved points)

The stored file for p = 5e-6 is a run that was stopped after 386 of 900 grid points, the starting equilibrium and 385 solved points (no failed solve up to that
point); a full run of 900 points takes much longer than the others.

Times are wall times on one core of a desktop PC.

Table 5, first row, column "min rho/res.": the solve residuals of `shooting_map.py` are at the level of
floating-point noise and differ from one run to the next. The stored output has a largest residual of 9.0e-10,
so `rho_scale.out` prints the ratio 7.9e+08; a second run of the same command gave 2.0e-08 and the ratio 3.6e+07,
with every other column unchanged. The paper reports the smaller ratio.

The folder `second_runs/` holds the saved outputs behind the two second-run values that the paper quotes. In each
file the first line (the command) and, in the first file, the names of the shooting files are written as in this
folder; the numbers are as the runs printed them.

* `second_runs/rho_scale_second_run.out`: output of `python rho_scale.py` after the first shooting command above
  was run a second time (Table 5, first row: largest residual 2.0e-08, ratio 3.57e+07).
* `second_runs/p0run_r0.05_0.1_second_run.log`: output of `python p0run.py 0.05 0.1 3600`, run in a copy of
  `project/certificates_p0` (107 intervals, three kink pairs, against 128 intervals and none in the stored run).
* `second_runs/check_p0_second_run.out`: output of `python check_p0.py` in that copy after the second run (the
  segment [0.05, 0.1] with 107 intervals and 3 kinks, every junction glued).

Rerunning overwrites stored files: `shooting_map.py` writes its output file in `project/code/`, `make_figures.py`
rewrites `make_figures.out` and writes the figure tables to `../figures/` (one level above this folder), and
`endpoints.py` adds to `endpoints.json` and `endpoints.log`. Work on a copy to keep the stored results.

## Regenerating the stored data

* Equilibria: `cd project/equilibria && python make_equilibria.py c theta kappa tag` (for example
  `python make_equilibria.py 1 0.0625 0 c1th16k0`) solves nine values of p in turn and writes `eq_<tag>_p<p>.npz`;
  the logs `make_equilibria_<tag>.txt` record each solve. The smallest p values take hours. Seventeen of the 72 solves stopped at
  the iteration cap (it=99999 in the logs) and are stored with their final residual d (at most 3.4e-6).
* p = 0 certificate: `cd project/certificates_p0 && python p0run.py r_a r_b budget_seconds` writes
  `cert_p0_N200_r<r_a>_<r_b>.json/.log/.ckpt/.first`. The seven segments are [0.0003, 0.0004], [0.0004, 0.0005],
  [0.0005, 0.001], [0.001, 0.003], [0.003, 0.01], [0.01, 0.05] and [0.05, 0.1]; each took between 1.5 and
  10 minutes on the machine that produced them (up to about 7 times longer on a slower shared PC). A rerun
  need not split the range into the same intervals: a rerun of [0.05, 0.1] gave 107 intervals with 3 kink
  pairs instead of 128 with none, with the same overall bounds and every junction glued. `check_p0.py` then re-checks every junction between segments from the checkpoint files.
* p > 0 certificates: `cd project/certificates_p_positive && python run_inf.py p 200 64 budget_seconds _inf`
  writes `cert_p<p>_N200_T64_inf.json/.log` (and checkpoint files `.ckpt`, `.first`, not included here).
  `python endpoints.py p base base` then encloses the end points. The p = 0.002 certificate was computed in four
  segments of theta (0 to 0.25, 0.25 to 0.5, 0.5 to 3, 3 to 64) and merged with `merge_segments.py`; the junction
  results are recorded in the merged JSON under `junctions`.

## What the checkers check

`check_cert.py` and `check_p0.py` read the stored results. They check that the certified intervals cover the
whole parameter range with no gap, that kink pieces come in pairs, that every recorded derivative bound has the
claimed sign, that the summary fields agree with the intervals, and that log and JSON agree. `check_p0.py` also
re-glues the six junctions between the p = 0 segments with interval arithmetic, from the checkpoint files.
The Krawczyk test on each interval is not repeated by the checkers: the JSON files record the results of the
tests, not the boxes and matrices. To verify an interval independently, rerun the generator for that segment
(commands above) and compare.

## What is not included

* Checkpoint files (`.ckpt`, `.first`) and the separate segment results for the p > 0 certificates. They are needed
  only by `endpoints.py` and `merge_segments.py`; to rerun those, first regenerate the certificate with `run_inf.py`.

## Names used in the code

Comments and outputs use other names for several results: Theorem U = Theorem 4; Theorem T = Theorem 7;
Lemmas BF, BL, TX = Lemmas 6, 7, 8; Corollary T2 = Corollary 3; Proposition Y = Proposition 6;
Proposition X' = Proposition 7; Lemma X' = Lemma 9; Lemma K = Lemma 10; Lemma IV = Lemma 4.
Lemma X, Lemma F, Lemma G, Theorem C, Theorem P, Theorem V and Corollaries C1 and C2 are intermediate steps
or side checks that the paper does not number.
In the certificate code, Lemma S and Lemma T are the two tail lemmas (the structured linear bound and the
Newton-Kantorovich step), which the paper states as Hypotheses 2 and 3 and does not prove; the sensitivity
bounds of `mass_tail` in `tail.py` are Hypothesis 4, and its bounds on the tail mass are Lemma 11, which is proved.
The shooting programs do not use the name Lemma S; the shooting lemma is Lemma 5.
