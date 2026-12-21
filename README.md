# Radical Catch-Up and the Low-Rate Growth Collapse: Growth Floors, a Boundary Layer and a Conditional Dichotomy

Tohid Atashbar. Version v1.0, 9 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24991749 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.24991750 .

## What this is

A paper (`paper/leapfrog_growth.pdf`, with its LaTeX source and the data tables of its figures) and the programs
behind its numbers, tables, figures and computer-assisted steps, with their saved outputs, the stored equilibria
and the certificate files side by side (`code/`).

## Summary

In the leader-follower model of Liu, Mian and Sufi (2022), productivity growth falls to the rate of technology
diffusion as the interest rate goes to zero; they prove this for a linear cost of effort. The paper studies the
model with radical catch-up, as in Chikis, Goldberg and López-Salido (2021) and Akcigit and Ates (2023): a
follower's success closes the whole gap with a constant probability `p > 0`. The cost of effort is strictly convex
with zero marginal cost at zero. For every symmetric stationary Markov perfect equilibrium the paper proves an
exact law for the effort of the deepest follower, a floor on effort at the tie, a flux identity for growth and a
rent-dissipation bound; they give a floor on low-rate growth that is uniform in `p`
on `(0, 0.05]` and is 3.2 times the diffusion rate in the calibration with cost scale 1. On a branch of
equilibria at `p = 0` certified by interval arithmetic, growth stays below 0.00213 for interest rates between
0.0003 and 0.1, about a third of that floor, and on certified branches for four positive values of `p` growth
falls strictly as the rate rises up to `64 p`. On the ray `r = theta p` the paper derives a boundary-layer limit
whose growth rate decays like `1/theta` and which, with a first-order correction for diffusion, matches thirty
computed equilibria to within 2.2 percent. The main result at finite `p` is a dichotomy on explicit parameter
boxes: under a lower bound on the flow value of a tie, every equilibrium either has a bounded tie loss or grows
at a rate of at least 1.9 to 11 percent of the smallest boundary-layer growth rate on the box. The limits are
these. The two certified results hold on the certified branches, not for every equilibrium, and are proved given
three tail lemmas that the paper states as hypotheses and does not prove; the interval code has not been verified
by a proof assistant or by a second implementation. The floor that is uniform in `p` bites only for `r` of order
`p^3`. Nothing is proved about growth at `p = 0` below the rate 0.0003, nor about the convergence of equilibria
as `p` goes to zero at a fixed rate, so the paper does not prove that the two low-rate limits differ. The
boundary-layer limit and the `1/theta` decay are formal derivations, confirmed numerically. The dichotomy is
proved without diffusion, at cost scale 1 and for `p` up to `10^-5`, and it is conditional on a hypothesis that
is not proved; the exclusion of a bounded tie loss is also open, and both are stated as open problems with
numerical evidence. The comparison with computed equilibria, the searches for a second equilibrium and one
example with a non-monotone leader value are computed, not proved. The paper contains no empirical work.

## How to run

Python 3 with NumPy and SciPy, and mpmath for the interval certificates; the saved outputs were produced with
Python 3.11.0, NumPy 2.4.2, SciPy 1.17.1 and mpmath 1.3.0. `code/README.md` maps every table, figure and
statement of the paper to its program, with the command, the output file and the run time, and says from which
folder each program is run. The saved outputs lie next to the programs. The checkers of the certificates
(`check_cert.py`, `check_p0.py`) read the stored certificate files; to verify an interval, run the generating
program again (`run_inf.py`, `p0run.py`), as `code/README.md` describes. `make_figures.py` writes the data
tables of the figures to a folder `figures/` one level above `code/`; the paper reads them from
`paper/figures/`. To rebuild the paper: `pdflatex leapfrog_growth.tex`, three times, in `paper/`; the reference
list is written out in the source, so no bibliography program is needed (`leapfrog_growth.bbl` holds the same
list in natbib form).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Claude Fable 5.2
(Anthropic) and Astra 6.2 (OpenAI), inside his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance;
see the section of that name in the paper. The author is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs, stored data and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Radical Catch-Up and the Low-Rate Growth Collapse: Growth Floors, a Boundary Layer and a Conditional Dichotomy.* Version 1.0, 9 December 2026. https://doi.org/10.5281/zenodo.24991749 (all versions); https://github.com/tatashbar/radical-catch-up-low-rate-growth.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
