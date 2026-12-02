# Causal Machine Learning Replications

Replications of four published applications of causal machine learning and modern difference-in-differences, followed by an original study on Korean welfare policy using the same methods. Every replication reports its estimates next to the published numbers, and the shared estimators live in a small, tested package (`src/causalkit`).

Author: Heesu Kim (Ph.D. in Economics, UCLA)

## Status

| Project | Paper | Status | Key estimate: this repo vs. paper |
|---|---|---|---|
| 1. Double/debiased ML | Chernozhukov et al. (2018), *Econometrics Journal* | First run done | PLR 8,871 vs. 9,247; IRM 7,882 vs. 8,105 (USD) |
| 2. Nonexperimental vs. experimental estimates | Imbens & Xu (2025), *Journal of Economic Perspectives* | First run done | Experimental benchmark 1,794 reproduced; DML on LDW-CPS 1,451 (Lasso) / 1,425 (RF) vs. authors' 1,023 (DML) / 1,550 (AIPW-GRF) |
| 3. Causal forests | Athey & Wager (2019), *Observational Studies* | First run done | ATE 0.239 ± 0.042 vs. 0.247 ± 0.04 |
| 4. Staggered difference-in-differences | Callaway & Sant'Anna (2021), *Journal of Econometrics* | First run done | All 12 ATT(g,t) match the authors' `did` package to 4 decimals; event-study overall −0.0772 vs. −0.0772; DML-DiD with covariate −0.0818 / −0.0796 |
| 5. Original study | Korea Welfare Panel Study (KoWePS), removal of the family-support obligation rule for livelihood benefits (Oct 2021) | Data assembled | — |

Differences from the published numbers are expected at this stage: the papers average over 100 sample splits (this repo: 3), and projects 2–3 port R code (grf) to Python. Items marked (optional) are scheduled after the core twelve-week plan.

## Roadmap

Project 1 — 401(k) eligibility and net financial assets
- [x] 1.0 First run: hand-coded PLR, DoubleML PLR/IRM
- [ ] 1.1 Full Table 2: six learners × PLR/IRM × 2/5 folds, median over 100 splits
- [ ] 1.2 Table 3: participation effects with eligibility as instrument (PLIV, IIVM)
- [ ] 1.3 Omitted-variable sensitivity analysis with benchmarking
- [ ] 1.4 (optional) Heterogeneity by income quintile (GATE/CATE)

Project 2 — LaLonde data (port of the authors' R pipeline)
- [x] 2.0 First run: experimental benchmark, overlap, DML ATT
- [ ] 2.1 Data preparation and overlap diagnostics (`lalonde1_prepare.R`, `lalonde3_overlap.R`)
- [ ] 2.2 Trimming (`lalonde2_trim.R`)
- [ ] 2.3 Estimator comparison reproducing `tables/ldw.csv`
- [ ] 2.4 Placebo tests and sensitivity (`lalonde7_sens.R`)
- [ ] 2.5 (optional) Conditional ATT (`lalonde5_catt.R`)

Project 3 — Growth-mindset intervention (port of the grf script)
- [x] 3.0 First run: causal forest, cluster-robust AIPW ATE
- [ ] 3.1 Full port of `script.R`: variable selection, refit, paper figures
- [ ] 3.2 Heterogeneity tests: calibration test, best linear projection, rank-weighted ATE / TOC
- [ ] 3.3 (optional) Policy trees and cost-aware targeting

Project 4 — Minimum wage and teen employment (staggered DiD)
- [x] 4.0 First run: TWFE vs. hand-coded ATT(g,t), event study, `csdid` cross-check, DML-DiD with covariates
- [ ] 4.1 (optional) Not-yet-treated controls, pre-trend tests, DML-DiD sensitivity analysis

Project 5 — Original study (KoWePS)
- [ ] Data construction script (raw `.dta` → analysis panel)
- [ ] 5.1 Descriptives and pre-trends
- [ ] 5.2 Main estimates: DML difference-in-differences
- [ ] 5.3 Heterogeneous effects
- [ ] 5.4 Sensitivity and robustness
- [ ] Working paper

## Repository layout

```
├── notebooks/
│   ├── 01_dml_401k/        1.x notebooks
│   ├── 02_lalonde/         2.x notebooks
│   ├── 03_causal_forest/   3.x notebooks
│   ├── 04_did_callaway_santanna/  4.x notebooks
│   └── 05_koweps/          5.x notebooks (code only; see Data)
├── src/causalkit/          shared estimators and diagnostics
│   ├── dml.py              cross-fitted partially linear DML
│   ├── overlap.py          propensity diagnostics, plots, trimming
│   ├── aipw.py             doubly robust scores, cluster-robust means
│   ├── did.py              group-time ATT(g,t) and event-study aggregation
│   └── compare.py          estimate-vs-benchmark tables
├── tests/                  simulation tests (pytest), run on every push
├── scripts/get_data.py     downloads all public inputs
├── data/raw/               downloaded data (git-ignored)
└── external/               authors' replication code (git-ignored)
```

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # also installs causalkit in editable mode
python scripts/get_data.py         # data/raw/ and external/
pytest -q
jupyter lab notebooks/
```

Each first-run notebook takes about two minutes on a laptop CPU; no GPU is needed.

## Data and third-party code

| Input | Source | License / terms |
|---|---|---|
| SIPP 1991 401(k) data | [VC2015/DMLonGitHub](https://github.com/VC2015/DMLonGitHub) (same file as `doubleml.datasets.fetch_401K`) | Public replication data |
| `mpdta` minimum-wage panel | R package [`did`](https://github.com/bcallaway11/did) (copy from [d2cml-ai/csdid](https://github.com/d2cml-ai/csdid)) | GPL-2 (`did`) |
| LaLonde / Dehejia–Wahba data and R code | [xuyiqing/lalonde](https://github.com/xuyiqing/lalonde) | MIT |
| National Study of Learning Mindsets synthetic data and R script | [grf-labs/grf](https://github.com/grf-labs/grf), `experiments/acic18` | GPL-3.0 |
| Korea Welfare Panel Study | Korea Institute for Health and Social Affairs | Microdata are not redistributed; only code and aggregate results are published here |

None of these inputs are committed; `scripts/get_data.py` downloads the public ones.

## References

- Athey, S., & Wager, S. (2019). Estimating treatment effects with causal forests: An application. *Observational Studies*, 5, 36–51. arXiv:1902.07409
- Callaway, B., & Sant'Anna, P. H. C. (2021). Difference-in-differences with multiple time periods. *Journal of Econometrics*, 225(2), 200–230. https://doi.org/10.1016/j.jeconom.2020.12.001
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68. https://doi.org/10.1111/ectj.12097
- Chernozhukov, V., Hansen, C., Kallus, N., Spindler, M., & Syrgkanis, V. (2024). *Applied Causal Inference Powered by ML and AI*. arXiv:2403.02467
- Imbens, G. W., & Xu, Y. (2025). Comparing experimental and nonexperimental methods: What lessons have we learned four decades after LaLonde (1986)? *Journal of Economic Perspectives*, 39(4), 173–202. arXiv:2406.00827

## License

Code in this repository: MIT (see `LICENSE`). Third-party code and data keep their own licenses.
