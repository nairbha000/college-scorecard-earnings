# Do Higher-SAT Colleges Produce Higher Earners? College Scorecard Regression

[![tests](https://github.com/nairbha000/college-scorecard-earnings/actions/workflows/tests.yml/badge.svg)](https://github.com/nairbha000/college-scorecard-earnings/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Question:** Is a college's average SAT score linked to how much its students earn 10 years later, and how much of that link survives once cost, selectivity, graduation rate and school type are taken into account?

**Data:** U.S. Department of Education College Scorecard, via the open [collegeScorecard](https://github.com/gadenbuie/scorecard-db) package (CC0). 1,322 bachelor's-degree colleges with both SAT and earnings data.

**Tools:** DuckDB SQL to build the dataset, Python (statsmodels, pandas, matplotlib) for regression with robust standard errors, pytest for data checks.

## What's different from a basic version

Median earnings in the 2020-21 Scorecard release follow students who entered college in roughly 2009-10 and 2010-11. A simple analysis pairs those earnings with *today's* SAT averages, which belong to a different group of students. This project matches each school's earnings to the SAT average of **the same entering cohort**.

## Findings

| Model | Colleges | $ per SAT point | 95% CI | R² |
|---|---|---|---|---|
| Today's SAT (naive) | 930 | 80 | 74 to 86 | 0.55 |
| Cohort-matched SAT | 1,322 | **81** | 75 to 87 | 0.47 |
| Cohort-matched + controls | 1,303 | **42** | 32 to 52 | 0.55 |

1. **A 100-point higher average SAT is linked to about $8,100 more in median earnings** 10 years after entry, and SAT alone explains 47% of the variation across colleges.
2. **About half of that effect disappears with controls.** Holding net price, admit rate, graduation rate and school type constant, the effect falls to $42 a point. The rest is explained by those other factors.
3. **Graduation rate matters on its own.** A 10-point higher graduation rate is linked to about $2,500 more in earnings, at the same SAT level.
4. **Field of study drives the biggest outliers.** The schools that beat their predicted earnings by the most are pharmacy and engineering schools (Albany and Massachusetts pharmacy colleges, MIT, Harvey Mudd, Olin), which the model can't see because it has no major mix.
5. **Midwest check:** UW–Madison and Minnesota–Twin Cities land within about $3,000 of their predicted earnings; UIC and UW–Platteville beat their predictions by $7,000 to $9,000.

![SAT vs earnings](charts/sat_vs_earnings.png)
![Effect with controls](charts/sat_effect_with_controls.png)

## Method

- `src/analyze.py` builds a cohort table in DuckDB SQL: earnings from the 2020-21 release, SAT, admit rate, net price and graduation rate averaged over the 2009-10 and 2010-11 entering years.
- Linear regression (OLS) with heteroskedasticity-robust (HC3) standard errors.
- Over- and under-performers are the residuals from the controlled model: actual minus predicted earnings.
- Outputs land in `output/` (model table, full controlled-model summary, top and bottom performers, Midwest publics).

## Run it

```bash
pip install -r requirements.txt
python src/analyze.py
pytest
```

## Limitations

- These are school-level averages, so they say nothing about any one student (ecological fallacy).
- Correlation, not causation: SAT averages partly reflect family income and student background, which earn more regardless of college.
- No major or field-of-study mix, which explains the largest outliers.
- Earnings cover only students who received federal financial aid.
