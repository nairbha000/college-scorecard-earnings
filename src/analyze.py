"""Do higher-SAT colleges produce higher-earning graduates, and does that hold once
cost, selectivity, completion and school type are accounted for?

Data: U.S. Department of Education College Scorecard (via the open collegeScorecard
package), bachelor's-predominant institutions.

Earnings in the 2020-21 release are median earnings 10 years after entry for students
who entered in roughly 2009-10 and 2010-11, so each school's SAT average is taken from
those same two entering years (cohort-matched), not from today's class.
"""
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

BUILD_SQL = """
CREATE OR REPLACE TABLE cohort AS
WITH entry AS (               -- entering cohorts the earnings figure follows
    SELECT id,
           avg(score_sat_avg)            AS sat_entry,
           avg(rate_admissions)          AS admit_rate,
           avg(cost_avg)                 AS net_price,
           avg(rate_completion_150_4yr)  AS grad_rate
    FROM read_csv_auto('data/scorecard_panel.csv')
    WHERE academic_year IN ('2009-10', '2010-11')
    GROUP BY id),
earn AS (
    SELECT id, amnt_earnings_med_10y AS earnings
    FROM read_csv_auto('data/scorecard_panel.csv')
    WHERE academic_year = '2020-21' AND amnt_earnings_med_10y IS NOT NULL),
latest AS (                   -- the naive version: today's SAT
    SELECT id, score_sat_avg AS sat_latest
    FROM read_csv_auto('data/scorecard_panel.csv')
    WHERE academic_year = '2023-24')
SELECT s.id, s.name, s.state, s.control, e.earnings, en.sat_entry, l.sat_latest,
       en.admit_rate, en.net_price, en.grad_rate
FROM earn e
JOIN entry en USING (id)
JOIN read_csv_auto('data/schools.csv') s USING (id)
LEFT JOIN latest l USING (id)
WHERE en.sat_entry IS NOT NULL;
"""


def fit(df: pd.DataFrame, formula: str):
    return smf.ols(formula, data=df).fit(cov_type="HC3")  # robust standard errors


def main() -> None:
    import os
    os.chdir(ROOT)
    con = duckdb.connect()
    con.execute(BUILD_SQL)
    df = con.execute("SELECT * FROM cohort").df()
    df["earn_k"] = df.earnings / 1000
    df["sat100"] = df.sat_entry / 100

    # 1. Simple model, cohort-matched
    m1 = fit(df, "earnings ~ sat_entry")
    # 2. Naive version (today's SAT), for comparison with the class project
    naive = df.dropna(subset=["sat_latest"])
    m0 = fit(naive, "earnings ~ sat_latest")
    # 3. With controls
    full = df.dropna(subset=["admit_rate", "net_price", "grad_rate"]).copy()
    full["net_price_k"] = full.net_price / 1000
    m2 = fit(full, "earnings ~ sat_entry + admit_rate + net_price_k + grad_rate + C(control)")
    m1f = fit(full, "earnings ~ sat_entry")  # same sample as m2, for a fair comparison

    ci1 = m1.conf_int().loc["sat_entry"]
    ci2 = m2.conf_int().loc["sat_entry"]
    rows = [
        ("Naive: today's SAT (2023-24)", len(naive), m0.params["sat_latest"], *m0.conf_int().loc["sat_latest"], m0.rsquared),
        ("Cohort-matched SAT", len(df), m1.params["sat_entry"], *ci1, m1.rsquared),
        ("Cohort-matched, same sample as controls", len(full), m1f.params["sat_entry"], *m1f.conf_int().loc["sat_entry"], m1f.rsquared),
        ("Cohort-matched + controls", len(full), m2.params["sat_entry"], *ci2, m2.rsquared),
    ]
    summary = pd.DataFrame(rows, columns=["model", "n", "dollars_per_sat_point", "ci_low", "ci_high", "r_squared"]).round(2)

    # 4. Over- and under-performers: residuals from the controlled model
    full["predicted"] = m2.fittedvalues
    full["residual"] = full.earnings - full.predicted
    top = full.nlargest(10, "residual")[["name", "state", "control", "sat_entry", "earnings", "predicted", "residual"]]
    bottom = full.nsmallest(10, "residual")[["name", "state", "control", "sat_entry", "earnings", "predicted", "residual"]]
    midwest = full[full.state.isin(["WI", "MN", "IL"]) & (full.control == "Public")].sort_values("residual", ascending=False)

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "model_summary.csv", index=False)
    top.round(0).to_csv(out / "top_overperformers.csv", index=False)
    bottom.round(0).to_csv(out / "top_underperformers.csv", index=False)
    midwest[["name", "state", "sat_entry", "earnings", "predicted", "residual"]].round(0).to_csv(out / "midwest_public.csv", index=False)
    (out / "controlled_model.txt").write_text(m2.summary().as_text())

    charts(df, full, m1, m2)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print("\nControlled model coefficients:\n", m2.params.round(2).to_string())
    print("\nTop overperformers:\n", top.round(0).to_string(index=False))
    print("\nMidwest publics:\n", midwest[["name", "sat_entry", "earnings", "residual"]].round(0).to_string(index=False))


def charts(df, full, m1, m2) -> None:
    (ROOT / "charts").mkdir(exist_ok=True)
    colors = {"Public": "#1b6ca8", "Nonprofit": "#e09f3e", "For-profit": "#9e2a2b"}

    fig, ax = plt.subplots(figsize=(8, 5))
    for c, g in df.groupby("control"):
        ax.scatter(g.sat_entry, g.earnings / 1000, s=10, alpha=0.5, color=colors.get(c, "gray"), label=c)
    xs = np.linspace(df.sat_entry.min(), df.sat_entry.max(), 50)
    ax.plot(xs, (m1.params["Intercept"] + m1.params["sat_entry"] * xs) / 1000, color="black", lw=2)
    ax.set_xlabel("Average SAT of the entering class (2009-11)")
    ax.set_ylabel("Median earnings 10 years after entry ($000s)")
    ax.set_title(f"Each SAT point is worth ~${m1.params['sat_entry']:.0f} a year in graduate earnings\n"
                 f"{len(df):,} bachelor's colleges, R² = {m1.rsquared:.2f}")
    ax.legend(frameon=False, title="School type")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "charts" / "sat_vs_earnings.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    labels = ["SAT only", "SAT + cost, admit rate,\ngrad rate, school type"]
    vals = [fit(full, "earnings ~ sat_entry").params["sat_entry"], m2.params["sat_entry"]]
    cis = [fit(full, "earnings ~ sat_entry").conf_int().loc["sat_entry"], m2.conf_int().loc["sat_entry"]]
    err = [[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]]
    ax.barh(labels, vals, xerr=err, color=["#1b6ca8", "#e09f3e"], height=0.5, capsize=5)
    for i, v in enumerate(vals):
        ax.text(cis[i][1] + 3, i, f"${v:.0f} per point", va="center")
    ax.set_xlabel("Earnings gain per 1-point higher average SAT (95% CI)")
    ax.set_title("About half of the SAT effect disappears once other factors are controlled")
    ax.invert_yaxis()
    ax.set_xlim(0, max(c[1] for c in cis) * 1.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "charts" / "sat_effect_with_controls.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
