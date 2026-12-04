# Do FOMC statements change the factor structure of returns?

When the Federal Reserve releases a policy statement, one piece of news reaches every investor at the same minute. This project asks what that does to the way asset prices move together. A statement can add a new common factor, one that is not there on other days. It can leave the factors as they are and only make them move more. Or it can change how assets load on the same factors. The answer says whether monetary news is a separate source of common risk, or whether it works through exposures that are always there.

**Project page with moving figures: <https://tugsuz.github.io/fomc-factor-structure/>**

![In the 30 minutes around a statement a common factor appears in stock returns and then fades](figures/moving/window_factor.gif)

The work has two stages in this one repository.

| Stage | What | Status |
|---|---|---|
| 1 | Term paper for ECN 791 (Advanced Econometrics), Arizona State University | Finished, November 2026. The tag `term-paper-2026-12` marks this state. |
| 2 | M.S. thesis (ECN 593), which continues the term paper | In progress |

## Stage 1: the term paper

Paper: [`paper/Tugsuz_FOMC_factor_structure_term_paper.pdf`](paper/Tugsuz_FOMC_factor_structure_term_paper.pdf) (24 pages). Slides: [`paper/Tugsuz_FOMC_factor_structure_slides.pdf`](paper/Tugsuz_FOMC_factor_structure_slides.pdf).

The main tool is a count: the number of common factors on statement days against other days. Each panel gets the estimator whose theory fits its shape. Counting factors is hard when a panel is small, so each estimator is first checked on artificial data at the sample sizes used here.

### Three cases

| Case | What changes at a statement | How it shows |
|---|---|---|
| 1 | A new factor appears | Statement days have more factors than other days |
| 2 | Same factors, same loadings, only the factors move more | Same number of factors; the loading vectors agree |
| 3 | Same factors, but the loadings change | The pooled panel has more factors, or the loading vectors differ |

### Data

| Panel | Series | Periods | Source |
|---|---|---|---|
| Daily portfolios | 379 portfolios | 260 scheduled FOMC days, 5,813 days with no Fed or macro news, 8,220 days in all, 1994 to 2026 | Kenneth French data library |
| Daily stocks | 710 stocks (and the 500 largest) | the same day sets, 1994 to 2025 | CRSP (WRDS) |
| Monthly portfolios | 25 and 95 portfolios | 759 months, a check with a known answer | Kenneth French data library |
| 30-minute window | 171 stocks and 31 ETFs | 167 statement days and 316 control days, 2005 to 2025 | TAQ (WRDS) |
| Interest rates | 6 futures on short rates and 6 Treasury yields | 243 statements and 199 releases of minutes | U.S. Monetary Policy Event-Study Database |

### Results

Four results are firm.

1. **Daily returns: no new factor and no break in the loadings (case 2).** With each day scaled to the same weight, there is one factor beyond the market on FOMC days and one on days without news. The pooled panel also has one. The first loading vectors of the two day sets have a correlation of 0.978. In random sets of 260 days without news the median is 0.983 and the 5th percentile is 0.964, so the FOMC days are inside the usual range.
2. **One day can move the estimate.** In raw returns the estimate on FOMC days is four. Without 27 January 2021 it is one. That day adds a single eigenvalue, which splits the largest gap in two (Figure 1). The day was large because of GameStop, not because of the statement.
3. **In the 30 minutes around a statement there is one extra factor (case 1), and it is a rate factor.** Stocks have one common factor beyond the market on statement days and none in the same half hour one week earlier or later. The change of the two-year Treasury yield explains 51 percent of its variance. It is gone once yields are taken out.
4. **Futures and Treasury yields are more closely linked at statements than at releases of the minutes.** The first three canonical correlations between the two markets are 0.92, 0.67 and 0.38 at statements and 0.85, 0.39 and 0.20 at minutes. A permutation test finds each gap significant (p = 0.003, 0.001 and 0.002).

One more firm result is about the method. Inside a single panel of rate series, the GMM estimate of the number of factors is not reliable. It sits at the largest value it can reach and rises by one with every two series added (Figure 2). A simulation shows that noise shared by neighbouring contracts is enough to cause this. The two-market design replaced it.

Four results are not firm, and the paper says so.

1. The 30-minute factor is found in 2013 to 2019 only, but the periods were set after a look at the data.
2. The number of factors that the two rate markets share is three at statements and two at minutes under two selection rules, and two and one under the other two.
3. That gap of one is significant under one rule out of four.
4. The third shared factor rests on three series of similar maturity and disappears when the surprise in the current policy rate is taken out.

![One day moves the estimated number of factors from one to four](figures/moving/one_day.gif)

*The weight of 27 January 2021 is turned up from 0 to 2. At weight 1 the panel is the data, and the eigenvalue ratio estimate is four.*

![Eigenvalues of the daily portfolios on FOMC days](figures/fig1_eigenvalues.png)

*Figure 1. Eigenvalues of the daily portfolios on the 260 FOMC days, with and without 27 January 2021. The band is the 5th to 95th percentile over 2,000 random sets of 260 days without news.*

![The estimate inside one panel of rate series](figures/fig2_one_panel.png)

*Figure 2. The estimated number of factors inside one panel of N rate series. In the data the estimate follows its largest possible value. Artificial panels with two factors do the same once neighbouring series share noise.*

### Methods

| Question | Estimator | File |
|---|---|---|
| How many factors, large panel | eigenvalue ratio and growth ratio, Ahn and Horenstein (2013) | `code/factor_count.py`, `code/factor_count_v2.py` |
| How many factors do two markets share, small panel | GMM estimate with random orders, Ahn and Perez (2010) | `code/ap_tools_v2.py` |
| Is a factor special to FOMC days | residual check after the loadings of the other days are projected out | `code/min_comments_checks.py` |
| Statement days against other days | random sets of days and permutation tests | `code/paper_checks.py`, `code/review_checks.py` |
| Does each estimator work at these sample sizes | simulation on artificial panels | `code/v4_checks.py`, `code/next_step_checks.py`, `code/adp_simulation.py` |

Each tool file says which page of the source article each step comes from.

### Which script makes which part of the paper

| Part of the paper | Script |
|---|---|
| Daily portfolios: estimates by day set and scaling, p-values from 2,000 random sets | `paper_checks.py a`, `paper_checks.py aref` |
| The day of 27 January 2021 | `paper_checks.py b` |
| Individual stocks | `paper_checks.py ccache 1994 2025`, then `paper_checks.py c` and `m` |
| Residual check, pooled panel, loading vectors | `min_comments_checks.py` |
| FOMC days split by surprise size | `paper_checks.py s` |
| Monthly check | `paper_checks.py d` |
| 30-minute window: pull, windows, estimates, periods | `taq_fomc_pull.py`, `taq_windows.py`, `taq_audit_data.py`, `taq_audit_counts.py`, `taq_time_profile.py` |
| 30-minute window: eigenvalues | `paper_v7_eigenvalues.py a`, `b`, `write` |
| Rates inside one panel, and the simulation | `paper_checks.py g`, `v4_checks.py bound`, `v4_checks.py boundsim` |
| Rates, two markets, permutation tests | `review_checks.py`, `next_step_checks.py` |
| Figure 1 | `make_paper_figures_v2.py` |
| Figure 2 | `make_paper_figures_v5.py` |
| Moving figures, README and project page | `rolling_window_eigenvalues.py`, `daily_animation_data.py`, then `make_moving_figures.py` |

File names carry the draft they were written for (`v2`, `v4`, `v7`). They are kept as they were run, so the record matches the paper. The numbers behind the two figures and the canonical correlations are in `figures/*.csv`.

## Stage 2: the thesis (in progress)

The thesis continues from the term paper. New work is added to this repository as it is finished. One part is already here.

### Look-ahead bias when a language model reads old statements

A language model that is tested on old Fed statements may remember what happened next. Then a backtest looks better than live use would. The extension follows the Entity Neutering method of Engelberg, Manela, Mullins and Vulicevic. A statement is masked and paraphrased until the model can no longer tell which meeting it comes from. The model then scores the raw and the neutered text, and the gap between the two results bounds the leak. Statements released after the model's knowledge cutoff are the control group.

- `code/fomc_statements_pull.py` downloads the statements from the Federal Reserve site.
- `code/neuter_fomc.py` runs the masking rounds and the scoring. It has a dry run that prints the cost before any call is made, and a spending limit.
- `code/neuter_fomc_test.py` compares raw and neutered scores with a paired bootstrap.

This part is being built. No full run is reported yet.

## How to run

```
pip install -r requirements.txt
bash code/download_public_data.sh        # French portfolios and Fed pages
cd code
python3 day_types.py                     # FOMC days, macro release days, days without news
python3 paper_checks.py a                # daily table, public data only
python3 paper_checks.py aref             # the 2,000 random sets
python3 paper_checks.py b                # the day of 27 January 2021
python3 min_comments_checks.py           # residual check and loading vectors
python3 neuter_fomc.py --dry-run         # cost of the language-model run, no key needed
```

The daily portfolio results, the monthly check and the rate results use public data only. The stock and 30-minute parts need a WRDS account. Set the user name in the environment variable `WRDS_USER`. Each pull script (`crsp_pull.py`, `taq_fomc_pull.py` and others) has a `--probe` option that checks tables and columns before it pulls anything.

## Data

Public data are downloaded by the scripts and are not stored in this repository. CRSP, TAQ and Compustat data are licensed and are never committed. Only the list of FOMC meeting days and the list of macro release days are included. The `panel_*` and `compustat_*` files belong to a part on firm traits that is not in the term paper.

## References

- Acosta, M., A. Ajello, M. Bauer, F. Loria and S. Miranda-Agrippino (2025). Financial market effects of FOMC communication: evidence from a new event-study database. Federal Reserve Bank of San Francisco Working Paper 2025-30.
- Ahn, S. C. and A. R. Horenstein (2013). Eigenvalue ratio test for the number of factors. Econometrica 81(3), 1203-1227.
- Ahn, S. C. and M. F. Perez (2010). GMM estimation of the number of latent factors. Journal of Empirical Finance 17(4), 783-802.
- Ahn, S. C., S. Dieckmann and M. F. Perez (2018). Is there a missing factor? A canonical correlation approach to factor models. Review of Financial Economics 36(4), 321-347.
- Ahn, S. C., Y. H. Lee and P. Schmidt (2013). Panel data models with multiple time-varying individual effects. Journal of Econometrics 174, 1-14.
- Bai, J. (2009). Panel data models with interactive fixed effects. Econometrica 77, 1229-1279.
- Engelberg, J., A. Manela, W. Mullins and L. Vulicevic (2026). Entity neutering. Working paper.
- Gurkaynak, R. S., B. Sack and E. T. Swanson (2005). Do actions speak louder than words? International Journal of Central Banking 1(1), 55-93.
- Swanson, E. T. (2021). Measuring the effects of Federal Reserve forward guidance and asset purchases on financial markets. Journal of Monetary Economics 118, 32-53.

## License

Code: MIT. See `LICENSE`.
