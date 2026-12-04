# Customer Value Intelligence

**Churn, uplift modelling and experimentation** · CVM / Customer Analytics

[![ci](https://github.com/ayman-stat/powerbi-cvm-experiments/actions/workflows/ci.yml/badge.svg)](https://github.com/ayman-stat/powerbi-cvm-experiments/actions/workflows/ci.yml) · [Research notebooks](ds/README.md) · [Model card](ds/model_card.md) · [Architecture](docs/architecture.md) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/cvm-command-centre) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV](https://mohamedaymanstat.vercel.app/resume.pdf)

**Business question:** Which customers are about to lapse, and which e-mail offer, if any, should each one get?

| Dataset / evidence | Scale or validation | Headline result |
| :--- | :--- | :--- |
| 805,830 cleaned order lines | 64,000 randomized customers | 0.770 logistic AUC vs 0.761 report benchmark |

**Recommendation:** A simpler regularized logistic model is competitive with tuned LightGBM; the next-best offer shows no statistically clear improvement over a blanket Mens email.

> **Evidence type: public data.** UCI Online Retail II (a UK online retailer, Dec 2009 - Dec 2011) for churn, and the Hillstrom MineThatData e-mail experiment (64,000 randomised customers) for offer effects. Results are historical analyses or offline simulations unless explicitly identified as randomized experimental estimates. No client or employer data is used, and no deployment is claimed.

[![Base health — report preview](docs/img/01-base-health.png)](docs/img/01-base-health.png)

**Explore:** [Key findings](#key-findings) · [Research workflow](#research-workflow) · [Research evidence](#research-evidence) · [Dashboard gallery](#dashboard-gallery) · [Reproduce the report](#reproduce-the-report) · [Engineering checks](#engineering-checks)

## Decision context

Prioritise retention contacts and evaluate email policies without confusing churn propensity with treatment effect.

**Evidence boundary:** Two independent public datasets support distinct decisions; no customer-level join is intended. Retention economics are scenario estimates, while the Hillstrom randomized comparison estimates short-term incremental spend.

**Release gate:** The recommended logistic challenger needs prospective shadow validation; do not replace the existing report benchmark without refreshing the report and metrics together.

This is an independent public-data case study, not a deployed client system. See the [architecture and reproducibility guide](docs/architecture.md) and the [model card](ds/model_card.md).

## Key findings

- The active base fell 42% over the winter, then rebuilt itself on reactivations (2,864 reactivated vs 1,585 new in Dec 2010 - Nov 2011).
- Only 1 in 5 new customers buys again the next month; 18% are still buying a year later.
- Churn model (report benchmark): out-of-time AUC 0.76 vs 0.71 for recency alone, and the top decile churned at 77%. A regularised logistic challenger reaches 0.77.
- The Mens e-mail lifted two-week spend by $0.77 per customer (p < 0.001): about $16K across 21K treated customers.
- Mailing the uplift model's top 10% returns 3.6x the incremental two-week spend of mailing a random 10%; beyond 20% of the base the model can't be told apart from random. A personalised next-best offer is no better than mailing everyone the Mens offer (+$7 per 1,000 customers, 95% CI -$148 to +$171).

## Semantic model and business intelligence

- Customer bridge (opening + new + reactivated - churned = closing) as a waterfall, verified every month.
- DAX user-defined functions for a two-proportion z-test and a Welch test: p-values and confidence intervals live in the model.
- Field parameter for segment uplift; what-if tables for share targeted and contact cost.

## Machine learning

- Churn: gradient boosting on 13 behavioural features, trained on Mar and Jun 2011 snapshots, scored 1 Sep 2011, judged on the next 90 days.
- Uplift: cross-fitted logistic T-learner on visit uplift (spend is too sparse to rank individuals; tested and documented).
- Policies valued by self-normalised inverse-propensity weighting with bootstrap intervals: randomisation supports identification; the self-normalised ratio estimator is consistent under the usual overlap and independence assumptions, but is not exactly unbiased in finite samples.

## Research workflow

Three notebooks reproduce every model number in this report, then test it ([ds/README](ds/README.md), [model card](ds/model_card.md)):

- [01 EDA](ds/notebooks/01_eda_lifecycle_and_experiment.ipynb): cleaning with row counts, the seasonal churn base rate (42%-67%), label-window sensitivity and randomisation checks.
- [02 Churn model](ds/notebooks/02_churn_model.ipynb): out-of-time champion vs challenger. A regularised logistic (AUC 0.770) and a tuned LightGBM (0.773) beat the report benchmark (0.761); a seasonal calibration fix; a retention budget ranked by margin at risk.
- [03 Uplift and policy](ds/notebooks/03_uplift_and_policy.ipynb): alternative uplift learners, uplift calibration, policy values with paired intervals, and the power analysis for the next test.

## Research evidence

| Calibration | Policy evaluation |
| :---: | :---: |
| [![Calibration](ds/figures/02-calibration.png)](ds/figures/02-calibration.png) | [![Policy evaluation](ds/figures/03-policies.png)](ds/figures/03-policies.png) |

## Dashboard gallery

| Page | Preview |
|---|---|
| 1. Base health | <img src="docs/img/01-base-health.png" width="420"> |
| 2. Retention & cohorts | <img src="docs/img/02-retention-cohorts.png" width="420"> |
| 3. Churn risk model | <img src="docs/img/03-churn-risk-model.png" width="420"> |
| 4. A/B test readout | <img src="docs/img/04-a-b-test-readout.png" width="420"> |
| 5. Customised offers | <img src="docs/img/05-customised-offers.png" width="420"> |
| 6. Targeting simulator | <img src="docs/img/06-targeting-simulator.png" width="420"> |
| 7. About & method | <img src="docs/img/07-about-method.png" width="420"> |

## Design

- Identity: **Command centre**: dark mode, violet for treatment, slate for control, mint for gains, pill-tab navigation, KPI tiles.
- Every page states its finding as the title, names its source in the footer and uses readable field names.
- Value-driven colour (gradients) on bars, conditional formatting in tables, numbers right-aligned under right-aligned headers.
- Each report in this portfolio has its own visual identity; see the other repos linked below.

## Data

- [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): Every transaction of a UK online gift retailer, Dec 2009 - Dec 2011 (805,830 clean order lines). Licence: CC BY 4.0.
- [MineThatData E-Mail Analytics challenge (Kevin Hillstrom, 2008)](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html): 64,000 customers randomised 1/3 each to a Mens e-mail, a Womens e-mail or no e-mail. Licence: Public research dataset.

The derived CSVs in `data/` are built by `etl/build_data.py` and keep the source licence above.

## Reproduce the report

1. Open `CVMExperiments.pbip` in Power BI Desktop (October 2026 or later; PBIR and DAX user-defined functions).
2. Refresh. The model reads `data/*.csv` straight from this GitHub repo (parameter `DataSource` = GitHub), so no setup or gateway is needed.
3. To rebuild everything from source:

```bash
pip install pandas numpy scikit-learn scipy openpyxl xlrd pyarrow
python etl/build_data.py      # source data -> data/*.csv (and models, where relevant)
python build/model.py         # writes the TMDL semantic model
python build/report.py        # writes the PBIR report
```

The report and model are generated from code (`build/`, using a shared design toolkit), so every visual, measure and page is reviewable in a diff.

## Executable ML workflow

The [batch ML workflow](docs/batch-ml.md) implements point-in-time training, temporal holdout evaluation, a versioned JSON logistic model and local customer scoring. It is tested with synthetic data and kept separate from the published Power BI benchmark.

## Engineering checks

```bash
python -m pip install -r requirements-ci.txt
ruff check ds tests
pytest -q
```

These synthetic-data checks do not regenerate the datasets, execute all research notebooks, or validate the Power BI report in Desktop. For the full data-science workflow, follow [ds/README.md](ds/README.md).

## Limitations

- The two selected datasets cover separate retail populations; every page names its source.
- Two-week test outcomes; long-term effects of the e-mails are not observed.

## Related case studies

- [Olist Marketplace Performance](https://github.com/ayman-stat/powerbi-olist-marketplace): E-commerce / marketplace
- [Retail Bank Campaign Strategy](https://github.com/ayman-stat/powerbi-bank-campaign-strategy): Banking / direct marketing
- [Retail Network Performance](https://github.com/ayman-stat/powerbi-retail-network): Retail / store operations
- [Card Portfolio & Risk](https://github.com/ayman-stat/powerbi-card-portfolio-risk): Payments / cards / credit risk
- [Telecom Churn & Subscriber Value](https://github.com/ayman-stat/powerbi-telecom-churn-value): Telecom / CVM

---
## Work with me

Mohamed Ayman, Senior Data Scientist: customer analytics, experimentation and applied statistics. Open to senior roles (remote, or relocating to KSA, UAE or Qatar), part-time contracts and scoped projects.

[Hire me](https://mohamedaymanstat.vercel.app/hire) · [Consulting services](https://mohamedaymanstat.vercel.app/services) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/cvm-command-centre) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV (PDF)](https://mohamedaymanstat.vercel.app/resume.pdf) · [LinkedIn](https://www.linkedin.com/in/mohamed-ghareb/) · [GitHub](https://github.com/ayman-stat)
