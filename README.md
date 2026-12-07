# CrossSiteHarm

**Do No Harm Across Sites: cross-site sign reversals and the transportability of learned treatment
rules in multi-site experiments.**

Suppose a treatment rule (who should receive an intervention) is learned from a randomised experiment
run in several sites and then applied in a *new* site. If the effects for some groups reverse sign
from site to site, a rule that helps on average in the training sites can harm people in the new one.
This project studies how large that risk is and how well different rules handle it. It uses the
Tennessee STAR class-size experiment and a semi-synthetic benchmark in which the true effects are
known.

📓 **Notebook with outputs:** [`CrossSiteHarm.ipynb`](CrossSiteHarm.ipynb)

## Main findings

1. **The small-class effect varies strongly across schools.**
   - The average effect is **0.18 control-group SD**, but the estimated SD of true school-level
     effects is **0.34** (I² = 0.71; homogeneity rejected, p < 0.001).
   - The random-effects model predicts a **30% chance that a new school's effect is negative**.
   - 37% of schools have an opposite-sign estimate, against 21% expected from sampling noise alone
     (p = 0.002).
   - The spread is similar in all four student groups (0.35–0.39), so the variation lies between
     schools rather than between these groups.
2. **No learned rule beats treating everyone in held-out schools.**
   - Without a treatment cost, treating all students gives the largest gain (+0.20 SD).
   - With a cost of 0.15 SD, no rule is significantly better than treat-all.
   - The pooled machine-learning rule (doubly robust CATE) is slightly worse than treat-all: −0.059,
     Holm-adjusted p = 0.079.
3. **The heterogeneity found by machine learning does not transfer across schools.** Among students
   in held-out schools, the top-minus-bottom tercile difference in predicted benefit is −0.13
   (95% CI −0.31 to 0.06). A semi-synthetic check with known effects shows the procedure itself is
   sound.
4. **Harm-aware rules trade gain for protection.** The empirical-Bayes rule treats a group only if
   its effect in a *new* school is predicted to exceed the cost with probability at least 1 − α. In
   the semi-synthetic benchmark with high heterogeneity (ρ = 2), at α = 0.3 it:
   - lowers the share of schools that truly lose from **41% to 13%**;
   - lowers the harm rate among treated students from 0.30 to 0.17;
   - keeps about 35% of the gain of treating everyone.

   On the real data the between-school spread is so large that, at α ≤ 0.3, the rule treats almost
   no one.
5. **Site-level conformal bounds are valid but uninformative here.** The distribution-free lower
   bound on a rule's gain in a new school reaches its target coverage, but it is negative for every
   rule that treats a meaningful share of students. **No rule's gain in a new school can be certified
   as positive.**

**In short:** in STAR the effect of class size varies so much between schools that a treatment rule
learned in some schools cannot be guaranteed to help in a new one. Rules that guard against harm do
so mainly by treating fewer students.

## Results

All effects are in control-group SD units. *Gain* is the change in mean outcome per student relative
to treating no one, minus the treatment cost.

### 1. Cross-school heterogeneity (all 79 schools)

DerSimonian–Laird random-effects meta-analysis of school-level effect estimates.

| Group | Schools | Mean effect μ | SE(μ) | Between-school SD σ | I² | Q p-value | P(reversal in new school) | Opposite-sign schools: observed | Expected if homogeneous | p (excess) |
|---|---|---|---|---|---|---|---|---|---|---|
| All students | 79 | 0.183 | 0.046 | 0.336 | 0.71 | < 0.001 | 0.295 | 0.367 | 0.210 | 0.002 |
| Non-free lunch, not Afr. Am. | 60 | 0.150 | 0.064 | 0.383 | 0.65 | < 0.001 | 0.350 | 0.417 | 0.309 | 0.044 |
| Non-free lunch, Afr. Am. | 10 | 0.167 | 0.176 | 0.354 | 0.47 | 0.051 | 0.336 | 0.500 | 0.348 | 0.245 |
| Free lunch, not Afr. Am. | 49 | 0.141 | 0.070 | 0.350 | 0.55 | < 0.001 | 0.346 | 0.388 | 0.337 | 0.284 |
| Free lunch, Afr. Am. | 28 | 0.169 | 0.092 | 0.393 | 0.74 | < 0.001 | 0.338 | 0.357 | 0.257 | 0.158 |

Schools enter a group's row only if they have at least 3 small-class and 3 regular-class students in
that group.

### 2. Learned rules in held-out schools (real data)

The 79 schools are split into 10 folds, repeated 20 times. Each held-out school's gain is averaged
over the repeats; the SE is computed across schools.

| Rule | Gain (c = 0) | SE | Share treated | Gain (c = 0.15) | SE | Share treated |
|---|---|---|---|---|---|---|
| Treat all | **0.200** | 0.047 | 1.00 | **0.050** | 0.047 | 1.00 |
| Pooled CATE | 0.179 | 0.043 | 0.94 | −0.009 | 0.030 | 0.68 |
| Quantile-robust | 0.013 | 0.011 | 0.20 | −0.004 | 0.002 | 0.01 |
| Pooled cell mean | 0.200 | 0.047 | 1.00 | 0.026 | 0.044 | 0.91 |
| Meta-analytic mean | 0.199 | 0.047 | 1.00 | −0.055 | 0.023 | 0.50 |
| Harm-aware EB (α = 0.4) | 0.187 | 0.046 | 0.98 | −0.005 | 0.005 | 0.01 |
| Harm-aware EB (α = 0.3) | −0.011 | 0.006 | 0.06 | −0.001 | 0.001 | < 0.01 |
| Harm-aware EB (α = 0.2) | −0.002 | 0.004 | 0.01 | −0.0003 | 0.0003 | < 0.01 |

The full tables, including the share of schools with a negative *estimated* gain and the 20th
percentile of school gains, are in [`results/real_rules.txt`](results/real_rules.txt). Estimated
school-level gains contain sampling noise, so true harm is measured in the semi-synthetic benchmark
instead.

**Paired comparisons** at c = 0.15: difference in school-level gain (A − B), with a t-test across the
79 schools and Holm correction.

| Comparison | Difference | t | p | p (Holm) |
|---|---|---|---|---|
| Harm-aware EB (α = 0.3) − Meta-analytic mean | 0.054 | 2.36 | 0.021 | 0.084 |
| Harm-aware EB (α = 0.3) − Pooled CATE | 0.008 | 0.26 | 0.796 | 1.000 |
| Harm-aware EB (α = 0.3) − Treat all | −0.051 | −1.09 | 0.281 | 0.843 |
| Pooled CATE − Treat all | −0.059 | −2.47 | 0.016 | 0.079 |
| Quantile-robust − Pooled CATE | 0.005 | 0.17 | 0.866 | 1.000 |
| Meta-analytic mean − Pooled cell mean | −0.082 | −3.22 | 0.002 | **0.011** |

### 3. Machine-learning heterogeneity in held-out schools

Group average treatment effects (GATES) by tercile of the pooled CATE prediction. Terciles are
formed within each held-out fold, with school-clustered 95% intervals, averaged over 5 fold
assignments.

| Group | Mean predicted effect | GATE | 95% CI |
|---|---|---|---|
| Tercile 1 (lowest predicted) | 0.059 | 0.289 | 0.127 to 0.451 |
| Tercile 2 | 0.209 | 0.212 | 0.092 to 0.332 |
| Tercile 3 (highest predicted) | 0.372 | 0.163 | 0.034 to 0.292 |
| Top − bottom | | −0.126 | −0.309 to 0.058 |

On semi-synthetic data with known effects (ρ = 1), the same procedure estimates a top-minus-bottom
difference of 0.008 (95% CI −0.12 to 0.13); the true value for the same grouping is 0.048.

### 4. Semi-synthetic benchmark (true effects known, c = 0.15)

| ρ | Rule | True gain | Share of schools with true loss | Harm rate among treated |
|---|---|---|---|---|
| 0 | Treat all | 0.062 | 0.00 | 0.00 |
| 0 | Pooled CATE | 0.051 | 0.00 | 0.00 |
| 0 | Meta-analytic mean | 0.062 | 0.00 | 0.00 |
| 0 | Harm-aware EB (α = 0.3) | 0.047 | 0.00 | 0.00 |
| 1 | Treat all | 0.066 | 0.36 | 0.17 |
| 1 | Pooled CATE | 0.054 | 0.34 | 0.15 |
| 1 | Meta-analytic mean | 0.060 | 0.31 | 0.15 |
| 1 | Quantile-robust | 0.034 | 0.25 | 0.13 |
| 1 | Harm-aware EB (α = 0.3) | 0.033 | 0.20 | 0.11 |
| 2 | Treat all | 0.074 | 0.41 | 0.30 |
| 2 | Pooled CATE | 0.062 | 0.40 | 0.28 |
| 2 | Meta-analytic mean | 0.058 | 0.41 | 0.29 |
| 2 | Quantile-robust | 0.007 | 0.14 | 0.25 |
| 2 | Harm-aware EB (α = 0.3) | 0.026 | 0.13 | 0.17 |

All rules and ρ values are in [`results/semi_synthetic.txt`](results/semi_synthetic.txt).

**Calibration of the predicted reversal probability.** The table compares the predicted probability
of a sign reversal in a new school with the share of held-out schools that actually reverse:

| ρ | Predicted | Realised |
|---|---|---|
| 0 | 0.094 | 0.026 |
| 1 | 0.179 | 0.147 |
| 2 | 0.286 | 0.316 |

At ρ = 0 the model overstates the risk, because the DerSimonian–Laird estimate of the between-school
SD is biased upwards when the true SD is zero. As a result, the harm-aware rule gives up some gain
when there is no heterogeneity (0.047 against 0.062 at α = 0.3).

### 5. Site-level conformal bounds (c = 0.15, target coverage ≥ 0.8)

| Rule | Real data: bound | Real data: coverage | Semi-synthetic: bound | Coverage (estimated gain) | Coverage (true gain) |
|---|---|---|---|---|---|
| Treat all | −0.323 | 0.821 | −0.237 | 0.803 | 0.924 |
| Pooled CATE | −0.257 | 0.827 | −0.180 | 0.823 | 0.933 |
| Meta-analytic mean | −0.241 | 0.839 | −0.170 | 0.809 | 0.941 |
| Harm-aware EB (α = 0.4) | −0.069 | 0.891 | −0.092 | 0.793 | 0.923 |
| Harm-aware EB (α = 0.3) | −0.007 | 0.974 | −0.045 | 0.825 | 0.928 |

Coverage is averaged over 50 random partitions into learning, calibration and test schools. The
values of 0.793 and 0.803 are within the Monte Carlo error of that design.

<p align="center">
  <img src="figures/measurement.png" width="95%"><br>
  <img src="figures/semi_synthetic.png" width="95%">
</p>

## Data

| | |
|---|---|
| Source | Tennessee STAR (Project STAR), `STAR` data set of the R package `AER`, via Rdatasets |
| Sample | Kindergarten cohort: **5,765 students in 79 schools** (of 11,598 students in the data set), after excluding students with missing class type, scores or covariates |
| Treatment | Small class (30.0% of students) vs regular class with or without an aide |
| Outcome | Sum of kindergarten reading and mathematics scores, standardised by the control group |
| Covariates | Female, African American, free lunch, age, school type (inner-city, suburban, rural, urban) |
| Groups | Free lunch × African American (4 groups) |
| Propensity | Each school's share of small-class students (randomisation was within schools) |
| Average effect | Difference in means 0.192 SD; mean AIPW score 0.220 SD |

## Method

### Measurement
- **School-level estimates:** a difference in means within each school and group, with its standard
  error.
- **Meta-analysis:** a DerSimonian–Laird random-effects model per group.
- **Reported:** the predicted probability that a new school's effect has the opposite sign to the
  mean, and a comparison of observed opposite-sign schools with a homogeneous-effects simulation.

### Treatment rules
All rules are learned from training schools only.

| Rule | Description |
|---|---|
| Treat all | Treat every student |
| Pooled CATE | Doubly robust learner: gradient boosting of cross-fitted AIPW scores; treat if the predicted effect exceeds the cost |
| Quantile-robust | Threshold on the CATE prediction, chosen to maximise the 20th percentile of *true* school gains (estimated with a random-effects model) |
| Pooled cell mean | Treat a group if its mean AIPW score exceeds the cost |
| Meta-analytic mean | Treat a group if its random-effects mean exceeds the cost |
| Harm-aware EB (α) | Treat a group only if (μ̂ − c) / √(σ̂² + SE(μ̂)²) ≥ z₁₋α, i.e. the predicted probability that the effect in a new school exceeds the cost is at least 1 − α; α = 0.4, 0.3, 0.2 |

### Evaluation
- **Held-out schools:** 10-fold cross-validation over schools, repeated 20 times. Gains are AIPW
  estimates using outcome models fitted on the training schools, with treatment costs of 0 and 0.15.
  Paired t-tests across schools use Holm correction.
- **Semi-synthetic benchmark:** real students, schools and treatment assignments with simulated
  outcomes. The true effect is τ(x, s) = 0.15 + 0.10·lunch + 0.05·afam + ρ·(a_s + b_s·(2·lunch − 1)),
  with a_s, b_s ~ N(0, 0.15²), for ρ ∈ {0, 1, 2}, over 10 replicates.
- **Conformal bounds:** schools split 39 / 20 / 20 into learning, calibration and test. The bound is
  the ⌊α(m + 1)⌋-th smallest calibration-school gain; its guarantee covers a new school's *estimated*
  gain when schools are exchangeable.

### Sanity checks (all passed)
- AIPW is unbiased even with a wrong outcome model.
- The DerSimonian–Laird estimator recovers a known between-site SD.
- No school appears in both training and test folds.
- Conformal coverage reaches its target in a simulation.

## Reproducing

1. Open `CrossSiteHarm.ipynb` in Google Colab (no GPU needed).
2. Run all cells.

The STAR data download automatically. Results are cached in Google Drive (`MyDrive/CrossSiteHarm/`).
The full run took about 28 minutes. `cross_site_harm.py` is the same code as a plain script.

## Repository layout

```
CrossSiteHarm.ipynb     Colab notebook with outputs (the run reported here)
cross_site_harm.py      same code as a script
results/                data summary and all result tables (text)
figures/                measurement and semi-synthetic figures
```

## Limitations

- **Classroom effects.** In STAR a school typically has one or two small classes, so a school-level
  effect also reflects which teachers and classrooms it drew. This version of the data has no
  classroom identifiers, so standard errors treat students as independent within a school arm, and
  σ̂ includes classroom-level variation. For deciding whether to treat students in a new school this
  variation is relevant, but σ̂ should not be read as variation in the effect of class size alone.
  The official STAR release (Harvard Dataverse) contains teacher identifiers that would allow
  classroom-level analysis.
- **Upward bias of σ̂ when effects are homogeneous** (see the calibration table). As a result, the
  harm-aware rule is conservative when there is no real heterogeneity.
- **One experiment.** The conclusions concern STAR's kindergarten cohort and analysis sample.
  Attrition and missing scores in STAR are not fully random.
- **Simple rules.** The harm-aware rule is a normal random-effects threshold rule. It is a
  principled baseline, not a new method with new guarantees.

## Related work

- Ben-Michael, Greiner, Imai & Jiang, *Safe policy learning through extrapolation: application to
  pre-trial risk assessment* (2021).
- Imai and co-authors' work on learning heterogeneous treatment effects across sites with robust
  optimisation.
- Jin & Egami, *Conformal policy learning with distribution-free safety guarantees* (2026).
- Adjaho & Christensen, *Externally valid policy choice* (2023).
- Krueger, *Experimental estimates of education production functions*, QJE (1999).

## License

MIT
