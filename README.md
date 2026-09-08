# Credit Rating Migration & Default Risk Modeling

A quantitative credit risk framework for modeling rating migrations, cumulative default probabilities, hazard rates, expected time to default, stress scenarios, and benchmark validation using historical credit transition data.

## Project Overview

This project develops a multi-period credit risk modeling framework based on historical rating transition matrices.

Starting from a one-year credit rating transition matrix, the framework models how firms migrate across credit states over time using a time-homogeneous Markov chain. The resulting migration distributions are used to estimate cumulative and marginal default probabilities, survival probabilities, hazard rates, and expected time to default (ETD).

The framework also includes stress testing and external benchmark validation to evaluate how default risk changes under adverse scenarios and how closely the model-generated default curves align with historical benchmark data.

## Methodology

The modeling pipeline follows:

**Historical Transition Matrix → Rating Aggregation → Markov Migration → Default Probability Modeling → Hazard Rate Estimation → Expected Time to Default → Stress Testing → Benchmark Validation**

### 1. Credit Rating Transition Matrix

A historical one-year Moody's rating transition matrix is used as the starting point.

The original rating categories are simplified into four states:

- `A`: AAA, AA, A
- `BBB`: BBB
- `BB`: BB, B, CCC, CC
- `D`: Default

Default is treated as an absorbing state:

$$
P(D \rightarrow D) = 1
$$

The resulting transition matrix is normalized so that each row represents a valid probability distribution.

### 2. Multi-Year Rating Migration

Future rating distributions are projected using a time-homogeneous Markov chain.

For an initial rating distribution $v_0$:

$$
v_{t+1} = v_t P
$$

where $P$ is the one-year transition matrix.

Therefore:

$$
v_t = v_0 P^t
$$

The framework generates rating distributions for initial A, BBB, and BB states over a 10-year horizon.

Because default is absorbing, the probability mass in the default state at year $t$ represents the cumulative probability of default by that year.

### 3. Default Probability Modeling

From the cumulative default curve $F(t)$, several credit risk measures are derived.

**Survival Probability**

$$
S(t) = 1 - F(t)
$$

**Marginal Default Probability**

$$
m(t) = F(t) - F(t-1)
$$

**Hazard Rate**

$$
h(t) =
\frac{F(t)-F(t-1)}
{1-F(t-1)}
$$

The hazard rate represents the conditional probability of default during a period, given that the firm has survived to the beginning of that period.

### 4. Hazard Rate Fitting

Raw annual hazard rates are modeled using two approaches.

**Piecewise Constant Hazard**

Hazard rates are averaged within predefined time segments to produce a smoother piecewise approximation.

**Exponential Hazard Model**

An exponential hazard curve is fitted separately for each rating:

$$
h(t) = a e^{bt}
$$

where $a$ controls the hazard level and $b$ captures how default intensity changes over time.

### 5. Expected Time to Default

Expected time to default is estimated using absorbing Markov chain theory.

After removing the absorbing default state, the transient transition matrix is denoted by $Q$.

The fundamental matrix is:

$$
N = (I-Q)^{-1}
$$

where each element $N_{ij}$ represents the expected number of periods spent in transient state $j$ before default when starting from state $i$.

Expected time to default is then:

$$
ETD = N\mathbf{1}
$$

### 6. Stress Testing

A stressed transition matrix is constructed by increasing one-year default probabilities by 50%:

$$
P_{i,D}^{stress}
=
1.5P_{i,D}^{base}
$$

The remaining non-default transition probabilities are proportionally rescaled so that each row continues to sum to one.

The stressed matrix is then propagated through the same Markov framework to measure the impact on multi-year cumulative default probabilities.

### 7. Benchmark Validation

Model-generated cumulative default curves are compared with historical S&P cumulative default benchmarks for A, BBB, and BB rating categories.

Validation is measured using:

**Mean Absolute Gap**

$$
\text{Mean Absolute Gap}
=
\frac{1}{T}
\sum_{t=1}^{T}
\left|F_{model}(t)-F_{benchmark}(t)\right|
$$

**Maximum Absolute Gap**

$$
\text{Maximum Absolute Gap}
=
\max_t
\left|F_{model}(t)-F_{benchmark}(t)\right|
$$

This provides an external reasonableness check on the model's multi-year default projections.

## Key Results

### 10-Year Cumulative Default Probability

The simplified model produces approximately:

| Initial Rating | 10-Year Cumulative Default Probability |
|---|---:|
| A | 2.4% |
| BBB | 20.3% |
| BB | 77.3% |

Default risk increases sharply as credit quality deteriorates.

The BB result refers to the project's aggregated speculative-grade state, which combines BB, B, CCC, and CC ratings rather than representing a standalone historical BB rating.

### Expected Time to Default

| Initial Rating | Expected Time to Default |
|---|---:|
| A | ~110 years |
| BBB | ~68 years |
| BB | ~13.7 years |

Lower-rated firms exhibit substantially shorter expected times to absorption into default.

ETD should be interpreted as the mathematical expected absorption time under a time-homogeneous Markov process rather than as a literal forecast of when an individual firm will default.

### Hazard Rate Behavior

Lower-rated firms exhibit higher and more front-loaded hazard rates.

This indicates that weaker credit quality is associated not only with a higher overall probability of default, but also with default risk occurring earlier in the credit lifecycle.

### Stress Testing

Increasing one-year default probabilities under the stress scenario produces higher cumulative default probabilities across the projection horizon.

The difference between stressed and baseline default curves generally increases over time as the one-year stress propagates through repeated rating transitions.

### Benchmark Validation

The model captures the general ordering and shape of historical default curves but shows quantitative deviations from the external benchmark.

Approximate mean absolute validation gaps are:

| Rating | Mean Absolute Gap |
|---|---:|
| A | ~7.5% |
| BBB | ~12% |
| BB | ~16% |

The results highlight the limitations of using a static transition matrix and coarse rating aggregation to represent real-world credit dynamics.

## Model Limitations

The framework intentionally uses a simplified credit migration structure. Important limitations include:

- **Time-homogeneous transitions:** the same transition matrix is assumed to apply in every future period.
- **Coarse rating aggregation:** several original rating categories are combined into broader states, particularly the aggregated BB category.
- **Simplified aggregation:** transition probabilities are aggregated without issuer- or exposure-weighted averaging.
- **Limited macroeconomic dynamics:** transition probabilities do not explicitly depend on interest rates, economic growth, unemployment, or credit-cycle conditions.
- **Simplified stress scenario:** stress is applied primarily through higher default probabilities rather than explicitly increasing downgrade probabilities or reducing upgrade probabilities.
- **Historical benchmark differences:** Moody's transition data and S&P benchmark data may reflect different samples, periods, and rating methodologies.

These limitations help explain the observed deviations between model-generated and benchmark default curves.

## Potential Improvements

Future extensions could include:

- Estimating transition matrices separately for different economic regimes
- Introducing time-varying or macro-conditioned transition probabilities
- Using issuer- or exposure-weighted rating aggregation
- Modeling finer rating categories instead of broad A / BBB / BB states
- Designing stress scenarios that jointly increase downgrade and default probabilities
- Calibrating hazard models directly to market or historical default data
- Incorporating recovery rates and loss given default (LGD)
- Extending the framework toward expected credit loss or credit portfolio loss modeling

## Project Structure

```text
credit-risk-migration-model/
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── transition_matrix.py
│   ├── migration_simulator.py
│   ├── default_model.py
│   ├── hazard_fitting.py
│   ├── etd.py
│   ├── stress_test.py
│   ├── validation.py
│   └── visualization.py
│
├── outputs/
│   ├── figures/
│   └── tables/
│
├── main.py
├── requirements.txt
└── README.md
```

## Output Files

The project generates tables for:

- Transition matrices
- Cumulative default probabilities
- Survival probabilities
- Marginal default probabilities
- Hazard rates
- Piecewise and fitted hazard curves
- Expected time to default
- Baseline vs. stressed default curves
- Model vs. benchmark validation
- Validation gap summaries

Figures are also generated for the major model outputs and diagnostic comparisons.

## Technologies

- Python
- NumPy
- pandas
- SciPy
- Matplotlib
- Markov Chain Modeling
- Nonlinear Curve Fitting
- Credit Risk Modeling

## Summary

This project demonstrates an end-to-end quantitative credit risk framework that transforms historical one-year rating transitions into multi-year measures of migration and default risk.

By combining Markov-chain migration modeling, hazard-rate analysis, absorbing-chain expected time to default, stress testing, and external benchmark validation, the framework provides both quantitative estimates of credit deterioration and diagnostics of where a simplified static transition model diverges from historical credit behavior.