# Flight Delay Prediction

**UC Berkeley MIDS — W261 Machine Learning at Scale**  
Colton Hester · Kenzie Nguyen · Nitya Sree · Anne Hsu · Sai Sriya Mudigonda

---

## Overview

Flight delays cost the US aviation industry billions of dollars annually and create cascading disruptions across airline operations, airports, and passengers. This project builds a **scalable binary classification pipeline** to predict whether a US domestic flight will depart 15+ minutes late — **2 hours before scheduled departure** — giving airlines, airports, and passengers actionable advance notice.

The full dataset spans **2015–2021**, covering 31.7M+ flight records and 630M+ hourly weather observations across all major US domestic airports and territories.

---

## Problem Framing

**Stakeholder:** Airlines and airport operations teams  
**Task:** Binary classification — delayed (≥15 min late) vs. on-time  
**Prediction window:** 2 hours before scheduled departure  
**Primary metric:** F-beta (β=2) — weighted toward recall to minimize missed delay alerts

**Why F-beta with β=2?**  
A false negative (predicting on-time when the flight will be delayed) is more costly than a false positive: passengers miss rebooking opportunities, ground crews aren't repositioned, and airlines incur higher last-minute costs. β=2 penalizes missed delays twice as heavily as false alarms.

---

## Data

| Dataset | Source | Scale |
|---------|--------|-------|
| **Flights** | US DOT TranStats on-time performance | 31,746,841 × 109 (2015–2019) |
| **Weather** | NOAA Global Hourly Surface Data | 630,904,436 × 177 (2015–2021) |
| **Airports** | US DOT airport metadata | 18,097 × 10 |
| **Airport codes** | Datahub.io IATA/ICAO crosswalk | — |

All data accessed via **Databricks** on cloud-hosted Parquet files:
```
dbfs:/mnt/mids-w261/datasets_final_project_2022/parquet_airlines_data/      # 2015–2021
dbfs:/mnt/mids-w261/datasets_final_project_2022/parquet_weather_data/       # 2015–2021
```

The joined **OTPW (On-Time Performance + Weather)** dataset merges flight records with origin-airport weather conditions at departure time, enabling weather-aware feature engineering.

---

## Pipeline

### Phase 1 — EDA & Baseline (Q1 2015)
- Exploratory analysis of delay distributions, null rates, and temporal patterns
- Baseline feature set: carrier, origin, scheduled departure hour, day of week
- Target distribution: ~20% of flights delayed ≥15 min

### Phase 2 — Feature Engineering & Modeling (6-month + 1-year)
Key engineered features:
- **Weather:** precipitation, wind speed, visibility, temperature at origin airport
- **Congestion:** rolling airport-level delay rates by hour and carrier
- **Temporal:** hour of day, day of week, month, holiday proximity
- **Flight history:** prior-leg delay (tail number chaining)

Models evaluated:
- Logistic Regression (baseline)
- Gradient Boosted Trees (GBT) via PySpark MLlib
- MLP (sklearn) with regularization sweep and optimizer comparison
- Threshold tuning across all models using F-beta (β=2)

### Phase 3 — Deep Learning & Scale (2015–2021 full dataset)
- **PyTorch MLP** with dropout ablation and architecture search
- **PySpark distributed training** vs. PyTorch comparison
- Feature ablation study to identify most predictive signals
- PCA for dimensionality analysis
- Weather delay pattern deep-dive (Phase 3.1)

---

## Key Findings

- **Holiday proximity** and **hour of day** were among the strongest temporal predictors — delays compound through the day as aircraft fall behind schedule
- **Airport congestion rate** (rolling % delayed departures in prior 2 hours) was the highest-signal engineered feature
- **Weather features** (especially low visibility and precipitation) improved recall significantly on high-delay days
- **GBT outperformed** logistic regression and sklearn MLP on F-beta (β=2) at matched thresholds
- **PyTorch MLP** matched GBT performance on the full dataset with proper dropout and learning rate tuning, while enabling more flexible architecture search
- Threshold tuning was critical: default 0.5 cutoff underperformed significantly vs. threshold optimized on validation F-beta

---

## Tools & Technologies

| Category | Tools |
|----------|-------|
| Distributed compute | Apache Spark (PySpark) · Databricks |
| ML frameworks | PySpark MLlib · scikit-learn · PyTorch |
| Feature engineering | PySpark SQL · pandas |
| Data storage | Parquet · DBFS |
| Visualization | matplotlib · seaborn |
| Languages | Python · SQL |

---

## Repository Structure

```
.
├── notebooks/
│   ├── data-pipeline/
│   │   ├── Phase2.4_Pipeline_AssemblerOnly_ML_undersample.ipynb
│   │   ├── Phase2.4_Pipeline_StandardScaler_ML_udersample.ipynb
│   │   ├── Phase3.3_Feature_Engineering_under_sampling.ipynb
│   │   ├── Phase3_EDA_Charts_v2.ipynb
│   │   └── Phase4_2_Flight_Weather_Join_Pipeline.ipynb
│   └── models/
│       ├── phase2.5_modeling_GBT_undersample.ipynb
│       ├── phase2.5_modeling_StandardScaler_LR_RF_undersample.ipynb
│       ├── Phase3_MLP_Modeling.ipynb
│       ├── Phase3_MLP_PyTorch.ipynb
│       └── time for transformers.ipynb
├── reports/
│   └── Phase3_Report_Final.html
└── presentations/
    └── MayD(el)ay.pptx.pdf
```

---

## Requirements

- Databricks (ML Runtime)
- PySpark 3.x
- PyTorch 2.x
- Python: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
