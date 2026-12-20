# Screen Time & Mental Health — Data Analytics Model

An analysis of the relationship between screen time, social media usage and mental health indicators, including a data-quality audit and regression modelling.

## Dataset

`mental_health_analysis.csv` — per-respondent records covering screen time, social media hours and associated wellbeing measures.

## What the analysis covers

**1. Data quality audit**

`analyze_screen_social_time()` flags logically inconsistent rows — records where `Social_Media_Hours` exceeds total `Screen_Time_Hours`. The script reports those rows with descriptive statistics and enumerates plausible causes:

- Definition differences (social media counted outside total screen time, background usage)
- Collection issues (instrumentation errors, differing measurement methods)
- User behaviour (multitasking, multiple devices)
- Dataset construction (sources combined inconsistently)

**2. Modelling**

- Categorical features encoded with `LabelEncoder`
- Train/test split
- **Linear Regression** as an interpretable baseline
- **Random Forest Regressor** for comparison
- Evaluated with RMSE and R²

## Getting started

```bash
pip install pandas matplotlib scikit-learn
python data_analytics_model.py
```

## Tech stack

pandas · matplotlib · scikit-learn
