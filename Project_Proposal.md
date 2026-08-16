# Beyond Hours: A Behavioural Early-Warning System for Workplace Absenteeism Risk

## A. Title
Beyond Hours: Reframing Absenteeism as a Disciplinary-and-Workload Risk Classification Problem

## B. Problem statement
The original dataset is built for regressing absenteeism hours. This project reframes the target: instead of predicting exact hours (noisy, dominated by a few extreme outliers), predict absenteeism risk tier (Low/Medium/High, derived by binning the continuous hours), turning a hard regression task into an actionable HR classification tool.

## C. Research question
Can disciplinary history, workload, and commute/transport burden predict an employee's absenteeism risk tier better than demographic attributes alone?

## D. Dataset
- **Name:** Absenteeism at Work
- **Source:** UCI Machine Learning Repository (id 445), Brazilian courier company, 2007-2010
- **Rows:** 740 records (36 employees, monthly records)
- **Columns:** 21 attributes (target: absenteeism time in hours, continuous — you bin this)
- **Missing values:** None reported
- **Categorical features:** reason for absence (ICD-coded, 28 levels), month, day of week, season, disciplinary failure, education, social drinker/smoker (~8 categorical)
- **Numerical features:** transportation expense, distance from residence to work, service time, age, workload average/day, hit target, weight, height, BMI (~9 numerical)

## E. Why the dataset is suitable
Small, entirely numeric/coded, has genuinely different feature types needing different treatment (high-cardinality ICD codes vs continuous BMI/age), and its natural target is continuous — giving a legitimate reason to build your own classification target rather than using a pre-made one.

## F. Preprocessing possibilities
- Re-type "Reason for absence" (28 ICD codes) as high-cardinality categorical; group rare codes into "Other" to reduce sparsity.
- Bin the continuous target into risk tiers — decide and document thresholds (e.g., tertiles or domain cutoffs); this binning decision is your originality move.
- Outlier treatment on absenteeism hours before binning — a few employees have very large single absences; decide cap vs keep and explain the effect on tier boundaries.
- Multicollinearity check between "Service time" and "Age."
- Scale transportation expense/distance/workload for SVM and Logistic Regression only.

## G. EDA possibilities (6-8 graphs)
- Histogram of raw absenteeism hours (justifies binning choice)
- Bar chart of absence reason frequency
- Box plot of transportation expense by risk tier
- Box plot of BMI by risk tier
- Correlation heatmap of numeric features
- Grouped bar: disciplinary failure vs risk tier
- Box plot: workload average per day vs risk tier
- Count plot: season vs risk tier

## H. Best 4-5 for the A3 poster
Raw hours histogram, absence-reason bar chart, correlation heatmap, transportation-expense box plot by tier, disciplinary-failure grouped bar.

## I. Feature engineering (4-6 features)
- **Absence Rate** = prior absence records for that employee ID / total records → per-employee historical tendency; must be computed only from training folds to avoid leakage.
- **Commute Burden Index** = transportation expense x distance → combined commute cost proxy.
- **Workload Pressure** = workload average per day / hit target → normalizes workload against expected output.
- **Age-Service Ratio** = service time / age → career-stage proxy.
- **High-BMI Flag** = 1 if BMI >= 30 else 0.
- **Reason Category** = group 28 ICD codes into 4-5 broader categories (medical, injury, dental, other).

## J. Original vs engineered feature experiment
Compare Experiment A (raw 21 features minus target) vs Experiment B (A + engineered) on identical models/splits, reporting Accuracy/macro-F1/ROC-AUC. Flag "Absence Rate" as leakage-risk and show results with/without leave-one-employee-out care.

## K. Recommended 2-3 ML models
Logistic Regression, Decision Tree (CART), Random Forest

## L. Why those models
CART fits Unit 5 directly and produces a human-readable tree HR staff could act on. Logistic Regression is the interpretable linear baseline. Random Forest lets you compare a single tree against an ensemble and discuss variance reduction.

## M. K-Fold feasibility
Fully feasible — 5 or 10-fold, stratified by risk tier.

## N. LOOCV feasibility
Feasible and fast at 740 rows — good candidate to show the K-Fold vs LOOCV variance comparison.

## O. Model evaluation metrics
Accuracy, macro-Precision/Recall/F1, ROC-AUC (OvR), confusion matrix. Recall on "High risk" tier is arguably the most operationally important metric.
