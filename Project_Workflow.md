# Project Workflow: Beyond Hours

## The Big Picture
Your dataset (Absenteeism at Work) naturally supports regression — predicting exact hours absent. But you're deliberately turning it into a classification problem — predicting a risk category instead. Why does this matter? Because hours-absent is dominated by a few extreme outliers (one employee gone for 120 hours skews everything), so predicting the exact number is noisy and not very actionable for HR. Predicting "Low / Medium / High risk" is cleaner and something a manager can actually act on. That reframing is the spine of your whole project.

## Step 1: Understand the raw data
Before touching any code logic, you just look:
- **Shape** — 740 rows, 21 columns
- **Data types** — everything arrives as numbers, even things that aren't really numeric (e.g., "Reason for absence" is stored as an integer 1–28, but it's actually a category — code 1 doesn't mean "more" than code 2, it's just a different reason)
- **The target** — "Absenteeism time in hours" — you'll look at its distribution first (histogram) before deciding anything else, because that distribution is what tells you how to bin it

This step matters because a huge number of beginner mistakes come from not noticing that a column is secretly categorical.

## Step 2: Define your risk tiers (the most important decision in the project)
This is where your originality lives, so it deserves real thought, not a guess.
- Plot the histogram of absenteeism hours first
- You'll likely see: a big cluster at low hours, a long thin tail of rare extreme absences
- From that shape, decide your cutoffs — e.g., tertiles (roughly equal-sized groups) vs domain-informed cutoffs (e.g., "0–3 hours = Low, 4–16 = Medium, 17+ = High" based on what a "typical sick day" vs "extended leave" looks like)
- Write down why you picked your cutoffs — this justification is literally what makes your project defensible as "original" rather than arbitrary

## Step 3: Preprocessing
Now you clean the data for modeling:
- **Re-type categoricals** — Reason for absence, Month, Day of week, Season, Disciplinary failure, Education, Social drinker/smoker get treated as categories, not numbers
- **Handle the high-cardinality reason codes** — 28 distinct reasons is a lot for one-hot encoding on a 740-row dataset (too many columns, too little data per column); group rare codes into an "Other" bucket, or roll them into broader categories (medical, injury, other)
- **Outlier decision on hours** — since you've already used this distribution to set your tiers, decide whether extreme values need capping before any numeric features (not the target) are scaled
- **Scaling** — only needed for models sensitive to feature scale (Logistic Regression); tree-based models (CART, Random Forest) don't need it

## Step 4: EDA (Exploratory Data Analysis)
This is where you look for patterns, not just clean data:
- Plot each meaningful feature against your risk tiers (box plots for numeric, bar charts for categorical)
- Look for: does high transportation expense correlate with higher risk tier? Does disciplinary failure history correlate with risk?
- You genuinely don't know the answers yet — that's the point of EDA, it's discovery, not confirmation
- From these plots, pick your best 4–5 for the poster (the ones that show the clearest, most interesting pattern)

## Step 5: Feature engineering
Now you build new columns from the existing ones, based on domain logic:
- e.g., **"Commute Burden"** = transportation expense × distance — captures total commute cost as one number instead of two separate ones
- e.g., **"Workload Pressure"** = workload average ÷ hit target — normalizes workload against expected output
- Each new feature needs a reason — you're not just throwing in random combinations

## Step 6: Original vs Engineered comparison
This is a controlled experiment:
- Train your models once using only the raw features (Experiment A)
- Train the same models again using raw + engineered features (Experiment B)
- Compare accuracy/F1/etc. between the two
- You don't know the answer until you run it — maybe engineering helps, maybe it doesn't. Either result is a valid, reportable finding.

## Step 7: Train/test split
Split the data (e.g., 80/20) before you do anything that "learns" from the data (like fitting a scaler) — this prevents your test set from silently leaking information into training, which would make your evaluation dishonest.

## Step 8: Models
You'll train three: Logistic Regression (simple, interpretable baseline), CART/Decision Tree (produces a readable rulebook), Random Forest (ensemble of trees, usually more accurate). Comparing these three tells a clean story: simple linear model → single tree → ensemble of trees.

## Step 9: Cross-validation (K-Fold and LOOCV)
Instead of trusting a single train/test split (which could be lucky or unlucky), you validate more rigorously:
- **K-Fold** — split data into K chunks, train on K−1, test on the last, repeat K times, average the results. Gives a stable estimate.
- **LOOCV** — the extreme version: each "fold" is just 1 row held out, repeated 740 times. More thorough, but only feasible here because your dataset is small (740 rows means it doesn't take too long to run).
- You'll compare the two and discuss whether they roughly agree or diverge.

## Step 10: Final evaluation
On your held-out test set, report accuracy, precision, recall, F1, ROC-AUC, and the confusion matrix. Then interpret it: which tier's recall matters most? Probably "High risk" — missing a genuinely high-risk employee is more costly to HR than a false alarm.

## Step 11: Conclusion
Tie it back to your research question: did workload/disciplinary/commute features predict risk better than demographics alone? What did feature importance show? What would you do differently with more data?
