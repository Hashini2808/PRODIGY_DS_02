# PRODIGY_DS_02
Data Science Internship, Prodigy InfoTech, Task 02: data cleaning and exploratory data analysis (EDA).

**Dataset:** Titanic (Kaggle), `train.csv`, 891 passengers.

## Data cleaning
- **Age** (177 missing): filled with the median age of the passenger's class and sex
- **Embarked** (2 missing): filled with the most common port (S)
- **Cabin** (687 missing, 77%): dropped, but kept as a `HasCabin` flag
- No duplicate rows found
- **New features:** `FamilySize`, `IsAlone`, `Title` (from names), `AgeGroup`
- Cleaned data saved as `titanic_cleaned.csv`

## Charts
- `survival_by_sex_class.png`: survival by sex, and by class and sex
- `age_analysis.png`: age distribution and survival by age group
- `fare_family.png`: fare by class and survival by family size
- `correlation_heatmap.png`: correlations between variables

## Key findings
- Overall survival rate was 38.4%.
- **Sex:** 74.2% of women survived versus 18.9% of men (correlation -0.54, the strongest).
- **Class:** survival fell from 63.0% in 1st class to 47.3% in 2nd and 24.2% in 3rd.
- **Age:** children (12 and under) had a 58% survival rate; seniors had the lowest (22.7%).
- **Family:** passengers travelling with family survived more (50.6%) than those alone (30.4%).
- **Port:** passengers who boarded at Cherbourg survived more (55.4%) than at Southampton (33.9%).
- Having a recorded cabin and paying a higher fare were both linked to survival.

## Run
```
pip install pandas numpy matplotlib seaborn
python task02.py
```
