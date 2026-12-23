"""PRODIGY_DS_02 - Data cleaning and EDA on the Titanic dataset."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
df = pd.read_csv("train.csv")

# ---------------- 1. DATA CLEANING ----------------
print("Shape:", df.shape)
print("Missing values:\n", df.isna().sum()[lambda s: s > 0])
print("Duplicate rows:", df.duplicated().sum())

df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(lambda s: s.fillna(s.median()))
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["HasCabin"] = df["Cabin"].notna().astype(int)   # Cabin is 77% missing
df = df.drop(columns=["Cabin"])

# Feature engineering
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
common = ["Mr", "Miss", "Mrs", "Master"]
df["Title"] = df["Title"].where(df["Title"].isin(common), "Other")
df["AgeGroup"] = pd.cut(df["Age"], [0, 12, 18, 35, 60, 100],
                        labels=["Child", "Teen", "Young Adult", "Adult", "Senior"])

print("\nMissing after cleaning:", int(df.isna().sum().sum()))
df.to_csv("titanic_cleaned.csv", index=False)

# ---------------- 2. EDA ----------------
print(f"\nOverall survival rate: {df.Survived.mean():.1%}")
for col in ["Sex", "Pclass", "Embarked", "AgeGroup", "IsAlone", "Title"]:
    print(f"\nSurvival rate by {col}:\n{(df.groupby(col, observed=True).Survived.mean()*100).round(1).to_string()}")

# Chart 1: survival by sex and class
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.barplot(data=df, x="Sex", y="Survived", ax=ax[0], palette="Set2", errorbar=None)
ax[0].set_title("Survival Rate by Sex"); ax[0].set_ylabel("Survival rate")
sns.barplot(data=df, x="Pclass", y="Survived", hue="Sex", ax=ax[1], palette="Set2", errorbar=None)
ax[1].set_title("Survival Rate by Class and Sex"); ax[1].set_ylabel("Survival rate")
plt.tight_layout(); plt.savefig("survival_by_sex_class.png", dpi=150); plt.close()

# Chart 2: age distribution
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(data=df, x="Age", hue="Survived", bins=25, multiple="stack", ax=ax[0], palette="Set1")
ax[0].set_title("Age Distribution by Survival")
sns.barplot(data=df, x="AgeGroup", y="Survived", ax=ax[1], palette="Blues_d", errorbar=None)
ax[1].set_title("Survival Rate by Age Group"); ax[1].set_ylabel("Survival rate")
plt.tight_layout(); plt.savefig("age_analysis.png", dpi=150); plt.close()

# Chart 3: fare and family
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=df, x="Pclass", y="Fare", ax=ax[0], palette="Pastel1")
ax[0].set_yscale("log"); ax[0].set_title("Fare by Class (log scale)")
sns.barplot(data=df, x="FamilySize", y="Survived", ax=ax[1], color="#4c6ef5", errorbar=None)
ax[1].set_title("Survival Rate by Family Size"); ax[1].set_ylabel("Survival rate")
plt.tight_layout(); plt.savefig("fare_family.png", dpi=150); plt.close()

# Chart 4: correlation heatmap
num = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone", "HasCabin"]]
df_c = num.copy(); df_c["Sex (male=1)"] = (df.Sex == "male").astype(int)
plt.figure(figsize=(9, 7))
sns.heatmap(df_c.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap"); plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150); plt.close()

print("\nCorrelation with Survived:\n", df_c.corr()["Survived"].drop("Survived").round(2).sort_values().to_string())
