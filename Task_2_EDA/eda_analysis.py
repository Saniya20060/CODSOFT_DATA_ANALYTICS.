
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Set project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "retail_sales.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# 2. Load the dataset
df = pd.read_csv(DATA_FILE)
df["Date"] = pd.to_datetime(df["Date"])

print("\n========== RETAIL SALES EDA ==========")

# 3. Inspect the dataset
print("\nFirst five rows:")
print(df.head())

print("\nDataset shape (rows, columns):")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

# 4. Descriptive statistics
print("\n========== DESCRIPTIVE STATISTICS ==========")
print(df[["Quantity", "Revenue", "Profit"]].describe())

# 5. Business question 1:
# Which category generates the highest revenue?
category_sales = df.groupby("Category")["Revenue"].sum().sort_values(
    ascending=False
)

print("\nRevenue by category:")
print(category_sales)

# 6. Business question 2:
# Which region generates the highest revenue?
region_sales = df.groupby("Region")["Revenue"].sum().sort_values(
    ascending=False
)

print("\nRevenue by region:")
print(region_sales)

# 7. Business question 3:
# Which month has the highest revenue?
df["Month"] = df["Date"].dt.to_period("M").astype(str)
monthly_sales = df.groupby("Month")["Revenue"].sum()

print("\nMonthly revenue:")
print(monthly_sales)

# 8. Business question 4:
# Which customer type generates more revenue?
customer_sales = df.groupby("CustomerType")["Revenue"].sum()

print("\nRevenue by customer type:")
print(customer_sales)

# 9. Detect unusual values using IQR
Q1 = df["Revenue"].quantile(0.25)
Q3 = df["Revenue"].quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["Revenue"] < lower_limit) |
    (df["Revenue"] > upper_limit)
]

print("\n========== OUTLIER ANALYSIS ==========")
print("Lower limit:", lower_limit)
print("Upper limit:", upper_limit)
print("Possible revenue outliers:")
print(outliers[["Product", "Revenue"]])

# 10. Relationship between numerical variables
print("\n========== CORRELATION ==========")
print(df[["Quantity", "Revenue", "Profit"]].corr())

# 11. Create charts
sns.set_theme(style="whitegrid")

# Bar chart: Revenue by category
plt.figure(figsize=(8, 5))
category_sales.plot(kind="bar")
plt.title("Revenue by Product Category")
plt.xlabel("Category")
plt.ylabel("Total Revenue")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "category_revenue.png")
plt.close()

# Line chart: Monthly revenue
plt.figure(figsize=(8, 5))
monthly_sales.plot(kind="line", marker="o")
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "monthly_revenue.png")
plt.close()

# Histogram: Revenue distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Revenue"], bins=8, kde=True)
plt.title("Revenue Distribution")
plt.xlabel("Revenue")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "revenue_distribution.png")
plt.close()

# Scatter plot: Revenue and profit
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Revenue", y="Profit", hue="Category")
plt.title("Relationship Between Revenue and Profit")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "revenue_profit.png")
plt.close()

# Box plot: Revenue outliers
plt.figure(figsize=(8, 5))
sns.boxplot(y=df["Revenue"])
plt.title("Revenue Outlier Detection")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "revenue_outliers.png")
plt.close()

# 12. Create a short findings report
best_category = category_sales.idxmax()
best_region = region_sales.idxmax()
best_month = monthly_sales.idxmax()
best_customer = customer_sales.idxmax()

report = f"""
RETAIL SALES - EDA FINDINGS REPORT

Total records: {len(df)}
Total revenue: {df['Revenue'].sum():,.2f}
Total profit: {df['Profit'].sum():,.2f}

Highest revenue category: {best_category}
Highest revenue region: {best_region}
Best revenue month: {best_month}
Highest revenue customer type: {best_customer}

Possible revenue outliers: {len(outliers)}

Correlation between revenue and profit:
{df[['Revenue', 'Profit']].corr().iloc[0, 1]:.2f}

This report was generated using Python and Pandas.
"""

report_file = OUTPUT_DIR / "eda_report.txt"
report_file.write_text(report, encoding="utf-8")

print("\n========== FINAL FINDINGS ==========")
print(report)

print("\nAnalysis completed successfully!")
print("Charts and report saved inside the outputs folder.")
