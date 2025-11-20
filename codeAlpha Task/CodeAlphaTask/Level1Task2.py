#-----------------------------
# ✅ TASK 2 : Unemployment Analysis with Python
#-----------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy import stats

# -------------------------
#  Load & inspect
# -------------------------

df = pd.read_csv('CodeAlphaTask/Unemployment in India.csv')
print("Columns:", df.columns.tolist())
print("Rows:", len(df))
print("Sample:")
print(df.head())

# -------------------------
#  Clean column names (remove extra spaces)
# -------------------------

df.columns = df.columns.str.strip()
print("Clean Columns :" , df.columns.tolist())

# -------------------------
# Convert Date to datetime format
# -------------------------

df["Date"] = pd.to_datetime(df["Date"],errors = "coerce")
 # drop rows where date not valid
df = df.dropna(subset=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Basic info
print("\nDataset Info:")
print(df.info())
print("\nMissing values per column:")
print(df.isna().sum())

# Fill missing unemployment rate with interpolation (if needed)
df["Estimated Unemployment Rate (%)"] = df["Estimated Unemployment Rate (%)"].interpolate()

# Overall Unemployment Trend (India-wide)
plt.figure(figsize=(12,6))
plt.plot(df["Date"],df["Estimated Unemployment Rate (%)"],color = "purple")
plt.title(" Overall Unemployment Rate Trend in India")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.grid(True)
plt.tight_layout()
plt.show()

# Region-wise Average Unemployment
region_mean = df.groupby("Region")["Estimated Unemployment Rate (%)"].mean().sort_values(ascending=False)
plt.figure(figsize=(10,6))
region_mean.plot(kind="bar",color = "teal")
plt.title(" Average Unemployment Rate by Region")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# Rural vs Urban comparison
plt.figure(figsize=(8,5))
sns.boxplot(x="Area" , y="Estimated Unemployment Rate (%)",data=df , palette="Set2" ,hue=True)
plt.title("Rural vs Urban Unemployment Comparison")
plt.tight_layout()
plt.show()

# Monthly trend analysis (average by month)
df["Month"] = df["Date"].dt.month
month_avg = df.groupby("Month")["Estimated Unemployment Rate (%)"].mean()
plt.figure(figsize=(8,4))
plt.plot(month_avg.index , month_avg.values , marker = "o")
plt.xticks(range(1,13))
plt.title(" Average Unemployment Rate by Month")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.grid(True)
plt.tight_layout()
plt.show()

# Covid-19 Impact (March 2020 – Dec 2021)
covid_start = "2020-03-01"
covid_end = "2021-12-31"

pre_covid = df[df["Date"] < covid_start]
covid = df[(df["Date"] >= covid_start) & (df["Date"] <= covid_end)]
post_covid = df[df["Date"] > covid_end]

pre_mean = pre_covid["Estimated Unemployment Rate (%)"].mean()
covid_mean = covid["Estimated Unemployment Rate (%)"].mean()
post_mean = post_covid["Estimated Unemployment Rate (%)"].mean()

print("\n Mean Unemployment Rates:")
print(f"Pre-COVID:  {pre_mean:.2f}%")
print(f"During COVID: {covid_mean:.2f}%")
print(f"Post-COVID:  {post_mean:.2f}%")

# Percent change
change = (covid_mean - pre_mean) / pre_mean *100
print(f"🔺 Change in unemployment during COVID: {change:.2f}%")

# t-test (statistical difference)
t_test = stats.ttest_ind(pre_covid["Estimated Unemployment Rate (%)"],
                         covid["Estimated Unemployment Rate (%)"],
                         equal_var=False)
print("\nT-test result (pre vs covid):", t_test)


# Plot with COVID highlighted
plt.figure(figsize=(12,6))
plt.plot(df["Date"] , df["Estimated Unemployment Rate (%)"] , label = "Unemployment Rate")
plt.axvspan(pd.to_datetime(covid_start) , pd.to_datetime(covid_end) , color = "red", alpha=0.1 , label ="COVID Period" )
plt.title(" Unemployment Trend Highlighting COVID Period")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.tight_layout()
plt.show()

# Region-wise trend line (top 5 states)
top_regions = df["Region"].value_counts().head(5).index
plt.figure(figsize=(12,6))
for region in top_regions:
    region_df = df[df["Region"]==region]
    plt.plot(region_df["Date"], region_df["Estimated Unemployment Rate (%)"], label=region)
plt.legend()
plt.title("Top 5 Regions - Unemployment Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.show()   

# Policy Insights (automatic summary)
insights = []
if change > 5 :
    insights.append(f"Unemployment increased by {change:.1f}% during COVID → indicates economic slowdown and job loss.")
elif change < -5:
    insights.append(f"Unemployment decreased by {abs(change):.1f}% during COVID → verify data reliability or essential sector hiring.")
else:
    insights.append("Minor change in unemployment during COVID → possible resilience or mixed effects across regions.")


# Seasonal insight
if month_avg.max() - month_avg.min() > 1.5 :
    insights.append("Seasonal trend detected → unemployment peaks during certain months (check agriculture/off-season pattern).")


# Rural/urban insight
rular_mean = df[df["Area"] == "Rular"]["Estimated Unemployment Rate (%)"].mean()
urban_means = df[df["Area"]=="Urban"]["Estimated Unemployment Rate (%)"].mean()
if urban_means > rular_mean:
    insights.append(f"Urban areas ({urban_means:.1f}%) show higher unemployment than rural ({rular_mean:.1f}%) → urban job programs needed.")
else:
    insights.append(f"Rural areas ({rular_mean:.1f}%) show higher unemployment → rural employment schemes (MGNREGA etc.) can help.")


print("\n💡 Key Insights:")
for s in insights:
    print("•", s)