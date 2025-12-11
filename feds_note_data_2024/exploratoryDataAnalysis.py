import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

filePath = "total_equity_and_bonds_data_table.csv"
df = pd.read_csv(filePath)

distortionCols = [col for col in df.columns if "mv_difference" in col]
yearList = [int(col.split("_")[-1]) for col in distortionCols]

dfDistort = df[distortionCols]
summaryStats = dfDistort.describe()
print(summaryStats)

plt.figure(figsize=(10,6))
plt.hist(dfDistort["mv_difference_nat_vs_res_2020"], bins=30)
plt.title("distortionHistogram2020")
plt.xlabel("distortionValue")
plt.ylabel("frequencyValue")
plt.show()

df["countryGroup"] = "otherGroup"

df.loc[df["cntry_name"].isin(["UNITED STATES","UNITED KINGDOM","GERMANY","FRANCE","CANADA","JAPAN","AUSTRALIA"]), "countryGroup"] = "advancedGroup"
df.loc[df["cntry_name"].isin(["CHINA","BRAZIL","INDIA","MEXICO","SOUTH AFRICA","INDONESIA"]), "countryGroup"] = "emergingGroup"
df.loc[df["cntry_name"].isin(["CAYMAN ISLANDS","LUXEMBOURG","IRELAND","NETHERLANDS","BERMUDA","SINGAPORE"]), "countryGroup"] = "offshoreGroup"

latestDistCol = "mv_difference_nat_vs_res_2020"

plt.figure(figsize=(10,6))
sns.boxplot(x="countryGroup", y=latestDistCol, data=df)
plt.title("distortionByCountryGroup2020")
plt.xlabel("countryGroup")
plt.ylabel("distortionValue")
plt.show()

meanDistortions = []
for col in distortionCols:
    meanDistortions.append(df[col].mean())

plt.figure(figsize=(12,6))
plt.plot(yearList, meanDistortions, marker="o")
plt.title("meanDistortionOverTime")
plt.xlabel("yearValue")
plt.ylabel("meanDistortionValue")
plt.grid(True)
plt.show()

corrMatrix = dfDistort.corr()

plt.figure(figsize=(12,10))
sns.heatmap(corrMatrix, cmap="viridis")
plt.title("distortionCorrelationHeatmap")
plt.show()
