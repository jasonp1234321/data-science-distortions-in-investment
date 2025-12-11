import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

dataFile = "total_equity_and_bonds_data_table.csv"
df = pd.read_csv(dataFile)

df["countryGroup"] = "otherGroup"

df.loc[df["cntry_name"].isin(["UNITED STATES","UNITED KINGDOM","GERMANY","FRANCE","CANADA","JAPAN","AUSTRALIA"]), "countryGroup"] = "advancedGroup"
df.loc[df["cntry_name"].isin(["CHINA","BRAZIL","INDIA","MEXICO","SOUTH AFRICA","INDONESIA"]), "countryGroup"] = "emergingGroup"

df = df[df["countryGroup"].isin(["emergingGroup","advancedGroup"])]

distortionCols = [c for c in df.columns if "mv_difference_nat_vs_res_" in c]

dfLong = df.melt(id_vars=["cntry_name","countryGroup"], value_vars=distortionCols,
                 var_name="yearCol", value_name="distortionValue")

dfLong["year"] = dfLong["yearCol"].str.extract(r"(\d{4})").astype(int)

plt.figure(figsize=(12,6))
sns.lineplot(data=dfLong, x="year", y="distortionValue", hue="countryGroup")
plt.title("Distortion Over Time Emerging Vs Advanced")
plt.xlabel("year")
plt.ylabel("Distortion Value")
plt.show()
