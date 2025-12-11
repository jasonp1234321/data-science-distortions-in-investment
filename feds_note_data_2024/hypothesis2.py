import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

dataFile = "total_equity_and_bonds_data_table.csv"
df = pd.read_csv(dataFile)

df["countryGroup"] = "otherGroup"
df.loc[df["cntry_name"].isin(["UNITED STATES","UNITED KINGDOM","GERMANY","FRANCE","CANADA","JAPAN","AUSTRALIA"]), "countryGroup"] = "advancedGroup"
df.loc[df["cntry_name"].isin(["CHINA","BRAZIL","INDIA","MEXICO","SOUTH AFRICA","INDONESIA"]), "countryGroup"] = "emergingGroup"
df.loc[df["cntry_name"].isin(["CAYMAN ISLANDS","LUXEMBOURG","IRELAND","NETHERLANDS","BERMUDA","SINGAPORE"]), "countryGroup"] = "offshoreGroup"

distortionCols = [c for c in df.columns if "mv_difference_nat_vs_res_" in c]

dfLong = df.melt(id_vars=["cntry_name","countryGroup"],
                 value_vars=distortionCols,
                 var_name="yearCol",
                 value_name="distortionValue")

dfLong["year"] = dfLong["yearCol"].str.extract(r"(\d{4})").astype(int)

xValues = dfLong[["year","countryGroup"]]
yValues = dfLong["distortionValue"]

encoder = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["countryGroup"])
    ],
    remainder="passthrough"
)

model = Pipeline([
    ("encoder", encoder),
    ("regressor", RandomForestRegressor(n_estimators=200, random_state=0))
])

xTrain, xTest, yTrain, yTest = train_test_split(xValues, yValues, test_size=0.2, random_state=0)

model.fit(xTrain, yTrain)

r2Value = model.score(xTest, yTest)
print("r2Value:", r2Value)

plt.figure(figsize=(10,6))
sns.scatterplot(x=yTest, y=model.predict(xTest))
plt.xlabel("actualDistortion")
plt.ylabel("predictedDistortion")
plt.title("actualVsPredictedDistortion")
plt.show()
