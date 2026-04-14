import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# load data
df = pd.read_csv("datasets/final_dataset_full_clean.csv")
df["time"] = pd.to_datetime(df["time"])

# compute z-scores
numeric_df = df.select_dtypes(include=[np.number])
z_scores = np.abs(stats.zscore(numeric_df, nan_policy="omit"))
z_scores = pd.DataFrame(z_scores, columns=numeric_df.columns)

feature = "shortwave_radiation"
anomaly_mask = z_scores[feature] > 3

plt.figure(figsize=(14, 6))
plt.plot(df["time"], df[feature], linewidth=1, alpha=0.7, label="Shortwave Radiation")
plt.scatter(
    df.loc[anomaly_mask, "time"],
    df.loc[anomaly_mask, feature],
    color="red",
    s=20,
    label="Anomalies (|Z| > 3)"
)

plt.title("Shortwave Radiation with Detected Anomalies")
plt.xlabel("Year")
plt.ylabel("Shortwave Radiation")
plt.legend()

ax = plt.gca()
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("datasets/shortwave_radiation_anomalies.png", dpi=200)
print("Saved datasets/shortwave_radiation_anomalies.png")