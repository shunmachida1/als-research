
import pandas as pd
import numpy as np

FEATURE_SET = "egemaps"

minsk = pd.read_csv(
    f"data/processed/minsk/{FEATURE_SET}_features.csv"
)

voc = pd.read_csv(
    f"data/processed/voc/{FEATURE_SET}_features.csv"
)

print("Minsk shape:", minsk.shape)
print("VOC shape:", voc.shape)

print("Minsk columns missing from VOC:",
      set(minsk.columns) - set(voc.columns))

print("VOC columns missing from Minsk:",
      set(voc.columns) - set(minsk.columns))

print("Same column order:", 
      list(minsk.columns) == list(voc.columns))
feature_columns = minsk.drop(
    columns=["participant_id", "diagnosis"]
).columns

minsk_features = minsk[feature_columns]
voc_features = voc[feature_columns]

minsk_means = minsk_features.mean()
voc_means = voc_features.mean()

minsk_stds = minsk_features.std()
voc_stds = voc_features.std()

comparison = pd.DataFrame({
    "minsk_mean": minsk_means,
    "voc_mean": voc_means,
    "minsk_std": minsk_stds,
    "voc_std": voc_stds
})

comparison["mean_difference"] = (
    comparison["voc_mean"] - comparison["minsk_mean"]
)

comparison["standardized_difference"] = (
    comparison["mean_difference"] /
    np.sqrt(
        (comparison["minsk_std"] ** 2 +
         comparison["voc_std"] ** 2) / 2
    )
)

comparison["abs_difference"] = (
    comparison["standardized_difference"].abs()
)

comparison = comparison.sort_values(
    "abs_difference", ascending=False
)

print("\nTOP 20 FEATURES WITH LARGEST DISTRIBUTION DIFFERENCES")
print(comparison.head(20).round(3).to_string())

print("\nSUMMARY")
print(
    "Features with standardized difference > 1:",
    (comparison["abs_difference"] > 1).sum()
)
print(
    "Features with standardized difference > 2:",
    (comparison["abs_difference"] > 2).sum()
)

comparison.to_csv(
    "data/processed/feature_distribution_comparison.csv"
)

print("\nSaved comparison CSV.")
