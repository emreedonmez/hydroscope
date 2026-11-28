from hydroscope.data import Dataset, prepare

prepare()
dataset = Dataset()
print(
    f"Prepared {dataset.features.shape[0]} cycles and {dataset.features.shape[1]} features."
)
