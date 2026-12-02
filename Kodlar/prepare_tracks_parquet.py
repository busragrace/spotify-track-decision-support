import pandas as pd

zen = pd.read_csv(r"C:\Makine_Ogrenmesi\tracks.csv", low_memory=False, nrows=20000)
zen.sample(2000, random_state=42).to_csv(r"C:\Makine_Ogrenmesi\zenodo_sample.csv", index=False)

mp = pd.read_csv(r"C:\Makine_Ogrenmesi\dataset.csv")
mp.sample(2000, random_state=42).to_csv(r"C:\Makine_Ogrenmesi\mp_sample.csv", index=False)