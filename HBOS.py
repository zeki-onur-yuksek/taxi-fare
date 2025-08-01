import pandas as pd
from sklearn.preprocessing import StandardScaler
from pyod.models.hbos import HBOS


original_train_df = pd.read_csv("train.csv")
original_test_df = pd.read_csv("test.csv")


train_df = original_train_df.copy()
test_df = original_test_df.copy()


X_train = train_df[["fare"]]
X_test = test_df[["fare"]]


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


hbos = HBOS()
hbos.fit(X_train_scaled)


train_df["fare_anomaly"] = hbos.labels_
test_df["fare_anomaly"] = hbos.predict(X_test_scaled)


print(" TRAIN")
print(f"Toplam Satır: {len(train_df)}")
print(f"Anomali Sayısı: {train_df['fare_anomaly'].sum()}")

print(f"Toplam Satır: {len(test_df)}")
print(f"Anomali Sayısı: {test_df['fare_anomaly'].sum()}")


train_clean = train_df[train_df["fare_anomaly"] == 0].reset_index(drop=True)
test_clean = test_df[test_df["fare_anomaly"] == 0].reset_index(drop=True)


train_df.to_csv("train_with_hbos.csv", index=False)
test_df.to_csv("test_with_hbos.csv", index=False)

train_clean.to_csv("train_cleaned.csv", index=False)
test_clean.to_csv("test_cleaned.csv", index=False)


