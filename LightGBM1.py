import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

#Verileri oku
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")


def basic_info(train_df):
    print("İlk 5 Satır:")
    print(train_df.head(), "\n")
    print("Boyut:", train_df.shape, "\n")
    print("Bilgi:")
    print(train_df.info(), "\n")
    print("Tanımlayıcı İstatistikler:")
    print(train_df.describe(), "\n")

basic_info(train_df)


def compute_target_correlations(train_df, target_columns, top_n=5):
    results = {}
    for target in target_columns:
        correlations = train_df.corr()[target].sort_values(ascending=False)
        results[target] = correlations.drop(labels=target).head(top_n)
    return results

def pprint_target_correlations(train_df, target_columns, top_n=5):
    correlations_dict = compute_target_correlations(train_df, target_columns, top_n)
    for target, correlations in correlations_dict.items():
        print(f"\n Hedef Değişken: '{target}' ile En İlişkili Değişkenler:")
        print(correlations.to_string())

def correlation_analysis(train_df):
    corr_matrix = train_df.corr()
    print("🔗 Genel Korelasyonlar (total_fare ile):")
    print(corr_matrix["total_fare"].sort_values(ascending=False), "\n")

    # Görsel ısı haritası
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Korelasyon Matrisi")
    plt.tight_layout()
    plt.show()

    # Hedef odaklı korelasyonlar
    target_columns = ["fare", "tip", "miscellaneous_fees"]
    pprint_target_correlations(train_df, target_columns)

correlation_analysis(train_df)



## MODELL ################

import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from skopt import BayesSearchCV
from skopt.space import Real, Integer
from sklearn.model_selection import train_test_split
import joblib

features = ["trip_duration", "surge_applied", "distance_traveled", "num_of_passengers"]
X = train_df[features]
y = train_df["fare"]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = lgb.LGBMRegressor(random_state=42)
param_space = {
    "num_leaves": Integer(10, 100),
    "max_depth": Integer(3, 15),
    "learning_rate": Real(0.01, 0.3, prior='log-uniform'),
    "n_estimators": Integer(50, 500),
    "min_child_samples": Integer(5, 50)
}

# Bayes optimizasyonu
opt = BayesSearchCV(
    estimator=model,
    search_spaces=param_space,
    scoring='neg_mean_absolute_error',
    n_iter=32,
    cv=3,
    n_jobs=-1,
    random_state=42,
    verbose=0
)

opt.fit(X_train, y_train)


print(" En iyi hiperparametreler:")
print(opt.best_params_)

# Doğrulama performansı
best_model = opt.best_estimator_
y_pred = best_model.predict(X_val)

print("\n Doğrulama Performansı:")
print(f"MAE : {mean_absolute_error(y_val, y_pred):.2f}")
rmse = np.sqrt(mean_squared_error(y_val, y_pred))
print(f"RMSE: {rmse:.2f}")
print(f"R^2  : {r2_score(y_val, y_pred):.3f}")

# Doğrulama Performansı:
#MAE : 8.33
#RMSE: 44.63
#R^2  : 0.734

####################################### hata oranını azltmak için anomalileri yakalayıp çıkarmak istiyorum #########################

