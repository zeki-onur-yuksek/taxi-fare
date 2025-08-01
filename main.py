import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from skopt import BayesSearchCV
from skopt.space import Real, Integer
from sklearn.model_selection import train_test_split
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

#Verileri oku
train_df = pd.read_csv("train_cleaned.csv")
test_df = pd.read_csv("test_cleaned.csv")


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
#MAE : 5.64
#RMSE: 19.28
#R^2  : 0.911