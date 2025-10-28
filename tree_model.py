# -*- encoding: utf-8 -*-
"""
@File    :   tree_model.py
@Time    :   2025-10-28
@Author  :   niuliang
@Version :   1.0
@Contact :   niouleung@gmail.com.cn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

warnings.filterwarnings("ignore")

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

# 读取数据
df = pd.read_csv('base_full.csv')

from sklearn.model_selection import train_test_split

# 划分特征和目标变量
features = df.columns[:10].tolist()
target = df.columns[-3]
X = df[features]
y = df[target]

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=40
)


# 1. KNN模型
print("\nTraining KNN model...")
knn_model = KNeighborsRegressor()
knn_param_grid = {
    'n_neighbors': list(range(1, 31)),
    'weights': ['uniform', 'distance'],
    'p': [1, 2]
}
knn_cv = KFold(n_splits=5, shuffle=True, random_state=42)
knn_grid_search = GridSearchCV(
    estimator=knn_model,
    param_grid=knn_param_grid,
    cv=knn_cv,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=0
)
knn_grid_search.fit(X_train, y_train)
print("KNN Best parameters found: ", knn_grid_search.best_params_)

# 2. 随机森林模型
print("\nTraining Random Forest model...")
rf_model = RandomForestRegressor(random_state=42)
rf_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'bootstrap': [True, False]
}
rf_cv = KFold(n_splits=5, shuffle=True, random_state=42)
rf_grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=rf_param_grid,
    cv=rf_cv,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=0
)
rf_grid_search.fit(X_train, y_train)
print("RF Best parameters found: ", rf_grid_search.best_params_)

# 3. XGBoost模型
print("\nTraining XGBoost model...")
xgb_model = XGBRegressor(random_state=42)
xgb_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 6, 10],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'gamma': [0, 0.1],
    'min_child_weight': [1, 5]
}
xgb_cv = KFold(n_splits=5, shuffle=True, random_state=42)
xgb_grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=xgb_param_grid,
    cv=xgb_cv,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=0
)
xgb_grid_search.fit(X_train, y_train)
print("XGBoost Best parameters found: ", xgb_grid_search.best_params_)

# 4. LightGBM模型
print("\nTraining LightGBM model...")
lgbm_model = LGBMRegressor(random_state=42, verbose=-1)
lgbm_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 10],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'min_child_samples': [10, 20],
    'reg_alpha': [0, 0.1],
    'reg_lambda': [0, 0.1]
}
lgbm_cv = KFold(n_splits=5, shuffle=True, random_state=42)
lgbm_grid_search = GridSearchCV(
    estimator=lgbm_model,
    param_grid=lgbm_param_grid,
    cv=lgbm_cv,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=0
)
lgbm_grid_search.fit(X_train, y_train)
print("LGBM Best parameters found: ", lgbm_grid_search.best_params_)

# 5. CatBoost模型
print("\nTraining CatBoost model...")
catboost_model = CatBoostRegressor(random_state=42, verbose=0)
catboost_param_grid = {
    'iterations': [100, 200],
    'depth': [3, 10],
    'learning_rate': [0.01, 0.3],
    'l2_leaf_reg': [1, 5],
    'border_count': [32, 128],
    'subsample': [0.8, 1.0],
    'colsample_bylevel': [0.8, 1.0]
}
catboost_cv = KFold(n_splits=5, shuffle=True, random_state=42)
catboost_grid_search = GridSearchCV(
    estimator=catboost_model,
    param_grid=catboost_param_grid,
    cv=catboost_cv,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=0
)
catboost_grid_search.fit(X_train, y_train)
print("CatBoost Best parameters found: ", catboost_grid_search.best_params_)

# 评估所有模型在测试集上的表现
print("\nEvaluating models on test set...")

# 获取最佳模型
best_models = {
    'KNN': knn_grid_search.best_estimator_,
    'Random Forest': rf_grid_search.best_estimator_,
    'XGBoost': xgb_grid_search.best_estimator_,
    'LightGBM': lgbm_grid_search.best_estimator_,
    'CatBoost': catboost_grid_search.best_estimator_
}

# 评估指标
results = []
for name, model in best_models.items():
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    results.append({
        'Model': name,
        'RMSE': f"{rmse:.3f}",
        'R2 Score': f"{r2:.3f}",
        'MAE': f"{mae:.3f}"
    })

# 显示结果
results_df = pd.DataFrame(results)
print("\nTest Set Performance:")
print(results_df.to_string(index=False))

