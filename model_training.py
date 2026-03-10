import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import Lasso, ElasticNet, LassoLars, Ridge, BayesianRidge, LinearRegression, TheilSenRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor, AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
import warnings
warnings.filterwarnings('ignore')

# 读取数据
train = pd.read_excel('/Users/huxindan/Desktop/毕设论文数据集/训练集.xlsx')
test = pd.read_excel('/Users/huxindan/Desktop/毕设论文数据集/测试集.xlsx')

# 定义列
target_col = 'λ_s max(nm)'
exclude_cols = ['ID', 'name', 'SMILES']

# 提取特征和目标
feature_cols = [c for c in train.columns if c not in exclude_cols + [target_col]]
X_train = train[feature_cols].dropna()
y_train = train.loc[X_train.index, target_col]
X_test = test[feature_cols].dropna()
y_test = test.loc[X_test.index, target_col]

print(f'训练集: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征')
print(f'测试集: {X_test.shape[0]} 样本, {X_test.shape[1]} 特征\n')

# 模型配置
models_config = [
    # 需要标准化的模型
    ('Lasso Regression', Lasso(random_state=42), True, {'model__alpha': [0.001, 0.01, 0.1, 1, 10]}),
    ('Elastic Net', ElasticNet(random_state=42), True, {'model__alpha': [0.001, 0.01, 0.1, 1], 'model__l1_ratio': [0.3, 0.5, 0.7]}),
    ('Lasso Least Angle Regression', LassoLars(random_state=42), True, {'model__alpha': [0.001, 0.01, 0.1, 1, 10]}),
    ('Ridge Regression', Ridge(random_state=42), True, {'model__alpha': [0.001, 0.01, 0.1, 1, 10]}),
    ('Bayesian Ridge', BayesianRidge(), True, {}),
    ('Linear Regression', LinearRegression(), True, {}),
    ('TheilSen Regressor', TheilSenRegressor(random_state=42), True, {}),

    # 不需要标准化的模型
    ('Extra Trees Regressor', ExtraTreesRegressor(random_state=42), False, {'model__n_estimators': [50, 100], 'model__max_depth': [None, 10, 20]}),
    ('Gradient Boosting Regressor', GradientBoostingRegressor(random_state=42), False, {'model__n_estimators': [50, 100], 'model__learning_rate': [0.05, 0.1], 'model__max_depth': [3, 5]}),
    ('Random Forest', RandomForestRegressor(random_state=42), False, {'model__n_estimators': [50, 100], 'model__max_depth': [None, 10, 20]}),
    ('AdaBoost Regressor', AdaBoostRegressor(random_state=42), False, {'model__n_estimators': [50, 100], 'model__learning_rate': [0.5, 1.0]}),
    ('Decision Tree', DecisionTreeRegressor(random_state=42), False, {'model__max_depth': [3, 5, 10, None]}),
]

# XGBoost
try:
    from xgboost import XGBRegressor
    models_config.append(('Extreme Gradient Boosting', XGBRegressor(random_state=42), False, {'model__n_estimators': [50, 100], 'model__max_depth': [3, 5, 7], 'model__learning_rate': [0.05, 0.1]}))
except Exception as e:
    print(f'⚠ XGBoost 跳过: {e}')

# LightGBM
try:
    from lightgbm import LGBMRegressor
    models_config.append(('Light Gradient Boosting Machine', LGBMRegressor(random_state=42, verbose=-1), False, {'model__n_estimators': [50, 100], 'model__max_depth': [3, 5, -1], 'model__learning_rate': [0.05, 0.1]}))
except Exception as e:
    print(f'⚠ LightGBM 跳过: {e}')

# CatBoost
try:
    from catboost import CatBoostRegressor
    models_config.append(('CatBoost Regressor', CatBoostRegressor(random_state=42, verbose=0), False, {'model__iterations': [50, 100], 'model__depth': [3, 5, 7], 'model__learning_rate': [0.05, 0.1]}))
except Exception as e:
    print(f'⚠ CatBoost 跳过: {e}')

# 训练和评估
results = []
for name, model, need_scale, params in models_config:
    try:
        print(f'训练 {name}...')

        if need_scale:
            pipeline = Pipeline([('scaler', StandardScaler()), ('model', model)])
        else:
            pipeline = Pipeline([('model', model)])

        if params:
            grid = GridSearchCV(pipeline, params, cv=5, scoring='r2', n_jobs=-1)
            grid.fit(X_train, y_train)
            best_model = grid.best_estimator_
            best_params = grid.best_params_
        else:
            pipeline.fit(X_train, y_train)
            best_model = pipeline
            best_params = '默认参数'

        y_pred = best_model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        results.append({
            '模型': name,
            '最佳参数': str(best_params),
            'R²': r2,
            'RMSE': rmse,
            'MAE': mae
        })
        print(f'  R²={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}\n')
    except Exception as e:
        print(f'✗ {name} 失败: {e}\n')

# 保存结果
if results:
    df_results = pd.DataFrame(results).sort_values('R²', ascending=False)
    output_path = '/Users/huxindan/Desktop/毕设论文数据集/机器模型训练结果.xlsx'
    df_results.to_excel(output_path, index=False)

    print('\n' + '='*80)
    print('最终结果（按R²排序）:')
    print('='*80)
    print(df_results.to_string(index=False))
    print(f'\n结果已保存至: {output_path}')
else:
    print('\n所有模型均失败，无结果生成')
