import pandas as pd
import numpy as np
import os
import sys
import pickle
import warnings
warnings.filterwarnings('ignore')

import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, 'data')
TEMP_DIR = os.path.join(BASE_DIR, 'temp')
MODEL_DIR = os.path.join(BASE_DIR, 'model')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from featurework import process_train_data, get_feature_columns


def compute_sample_weights(target_return, quantile_threshold=0.1):
    upper = target_return.quantile(1 - quantile_threshold)
    lower = target_return.quantile(quantile_threshold)
    weights = np.ones(len(target_return))
    extreme_mask = (target_return >= upper) | (target_return <= lower)
    weights[extreme_mask] = 3.0
    moderate_mask = ((target_return >= target_return.quantile(0.75)) & (target_return < upper)) | \
                    ((target_return <= target_return.quantile(0.25)) & (target_return > lower))
    weights[moderate_mask] = 1.5
    return weights


def train_lightgbm(X_train, y_train, X_val, y_val, sample_weight=None):
    params = {
        'objective': 'regression',
        'metric': 'mse',
        'boosting_type': 'gbdt',
        'num_leaves': 63,
        'learning_rate': 0.01,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.7,
        'bagging_freq': 5,
        'max_depth': 8,
        'min_child_samples': 100,
        'reg_alpha': 0.5,
        'reg_lambda': 0.5,
        'verbose': -1,
        'n_jobs': -1,
        'seed': 42
    }

    train_data = lgb.Dataset(X_train, label=y_train, weight=sample_weight)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        num_boost_round=5000,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(200), lgb.log_evaluation(500)]
    )
    return model


def train_xgboost(X_train, y_train, X_val, y_val, sample_weight=None):
    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'max_depth': 6,
        'learning_rate': 0.01,
        'subsample': 0.7,
        'colsample_bytree': 0.7,
        'min_child_weight': 100,
        'reg_alpha': 0.5,
        'reg_lambda': 0.5,
        'tree_method': 'hist',
        'seed': 42,
        'n_jobs': -1
    }

    dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_weight)
    dval = xgb.DMatrix(X_val, label=y_val)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=5000,
        evals=[(dval, 'val')],
        early_stopping_rounds=200,
        verbose_eval=500
    )
    return model


def train_models():
    train_features_path = os.path.join(TEMP_DIR, 'train_features.pkl')
    if os.path.exists(train_features_path):
        print("Loading cached training features...")
        df = pd.read_pickle(train_features_path)
    else:
        print("Processing training data...")
        df = process_train_data()

    feature_cols = get_feature_columns(df)
    print(f"Number of features: {len(feature_cols)}")

    df = df.sort_values('日期').reset_index(drop=True)

    dates = df['日期'].unique()
    n_dates = len(dates)
    split_date = dates[int(n_dates * 0.8)]
    print(f"Train/Val split date: {split_date}")

    train_mask = df['日期'] < split_date
    val_mask = df['日期'] >= split_date

    X_train = df.loc[train_mask, feature_cols]
    y_train = df.loc[train_mask, 'target_return']
    X_val = df.loc[val_mask, feature_cols]
    y_val = df.loc[val_mask, 'target_return']

    print(f"Training set: {X_train.shape}, Validation set: {X_val.shape}")

    sample_weights = compute_sample_weights(y_train)
    print(f"Sample weights - mean: {sample_weights.mean():.3f}, max: {sample_weights.max():.1f}")

    print("\n" + "="*50)
    print("Training LightGBM model...")
    print("="*50)
    lgb_model = train_lightgbm(X_train, y_train, X_val, y_val, sample_weights)

    print("\n" + "="*50)
    print("Training XGBoost model...")
    print("="*50)
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val, sample_weights)

    lgb_val_pred = lgb_model.predict(X_val)
    xgb_val_pred = xgb_model.predict(xgb.DMatrix(X_val))
    ensemble_pred = 0.5 * lgb_val_pred + 0.5 * xgb_val_pred

    from sklearn.metrics import mean_squared_error
    lgb_mse = mean_squared_error(y_val, lgb_val_pred)
    xgb_mse = mean_squared_error(y_val, xgb_val_pred)
    ens_mse = mean_squared_error(y_val, ensemble_pred)
    print(f"\nValidation MSE - LGB: {lgb_mse:.6f}, XGB: {xgb_mse:.6f}, Ensemble: {ens_mse:.6f}")

    val_df = df.loc[val_mask, ['股票代码', '日期', 'target_return']].copy()
    val_df['pred_return'] = ensemble_pred

    last_val_date = val_df['日期'].max()
    last_day_df = val_df[val_df['日期'] == last_val_date].copy()

    if len(last_day_df) > 0:
        top10_max = last_day_df.nlargest(10, 'pred_return')['股票代码'].tolist()
        top10_min = last_day_df.nsmallest(10, 'pred_return')['股票代码'].tolist()
        actual_top10_max = last_day_df.nlargest(10, 'target_return')['股票代码'].tolist()
        actual_top10_min = last_day_df.nsmallest(10, 'target_return')['股票代码'].tolist()

        max_hit = len(set(top10_max) & set(actual_top10_max))
        min_hit = len(set(top10_min) & set(actual_top10_min))
        print(f"\nValidation Accuracy (last day):")
        print(f"  Top10 Max: {max_hit}/10 correct")
        print(f"  Top10 Min: {min_hit}/10 correct")

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, 'lgb_model.pkl'), 'wb') as f:
        pickle.dump(lgb_model, f)
    with open(os.path.join(MODEL_DIR, 'xgb_model.pkl'), 'wb') as f:
        pickle.dump(xgb_model, f)

    model_meta = {
        'feature_cols': feature_cols,
        'lgb_mse': lgb_mse,
        'xgb_mse': xgb_mse,
        'ensemble_mse': ens_mse,
        'lgb_weight': 0.5,
        'xgb_weight': 0.5,
    }
    with open(os.path.join(MODEL_DIR, 'model_meta.pkl'), 'wb') as f:
        pickle.dump(model_meta, f)

    print(f"\nModels saved to {MODEL_DIR}")
    print("Training complete!")


if __name__ == '__main__':
    train_models()
