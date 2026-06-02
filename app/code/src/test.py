import pandas as pd
import numpy as np
import os
import sys
import pickle
import warnings
warnings.filterwarnings('ignore')

import lightgbm as lgb
import xgboost as xgb

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, 'data')
TEMP_DIR = os.path.join(BASE_DIR, 'temp')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from featurework import process_test_data, get_feature_columns


def predict():
    test_features_path = os.path.join(TEMP_DIR, 'test_features.pkl')
    if os.path.exists(test_features_path):
        print("Loading cached test features...")
        df = pd.read_pickle(test_features_path)
    else:
        print("Processing test data...")
        df = process_test_data()

    with open(os.path.join(MODEL_DIR, 'model_meta.pkl'), 'rb') as f:
        model_meta = pickle.load(f)

    feature_cols = model_meta['feature_cols']
    lgb_weight = model_meta['lgb_weight']
    xgb_weight = model_meta['xgb_weight']

    print("Loading models...")
    with open(os.path.join(MODEL_DIR, 'lgb_model.pkl'), 'rb') as f:
        lgb_model = pickle.load(f)
    with open(os.path.join(MODEL_DIR, 'xgb_model.pkl'), 'rb') as f:
        xgb_model = pickle.load(f)

    last_date = df['日期'].max()
    print(f"Last date in test data: {last_date}")

    last_day_df = df[df['日期'] == last_date].copy()
    print(f"Stocks on last day: {len(last_day_df)}")

    missing_cols = [c for c in feature_cols if c not in last_day_df.columns]
    if missing_cols:
        print(f"Warning: Missing {len(missing_cols)} features, filling with 0")
        for col in missing_cols:
            last_day_df[col] = 0

    X_test = last_day_df[feature_cols]

    lgb_pred = lgb_model.predict(X_test)
    xgb_pred = xgb_model.predict(xgb.DMatrix(X_test))
    ensemble_pred = lgb_weight * lgb_pred + xgb_weight * xgb_pred

    last_day_df = last_day_df.copy()
    last_day_df['pred_return'] = ensemble_pred

    lgb_rank = pd.Series(lgb_pred).rank(pct=True).values
    xgb_rank = pd.Series(xgb_pred).rank(pct=True).values
    rank_ensemble = 0.5 * lgb_rank + 0.5 * xgb_rank
    last_day_df['rank_score'] = rank_ensemble

    top10_max_df = last_day_df.nlargest(10, 'rank_score')[['股票代码']].reset_index(drop=True)
    top10_min_df = last_day_df.nsmallest(10, 'rank_score')[['股票代码']].reset_index(drop=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    top10_max_df.columns = ['涨幅最大股票代码']
    top10_min_df.columns = ['涨幅最小股票代码']
    top10_max_df.to_csv(os.path.join(OUTPUT_DIR, 'top_10_max_target.csv'), index=False, encoding='utf-8-sig')
    top10_min_df.to_csv(os.path.join(OUTPUT_DIR, 'top_10_min_target.csv'), index=False, encoding='utf-8-sig')

    result = pd.DataFrame({
        '涨幅最大股票代码': top10_max_df['涨幅最大股票代码'].values,
        '涨幅最小股票代码': top10_min_df['涨幅最小股票代码'].values
    })
    result.to_csv(os.path.join(OUTPUT_DIR, 'result.csv'), index=False, encoding='utf-8-sig')

    print("\n" + "="*50)
    print("Prediction Results:")
    print("="*50)
    print(f"\nTop 10 stocks with MAX predicted return:")
    for i, row in top10_max_df.iterrows():
        code = row['涨幅最大股票代码']
        score = last_day_df[last_day_df['股票代码'] == code]['pred_return'].values[0]
        print(f"  {i+1}. {code} (predicted return: {score:.4f})")

    print(f"\nTop 10 stocks with MIN predicted return:")
    for i, row in top10_min_df.iterrows():
        code = row['涨幅最小股票代码']
        score = last_day_df[last_day_df['股票代码'] == code]['pred_return'].values[0]
        print(f"  {i+1}. {code} (predicted return: {score:.4f})")

    print(f"\nResults saved to {OUTPUT_DIR}")
    print("Prediction complete!")


if __name__ == '__main__':
    predict()
