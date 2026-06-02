import pandas as pd
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, 'data')
TEMP_DIR = os.path.join(BASE_DIR, 'temp')


def read_csv_auto(path):
    for enc in ['utf-8', 'gbk', 'gb18030', 'latin1']:
        try:
            return pd.read_csv(path, encoding=enc)
        except:
            continue
    return pd.read_csv(path, encoding='latin1')


def load_data(mode='train'):
    if mode == 'train':
        path = os.path.join(DATA_DIR, 'train.csv')
        if not os.path.exists(path):
            path = os.path.join(DATA_DIR, 'train .csv')
        df = read_csv_auto(path)
    else:
        path = os.path.join(DATA_DIR, 'test.csv')
        if not os.path.exists(path):
            path = os.path.join(DATA_DIR, 'test .csv')
        df = read_csv_auto(path)

    col_map = {}
    for col in df.columns:
        col_clean = col.strip()
        if col_clean != col:
            col_map[col] = col_clean
    if col_map:
        df.rename(columns=col_map, inplace=True)

    df['日期'] = pd.to_datetime(df['日期'])
    df['股票代码'] = df['股票代码'].astype(str).str.zfill(6)
    df = df.sort_values(['股票代码', '日期']).reset_index(drop=True)
    return df


def clean_data(df):
    numeric_cols = ['开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌额', '换手率', '涨跌幅']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['收盘', '开盘', '最高', '最低'])

    for col in ['成交量', '成交额', '换手率']:
        if col in df.columns:
            df[col] = df[col].fillna(df.groupby('股票代码')[col].transform('median'))

    df = df[df['成交量'] > 0]
    df = df[df['收盘'] > 0]
    df = df[df['开盘'] > 0]

    df = df[(df['涨跌幅'] > -20) & (df['涨跌幅'] < 20)]

    return df


def compute_ma(group, col='收盘', windows=[5, 10, 20, 60]):
    for w in windows:
        group[f'MA_{w}'] = group[col].rolling(window=w, min_periods=1).mean()
        group[f'MA_ratio_{w}'] = group[col] / group[f'MA_{w}']
    return group


def compute_ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def compute_macd(group, col='收盘'):
    ema12 = compute_ema(group[col], 12)
    ema26 = compute_ema(group[col], 26)
    group['MACD_DIF'] = ema12 - ema26
    group['MACD_DEA'] = compute_ema(group['MACD_DIF'], 9)
    group['MACD_HIST'] = 2 * (group['MACD_DIF'] - group['MACD_DEA'])
    return group


def compute_rsi(group, col='收盘', periods=[6, 12, 24]):
    delta = group[col].diff()
    for period in periods:
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.rolling(window=period, min_periods=1).mean()
        avg_loss = loss.rolling(window=period, min_periods=1).mean()
        rs = avg_gain / (avg_loss + 1e-10)
        group[f'RSI_{period}'] = 100 - (100 / (1 + rs))
    return group


def compute_volatility(group, col='收盘', windows=[5, 10, 20]):
    returns = group[col].pct_change()
    for w in windows:
        group[f'volatility_{w}'] = returns.rolling(window=w, min_periods=1).std()
    return group


def compute_volume_features(group):
    group['volume_ma5'] = group['成交量'].rolling(window=5, min_periods=1).mean()
    group['volume_ma10'] = group['成交量'].rolling(window=10, min_periods=1).mean()
    group['volume_ratio_5'] = group['成交量'] / (group['volume_ma5'] + 1)
    group['volume_ratio_10'] = group['成交量'] / (group['volume_ma10'] + 1)
    group['amount_ma5'] = group['成交额'].rolling(window=5, min_periods=1).mean()
    group['avg_price'] = group['成交额'] / (group['成交量'] + 1)
    return group


def compute_price_features(group):
    group['price_range'] = (group['最高'] - group['最低']) / (group['收盘'] + 1e-10)
    group['upper_shadow'] = (group['最高'] - group[['开盘', '收盘']].max(axis=1)) / (group['收盘'] + 1e-10)
    group['lower_shadow'] = (group[['开盘', '收盘']].min(axis=1) - group['最低']) / (group['收盘'] + 1e-10)
    group['body'] = (group['收盘'] - group['开盘']) / (group['收盘'] + 1e-10)

    group['return_1d'] = group['收盘'].pct_change(1)
    group['return_3d'] = group['收盘'].pct_change(3)
    group['return_5d'] = group['收盘'].pct_change(5)
    group['return_10d'] = group['收盘'].pct_change(10)
    group['return_20d'] = group['收盘'].pct_change(20)

    group['high_low_ratio'] = group['最高'] / (group['最低'] + 1e-10)
    group['close_open_ratio'] = group['收盘'] / (group['开盘'] + 1e-10)
    return group


def compute_momentum(group):
    group['momentum_5'] = group['收盘'] - group['收盘'].shift(5)
    group['momentum_10'] = group['收盘'] - group['收盘'].shift(10)
    group['momentum_20'] = group['收盘'] - group['收盘'].shift(20)

    group['roc_5'] = group['收盘'].pct_change(5) * 100
    group['roc_10'] = group['收盘'].pct_change(10) * 100
    group['roc_20'] = group['收盘'].pct_change(20) * 100
    return group


def compute_bollinger(group, col='收盘', window=20):
    ma = group[col].rolling(window=window, min_periods=1).mean()
    std = group[col].rolling(window=window, min_periods=1).std()
    group['boll_upper'] = ma + 2 * std
    group['boll_lower'] = ma - 2 * std
    group['boll_width'] = (group['boll_upper'] - group['boll_lower']) / (ma + 1e-10)
    group['boll_position'] = (group[col] - group['boll_lower']) / (group['boll_upper'] - group['boll_lower'] + 1e-10)
    return group


def compute_kdj(group, n=9):
    low_n = group['最低'].rolling(window=n, min_periods=1).min()
    high_n = group['最高'].rolling(window=n, min_periods=1).max()
    rsv = (group['收盘'] - low_n) / (high_n - low_n + 1e-10) * 100
    group['KDJ_K'] = rsv.ewm(alpha=1/3, adjust=False).mean()
    group['KDJ_D'] = group['KDJ_K'].ewm(alpha=1/3, adjust=False).mean()
    group['KDJ_J'] = 3 * group['KDJ_K'] - 2 * group['KDJ_D']
    return group


def build_features(df):
    print("Computing features...")
    groups = []
    stock_codes = df['股票代码'].unique()
    total = len(stock_codes)

    for i, code in enumerate(stock_codes):
        if (i + 1) % 50 == 0:
            print(f"  Processing stock {i+1}/{total}...")
        group = df[df['股票代码'] == code].copy()
        group = compute_ma(group)
        group = compute_macd(group)
        group = compute_rsi(group)
        group = compute_volatility(group)
        group = compute_volume_features(group)
        group = compute_price_features(group)
        group = compute_momentum(group)
        group = compute_bollinger(group)
        group = compute_kdj(group)
        groups.append(group)

    df = pd.concat(groups, ignore_index=True)

    df['weekday'] = df['日期'].dt.weekday
    df['month'] = df['日期'].dt.month
    df['quarter'] = df['日期'].dt.quarter

    df = df.replace([np.inf, -np.inf], np.nan)

    feature_cols = [c for c in df.columns if c not in ['股票代码', '日期', '涨跌幅', '涨跌额']]
    for col in feature_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    print(f"Feature engineering done. Shape: {df.shape}")
    return df


def create_target(df, future_days=1):
    df = df.sort_values(['股票代码', '日期']).reset_index(drop=True)
    df['target_return'] = df.groupby('股票代码')['涨跌幅'].shift(-future_days)
    df = df.dropna(subset=['target_return'])
    return df


def get_feature_columns(df):
    exclude_cols = ['股票代码', '日期', 'target_return']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    return feature_cols


def process_train_data():
    print("Loading training data...")
    df = load_data('train')
    print(f"Raw data shape: {df.shape}")

    print("Cleaning data...")
    df = clean_data(df)
    print(f"After cleaning: {df.shape}")

    df = build_features(df)
    df = create_target(df, future_days=1)
    print(f"Final training data shape: {df.shape}")

    os.makedirs(TEMP_DIR, exist_ok=True)
    output_path = os.path.join(TEMP_DIR, 'train_features.pkl')
    df.to_pickle(output_path)
    print(f"Training features saved to {output_path}")
    return df


def process_test_data():
    print("Loading test data...")
    df = load_data('test')
    print(f"Raw data shape: {df.shape}")

    print("Cleaning data...")
    df = clean_data(df)
    print(f"After cleaning: {df.shape}")

    df = build_features(df)
    print(f"Final test data shape: {df.shape}")

    os.makedirs(TEMP_DIR, exist_ok=True)
    output_path = os.path.join(TEMP_DIR, 'test_features.pkl')
    df.to_pickle(output_path)
    print(f"Test features saved to {output_path}")
    return df


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ['train', 'all']:
        process_train_data()
    if mode in ['test', 'all']:
        process_test_data()
