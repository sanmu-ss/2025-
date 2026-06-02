import pandas as pd

def read_csv_auto(path):
    for enc in ['utf-8', 'gbk', 'gb18030', 'latin1']:
        try:
            return pd.read_csv(path, encoding=enc)
        except:
            continue
    return pd.read_csv(path, encoding='latin1')

train = read_csv_auto(r'e:\2025中国高校计算机大赛——大数据挑战赛\data\train .csv')
test = read_csv_auto(r'e:\2025中国高校计算机大赛——大数据挑战赛\data\test .csv')

print('=== Train Data ===')
print(f'Shape: {train.shape}')
print(f'Columns: {list(train.columns)}')
print(train.head(3).to_string())
print(f'\nDtypes:\n{train.dtypes}')
date_col = [c for c in train.columns if '日期' in c or 'date' in c.lower()]
code_col = [c for c in train.columns if '代码' in c or 'code' in c.lower()]
print(f'\nDate col: {date_col}, Code col: {code_col}')
if date_col:
    dc = date_col[0]
    print(f'Date range: {train[dc].min()} to {train[dc].max()}')
if code_col:
    cc = code_col[0]
    print(f'Stock count: {train[cc].nunique()}')
    print(f'Sample codes: {sorted(train[cc].unique())[:10]}')
print(f'\nNull counts:\n{train.isnull().sum()}')
print(f'\nBasic stats:\n{train.describe().to_string()}')

print('\n\n=== Test Data ===')
print(f'Shape: {test.shape}')
print(f'Columns: {list(test.columns)}')
print(test.head(3).to_string())
if date_col:
    dc = date_col[0]
    print(f'Date range: {test[dc].min()} to {test[dc].max()}')
if code_col:
    cc = code_col[0]
    print(f'Stock count: {test[cc].nunique()}')
print(f'\nNull counts:\n{test.isnull().sum()}')
