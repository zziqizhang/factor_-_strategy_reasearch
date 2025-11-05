import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
    
def get_train_valid_test_data(train_start, test_start, test_end, factor_data, factor_columns):
    y_data = factor_data['y']
    X_data = factor_data[['code'] + factor_columns]
    
    # 获取训练和测试数据
    train_X_data = X_data[(X_data.index >= train_start) & (X_data.index < test_start)]
    train_y_data = y_data[(X_data.index >= train_start) & (X_data.index < test_start)]
    
    test_X_data = X_data[(X_data.index >= test_start) & (X_data.index < test_end)]
    test_y_data = y_data[(X_data.index >= test_start) & (X_data.index < test_end)]
    
    return train_X_data, train_y_data, test_X_data, test_y_data


def process_nan(train_x, train_y):
    mask1 = train_x.notna().all(axis=1).values
    mask2 = train_y.notna().values
    mask = mask1 & mask2
    result_x = train_x[mask]
    result_y = train_y[mask]
    return mask, result_x, result_y

def reverse_nan(mask, test_y, y_pred):
    # 将NaN值插入预测结果
    y_pred_with_nan = np.empty_like(test_y)
    y_pred_with_nan[~mask] = np.nan
    y_pred_with_nan[mask] = y_pred
    return y_pred_with_nan

def get_longshort(df, value_col='predicted_return'):
    def _func(x):
        # 对每个日期的数据进行操作
        rk = x.rank(method='min', ascending=False)
        longshort = pd.Series(np.nan, index=x.index)
        n = (~np.isnan(x)).sum()
        longshort[rk <= n*0.1] = 1
        longshort[rk > n*0.9] = -1
        return longshort
    
    # 按日期分组，并对每个日期的数据进行操作
    df['longshort'] = df.groupby('date', group_keys=False)[value_col].apply(lambda x: _func(x))
    return df[['date', 'code', 'longshort']]