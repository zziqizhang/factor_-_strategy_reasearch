import pandas as pd
import numpy as np
from scipy.stats import zscore
from statsmodels.stats.weightstats import DescrStatsW
import numba as nb

nb_list_type = nb.types.ListType(nb.types.float64) # this is the type for "typed list of float64s"
@nb.njit(nb.float64(nb.float64[:]))
def jit_sum(a):
    sum = 0
    for i in a:
        if not np.isnan(i): # 跳过NaN
            sum += i

    return sum   

@nb.njit(nb_list_type(nb.float64[:, :]))
def jit_row_sum(x):
    res = nb.typed.List()
    for xi in x:
        res.append(jit_sum(xi))
    return res  

def vec_norm(df):
    return pd.DataFrame(df.values / np.expand_dims(df.sum(axis = 1).values, -1), index = df.index, columns= df.columns)

def norm(ser):
    return ser / ser.sum()

def cross_universe(df, universe):
    assert all(df.index == universe.index)
    assert all(df.columns == universe.columns)
    arr = df.values * universe.values
    return pd.DataFrame(arr, index = df.index, columns = df.columns)

def universe2list(df):
    df = df.fillna(0)
    df = df.T
    I = np.squeeze(np.argwhere(df.values.sum(axis = 1) > 0))
    return list(df.iloc[I].index)
    
def keep_universe(df, universe):
    if type(universe) is list: 
        return df[universe]
    elif type(universe) is pd.DataFrame:
        return df[universe2list(universe)]
    else: 
        raise TypeError(f'unsupported universe type {type(universe)}')

def single_quantile_num(df, bins = 10, percent = None, expand_dims = True):
    num = len(df.columns) - np.isnan(df).sum(axis=1) # array
    num = np.ceil(num * 1 / bins) if bins is not None else np.ceil(num * percent)
    if expand_dims:
        num = np.expand_dims(num.values, 1).repeat(len(df.columns), axis=1) # matrix
    return num
        
def vec_top_weights(df, percent = 0.1, ascending = False, universe = None):
    if universe: df = cross_universe(df, universe)   
    num = np.ceil(len(df.columns) * percent)

    if ascending: arr = df.rank(axis = 1).values
    else: arr = (-df).rank(axis = 1).values

    arr[arr <= num] = 1; arr[arr > num] = 0
    arr_sum = np.array(jit_row_sum(arr)).reshape(-1, 1)
    arr = arr / arr_sum
    # arr = arr / np.expand_dims(arr.sum(axis = 1), -1)
    
    result = pd.DataFrame(arr, index=df.index, columns=df.columns)
    result.fillna(0, inplace = True) # 缺失值用0填充。xwq 20220308
    return result
        
def vec_top_custom_weights(df, custom_weights = None, percent = 0.1, ascending = False, universe = None, data_ranked = False):
    if universe: df = cross_universe(df, universe)   
    num = np.ceil(len(df.columns) * percent)

    if data_ranked:
        arr = df.values
    else:
        if ascending: arr = df.rank(axis = 1).values
        else: arr = (-df).rank(axis = 1).values

    arr[arr <= num] = 1; arr[arr > num] = 0
    if custom_weights is not None:
        arr = np.multiply(arr, custom_weights.values).astype(float)
    arr_sum = np.array(jit_row_sum(arr)).reshape(-1, 1)
    arr = arr / arr_sum
    # arr = arr / np.expand_dims(arr.sum(axis = 1), -1)
    
    result = pd.DataFrame(arr, index=df.index, columns=df.columns)
    result.fillna(0, inplace = True)
    return result

def vec_longshort_weights(df, percent = 0.1, ascending = False, universe = None):
    if universe: df = cross_universe(df, universe) 
    num = np.ceil(len(df.columns) * percent)
    
    if  ascending: 
        long = df.rank(axis = 1).values
        short = (-df).rank(axis = 1).values
    else: 
        long = (-df).rank(axis = 1).values
        short = df.rank(axis = 1).values
        
    long[long <= num] = 1; long[long > num] = 0
    long_sum = np.array(jit_row_sum(long)).reshape(-1, 1)
    long = 0.5 * long / long_sum
    # long = 0.5 * long / np.expand_dims(long.sum(axis = 1), -1)

    short[short <= num] = 1; short[short > num] = 0
    short_sum = np.array(jit_row_sum(short)).reshape(-1, 1)
    short = 0.5 * short / short_sum
    # short = 0.5 * short / np.expand_dims(short.sum(axis = 1), -1)
    short = -short
    
    result = pd.DataFrame(long + short, index=df.index, columns=df.columns)
    result.fillna(0, inplace = True)
    return result

def vec_longshort_custom_weights(df, custom_weights = None, percent = 0.1, ascending = False, universe = None):
    if universe: df = cross_universe(df, universe) 
    # num = np.ceil(len(df.columns) * percent)
    num = single_quantile_num(df, percent=percent)
    bins = 1 / percent
    
    rank_df = df.rank(axis = 1, ascending=ascending).values
    long_pos = np.zeros_like(rank_df)
    short_pos = np.zeros_like(rank_df)
        
    long_pos[rank_df > (bins-1)*num] = 1
    if custom_weights is not None:
        long_pos = np.multiply(long_pos, custom_weights.values).astype(float)
    long_sum = np.array(jit_row_sum(long_pos)).reshape(-1, 1)
    long_sum[long_sum == 0] = 1 # 将0换为1，避免warning。xwq 20230308
    long_pos = 0.5 * long_pos / long_sum

    short_pos[rank_df <= num] = 1
    if custom_weights is not None:
        short_pos = np.multiply(short_pos, custom_weights.values).astype(float)
    short_sum = np.array(jit_row_sum(short_pos)).reshape(-1, 1).astype(float)
    short_sum[short_sum == 0] = 1 # 将0换为1，避免warning。xwq 20230308
    short_pos = 0.5 * short_pos / short_sum
    short_pos = -short_pos

    result = pd.DataFrame(long_pos + short_pos, index=df.index, columns=df.columns)
    result.fillna(0, inplace = True)
    return result

def vec_quantile_flags(df, bins = 10, ascending = False, universe = None, data_ranked = False):
    if universe: df = cross_universe(df, universe) 
    # 每行若有缺失值，有效列数不等于len(df.columns)
    # num = np.ceil(len(df.columns) * 1 / bins)
    num = single_quantile_num(df, bins=bins)
    res = {}

    if data_ranked: # df本身就是排序
        rank = df.values
    else:
        if ascending: rank = df.rank(axis = 1, na_option = 'keep').values
        else: rank = (-df).rank(axis = 1, na_option = 'keep').values

    for i in range(bins):
        arr = np.zeros_like(rank)
        start = i * num
        end = start + num
        arr[(start <= rank) & (rank < end)] = 1
        res[i+1] = pd.DataFrame(arr, index=df.index, columns=df.columns)
    return res    

def vec_quantile_weights(df, bins = 10, ascending = False, universe = None, data_ranked = False):
    quantile_flags = vec_quantile_flags(df, bins, ascending, universe, data_ranked)
    for i in range(bins):
        arr = quantile_flags[i+1]
        arr_sum = np.array(jit_row_sum(arr.values)).reshape(-1, 1)
        arr = arr / arr_sum
        # arr = arr / np.expand_dims(arr.sum(axis = 1), -1)
        quantile_flags[i+1] = arr
    return quantile_flags

def vec_quantile_custom_weights(df, custom_weights = None, bins = 10, ascending = True, universe = None, data_ranked = False):
    if custom_weights is None: # 等权
        return vec_quantile_weights(df, bins, ascending, universe, data_ranked)
    
    quantile_flags = vec_quantile_flags(df, bins, ascending, universe, data_ranked)
    for i in range(bins):
        arr = quantile_flags[i+1]
        # arr = arr.mul(custom_weights)
        arr = np.multiply(arr, custom_weights).astype(float)
        arr_sum = np.array(jit_row_sum(arr.values)).reshape(-1, 1)
        arr = arr / arr_sum
        # arr = arr / np.expand_dims(arr.sum(axis = 1), -1)
        quantile_flags[i+1] = arr
        
    return quantile_flags
    

def vec_rank_ic_ser(factor_panel: pd.DataFrame, ret_panel: pd.DataFrame):
    # return factor_panel.T.corrwith(ret_panel.T, method = 'spearman')
    return factor_panel.corrwith(ret_panel, axis=1, method = 'spearman')
    
def vec_rankIC(factor_panel: pd.DataFrame, ret_panel: pd.DataFrame):
    # return factor_panel.T.corrwith(ret_panel.T, method = 'spearman').mean()
    return factor_panel.corrwith(ret_panel, axis=1, method = 'spearman').mean()

def vec_rankICIR(factor_panel: pd.DataFrame, ret_panel: pd.DataFrame):
    # ser = factor_panel.T.corrwith(ret_panel.T, method = 'spearman')
    ser = factor_panel.corrwith(ret_panel, axis=1, method = 'spearman')
    ic = ser.mean()
    ir = ic / ser.std()
    return ic, ir

def vec_zscore(df: pd.DataFrame):
    return zscore(df, axis = 1)

def vec_ret_ser(weights: pd.DataFrame, ret:pd.DataFrame):
    ret_ser = np.multiply(weights, ret)
    ret_ser = jit_row_sum(ret_ser.values)
    ret_ser = pd.Series(ret_ser, index=weights.index)
    # ret_ser = weights.mul(ret).sum(axis=1)
    return ret_ser

def vec_nav(weights: pd.DataFrame, ret:pd.DataFrame):
    nav = 1
    for w, r in zip(weights.values, ret.values):
        mult = np.nansum(w * r) + 1
        if np.isnan(mult): mult = 1
        nav *= mult
    return nav

def vec_nav_wt_ser(weights: pd.DataFrame, ret:pd.DataFrame):
    nav = 1
    nav_ser = []
    for w, r in zip(weights.values, ret.values):
        mult = np.nansum(w * r) + 1
        if np.isnan(mult): mult = 1
        nav *= mult
        nav_ser.append(nav)
    return nav, nav_ser

def vec_nav_sharp_mdd_wt_sers(weights: pd.DataFrame, ret:pd.DataFrame):
    """
    yearly sharp refers to: 
    https://stackoverflow.com/questions/2413522/weighted-standard-deviation-in-numpy
    """
    counter = 0
    nav = 1
    max_nav = 1
    nav_ser = []
    dd_ser = []

    yl_ret_ser = []
    yl_nav_ser = [1]

    for w, r in zip(weights.values, ret.values):

        counter += 1

        mult = np.nansum(w * r) + 1
        if np.isnan(mult): mult = 1
        nav *= mult
        if nav > max_nav: max_nav = nav
        dd_ser.append(nav-max_nav)
        nav_ser.append(nav)

        if counter == 250:
            yl_ret_ser.append(nav / yl_nav_ser[-1] - 1)
            yl_nav_ser.append(nav)
            counter = 0

    if counter > 0:
        last_year_weight = counter / 250
        yl_ret_ser.append(250 / last_year_weight * (nav / yl_nav_ser[-1] - 1)) 

    weights = np.ones(len(yl_ret_ser))
    weights[-1] = last_year_weight
    reduce = DescrStatsW(np.array(yl_ret_ser) - 1, weights)
    sharp = reduce.mean / reduce.std
    mdd = np.min(dd_ser)
    return nav, sharp, mdd, nav_ser, dd_ser

def melt(df, name):
    return df.reset_index().\
        melt(id_vars = ['index']).\
            rename(columns = {'index':'datetime','variable':'codes','value':name})


# 基于因子值，生成权重
def factor_weights(factor_data, suspend_data, demeaned=True):
    factor_data
    lst_weights = []
    for idx in range(len(factor_data)):
        se_factor = factor_data.iloc[idx]
        if demeaned:
            group_mean = se_factor.mean()
            se_factor = se_factor - group_mean

        abs_sum = se_factor.abs().sum()
        se_weights = se_factor/abs_sum

        # 停牌股票，权重修正为0
        if suspend_data is not None:
            se_suspend = suspend_data.loc[se_factor.name]
            se_factor[se_suspend > 0] = 0
        lst_weights.append(se_weights)

    weights = pd.concat(lst_weights, axis=1).T
    return weights


# 计算draw_down_duration
def calc_draw_down_duration(net_value: pd.Series, max_return: pd.Series):
    alpha_duration = []
    duration = 0
    for index in range(len(net_value)):
        duration = duration + 1
        if net_value.iloc[index] == max_return.iloc[index]:
            duration = 0
        alpha_duration.append(duration)
    alpha_duration = pd.Series(alpha_duration, index = net_value.index)
    return alpha_duration

def vec_nav_sharp_mdd_wt_sers_trancaction(ini_cash, weights, price, buy_cost_ratio, sell_cost_ratio, slippage):
    date_index = weights.index
    columns = weights.columns
    weights = weights.values
    price = price.values
    
    # trade_volume_arr, trade_price_arr, nav_ser, dd_ser = jit_calc_nav(ini_cash, weights, price, buy_cost_ratio, sell_cost_ratio, slippage)
    # nav = nav_ser[-1]
    nav_ser = np.zeros(weights.shape[0])
    dd_ser = np.zeros(weights.shape[0])
    max_nav = 1
    equity = ini_cash
    stock_holding_volume = np.zeros(weights.shape[1]) # 初始化权重
    trade_volume_arr = np.zeros_like(weights)
    trade_price_arr = np.zeros_like(weights)
    available_cash = equity
    
    for idx in range(weights.shape[0]):
        vwap = price[idx]
        new_se_weights = weights[idx] # 索引为股票代码

        stock_estimated_cash = equity*new_se_weights
        stock_new_volume = 100*np.floor(stock_estimated_cash / (100*vwap)) # 持仓股数
        mask = np.isnan(stock_new_volume)
        stock_new_volume[mask] = 0
        # np.nan_to_num(stock_new_volume, copy=False) # vwap包含缺失值时，stock_new_volume也会有nan

        trade_volume = stock_new_volume-stock_holding_volume # 权重增加，对应买入操作，权重减少，对应卖出操作
        trade_price = vwap.copy()
        trade_price[trade_volume < 0] =  trade_price[trade_volume < 0]*(1 - slippage)   # 卖出，成交价向下滑点
        trade_price[trade_volume > 0] = trade_price[trade_volume > 0]*(1 + slippage)   # 买入，成交价往上滑点
        trade_price[trade_volume == 0] = 0
        mask = np.isnan(trade_price)
        trade_price[mask] = 0

        sell_amount = np.dot(np.abs(trade_volume[trade_volume < 0]), trade_price[trade_volume<0]) # 卖出所得金额
        sell_cost = sell_amount * sell_cost_ratio # 卖出手续费
        available_cash = available_cash + sell_amount - sell_cost

        buy_amount = np.dot(trade_volume[trade_volume > 0], trade_price[trade_volume>0]) # 买入所用金额
        buy_cost = buy_amount * buy_cost_ratio
        available_cash = available_cash - buy_amount - buy_cost

        trade_volume_arr[idx] = trade_volume
        trade_price_arr[idx] = trade_price

        holding_value = np.nansum(stock_new_volume * vwap)
        equity = holding_value + available_cash # 账户权益

        nav = equity/ini_cash
        max_nav = max(nav, max_nav)
        dd_ser[idx] = (nav-max_nav)/max_nav
        nav_ser[idx] = nav
        
        stock_holding_volume = stock_new_volume # series
    
    dic_transaction = {}
    dic_transaction['trade_volume'] = pd.DataFrame(trade_volume_arr, index=date_index, columns=columns)
    dic_transaction['trade_price'] =  pd.DataFrame(trade_price_arr, index=date_index, columns=columns)

    nav_ser = pd.Series(nav_ser, index=date_index)
    ret_ser = nav_ser.pct_change().dropna()
    sharp = np.sqrt(250) * np.nanmean(ret_ser)/np.nanstd(ret_ser)
    mdd = np.min(dd_ser)
    return nav, sharp, mdd, nav_ser, dd_ser, dic_transaction

@nb.njit
def jit_calc_nav(ini_cash, weights, price, buy_cost_ratio, sell_cost_ratio, slippage):
    nav_ser = np.zeros(weights.shape[0])
    dd_ser = np.zeros(weights.shape[0])
    max_nav = 1
    equity = ini_cash
    stock_holding_volume = np.zeros(weights.shape[1]) # 初始化权重
    trade_volume_arr = np.zeros_like(weights)
    trade_price_arr = np.zeros_like(weights)
    available_cash = equity
    
    for idx in range(weights.shape[0]):
        vwap = price[idx]
        new_se_weights = weights[idx] # 索引为股票代码

        stock_estimated_cash = equity*new_se_weights
        stock_new_volume = 100*np.floor(stock_estimated_cash / (100*vwap)) # 持仓股数
        mask = np.isnan(stock_new_volume)
        stock_new_volume[mask] = 0
        # np.nan_to_num(stock_new_volume, copy=False) # vwap包含缺失值时，stock_new_volume也会有nan

        trade_volume = stock_new_volume-stock_holding_volume # 权重增加，对应买入操作，权重减少，对应卖出操作
        trade_price = vwap.copy()
        trade_price[trade_volume < 0] =  trade_price[trade_volume < 0]*(1 - slippage)   # 卖出，成交价向下滑点
        trade_price[trade_volume > 0] = trade_price[trade_volume > 0]*(1 + slippage)   # 买入，成交价往上滑点
        trade_price[trade_volume == 0] = 0

        sell_amount = np.dot(np.abs(trade_volume[trade_volume < 0]), trade_price[trade_volume<0]) # 卖出所得金额
        sell_cost = sell_amount * sell_cost_ratio # 卖出手续费
        available_cash = available_cash + sell_amount - sell_cost

        buy_amount = np.dot(trade_volume[trade_volume > 0], trade_price[trade_volume>0]) # 买入所用金额
        buy_cost = buy_amount * buy_cost_ratio
        available_cash = available_cash - buy_amount - buy_cost

        trade_volume_arr[idx] = trade_volume
        trade_price_arr[idx] = trade_price

        # holding_value = np.dot(stock_new_volume, vwap)
        holding_value = np.nansum(stock_new_volume * vwap)
        equity = holding_value + available_cash # 账户权益

        nav = equity/ini_cash
        max_nav = max(nav, max_nav)
        dd_ser[idx] = (nav-max_nav)/max_nav
        nav_ser[idx] = nav
        
        stock_holding_volume = stock_new_volume # series
        
    return trade_volume_arr, trade_price_arr, nav_ser, dd_ser