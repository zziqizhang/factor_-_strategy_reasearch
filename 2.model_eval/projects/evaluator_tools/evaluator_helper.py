from typing import Union
import sys
from pathlib import Path
from typing import Union
sys.path.append(str(Path(__file__).parents[0]))

from transmatrix.evaluator.signal import SignalEvaluator
from signal2weights import *
from transmatrix.data_api.model.data_model import NdarrayData
from scipy.stats import rankdata
import time
from xpinyin import Pinyin
import pandas as pd

import pkg_resources
def rank_data(a, method = 'average' ,axis = None, nan_policy = 'omit'):
    scipy_version = pkg_resources.get_distribution('scipy').version
    scipy_version = [int(v) for v in scipy_version.split('.')]
    scipy_version = scipy_version[0]+scipy_version[1]/100+scipy_version[2]/10000
    return rankdata(a, method=method, axis = axis, nan_policy = nan_policy) if scipy_version>= 1.10 else rankdata(a, method=method, axis = axis)

def vec_calc_ic(factor_data: pd.DataFrame, ret_data: pd.DataFrame, method = 'pearson'):
    if method == 'spearman':
        factor_data = factor_data.rank(axis=1)
        ret_data = ret_data.rank(axis=1)
    x_row_mean = np.nanmean(factor_data, axis=1)
    y_row_mean = np.nanmean(ret_data, axis=1)
    x_demean = factor_data - x_row_mean.values[:, np.newaxis]
    y_demean = ret_data - y_row_mean.values[:, np.newaxis]

    X = np.nansum(x_demean**2,axis=1)
    Y = np.nansum(y_demean**2,axis=1)
    rank_ic_ser = np.nansum(np.multiply(x_demean, y_demean), axis=1)/np.sqrt(np.multiply(X, Y))
    rank_ic_ser = pd.Series(rank_ic_ser, index=factor_data.index) 
    return rank_ic_ser   

import numba as nb
# 比np.mean更快
@nb.njit(nb.float64(nb.float64[:]))
def jit_mean(a):
    sum = 0
    count = 0
    for i in a:
        if not np.isnan(i): # 跳过NaN
            sum += i
            count += 1
    if count == 0:
        return np.NaN
    return sum / count

# 比scipy.stats.pearsonr更快
@nb.njit(nb.float64(nb.float64[:], nb.float64[:]))
def jit_corr(x,y):
    xbar = jit_mean(x)
    ybar = jit_mean(y)
    
    up = 0
    down_x = 0
    down_y = 0
    
    for xi, yi in zip(x, y):
        xdot = xi - xbar
        ydot = yi - ybar
        xy_mul = xdot * ydot
        if not np.isnan(xy_mul): # 跳过NaN
            up += xdot * ydot
            down_x += xdot ** 2
            down_y += ydot ** 2
            
    if down_x ==0 or down_y == 0:
        return np.NaN
    
    return up / (down_x * down_y) ** 0.5

nb_list_type = nb.types.ListType(nb.types.float64) # this is the type for "typed list of float64s"
@nb.njit(nb_list_type(nb.float64[:, :], nb.float64[:, :]))
def jit_ic(x, y):
    res = nb.typed.List()
    for xi, yi in zip(x,y):
        res.append(jit_corr(xi, yi))
    return res

np_unichar = np.dtype('<U6')
nb_unichar_type = nb.from_dtype(np_unichar)

nb_lst_int_type = nb.types.ListType(nb.types.int64)
nb_dic_type0 = nb.types.DictType(nb_unichar_type, nb_lst_int_type)

def collating_monthly_data(monthly_data):
    new_index_year = []
    new_index_month = []
    for date in monthly_data.index:
        new_index_year.append(date.year)
        new_index_month.append(date.month)
        

    monthly_data.index = pd.MultiIndex.from_arrays(
        [new_index_year, new_index_month], names=["year", "month"])
    monthly_data = monthly_data.unstack()
    monthly_data.rename(columns={1:'Jan',2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun', 7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'}, inplace=True)
    return monthly_data

def panel_concat_nonstock(data: NdarrayData):
    assert len(data.codes) == 1
    dic_data = data.to_dataframe()
    if data.dim == 2:
        fields = [fld for fld in data.fields if fld!='code']
        return dic_data[fields]

    lst_data = []
    for field, field_data in dic_data.items():
        field_data.columns = [field]
        lst_data.append(field_data)
    return pd.concat(lst_data, axis=1)   
    
ind_mapping = {'石油石化':'Petrochemical', '煤炭':'Coal', '有色金属':'Nonferrous Metals', '电力及公用事业':'Electricity & Utilities', '钢铁':'Steel', '基础化工':'Basic Chemicals', '建筑':'Construction', '建材':'Building Materials', '轻工制造':'Light Industry',
            '机械':'Machinery', '电力设备及新能源':'Power Equipment', '国防军工':'National Defense', '汽车':'Automobiles', '商贸零售':'Retail Trade', '餐饮旅游':'Catering & Travel', '家电':'Home Appliances', '纺织服装':'Textiles & Garments', '医药':'Pharmaceuticals',
            '食品饮料':'Food & Beverages', '农林牧渔':'Ariculture', '银行':'Banks', '房地产':'Real Estate', '交通运输':'Transportation', '综合金融':'Comprehensive Financial', '消费者服务':'Consumer Service', 
            '电子':'Electronics', '通信':'Communications', '计算机':'Computers', '传媒':'Media', '综合':'Conglomerates', '非银行金融':'Non-bank Financial' , '证券II': 'Securities II', '保险II':'Insurance II', '多元金融II':'Trust & Other', 
            '医药生物': 'Health Care', '休闲服务': 'Leisure', '机械设备': 'Machinery Equipment', '建筑装饰': 'Construction Decoration', '建筑材料': 'Building Materials', '家用电器': 'Household Appliances', '公用事业': 'Utilities', '商业贸易': 'Commerce', 
            '化工': 'Chemicals', '采掘': 'Mining', '非银金融': 'Non-bank Financial', '电气设备': 'Electrical Equipment', '金融服务': 'Financial Services', '建筑建材': 'Building Materials', '交运设备': 'Transportation Equipment', 
            '信息设备': 'Information Devices', '信息服务': 'Information Services'}

def evaluate_factor(factor_data: pd.DataFrame, critic_data: Union[NdarrayData, dict], benchmark_data: pd.DataFrame, verbose = True):
    perf = {} # 

    start_time = time.time()

    if type(critic_data) is NdarrayData:
        critic_data = critic_data.to_dataframe()
    # critic_data包含的股票通常多于factor_data
    for key, value in critic_data.items():
        critic_data[key] = value.reindex(factor_data.columns, axis = "columns")

    end_time0 = time.time()
    if verbose: print("数据规整: {:.4f}秒".format(end_time0 - start_time))

    # 一、因子覆盖度
    cover_count = factor_data.notnull().sum(axis=1) 
    # cover_ratio = cover_count / factor_data.shape[1]
    perf['cover_count'] = cover_count
    
    end_time1 = time.time()
    if verbose: print("因子覆盖度 {:.4f}秒".format(end_time1 - end_time0))

    # 二、IC类
    # 1. 每日IC
    price = critic_data['close']
    ret_1d = price.shift(-1) / price - 1 # 建议落地，否则最后1天 是nan。

    # ic_ser = factor_data.corrwith(ret_1d, axis=1, method = 'pearson')
    # rank_ic_ser = factor_data.corrwith(ret_1d, axis=1, method = 'spearman')
    factor_data_valid = factor_data.values[:-1]
    ret_1d_valid = ret_1d.values[:-1] # 最后一天为Nan
    index_valid = factor_data.index[:-1]
    ic_ser = jit_ic(factor_data_valid, ret_1d_valid)
    ic_ser = pd.Series(ic_ser, index = index_valid)
    rank_factor_data = rank_data(factor_data_valid, axis=1) # 因子横截面排序
    rank_ret_1d = rank_data(ret_1d_valid, axis=1) # 收益横截面排序
    rank_ic_ser = jit_ic(rank_factor_data, rank_ret_1d)
    rank_ic_ser = pd.Series(rank_ic_ser, index = index_valid)
    
    # ma_ic_ser = ic_ser.rolling(window=20).mean() # avg 20 period
    ma_rank_ic_ser = rank_ic_ser.rolling(window=20).mean()
    perf['rank_ic_ser'] = rank_ic_ser
    perf['ma_rank_ic_ser'] = ma_rank_ic_ser
    ic_1d = ic_ser.mean()
    
    end_time2 = time.time()
    if verbose: print("每日IC {:.4f}秒".format(end_time2 - end_time1))
    
    # 每日超额
    ascending = False if ic_1d >= 0 else True
    qw = vec_quantile_weights(factor_data, ascending = ascending)
    quantile_return_ser = {}
    
    # for k,v in qw.items():
    #     quantile_return_ser[k] = vec_ret_ser(v, ret_1d)
    # quantile_return_df = pd.DataFrame()
    # for k,v in quantile_return_ser.items():
    #     quantile_return_df = pd.concat([quantile_return_df, pd.Series(v, name = k)], axis = 1)
    # quantile_return_df.index = price.index
    # top_quantile_return = quantile_return_df[10 if ic_1d>0 else 1] # 取top组
    
    top_quant = 10 if ic_1d>0 else 1
    top_quantile_return = vec_ret_ser(qw[top_quant], ret_1d) # 只计算top组
    
    benchmark_close = benchmark_data['close'] # 基准的收盘价
    benchmark_return = benchmark_close.shift(-1) / benchmark_close - 1  # 指数每日收益率
    top_excess_return = top_quantile_return.sub(benchmark_return) # 头部超额收益
    top_excess_return = top_excess_return.reindex(index_valid) # 最后一天为Nan
    ma_top_excess_return = top_excess_return.rolling(window=20).mean()
    perf['top_excess_return'] = top_excess_return
    perf['ma_top_excess_return'] = ma_top_excess_return     
    
    end_time3 = time.time()
    if verbose: print("每日超额 {:.4f}秒".format(end_time3 - end_time2))   

    # 2. IC统计
    ic_stats = {}
    grouper=[pd.Grouper(freq="Y")]
    yearly_ic_mean = ic_ser.groupby(grouper).apply(lambda x: x.mean()) # 分年度ic均值
    yearly_ic_std = ic_ser.groupby(grouper).apply(lambda x: x.std()) # 分年度ic std
    yearly_icir = yearly_ic_mean.div(yearly_ic_std) 

    yearly_rank_ic_mean = rank_ic_ser.groupby(grouper).apply(lambda x: x.mean()) # 分年度ic均值
    yearly_rank_ic_std = rank_ic_ser.groupby(grouper).apply(lambda x: x.std()) # 分年度ic std  
    yearly_rank_icir = yearly_rank_ic_mean.div(yearly_rank_ic_std)      
    ic_stats['IC_Mean'] = yearly_ic_mean
    ic_stats['IC_Std'] = yearly_ic_std
    ic_stats['ICIR'] = yearly_icir
    ic_stats['RKIC_Mean'] = yearly_rank_ic_mean
    ic_stats['RKIC_Std'] = yearly_rank_ic_std
    ic_stats['RKICIR'] = yearly_rank_icir      
    ic_stats = pd.DataFrame.from_dict(ic_stats)  

    ic_stats.loc['All', 'IC_Mean'] = ic_ser.mean()
    ic_stats.loc['All', 'IC_Std'] = ic_ser.std()
    ic_stats.loc['All', 'ICIR'] = ic_ser.mean()/ic_ser.std()

    ic_stats.loc['All', 'RKIC_Mean'] = rank_ic_ser.mean()
    ic_stats.loc['All', 'RKIC_Std'] = rank_ic_ser.std()
    ic_stats.loc['All', 'RKICIR'] = rank_ic_ser.mean()/rank_ic_ser.std()   
    perf['ic_stats']= ic_stats

    ic_cumsum = pd.concat([ic_ser.cumsum(), rank_ic_ser.cumsum()], axis = 1)
    ic_cumsum.columns = ['ic', 'rankIC']
    perf['ic_cumsum'] = ic_cumsum
    
    end_time4 = time.time()
    if verbose: print("IC统计 {:.4f}秒".format(end_time4 - end_time3))
    
    # 3. 月度IC和超额
    grouper=[pd.Grouper(freq="M")]
    # perf['monthly_ic_mean'] = ic_ser.groupby(grouper).apply(lambda x: x.mean()) # 分月度ic均值    
    monthly_rank_ic_mean = rank_ic_ser.groupby(grouper).apply(lambda x: x.mean()) # 分月度rank ic均值
    perf['monthly_rank_ic_mean'] = collating_monthly_data(monthly_rank_ic_mean)
    monthly_excess_return = top_excess_return.groupby(grouper).apply(lambda x: (1+x).cumprod().iloc[-1]-1) # 分月度超额
    perf['monthly_excess_return'] = collating_monthly_data(monthly_excess_return)
    
    end_time5 = time.time()
    if verbose: print("月度IC和超额 {:.4f}秒".format(end_time5 - end_time4))

    # 4. 分行业ic，分年度
    # pool = mp.Pool()
    ind_info = critic_data['ind'].iloc[0].dropna().to_dict()
    p = Pinyin()
    ind_mapping_py = {ind:p.get_pinyin(str(ind), '') for ind in set(ind_info.values())}
    ind_info = {code:ind_mapping[ind] if ind in ind_mapping else ind_mapping_py[ind]  for code, ind in ind_info.items()} # 英文若没有，则用拼音
    
    bins = {x:[] for x in list(set(ind_info.values()))}
    for code, ind in ind_info.items(): bins[ind].append(code)
    # args = {k: (factor_data[v], ret_1d[v]) for k,v in bins.items()}
    # ind_stats = pool.starmap(vec_rank_ic_ser, args.values()) # tuple呈放结果
    
    # args = {k: (factor_data[v].values, ret_1d[v].values) for k,v in bins.items()}
    # ind_stats = pool.starmap(jit_ic, args.values()) # tuple呈放结果，默认pearson相关性
    # pool.close();pool.join()
    ind_stats = []
    for k, v in bins.items():
        ind_ic = jit_ic(factor_data[v].values[:-1], ret_1d[v].values[:-1])
        ind_stats.append(ind_ic)
    
    end_time51 = time.time()
    if verbose: print("分行业IC计算 {:.4f}秒".format(end_time51 - end_time5))

    ind_ic_yearly_mean = {}
    grouper=[pd.Grouper(freq="Y")]
    idx = 0
    for ind, codes in bins.items():
        quantile_stat = ind_stats[idx] # list
        quantile_stat = pd.Series(quantile_stat, index = index_valid)
        ic_mean = quantile_stat.groupby(grouper).apply(lambda x:x.mean())
        ind_ic_yearly_mean[ind] = ic_mean
        idx = idx + 1
    # 转换为DataFrame
    ind_ic_yearly_mean = pd.DataFrame.from_dict(ind_ic_yearly_mean).T
    ind_ic_yearly_mean.columns = [str(c.year) for c in ind_ic_yearly_mean.columns]
    perf['ind_ic_yearly_mean'] = ind_ic_yearly_mean
    
    end_time6 = time.time()
    if verbose: print("分行业IC分年度 {:.4f}秒".format(end_time6 - end_time51))

    # 5. ic衰减
    lst_ic_lag = []
    lst_ic_lag.append(ic_1d)
    for shift_i in range(2, 6):
        # ret_nd = price.shift(-shift_i) / price.shift(-shift_i+1) - 1 # 建议落地，否则最后1天 是nan。
        ret_nd = ret_1d.shift(-shift_i+1)
        # ic_nd = vec_rankIC(factor_data, ret_nd) 
        ic_nd = jit_ic(factor_data.values, ret_nd.values)
        lst_ic_lag.append(np.nanmean(ic_nd))
    se_ic_lag = pd.Series(lst_ic_lag, index=range(5))
    perf['se_ic_lag'] = se_ic_lag
    
    end_time7 = time.time()
    if verbose: print("ic衰减 {:.4f}秒".format(end_time7 - end_time6))

    # 三、收益类
    # 1. top组超额，分年度
    idx = 0
    year = -1
    df_year_id = pd.DataFrame()
    for dt_idx in top_excess_return.index:
        idx = idx + 1
        if dt_idx.year != year: # row.name是时间索引
            year = dt_idx.year
            idx = 0
        df_year_id.loc[dt_idx, 'year'] = dt_idx.year
        df_year_id.loc[dt_idx, 'id'] = idx
    
    top_excess_return.name = 'top_excess_return'
    yearly_top_excess_return = pd.concat([top_excess_return, df_year_id], axis=1)
    yearly_top_excess_return = yearly_top_excess_return.pivot(index = 'id', columns = 'year', values = 'top_excess_return')
    yearly_top_excess_net = (yearly_top_excess_return+1).cumprod()
    yearly_top_excess_net.columns = [str(int(c)) for c in yearly_top_excess_net.columns]
    perf['yearly_top_excess_net'] = yearly_top_excess_net
    
    end_time8 = time.time()
    if verbose: print("top组超额 {:.4f}秒".format(end_time8 - end_time7))

    # 2. 收益归因，分年度

    # 3. 风格因子相关性

    # 4. 与因子库相关性
    
    return perf

def evaluate_factor_default(factor_data: pd.DataFrame, critic_data: NdarrayData, \
    benchmark_data: pd.DataFrame, barra_factor_ret_data: pd.DataFrame, evaluator: SignalEvaluator, external_portfolio_weights = None):
    perf = {} # 
    config = evaluator.config
    
    if type(critic_data) is NdarrayData:
        critic_data = critic_data.to_dataframe()
    
    # 一、预处理：股票池过滤，其他过滤
    start_time = time.time()
    universe = config.get('universe')
    mask_filter = np.zeros_like(critic_data['is_szzs']) + 1
    if universe != '*': #  *表示全A股，不用过滤
        mask_filter = np.multiply(mask_filter, critic_data[universe] == 1)
        
    filter = config.get('filter', {'skip_paused': True, 'skip_st': True, 'skip_limit': True, 'skip_new': False})
    filter_fld_mapping = {'skip_paused': 'is_halt', 'skip_st': 'is_st', 'skip_limit': 'is_limit', 'skip_new': 'listdays'}
    for fld, opt in filter.items():
        if fld == 'skip_new' and opt:
            mask_filter = np.multiply(mask_filter, critic_data[filter_fld_mapping[fld]] > 90) # 上市时间大于3个月
            continue
        if opt: # 需要跳过
            mask_filter = np.multiply(mask_filter, critic_data[filter_fld_mapping[fld]] == 0)

    old_stock_count = factor_data.shape[1]
    factor_data = factor_data.where(mask_filter == 1, np.NaN) # 非股票池范围内，因子值为NaN
    factor_data = factor_data.dropna(axis=1, how="all")
    
    if factor_data.shape[1] != old_stock_count:
        print('因子数据依照设置完成股票过滤。')
        if factor_data.shape[1] < 10:
            print('error: 因子数据股票数量小于10，无法评价。')
            return None

    start_time = time.time()    
    # critic_data包含的股票通常多于factor_data
    for key, value in critic_data.items():
        # critic_data[key] = value.reindex(factor_data.columns, axis = "columns")
        critic_data[key] = value[factor_data.columns]
        # critic_data[key] = critic_data[key].reindex(factor_data.index)

    end_time0 = time.time()
    print("数据规整: {:.4f}秒".format(end_time0 - start_time))

    # 一、因子覆盖度
    cover_count = factor_data.notnull().sum(axis=1) 
    # cover_ratio = cover_count / factor_data.shape[1]
    perf['cover_count'] = cover_count
    
    end_time1 = time.time()
    print("因子覆盖度 {:.4f}秒".format(end_time1 - end_time0))

    # 二、IC类
    # 1. 每日IC
    trade = config.get('trade', 'close2close') # 成交模式
    ret_field = trade.split('2')[0]
    ret_1d = critic_data['ret1d_%s'%ret_field].astype(float)

    index_valid = factor_data.index
    ic_ser = jit_ic(factor_data.values, ret_1d.values)
    ic_ser = pd.Series(ic_ser, index = index_valid)
    rank_factor_data = factor_data.rank(axis=1, na_option='keep') # 因子横截面排序
    rank_ret_1d = ret_1d.rank(axis=1, na_option='keep') # 收益横截面排序
    rank_ic_ser = jit_ic(rank_factor_data.values, rank_ret_1d.values)
    rank_ic_ser = pd.Series(rank_ic_ser, index = index_valid)
    
    # ma_ic_ser = ic_ser.rolling(window=20).mean() # avg 20 period
    ma_rank_ic_ser = rank_ic_ser.rolling(window=20).mean()
    perf['rank_ic_ser'] = rank_ic_ser
    perf['ma_rank_ic_ser'] = ma_rank_ic_ser
    ic_1d = ic_ser.mean()
    
    end_time2 = time.time()
    print("每日IC {:.4f}秒".format(end_time2 - end_time1))
    
    # 每日超额
    # 组合日均收益。这里要结合组合构建方式
    portfolio = config.get('portfolio', 'top10p') # 组合构建 top10p, ls10p, top20p, ls20p
    if portfolio in ['top10p', 'ls10p']:
        quantile_num = 10 # 分为10组
    elif portfolio in ['top20p', 'ls20p']:
        quantile_num = 5 # 分为5组
    elif portfolio == 'external':
        quantile_num = 10
        
    weighting = config.get('weighting', 'equal') # 加权方式
    if weighting == 'equal':
        custom_weights = None
    elif weighting == 'mkt_cap':
        custom_weights = critic_data['market_cap']
    elif weighting == 'log_mkt_cap':
        custom_weights = np.log(critic_data['market_cap'])

    # quantile_weights = vec_quantile_custom_weights(rank_factor_data, custom_weights, bins=quantile_num, ascending=True, universe=None, data_ranked = True) # key为分组，value为权重
    # top_quantile_weights = quantile_weights[quantile_num]
    percent = 0.1 if quantile_num == 10 else 0.2
    top_quantile_weights = vec_top_custom_weights(rank_factor_data, custom_weights, percent=percent, data_ranked=True)
    
    portfolio_weights = None
    top_quantile_return = vec_ret_ser(top_quantile_weights, ret_1d) # top组收益
    if portfolio.startswith('top'):
        portfolio_return = top_quantile_return
        portfolio_weights = top_quantile_weights
    elif portfolio.startswith('ls'):
        percent = 0.1 if portfolio == 'ls10p' else 0.2
        long_short_weights = vec_longshort_custom_weights(factor_data, custom_weights, percent=percent, ascending=True, universe=None)
        portfolio_weights = long_short_weights
        portfolio_return = vec_ret_ser(portfolio_weights, ret_1d)
    elif portfolio == 'external': # 外部给定组合权重
        assert external_portfolio_weights is not None
        portfolio_weights = external_portfolio_weights
        portfolio_weights = portfolio_weights[factor_data.columns]
        portfolio_return = vec_ret_ser(portfolio_weights, ret_1d)
    
    fees = config.get('fees', {'buy_cost_ratio': 0, 'sell_cost_ratio': 0, 'slippage': 0})
    fees = fees['buy_cost_ratio'] + fees['sell_cost_ratio'] + fees['slippage']
    # 需要考虑交易成本
    if fees > 0: 
        top_turn_over = calc_turn_over(top_quantile_weights)
        top_quantile_return = top_quantile_return - top_turn_over*fees
        if portfolio.startswith('top'):
            portfolio_return = top_quantile_return
        else: # ls或者外部给定组合权重
            portfolio_turn_over = calc_turn_over(portfolio_weights)
            portfolio_return = portfolio_return - portfolio_turn_over*fees
  
    perf['portfolio_return'] = portfolio_return

    # 组合日度超额收益
    benchmark_close = benchmark_data['close'] # 基准的收盘价
    benchmark_return = benchmark_close.shift(-1) / benchmark_close - 1  # 指数每日收益率
    benchmark_return = benchmark_return.reindex(index_valid)
    portfolio_excess_return = portfolio_return.sub(benchmark_return) 
    ma_portfolio_excess_return = portfolio_excess_return.rolling(window=20).mean()   
    perf['portfolio_excess_return'] = portfolio_excess_return
    perf['ma_portfolio_excess_return'] = ma_portfolio_excess_return     
    
    end_time3 = time.time()
    print("每日超额 {:.4f}秒".format(end_time3 - end_time2))   

    # 2. IC统计
    ic_stats = {}
    grouper=[pd.Grouper(freq="Y")]
    yearly_ic_mean = ic_ser.groupby(grouper).apply(lambda x: x.mean()) # 分年度ic均值
    yearly_ic_std = ic_ser.groupby(grouper).apply(lambda x: x.std()) # 分年度ic std
    yearly_icir = yearly_ic_mean.div(yearly_ic_std) 

    yearly_rank_ic_mean = rank_ic_ser.groupby(grouper).apply(lambda x: x.mean()) # 分年度ic均值
    yearly_rank_ic_std = rank_ic_ser.groupby(grouper).apply(lambda x: x.std()) # 分年度ic std  
    yearly_rank_icir = yearly_rank_ic_mean.div(yearly_rank_ic_std)      
    ic_stats['IC_Mean'] = yearly_ic_mean
    ic_stats['IC_Std'] = yearly_ic_std
    ic_stats['ICIR'] = yearly_icir
    ic_stats['RKIC_Mean'] = yearly_rank_ic_mean
    ic_stats['RKIC_Std'] = yearly_rank_ic_std
    ic_stats['RKICIR'] = yearly_rank_icir      
    ic_stats = pd.DataFrame.from_dict(ic_stats)  

    ic_stats.loc['All', 'IC_Mean'] = ic_ser.mean()
    ic_stats.loc['All', 'IC_Std'] = ic_ser.std()
    ic_stats.loc['All', 'ICIR'] = ic_ser.mean()/ic_ser.std()

    ic_stats.loc['All', 'RKIC_Mean'] = rank_ic_ser.mean()
    ic_stats.loc['All', 'RKIC_Std'] = rank_ic_ser.std()
    ic_stats.loc['All', 'RKICIR'] = rank_ic_ser.mean()/rank_ic_ser.std()   
    perf['ic_stats']= ic_stats

    ic_cumsum = pd.concat([ic_ser.cumsum(), rank_ic_ser.cumsum()], axis = 1)
    ic_cumsum.columns = ['ic', 'rankIC']
    perf['ic_cumsum'] = ic_cumsum
    
    end_time4 = time.time()
    print("IC统计 {:.4f}秒".format(end_time4 - end_time3))
    
    # 3. 月度IC和超额
    grouper=[pd.Grouper(freq="M")]
    # perf['monthly_ic_mean'] = ic_ser.groupby(grouper).apply(lambda x: x.mean()) # 分月度ic均值    
    monthly_rank_ic_mean = rank_ic_ser.groupby(grouper).apply(lambda x: x.mean()) # 分月度rank ic均值
    perf['monthly_rank_ic_mean'] = collating_monthly_data(monthly_rank_ic_mean)
    monthly_excess_return = portfolio_excess_return.groupby(grouper).apply(lambda x: (1+x).cumprod().iloc[-1]-1) # 分月度超额
    perf['monthly_excess_return'] = collating_monthly_data(monthly_excess_return)
    
    end_time5 = time.time()
    print("月度IC和超额 {:.4f}秒".format(end_time5 - end_time4))

    # 4. 分行业ic，分年度
    ind_info = critic_data['ind'].iloc[0].dropna().to_dict()
    p = Pinyin()
    ind_mapping_py = {ind:p.get_pinyin(str(ind), '') for ind in set(ind_info.values())}
    ind_info = {code:ind_mapping[ind] if ind in ind_mapping else ind_mapping_py[ind]  for code, ind in ind_info.items()} # 英文若没有，则用拼音
    
    bins = {x:[] for x in list(set(ind_info.values()))}
    for code, ind in ind_info.items(): bins[ind].append(code)

    ind_stats = []
    for k, v in bins.items():
        ind_ic = jit_ic(factor_data[v].values, ret_1d[v].values)
        ind_stats.append(ind_ic)
    
    end_time51 = time.time()
    print("分行业IC计算 {:.4f}秒".format(end_time51 - end_time5))

    ind_ic_yearly_mean = {}
    grouper=[pd.Grouper(freq="Y")]
    idx = 0
    for ind, codes in bins.items():
        quantile_stat = ind_stats[idx] # list
        quantile_stat = pd.Series(quantile_stat, index = index_valid)
        ic_mean = quantile_stat.groupby(grouper).apply(lambda x:x.mean())
        ind_ic_yearly_mean[ind] = ic_mean
        idx = idx + 1
    # 转换为DataFrame
    ind_ic_yearly_mean = pd.DataFrame.from_dict(ind_ic_yearly_mean).T
    ind_ic_yearly_mean.columns = [str(c.year) for c in ind_ic_yearly_mean.columns]
    perf['ind_ic_yearly_mean'] = ind_ic_yearly_mean
    
    end_time6 = time.time()
    print("分行业IC分年度 {:.4f}秒".format(end_time6 - end_time51))

    # 5. ic衰减
    lst_ic_lag = []
    lst_ic_lag.append(ic_1d)
    ret_1d_temp = critic_data['ret1d_%s'%ret_field].astype(float)
    for shift_i in range(2, 6):
        ret_1d_lag = ret_1d_temp.shift(-shift_i+1)
        ret_1d_lag[np.isnan(factor_data)] = np.NaN
        # ic_nd = vec_rankIC(factor_data, ret_nd) 
        ic_nd = jit_ic(factor_data.values, ret_1d_lag.values)
        lst_ic_lag.append(np.nanmean(ic_nd))
    se_ic_lag = pd.Series(lst_ic_lag, index=range(5))
    perf['se_ic_lag'] = se_ic_lag
    
    end_time7 = time.time()
    print("ic衰减 {:.4f}秒".format(end_time7 - end_time6))

    # 三、收益类
    # 1. top组超额，分年度
    top_excess_return = top_quantile_return.sub(benchmark_return) # 头部超额收益
    idx = 0
    year = -1
    df_year_id = pd.DataFrame()
    for dt_idx in top_excess_return.index:
        idx = idx + 1
        if dt_idx.year != year: # row.name是时间索引
            year = dt_idx.year
            idx = 0
        df_year_id.loc[dt_idx, 'year'] = dt_idx.year
        df_year_id.loc[dt_idx, 'id'] = idx
    
    top_excess_return.name = 'top_excess_return'
    yearly_top_excess_return = pd.concat([top_excess_return, df_year_id], axis=1)
    yearly_top_excess_return = yearly_top_excess_return.pivot(index = 'id', columns = 'year', values = 'top_excess_return')
    yearly_top_excess_net = (yearly_top_excess_return+1).cumprod()
    yearly_top_excess_net.columns = [str(int(c)) for c in yearly_top_excess_net.columns]
    perf['yearly_top_excess_net'] = yearly_top_excess_net
    
    end_time8 = time.time()
    print("top组超额 {:.4f}秒".format(end_time8 - end_time7))

    # 2. 收益归因，分年度
    barra_factors = ['size','beta','momentum','residual_volatility','non_linear_size','book_to_price_ratio','liquidity','earnings_yield','growth','leverage']
    barra_display = ['size','beta','mom','resvol','nonlin','bp','liquidity','earnyild','growth','leverage']
    portfolio_barra_exposure = []
    for bf in barra_factors:
        exposure = np.multiply(portfolio_weights, critic_data['barra_%s'%bf]).astype(float)
        exposure = jit_row_sum(exposure.values)
        exposure = pd.Series(exposure, index=index_valid, name=bf)
        # exposure = exposure.sum(axis=1)
        portfolio_barra_exposure.append(exposure)
    portfolio_barra_exposure = pd.concat(portfolio_barra_exposure, axis=1) # 因子暴露，索引为日期，列为各个风格因子
    end_time90 = time.time()
    print("风格因子暴露 {:.4f}秒".format(end_time90 - end_time8))
    
    # barra_factor_ret_data = barra_factor_ret_data.reindex(index_valid)
    barra_factors2 = ['barra_%s'%bf for bf in barra_factors]
    portfolio_barra_return = np.multiply(portfolio_barra_exposure.values, barra_factor_ret_data[barra_factors2].values)
    portfolio_barra_return = pd.DataFrame(portfolio_barra_return, index=index_valid, columns=barra_display)
    grouper=[pd.Grouper(freq="Y")]
    yearly_portfolio_barra_return = portfolio_barra_return.groupby(grouper).apply(lambda x: (1+x).cumprod().iloc[-1]-1) # 分年度超额
    yearly_portfolio_barra_return.index = [str(idx.year) for idx in yearly_portfolio_barra_return.index]
    # yearly_portfolio_barra_return.columns = barra_display
    perf['yearly_portfolio_barra_return'] = yearly_portfolio_barra_return.T
    
    end_time9 = time.time()
    print("收益归因 {:.4f}秒".format(end_time9 - end_time90))
    
    # 3. 风格因子相关性
    barra_corr_daily = []
    for bf in barra_factors:
        critic_data['barra_%s'%bf] = critic_data['barra_%s'%bf].astype(float)
        corr_ser = jit_ic(factor_data.values, critic_data['barra_%s'%bf].values)
        barra_corr_daily.append(corr_ser)
        
    barra_corr_daily = pd.DataFrame(barra_corr_daily, index=barra_display, columns=index_valid).T
    perf['barra_corr_daily'] = barra_corr_daily
    
    end_time10 = time.time()
    print("风格因子相关性 {:.4f}秒".format(end_time10 - end_time9))

    # 4. 与因子库相关性
    
    return perf

# 因子看板。注意NaN值的处理。
def evaluator_factor_board(factor_data: pd.DataFrame, critic_data: Union[NdarrayData, dict], benchmark_data: pd.DataFrame, config: dict):
    perf = {}
    
    if type(critic_data) is NdarrayData:
        critic_data = critic_data.to_dataframe()
    
    # 一、预处理：股票池过滤，其他过滤
    start_time = time.time()
    universe = config.get('universe')
    mask_filter = np.zeros_like(critic_data['is_szzs']) + 1
    if universe != '*': #  *表示全A股，不用过滤
        mask_filter = np.multiply(mask_filter, critic_data[universe] == 1)
        
    filter = config.get('filter', {'skip_paused': True, 'skip_st': True, 'skip_limit': True, 'skip_new': False})
    filter_fld_mapping = {'skip_paused': 'is_halt', 'skip_st': 'is_st', 'skip_limit': 'is_limit', 'skip_new': 'listdays'}
    for fld, opt in filter.items():
        if fld == 'skip_new' and opt:
            mask_filter = np.multiply(mask_filter, critic_data[filter_fld_mapping[fld]] > 90) # 上市时间大于3个月
            continue
        if opt: # 需要跳过
            mask_filter = np.multiply(mask_filter, critic_data[filter_fld_mapping[fld]] == 0)

    factor_data = factor_data.where(mask_filter == 1, np.NaN) # 非股票池范围内，因子值为NaN
    factor_data = factor_data.dropna(axis=1, how="all")

    start_time = time.time()    
    # critic_data包含的股票通常多于factor_data
    for key, value in critic_data.items():
        # critic_data[key] = value.reindex(factor_data.columns, axis = "columns")
        critic_data[key] = value[factor_data.columns]
        # critic_data[key] = critic_data[key].reindex(factor_data.index)         

    factor_data = factor_data.astype(float)
    rank_factor_data = factor_data.rank(axis=1, na_option='keep') # 因子横截面排序
    index_valid = factor_data.index
    end_time0 = time.time()
    print("因子数据预处理: {:.4f}秒".format(end_time0 - start_time))
    
    # 二、收益分析
    weighting = config.get('weighting', 'equal') # 加权方式
    if weighting == 'equal':
        custom_weights = None
    elif weighting == 'mkt_cap':
        custom_weights = critic_data['market_cap']
    elif weighting == 'log_mkt_cap':
        custom_weights = np.log(critic_data['market_cap'])
    
    portfolio = config.get('portfolio', 'top10p') # 组合构建 top10p, ls10p, top20p, ls20p
    if portfolio in ['top10p', 'ls10p']:
        quantile_num = 10 # 分为10组
    else:
        quantile_num = 5 # 分为5组
    quantile_weights = vec_quantile_custom_weights(rank_factor_data, custom_weights, bins=quantile_num, \
        ascending=True, universe=None, data_ranked=True) # key为分组，value为权重
    
    end_time1 = time.time()
    print("因子分组权重: {:.4f}秒".format(end_time1 - end_time0))
    
    # 分组收益率
    trade = config.get('trade', 'close2close') # 成交模式
    ret_field = trade.split('2')[0]
    ret_1d = critic_data['ret1d_%s'%ret_field].astype(float)
    ret_1d[np.isnan(factor_data)] = np.NaN # 同样要设为NaN，否则会影响jit_ic计算
    quantile_return_df = pd.DataFrame()
    for k,v in quantile_weights.items():
        ret_ser = vec_ret_ser(v, ret_1d)
        quantile_return_df = pd.concat([quantile_return_df, pd.Series(ret_ser, name = k)], axis = 1)
    quantile_return_df.index = factor_data.index 
    perf['quantile_net_value'] = (quantile_return_df+1).cumprod()
      
    # 相对基准收益率
    benchmark_close = benchmark_data['close'] # 基准的收盘价
    benchmark_return = benchmark_close.shift(-1) / benchmark_close - 1  # 指数每日收益率
    benchmark_return = benchmark_return.reindex(index_valid)
    quantile_excess_return_df = []
    for quantile in range(1, quantile_num+1):
        excess_return = quantile_return_df[quantile].sub(benchmark_return) # 头部超额收益
        excess_return.name = quantile
        quantile_excess_return_df.append(excess_return)
    quantile_excess_return_df = pd.concat(quantile_excess_return_df, axis=1)
    perf['quantile_excess_net_value'] = (quantile_excess_return_df+1).cumprod()
    
    # 分组日均收益
    quantile_mean_return = quantile_return_df.mean()
    perf['quantile_mean_return'] = quantile_mean_return
    
    end_time2 = time.time()
    print("分组收益率: {:.4f}秒".format(end_time2 - end_time1))
    
    # 组合日均收益。这里要结合组合构建方式
    if portfolio == 'top10p': 
        portfolio_return = quantile_return_df[10]
    elif portfolio == 'top20p':
        portfolio_return = quantile_return_df[5]
    else:
        percent = 0.1 if portfolio == 'ls10p' else 0.2
        long_short_weights = vec_longshort_custom_weights(factor_data, custom_weights, percent=percent, ascending=True, universe=None)
        portfolio_return = vec_ret_ser(long_short_weights, ret_1d)
    perf['portfolio_return'] = portfolio_return
    
    # 组合日度超额收益
    portfolio_excess_return = portfolio_return.sub(benchmark_return) 
    ma_portfolio_excess_return = portfolio_excess_return.rolling(window=20).mean()   
    portfolio_excess_return = pd.concat([portfolio_excess_return, ma_portfolio_excess_return], axis=1, keys=['daily', 'monthly_average'])
    perf['portfolio_excess_return'] = portfolio_excess_return

    # 组合分月度超额
    grouper=[pd.Grouper(freq="M")]
    monthly_portfolio_excess_return = portfolio_excess_return['daily'].groupby(grouper).apply(lambda x: (1+x).cumprod().iloc[-1]-1) # 分月度超额
    perf['monthly_portfolio_excess_return'] = collating_monthly_data(monthly_portfolio_excess_return)
    
    end_time3 = time.time()
    print("组合收益率: {:.4f}秒".format(end_time3 - end_time2))
    
    # top组超额，分年度
    top_excess_return = quantile_excess_return_df[quantile_num] # 头部超额收益
    idx = 0
    year = -1
    df_year_id = pd.DataFrame()
    for dt_idx in top_excess_return.index:
        idx = idx + 1
        if dt_idx.year != year: # row.name是时间索引
            year = dt_idx.year
            idx = 0
        df_year_id.loc[dt_idx, 'year'] = dt_idx.year
        df_year_id.loc[dt_idx, 'id'] = idx
    
    top_excess_return.name = 'top_excess_return'
    yearly_top_excess_return = pd.concat([top_excess_return, df_year_id], axis=1)
    yearly_top_excess_return = yearly_top_excess_return.pivot(index = 'id', columns = 'year', values = 'top_excess_return')
    yearly_top_excess_net = (yearly_top_excess_return+1).cumprod()
    yearly_top_excess_net.columns = [str(int(c)) for c in yearly_top_excess_net.columns]
    perf['yearly_top_excess_net'] = yearly_top_excess_net
    
    end_time4 = time.time()
    print("top组超额: {:.4f}秒".format(end_time4 - end_time3))
    
    # 三、IC分析
    ic_ser = jit_ic(factor_data.values, ret_1d.values)
    ic_ser = pd.Series(ic_ser, index = index_valid)
    rank_ret_1d = ret_1d.rank(axis=1, na_option='keep') # 收益横截面排序
    rank_ic_ser = jit_ic(rank_factor_data.values, rank_ret_1d.values)
    rank_ic_ser = pd.Series(rank_ic_ser, index = index_valid)
    rank_ic_df = pd.concat([rank_ic_ser, rank_ic_ser.rolling(window=20).mean()], axis=1, keys=['daily', 'monthly_average'])
    perf['rank_ic_df'] = rank_ic_df
    # rank_ic_average = rank_ic_ser.mean()
    ic_average = ic_ser.mean()
    
    end_time5 = time.time()
    print("ic_1d: {:.4f}秒".format(end_time5 - end_time4))

    ret_3d = critic_data['ret3d_%s'%ret_field].astype(float)
    ret_3d[np.isnan(factor_data)] = np.NaN
    # rank_ret_3d = rankdata(ret_3d, axis=1)
    rank_ret_3d = ret_3d.rank(axis=1, na_option='keep')
    rank_ic_3d_ser = jit_ic(rank_factor_data.values, rank_ret_3d.values)
    rank_ic_3d_ser = pd.Series(rank_ic_3d_ser, index = index_valid)
    rank_ic_3d_df = pd.concat([rank_ic_3d_ser, rank_ic_3d_ser.rolling(window=20).mean()], axis=1, keys=['daily', 'monthly_average'])
    perf['rank_ic_3d_df'] = rank_ic_3d_df
    
    end_time6 = time.time()
    print("ic_3d: {:.4f}秒".format(end_time6 - end_time5))
    
    ret_5d = critic_data['ret5d_%s'%ret_field].astype(float)
    ret_5d[np.isnan(factor_data)] = np.NaN
    rank_ret_5d = ret_5d.rank(axis=1, na_option='keep')
    rank_ic_5d_ser = jit_ic(rank_factor_data.values, rank_ret_5d.values)
    rank_ic_5d_ser = pd.Series(rank_ic_5d_ser, index = index_valid)
    rank_ic_5d_df = pd.concat([rank_ic_5d_ser, rank_ic_5d_ser.rolling(window=20).mean()], axis=1, keys=['daily', 'monthly_average'])
    perf['rank_ic_5d_df'] = rank_ic_5d_df
    
    end_time7 = time.time()
    print("ic_5d: {:.4f}秒".format(end_time7 - end_time6))
    
    # 累积IC
    ic_cumsum = pd.concat([ic_ser.cumsum(), rank_ic_ser.cumsum()], axis = 1)
    ic_cumsum.columns = ['ic', 'rankIC']
    perf['ic_cumsum'] = ic_cumsum
    
    # 分月度IC
    monthly_rank_ic_mean = rank_ic_ser.groupby(grouper).apply(lambda x: x.mean()) # 分月度rank ic均值
    perf['monthly_rank_ic_mean'] = collating_monthly_data(monthly_rank_ic_mean)
    
    end_time8 = time.time()
    print("ic_cumsum & monthly: {:.4f}秒".format(end_time8 - end_time7))
    
    # 分行业IC，按年度和月度划分
    ind_info = critic_data['ind'].iloc[0].dropna().to_dict() # key为股票代码，值为行业名称。暂时先这么写
    p = Pinyin()
    ind_mapping_py = {ind:p.get_pinyin(str(ind), '') for ind in set(ind_info.values())}
    ind_info = {code:ind_mapping[ind] if ind in ind_mapping else ind_mapping_py[ind]  for code, ind in ind_info.items()} # 英文若没有，则用拼音
    
    bins = {x:[] for x in list(set(ind_info.values()))}
    for code, ind in ind_info.items(): bins[ind].append(code)

    ind_stats = []
    for k, v in bins.items():
        ind_ic = jit_ic(factor_data[v].values, ret_1d[v].values)
        ind_stats.append(ind_ic)

    ind_ic_yearly_mean = {}
    grouper=[pd.Grouper(freq="Y")]
    idx = 0
    for ind, codes in bins.items():
        quantile_stat = ind_stats[idx] # list
        quantile_stat = pd.Series(quantile_stat, index = index_valid)
        ic_mean = quantile_stat.groupby(grouper).apply(lambda x:x.mean())
        ind_ic_yearly_mean[ind] = ic_mean
        idx = idx + 1
    # 转换为DataFrame
    ind_ic_yearly_mean = pd.DataFrame.from_dict(ind_ic_yearly_mean).T
    ind_ic_yearly_mean.columns = [str(c.year) for c in ind_ic_yearly_mean.columns]
    perf['ind_ic_yearly_mean'] = ind_ic_yearly_mean
    
    end_time9 = time.time()
    print("分行业IC: {:.4f}秒".format(end_time9 - end_time8))
    
    # IC衰减。先用normal_IC，xwq
    lag_index = ['lag%d'%lag for lag in range(1, 11)]
    lst_ic_lag = []
    # lst_ic_lag.append(ic_average)
    ret_1d_temp = critic_data['ret1d_%s'%ret_field].astype(float)
    lst_ret_1d_lag = []
    for shift_i in range(10):
        ret_1d_lag = ret_1d_temp.shift(-shift_i-1)
        ret_1d_lag[np.isnan(factor_data)] = np.NaN
        # ret_1d_lag = rankdata(ret_1d_lag, axis = 1)
        lst_ret_1d_lag.append(ret_1d_lag)
        ic_nd = jit_ic(factor_data.values, ret_1d_lag.values)
        lst_ic_lag.append(np.nanmean(ic_nd))
    se_ic_lag = pd.Series(lst_ic_lag, index=lag_index)
    perf['se_ic_lag'] = se_ic_lag
    
    end_time10 = time.time()
    print("IC衰减: {:.4f}秒".format(end_time10 - end_time9))
    
    # IC衰减 最大最小分位数
    lst_top_bottom_ic_lag = []
    top_quantile_factor_data = factor_data.copy()
    top_quantile_weights = quantile_weights[quantile_num] # 最大分位数
    top_quantile_factor_data[top_quantile_weights==0] = np.NaN
    # top_quantile_factor_data = rankdata(top_quantile_factor_data, axis=1)
    
    bottom_quantile_factor_data = factor_data.copy()
    bottom_quantile_weights = quantile_weights[1] # 最小分位数
    bottom_quantile_factor_data[bottom_quantile_weights==0] = np.NaN
    # bottom_quantile_weights = rankdata(bottom_quantile_weights, axis=1)
    for shift_i in range(10):
        top_bottom_lag = []
        for quantile_data in [top_quantile_factor_data, bottom_quantile_factor_data]:
            ret_1d_lag = lst_ret_1d_lag[shift_i].copy()
            ret_1d_lag[np.isnan(quantile_data)] = np.NaN
            ic_lag = jit_ic(quantile_data.values, ret_1d_lag.values)
            top_bottom_lag.append(np.nanmean(ic_lag))
        lst_top_bottom_ic_lag.append(top_bottom_lag)
    df_top_bottom_lag = pd.DataFrame(lst_top_bottom_ic_lag, index=lag_index, columns=['top', 'bottom'])
    perf['top_bottom_ic_lag'] = df_top_bottom_lag
    
    end_time11 = time.time()
    print("IC衰减分位数: {:.4f}秒".format(end_time11 - end_time10))
    
    # 四、换手率分析
    top_turn_over = calc_turn_over(top_quantile_weights)
    bottom_turn_over = calc_turn_over(bottom_quantile_weights)
    top_bottom_turn_over = pd.concat([top_turn_over, bottom_turn_over], axis=1, keys=['top', 'bottom'])
    perf['top_bottom_turn_over'] = top_bottom_turn_over
    
    end_time12 = time.time()
    print("换手率分析: {:.4f}秒".format(end_time12 - end_time11))
    
    # 五、归因分析
    # 4张图
    
    # 六、模式分析
    # 因子覆盖度
    cover_count = factor_data.notnull().sum(axis=1) 
    perf['cover_count'] = cover_count
    
    # 相关性分析
    # 风格因子相关性2张图，库内因子相关性
    
    return perf

def calc_turn_over(weights: pd.DataFrame):
    weights_before = weights.shift(1)
    weights_before.fillna(0, inplace=True)
    turn_over = np.abs(weights-weights_before)
    turn_over = pd.Series(jit_row_sum(turn_over.values), index=weights.index)
    turn_over = turn_over / 2
    # turn_over = turn_over.sum(axis=1)/2
    return turn_over