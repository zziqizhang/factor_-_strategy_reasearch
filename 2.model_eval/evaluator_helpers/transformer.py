
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

# import missingno as msno
from typing import Literal, Union, Dict
from pandas._libs import algos as libalgos, lib
from abc import ABCMeta, abstractmethod
from multiprocessing.pool import ThreadPool, Pool
from sklearn.linear_model import LinearRegression

from transmatrix.data_api import NdarrayData, DataView3d
from projects.evaluator_tools.signal2weights import jit_row_sum

# 去极值
class FactorWinsorizeTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, multiplier = 5, win_method = 'median_ad'):
        self.multiplier = multiplier
        self.win_method = win_method
        self.lower_limit = self.upper_limit = None
        
    def fit(self, X):
        base = breadth = None
        
        if self.win_method=='std': # 标准差法
            base = X.mean(axis=1)
            breadth = X.std(axis=1)
        elif self.win_method =='mean_ad': # 平均绝对离差(mean absolute deviation)
            base = X.mean(axis=1)
            breadth = X.mad(axis=1)
        elif self.win_method == 'median_ad': # 中位数绝对离差(mean absolute deviation)
            base = X.median(axis=1)
            breadth = np.nanmedian(np.abs(X.subtract(base, axis='index')))
        elif self.win_method == 'fixed_ratio': # 固定比例法
            q = X.quantile([0.02, 0.98], axis='columns').T
            self.lower_limit, self.upper_limit = q.iloc[:, 0], q.iloc[:, 1]
        elif self.win_method == 'boxplot': # 箱型图法
            q = X.quantile([0.25, 0.75], axis='columns').T
            iqr = q.iloc[:, 1]-q.iloc[:, 0]
            self.lower_limit = q.iloc[:, 0] - 1.5 * iqr
            self.upper_limit = q.iloc[:, 1] + 1.5 * iqr
    
        # self.lower_limit为pd.Series，索引为日期，值为数据下限
        if self.lower_limit is None or self.upper_limit is None:
            self.lower_limit = base- self.multiplier * breadth
            self.upper_limit = base + self.multiplier * breadth
        return self
    
    def transform(self, X):
        # 将小于下限的值替换为下限值
        mask = X.subtract(self.lower_limit, axis='index') > 0
        lower_limit_2d = np.expand_dims(self.lower_limit, 1).repeat(X.shape[1], axis=1) # matrix
        result = np.where(mask, X, lower_limit_2d)
        
        # 将大于上限的值替换为上限值
        mask = X.subtract(self.upper_limit, axis='index') < 0
        upper_limit_2d = np.expand_dims(self.upper_limit, 1).repeat(X.shape[1], axis=1) # matrix
        result = np.where(mask, result, upper_limit_2d)
    
        result = pd.DataFrame(result, index = X.index, columns = X.columns)
        return result

# 标准化
class FactorScaleTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.mean = None
        self.std = None
        
    def fit(self, X):
        self.mean = X.mean(axis = 1)
        self.std = X.std(axis = 1)
        return self
    
    def transform(self, X):
        result = X.subtract(self.mean, axis = 'index')
        result = result.divide(self.std, axis = 'index')
        return result
    

# 缺失值填充
# 简单填充，市值中位数填充，行业中位数填充，线性回归填充，
class FactorFillNaTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, fill_method = 'simple', fill_value = 0):
        self.fill_method = fill_method
        self.fill_value = fill_value
        
    def fit(self, X: pd.DataFrame):
        if self.fill_method == 'simple': # 指定值填充
            pass
        elif self.fill_method == 'market_mean': # 市场均值
            self.fill_value = X.mean(axis = 1)
        elif self.fill_method == 'market_median': # 市场中位数
            self.fill_value == X.median(axis = 1)
        elif self.fill_method == 'ind_mean': # 行业均值
            pass
        elif self.fill_method == 'ind_median': # 行业中位数
            pass
        elif self.fill_method == 'ind_cap_reg': # 市值和行业为自变量，作回归
            pass
        elif self.fill_method == 'barra_reg': # 风格因子为自变量，作回归
            pass
        elif self.fill_method == 'barra_ind_reg': # 风格因子+行业为自变量，作回归
            pass
        
        if type(self.fill_value) is pd.Series and len(self.fill_value) == len(X):
            self.fill_value = np.expand_dims(self.fill_value, 1).repeat(X.shape[1], axis=1) # matrix
        
        return self
        
    def transform(self, X: pd.DataFrame):
        mask = X.notna()
        result = np.where(mask, X, self.fill_value)
        
        result = pd.DataFrame(result, index = X.index, columns = X.columns)
        return result        

def assemble_section_x(dic_df_x, date_index, ind_field, cap_field):
    section_x = []
    if ind_field is not None: # 行业要转成哑变量
        ind_data = dic_df_x[ind_field].loc[date_index]
        ind_data = pd.get_dummies(ind_data)
        # ind_data.fillna(0, inplace=True)
        section_x.append(ind_data)
    if cap_field is not None: # 市值要取对数
        cap_data = dic_df_x[cap_field].loc[date_index]
        cap_data = np.log(cap_data.astype(float))
        cap_data.name = cap_field
        section_x.append(cap_data)
    for field in dic_df_x: # 其他字段
        if field != ind_field and field != cap_field:
            iv_data = dic_df_x[field].loc[date_index]
            iv_data.name = field
            section_x.append(iv_data)                        
        
    assert len(section_x) > 0
    
    section_x = pd.concat(section_x, axis = 1)  
    # section_x.fillna(0, inplace=True) # 有缺失值回归会报错。这里待定。
    return section_x.astype(float)

def assemble_x(dic_df_x, ind_field, cap_field):
    section_x = []
    for field in dic_df_x: # 其他字段
        data = dic_df_x[field].stack(dropna = False) # 索引为日期和股票
        data.name = field
        if field == ind_field:
            data = pd.get_dummies(data) # 行业要转成哑变量
        if field == cap_field:
            data = np.log(data.astype(float)) # 市值要取对数
        section_x.append(data)
        
    assert len(section_x) > 0
    section_x = pd.concat(section_x, axis = 1)  
    # section_x.fillna(0, inplace=True) # 有缺失值回归会报错。这里待定。
    return section_x.astype(float)

def forward_calibrate(data: Union[pd.DataFrame, NdarrayData, Dict[str, pd.DataFrame]], date_index: pd.DatetimeIndex) \
    -> Union[pd.DataFrame, NdarrayData, Dict[str, pd.DataFrame]]:
    '''
    根据给定的时间戳对数据作校正，数据缺失时前向填充以避免使用未来数据
    
    Parameters
    ----------
    data: 待校正的数据
    date_index: 用作校正的时间戳
    
    Returns
    -------
    校正后的数据
    '''
    if isinstance(data, pd.DataFrame):
        data = {'data': data}
    elif isinstance(data, NdarrayData):
        data = data.to_dataframe()
    
    dic_result = {}
    for field, df_data in data.items():
        union_index = df_data.index.union(date_index)
        df_data2 = df_data.reindex(union_index)
        df_data2.fillna(method='ffill', inplace=True)
        df_data2 = df_data2.loc[date_index]
        dic_result[field] = df_data2
    
    if type(data) is pd.DataFrame: return dic_result['data']
    elif type(data) is NdarrayData: return NdarrayData.from_dataframes(dic_result)
    else: return dic_result

# 中性化
import time
class FactorNeutralizeTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.resid = []
        
        self._ind_field = None
        self._cap_field = None
   
    def fit_transform(self, X: Union[Dict[str, pd.DataFrame], NdarrayData], y: pd.DataFrame):      
        dic_df_x = forward_calibrate(X, y.index)
        
        self._ind_field = None
        self._cap_field = None
        for field in dic_df_x.keys():
            if 'ind' in field:
                self._ind_field = field
            if 'cap' in field:
                self._cap_field = field
            
        lst_args = []
        for date_index in y.index:
            section_x = assemble_section_x(dic_df_x, date_index, ind_field = self._ind_field, cap_field = self._cap_field)
            section_x.dropna(inplace=True)
            section_y = y.loc[date_index]
            section_y.dropna(inplace=True)
            inter_idx = section_x.index.intersection(section_y.index)
            section_x = section_x.loc[inter_idx]
            section_y = section_y.loc[inter_idx]
            
            lst_args.append((section_x, section_y))
            
        pool = ThreadPool()
        stats = pool.starmap(regression_section, lst_args) # (因子收益率, t_value)
        pool.close();pool.join()

        resid = pd.concat(stats, axis=1).T
        resid.index = y.index
        resid.columns = y.columns
            
        # resid = pd.concat(resid, axis=1).T
        return resid
   
    def fit(self, X: NdarrayData, y: pd.DataFrame):
        self.resid = self.fit_transform(X, y)
        return self
            
    
    def transform(self, X = None, y = None):
        return self.resid

def regression_section(section_x, section_y):
    section_x = np.mat(section_x)
    section_y = np.mat(section_y.values.reshape(-1,1))
    xTx = section_x.T * section_x       
    theta = xTx.I*(section_x.T*section_y)

    _resid = section_y - section_x.dot(theta)
    del section_x, section_y
    return pd.Series(_resid.A1)
           
# 绩效归因
class MetaAttribution(metaclass = ABCMeta):
    @abstractmethod
    def init(self):
        pass
    
    @abstractmethod
    def run_analysis(self, portfolio_weights: pd.DataFrame):
        pass

# Brinson归因
# 用到行业分类， 基准个股权重
class BrinsonAttribution(MetaAttribution):
    def __init__(self, benchmark = '000300'):
        self.benchmark = benchmark
        self.result = {}
    
    def init(self, benchmark_weights: pd.DataFrame = None, industry: pd.DataFrame = None, 
             bench_ret: pd.Series = None, stocks_ret: pd.DataFrame = None):
        self.benchmark_weights = benchmark_weights
        self.industry = industry
        self.bench_ret = bench_ret
        self.stocks_ret = stocks_ret

    def map2ind_pos(self, weights: pd.DataFrame, industry: pd.DataFrame, ind_all: np.ndarray):
        np_group = np.zeros((len(weights), len(ind_all)))
        for idx, ind in enumerate(ind_all):
            mask = industry == ind
            np_group[:, idx] = np.sum(weights[mask], axis=1)
        return np_group
    
    def run_analysis(self, portfolio_weights):
        assert (portfolio_weights.columns == self.benchmark_weights.columns).all()
        assert (portfolio_weights.columns == self.industry.columns).all()
        assert (portfolio_weights.columns == self.stocks_ret.columns).all()
        
        ind_all = np.unique(self.industry)
        # 转换为行业权重和收益率
        port_ind_pos = self.map2ind_pos(portfolio_weights, self.industry, ind_all) 
        bench_ind_pos = self.map2ind_pos(self.benchmark_weights, self.industry, ind_all)
        port_stock_ret = portfolio_weights * self.stocks_ret
        bench_stock_ret = self.benchmark_weights * self.stocks_ret
        port_ind_ret = self.map2ind_pos(port_stock_ret, self.industry, ind_all)
        bench_ind_ret = self.map2ind_pos(bench_stock_ret, self.industry, ind_all)
        
        SR = port_ind_pos*(port_ind_ret - bench_ind_ret) # 计算各单期选股收益
        AR = (port_ind_pos - bench_ind_pos)*(bench_ind_ret - self.bench_ret.values.reshape(-1, 1))   # 计算各单期择时收益
        
        # 期间因子
        port_ret = port_stock_ret.sum(axis=1)
        final_bench_ret = (1 + self.bench_ret).cumprod()[-1] - 1
        final_port_ret = (1 + port_ret).cumprod()[-1] - 1
        
        if final_port_ret != final_bench_ret:
            k = (np.log(1 + final_port_ret) - np.log(1 + final_bench_ret))/(final_port_ret - final_bench_ret)
        else: k = 1/(1 + final_port_ret)
        
        # 单期因子
        mask = port_ret == self.bench_ret
        k_t = np.zeros(len(port_ret))
        k_t[mask] = 1/(1 + port_ret[mask])
        k_t[~mask] = (np.log(1 + port_ret[~mask]) - np.log(1 + self.bench_ret[~mask])) / (port_ret[~mask] - self.bench_ret[~mask])
        k_t = k_t.reshape(-1, 1)
        SR_final = np.sum(k_t/k * SR, axis=0) # 终期选股收益
        AR_final = np.sum(k_t/k * AR, axis=0) # 终期择时收益
        
        index_valid = portfolio_weights.index
        self.result = {'SR': pd.DataFrame(SR, index=index_valid, columns=ind_all), \
            'AR': pd.DataFrame(AR, index=index_valid, columns=ind_all), \
            'k_t': pd.Series(k_t[:,0], index=index_valid), 'k': k, \
            'SR_final': pd.Series(SR_final, index=ind_all), 
            'AR_final': pd.Series(AR_final, index=ind_all)}
        return self.result
        

# Barra归因
# 用到barra因子暴露，barra因子收益率，行业分类，基准个股权重
class BarraAttribution(BrinsonAttribution):
    def __init__(self, benchmark = '000300'):
        super().__init__(benchmark)
        self.__barra_factors = ['size','beta','momentum','residual_volatility','non_linear_size','book_to_price_ratio','liquidity','earnings_yield','growth','leverage']
        self.__barra_display = ['size','beta','mom','resvol','nonlin','bp','liquidity','earnyild','growth','leverage']
    
    
    def init(self, benchmark_weights: pd.DataFrame = None, industry: pd.DataFrame = None,\
            barra_exposure: Union[NdarrayData, dict] = None, barra_return: pd.DataFrame = None):
        self.benchmark_weights = benchmark_weights
        self.industry = industry
        
        if barra_exposure is not None and type(barra_exposure) is NdarrayData:
            barra_exposure = barra_exposure.to_dataframe()
        self.barra_exposure = barra_exposure
        self.barra_return = barra_return
    
    def run_analysis(self, portfolio_weights):       
        portfolio_barra_exposure = []
        for bf in self.__barra_factors:
            exposure = np.multiply(portfolio_weights, self.barra_exposure['barra_%s'%bf]).astype(float)
            exposure = jit_row_sum(exposure.values)
            exposure = pd.Series(exposure, index=portfolio_weights.index, name=bf)
            portfolio_barra_exposure.append(exposure)
        portfolio_barra_exposure = pd.concat(portfolio_barra_exposure, axis=1) # 因子暴露，索引为日期，列为各个风格因子
        portfolio_barra_exposure.columns = self.__barra_display
        self.result['portfolio_barra_exposure'] = portfolio_barra_exposure
        
        portfolio_barra_return = np.multiply(portfolio_barra_exposure.values, self.barra_return.values)
        portfolio_barra_return = pd.DataFrame(portfolio_barra_return, index = portfolio_barra_exposure.index, columns = self.__barra_display)
        grouper = [pd.Grouper(freq="Y")]
        yearly_portfolio_barra_return = portfolio_barra_return.groupby(grouper).apply(lambda x: (1+x).cumprod().iloc[-1]-1) # 分年度因子收益
        yearly_portfolio_barra_return.index = [str(idx.year) for idx in yearly_portfolio_barra_return.index]
        self.result['portfolio_barra_return'] = portfolio_barra_return
        self.result['yearly_portfolio_barra_return'] = yearly_portfolio_barra_return
        
        # 基准暴露和收益
        
        # 因子主动暴露
        
        # 因子主动收益
        return self.result


class NdarrayDataUtils():
    @classmethod
    def panel_describe(cls, data: NdarrayData):
        dic_data = data.to_dataframe()
        result = []
        for field, df_data in dic_data.items():
            stack_data = df_data.stack(dropna = False)
            stack_data.name = field
            se_describe = stack_data.describe()
            nan_count = stack_data.isna().sum()
            se_describe['nan_count'] = nan_count # 缺失值数量
            se_describe['nan_ratio'] = nan_count / len(stack_data) # 缺失值比例
            result.append(se_describe)
        
        result = pd.concat(result, axis=1)
        return result

    # @classmethod
    # def panel_nan_matrix(cls, data: NdarrayData):
    #     dic_data = data.to_dataframe()
    #     result = []
    #     for field, df_data in dic_data.items():
    #         stack_data = df_data.stack(dropna = False)
    #         stack_data.name = field
    #         result.append(stack_data)
        
    #     result = pd.concat(result, axis=1)
    #     return msno.matrix(result, labels = True)

    # @classmethod
    # def panel_nan_bar(cls, data: NdarrayData):
    #     dic_data = data.to_dataframe()
    #     result = []
    #     for field, df_data in dic_data.items():
    #         stack_data = df_data.stack(dropna = False)
    #         stack_data.name = field
    #         result.append(stack_data)
        
    #     result = pd.concat(result, axis=1)
    #     return msno.bar(result)

    @classmethod
    def panel_drop_duplicates(cls, data: NdarrayData, keep='first'):
        dic_data = data.to_dataframe()
        for field, df_data in dic_data.items():
            df_data = df_data[~df_data.index.duplicated(keep=keep)]
            dic_data[field] = df_data
        return NdarrayData.from_dataframes(dic_data)

    @classmethod
    def panel_fillna(cls, data: NdarrayData, value = None, method: Union[Literal["backfill", "bfill", "pad", "ffill"], lib.NoDefault] = lib.no_default, axis: Literal["index", "columns"] = "index", limit: Union[int, None] = None, downcast: Union[dict, None] = None):
        dic_data = data.to_dataframe()
        for field, df_data in dic_data.items():
            df_data = df_data.fillna(value = value, method = method, axis = axis, inplace = False, limit = limit, downcast = downcast)
            dic_data[field] = df_data
        return NdarrayData.from_dataframes(dic_data) 

    @classmethod
    def panel_replace(cls, data: NdarrayData, to_replace=None, value=lib.no_default, limit: Union[int, None] = None, regex: bool = False, method: Union[Literal["pad", "ffill", "bfill"], lib.NoDefault] = lib.no_default):
        dic_data = data.to_dataframe()
        for field, df_data in dic_data.items():
            df_data = df_data.replace(to_replace = to_replace, value = value, inplace = False, limit = limit, regex = regex, method = method)
            dic_data[field] = df_data
        return NdarrayData.from_dataframes(dic_data) 

    @classmethod
    def panel_train_test_split(cls, data: NdarrayData, test_size: Union[int, float] = None, random_state = None, shuffle = False):
        dic_data = data.to_dataframe()
        index = 0
        dic_train = {}
        dic_test = {}
        idx_train = idx_test = None
        for field, df_data in dic_data.items():
            if index == 0:
                train_data, test_data = train_test_split(df_data, test_size = test_size, random_state = random_state, shuffle = shuffle)
                idx_train = train_data.index
                idx_test = test_data.index
            else:
                train_data = df_data.loc[idx_train]
                test_data = df_data.loc[idx_test]
                
            dic_train[field] = train_data
            dic_test[field] = test_data
            
        return NdarrayData.from_dataframes(dic_train), NdarrayData.from_dataframes(dic_test)
    
    @classmethod
    def panel_concat_nonstock(cls, data: NdarrayData):
        dic_data = data.to_dataframe()
        lst_data = []
        for field, field_data in dic_data.items():
            field_data.columns = [field]
            lst_data.append(field_data)
        return pd.concat(lst_data, axis=1)   