import sys
from pathlib import Path
path = str(Path(__file__).parent.absolute())
sys.path.append(path)

from transmatrix import Evaluator
from transmatrix.data_api import NdarrayData

from typing import Literal, Union, Dict
import pandas as pd
import numpy as np


class TestEval(Evaluator):
    
    def init(self):
        self.subscribe_data(
            'benchmark', ['*', 'stock_index', '000300.SH', 'close', 10]
        )
        self.subscribe_data(
            'critic_data', ['*','critic_data',self.codes,'ret1d_vwap,ret1d_close,ind,circulating_market_cap', 10]
        )
        barra_flds = 'barra_size,barra_beta,barra_momentum,barra_residual_volatility,barra_non_linear_size,barra_book_to_price_ratio,barra_liquidity,barra_earnings_yield,barra_growth,barra_leverage'
        self.subscribe_data(
            'barra_factor_exposure', ['*','barra_factor_exposure', self.codes, barra_flds, 10]
        )
        self.subscribe_data(
            'barra_factor_return', ['*','barra_factor_return', 'all', barra_flds, 10]
        )
        self.benchmark_code = '000300.SH'

    def critic(self):
        # 准备Barra分析数据 --校准评价数据的时间戳
        self.weights = self.strategy.weights_df
        
        critic_data = self.critic_data.to_dataframe()
        critic_data.update(self.barra_factor_exposure.to_dataframe())
        
        self.benchmark_data = panel_concat_nonstock(self.benchmark) 
        self.benchmark_data = forward_calibrate(self.benchmark_data, self.weights.index)
        self.barra_factor_return_data =  panel_concat_nonstock(self.barra_factor_return) # barra因子收益率数据
        self.barra_factor_return_data = forward_calibrate(self.barra_factor_return_data, self.weights.index)

        self.critic_data = critic_data
        for field in ['circulating_market_cap', 'ind']:
            self.critic_data[field].fillna(method='ffill', inplace=True)
        self.critic_data = forward_calibrate(self.critic_data, self.weights.index)
        
        # -----Barra归因分析-----
        self.attribution_results = attribution_analysis(self.critic_data, self)
        
        
        # 准备收益分析数据
        ini_cash = self.strategy.account.ini_cash
        daily_stats = self.get_daily_stats()
        pnl = self.get_pnl()
        
        dt_index = daily_stats.index.get_level_values('datetime').unique().sort_values()
        dt_index = pd.to_datetime(dt_index).date
        perf = pd.DataFrame(index=dt_index)
        
        # -----收益分析-----
        # 策略收益
        perf['每日损益'] = pnl
        stra_netvalue = (perf['每日损益'].cumsum() + ini_cash) / ini_cash
        perf['策略净值'] = stra_netvalue
        perf['策略收益率'] = (stra_netvalue / stra_netvalue.shift(1) - 1).fillna(0)
        perf['策略累计收益率'] = (1 + perf['策略收益率']).cumprod() - 1

        # benchmark收益
        bench = self.benchmark.to_dataframe()['close']
        bench.index = pd.to_datetime(bench.index).date
        bench = bench.loc[perf.index]
        bench_netvalue = bench / bench.iloc[0]
        perf['基准净值'] = bench_netvalue
        bench_return = (bench / bench.shift(1) - 1).fillna(0)
        perf['基准收益率'] = bench_return
        perf['基准累计收益率'] = (1 + perf['基准收益率']).cumprod() - 1
        
        # 超额收益
        perf['超额收益率'] = perf['策略收益率'] - perf['基准收益率']
        perf['累计超额收益率'] = perf['策略累计收益率'] - perf['基准累计收益率']
        
        self.perf = perf
          
    
    def show(self):
        perf = self.perf
        # 作图
        self.plot(perf[['策略净值','基准净值']], kind='line', title='策略和基准净值')
        self.plot(perf[['策略收益率','基准收益率','超额收益率']], kind='line', title='策略和基准收益率')
        self.plot(perf[['策略累计收益率','基准累计收益率','累计超额收益率']], kind='line', title='策略和基准累计收益率', areacol=0)
        self.plot(perf[['每日损益']], kind='line', title='每日损益', name='损益')
        # Barra归因可视化
        self.plot(self.attribution_results['portfolio_barra_exposure'], title = 'Barra因子暴露')
        self.plot(self.attribution_results['portfolio_barra_exposure'].mean(), title = 'Barra因子暴露均值', kind='bar', showlegend=False)
        self.plot((self.attribution_results['portfolio_barra_return']+1).cumprod(), title = 'Barra因子收益')
        self.plot(self.attribution_results['yearly_portfolio_barra_return'].T, kind='bar', title = '年度Barra因子收益')

    
    def regist(self):
        '''
        上传到策略库 (需要给self.kpis赋值)
        字段:
            回测时间区间: str
            年化收益: float
            波动率: float
            Beta: float
            基准: str
            基准年化收益: float
            Alpha: float
            夏普率: float
            索提诺比率: float
            最大回撤: float
            最大回撤时间区间: str
        '''
        perf = self.perf
        
        dates = perf.index.astype(str)
        kpis = {}
        kpis['回测时间区间'] = f"{dates[0]} ~ {dates[-1]}"
        kpis['年化收益'] = perf['策略收益率'].mean() * 250
        kpis['波动率'] = perf['策略收益率'].std() * np.sqrt(250)
        kpis['Beta'] = np.cov(perf['策略收益率'],perf['基准收益率'])[0,1] / np.var(perf['基准收益率'])
        kpis['基准'] = self.benchmark_code
        kpis['基准年化收益'] = perf['基准收益率'].mean() * 250
        kpis['Alpha'] = kpis['年化收益'] - kpis['Beta'] * kpis['基准年化收益']
        kpis['夏普率'] = kpis['年化收益'] / kpis['波动率']
        stratret = perf['策略收益率'].to_numpy()
        std_d = np.std(stratret[stratret<0]) * np.sqrt(250)
        kpis['索提诺比率'] = kpis['年化收益'] / std_d
        
        drawdrown = (perf['策略净值'].cummax() - perf['策略净值']) / perf['策略净值'].cummax()
        kpis['最大回撤'] = drawdrown.max()
        
        mask = perf['策略净值'].cummax() > perf['策略净值'].cummax().shift(1).fillna(-np.inf)
        dd_span = pd.Series(np.nan, index=mask.index)
        dd_span[mask.values] = mask.index[mask.values]
        dd_span.ffill(inplace=True)
        loc = drawdrown.argmax()
        d0,d1 = dd_span.iloc[loc],drawdrown.index[loc]
        kpis['最大回撤时间区间'] = f"{d0} ~ {d1}"
        
        self.kpis = kpis



# ------------------------- 以下为Barra归因分析工具 -------------------------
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

class BarraAttribution:
    def __init__(self, benchmark = '000300'):
        self.benchmark = benchmark
        self.result = {}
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
            exposure = np.multiply(portfolio_weights, self.barra_exposure[f'barra_{bf}']).astype(float)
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

        return self.result    
        
def attribution_analysis(critic_data, evaluator):
    barra_fields = 'barra_size,barra_beta,barra_momentum,barra_residual_volatility,barra_non_linear_size,barra_book_to_price_ratio,barra_liquidity,barra_earnings_yield,barra_growth,barra_leverage'
    barra_exposure = dict([(key, critic_data[key]) for key in barra_fields.split(',')] )
    
    benchmark_code = evaluator.benchmark_code
    ind_data = critic_data['ind']
    barra_factor_return_data = evaluator.barra_factor_return_data
    print(type(barra_factor_return_data))
    weights = evaluator.weights
    
    # Barra归因
    attribution = BarraAttribution(benchmark=benchmark_code)
    attribution.init(benchmark_weights = None, industry = ind_data, barra_exposure = barra_exposure, barra_return = barra_factor_return_data)
    
    analysis_result = attribution.run_analysis(weights)
    return analysis_result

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
        data1 = {'data': data}
    elif isinstance(data, NdarrayData):
        data1 = data.to_dataframe()
    else:
        data1 = data.copy()
    
    dic_result = {}
    for field, df_data in data1.items():
        union_index = df_data.index.union(date_index)
        df_data2 = df_data.reindex(union_index)
        df_data2.fillna(method='ffill', inplace=True)
        df_data2 = df_data2.loc[date_index]
        dic_result[field] = df_data2
    
    if type(data) is pd.DataFrame: return dic_result['data']
    elif type(data) is NdarrayData: return NdarrayData.from_dataframes(dic_result)
    else: return dic_result