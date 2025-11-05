import os, sys, time
from pathlib import Path
sys.path.append(str(Path(__file__).parents[2]))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from multiprocessing.dummy import Pool as ThreadPool

from projects.evaluator_tools.evaluator_helper import jit_ic, jit_row_sum, vec_ret_ser, collating_monthly_data
from evaluator_helpers.transformer import assemble_section_x, BarraAttribution, BrinsonAttribution

class ResearchHelpers():
    @classmethod
    def run_analysis(cls, evaluator, ana_type):
        if ana_type == 'ic':
            return ResearchHelpers.ic_analysis(evaluator.critic_data, evaluator)
        elif ana_type == 'regression':
            return ResearchHelpers.regression_analysis(evaluator.critic_data, evaluator)
        elif ana_type == 'return':
            return ResearchHelpers.return_analysis(evaluator.critic_data, evaluator)
        elif ana_type == 'decay':
            return ResearchHelpers.decay_analysis(evaluator.critic_data, evaluator)
        elif ana_type == 'attribution':
            return ResearchHelpers.attribution_analysis(evaluator.critic_data, evaluator)
    
    @classmethod
    def ic_analysis(cls, critic_data, evaluator):
        t0 = time.time()
        factor_data = critic_data['signal']
        rank_factor_data = critic_data['rank_factor_data']
        ret_1d = critic_data['ret1d_vwap']
        rank_ret_1d = critic_data['rank_ret1d_vwap']
        perf = {}
        # IC统计量
        ic_ser = jit_ic(factor_data.values, ret_1d.values)
        ic_ser = pd.Series(ic_ser, index = factor_data.index)
        rank_ic_ser = jit_ic(rank_factor_data.values, rank_ret_1d.values)
        rank_ic_ser = pd.Series(rank_ic_ser, index = factor_data.index)
        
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
        perf['ic_stats'] = ic_stats
        
        # ic和mean 20
        ma_rank_ic_ser = rank_ic_ser.rolling(window=20).mean()
        perf['rank_ic_ser'] = rank_ic_ser
        perf['ma_rank_ic_ser'] = ma_rank_ic_ser
                
        # ic_cumsum
        ic_cumsum = pd.concat([ic_ser.cumsum(), rank_ic_ser.cumsum()], axis = 1)
        ic_cumsum.columns = ['ic', 'rankIC']
        perf['ic_cumsum'] = ic_cumsum
        
        grouper=[pd.Grouper(freq="M")]
        monthly_rank_ic_mean = rank_ic_ser.groupby(grouper).apply(lambda x: x.mean()) # 分月度rank ic均值
        perf['monthly_rank_ic_mean'] = collating_monthly_data(monthly_rank_ic_mean)
        
        t1 = time.time()
        print("IC/IR分析 {:.4f}秒".format(t1 - t0))
        return perf

    @classmethod
    def regression_analysis(cls, critic_data, evaluator):
        # 自变量: 因子，对数市值和行业
        # 因变量：return1d_close
        t0 = time.time()
        ret1d_close = critic_data['ret1d_close']
        mkt_cap = critic_data['circulating_market_cap']
        ind_data = critic_data['ind']
        factor_data = critic_data['signal']
        
        perf = {}
        y = ret1d_close.astype(float)
        dic_df_x = {}        
        dic_df_x['cap'] = mkt_cap.astype(float)
        # dic_df_x['ind'] = ind_data
        dic_df_x['factor'] = factor_data
        
        lst_args = []
        for date_index in y.index:
            section_x = assemble_section_x(dic_df_x, date_index, ind_field = None, cap_field='cap')
            section_x.dropna(inplace=True)
            section_y = y.loc[date_index]
            section_y.dropna(inplace=True)
            inter_idx = section_x.index.intersection(section_y.index)
            section_x = section_x.loc[inter_idx]
            section_y = section_y.loc[inter_idx]
            lst_args.append((section_x, section_y, None))
            
        pool = ThreadPool()
        stats = pool.starmap(regression_section, lst_args) # (因子收益率, t_value)
        pool.close();pool.join()
        
        evaluator.lst_args = lst_args
        # reg_result = pd.DataFrame(dict(zip(y.index.tolist(), stats)), index = ['return', 't_value']).T
        reg_result = pd.DataFrame(dict(zip(y.index.tolist(), stats)), index = ['return']).T
    
        perf['reg_result'] = reg_result
        
        # 累积收益率
        se_accum_ret = (reg_result['return']+1).cumprod() # 计算因子累积收益率
        perf['factor_reg_accum_ret'] = se_accum_ret
        t1 = time.time()
        print("回归分析 {:.4f}秒".format(t1 - t0))
        return perf 

    @classmethod
    def return_analysis(cls, critic_data, evaluator):
        t0 = time.time()
        rank_factor_data = critic_data['rank_factor_data']
        ret_1d = critic_data['ret1d_vwap']
        benchmark_close = evaluator.benchmark_data['close']
        quantile_weights = evaluator.quantile_weights
        
        perf = {}
        quantile_return_df = pd.DataFrame()
        for k,v in quantile_weights.items():
            ret_ser = vec_ret_ser(v, ret_1d)
            quantile_return_df = pd.concat([quantile_return_df, pd.Series(ret_ser, name = k)], axis = 1)
        quantile_return_df.index = rank_factor_data.index 
        
        perf['quantile_net_value'] = (quantile_return_df+1).cumprod()
        
        quantile_mean_return = quantile_return_df.mean()
        quantile_mean_return.name = 'quantile_mean_return'
        perf['quantile_mean_return'] = quantile_mean_return
        
        benchmark_return = benchmark_close.shift(-1) / benchmark_close - 1  # 指数每日收益率
        benchmark_return = benchmark_return.dropna()
        
        top_quantile_return = quantile_return_df[10].reindex(benchmark_return.index)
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
        perf['top_excess_return'] = top_excess_return
        grouper=[pd.Grouper(freq="M")]
        monthly_excess_return = top_excess_return.groupby(grouper).apply(lambda x: (1+x).cumprod().iloc[-1]-1) # 分月度超额
        perf['monthly_excess_return'] = collating_monthly_data(monthly_excess_return)
        
        yearly_top_excess_return = pd.concat([top_excess_return, df_year_id], axis=1)
        yearly_top_excess_return = yearly_top_excess_return.pivot(index = 'id', columns = 'year', values = 'top_excess_return')
        yearly_top_excess_net = (yearly_top_excess_return+1).cumprod()
        yearly_top_excess_net.columns = [str(int(c)) for c in yearly_top_excess_net.columns]
        perf['yearly_top_excess_net'] = yearly_top_excess_net
        t1 = time.time()
        print("分层分析 {:.4f}秒".format(t1 - t0))
        return perf

    @classmethod
    def decay_analysis(cls, critic_data, evaluator): 
        t0 = time.time()
        ret_1d = critic_data['ret1d_vwap']
        factor_data = critic_data['signal']
        quantile_weights = evaluator.quantile_weights
         
        perf = {}
        lst_ic_lag = []
        ret_1d_temp = ret_1d
        for shift_i in range(1, 6):
            ret_1d_lag = ret_1d_temp.shift(-shift_i+1)
            ret_1d_lag[np.isnan(factor_data)] = np.NaN
            ic_nd = jit_ic(factor_data.values, ret_1d_lag.values)
            lst_ic_lag.append(np.nanmean(ic_nd))
        se_ic_lag = pd.Series(lst_ic_lag, index=range(5))
        perf['se_ic_lag'] = se_ic_lag
        
        # 买入信号重合度
        top_weights = quantile_weights[10] # top组
        bottom_weights = quantile_weights[1] # bottom组
        df_overlap = pd.DataFrame()
        for shift_i in range(1, 11):
            top_overlap = calc_overlap(top_weights, shift_i)
            bottom_overlap = calc_overlap(bottom_weights, shift_i)
            df_overlap.loc[shift_i, 'Top'] = top_overlap
            df_overlap.loc[shift_i, 'Bottom'] = bottom_overlap
        perf['buy_overlap'] = df_overlap
        t1 = time.time()
        print("信号分析 {:.4f}秒".format(t1 - t0))
        return perf

    @classmethod
    def attribution_analysis(cls, critic_data, evaluator):
        t0 = time.time()
        barra_fields = 'barra_size,barra_beta,barra_momentum,barra_residual_volatility,barra_non_linear_size,barra_book_to_price_ratio,barra_liquidity,barra_earnings_yield,barra_growth,barra_leverage'
        barra_exposure = dict([(key, critic_data[key]) for key in  barra_fields.split(',')] )
        
        benchmark_code = evaluator.benchmark_code
        ind_data = critic_data['ind']
        barra_factor_return_data = evaluator.barra_factor_return_data
        quantile_weights = evaluator.quantile_weights
        
        perf = {}
        # Barra归因
        attribution = BarraAttribution(benchmark=benchmark_code)
        attribution.init(benchmark_weights = None, industry = ind_data, barra_exposure = barra_exposure, barra_return = barra_factor_return_data)
        
        # Brinson归因
        # bench_ret = evaluator.benchmark_data['close'].shift(-1) / evaluator.benchmark_data['close'] - 1  # 指数每日收益率
        # bench_ret.fillna(0, inplace=True) # TODO: 待解决
        # attribution = BrinsonAttribution(benchmark=benchmark_code)
        # attribution.init(benchmark_weights = critic_data['hs300'], industry = ind_data, bench_ret = bench_ret, stocks_ret = critic_data['ret1d_vwap'])
        
        analysis_result = attribution.run_analysis(quantile_weights[10])
        perf['attribution_result'] = analysis_result
        t1 = time.time()
        print("归因分析 {:.4f}秒".format(t1 - t0))
        return perf
    
# 计算买入信号重合度
def calc_overlap(quantile_weights, shift_i):
    quantile_weights_lag = quantile_weights.shift(-shift_i).dropna()
    quantile_weights_temp = quantile_weights.reindex(quantile_weights_lag.index)
    turn_over = np.abs(quantile_weights_lag-quantile_weights_temp)
    turn_over = jit_row_sum(turn_over.values)
    turn_over = pd.Series(turn_over, index=quantile_weights_lag.index, dtype = 'float32')
    turn_over = np.nanmean(turn_over / 2) 
    overlap = 1 - turn_over    
    return overlap    

def regression_section(section_x, section_y, weights):
    # wls = sm.WLS(section_y, section_x, weights=weights)
    # output = wls.fit()
    
    section_x = np.mat(section_x)
    section_y = np.mat(section_y.values.reshape(-1,1))
    xTx = section_x.T * section_x
    theta = xTx.I*(section_x.T*section_y)

    del section_x, section_y
    # return output.params['factor'], output.tvalues['factor']
    return theta[-1, 0]
    
class PlotHelpers():
    @classmethod
    def ic_plot(cls, analyzer):
        pd.set_option('expand_frame_repr', False)
        if analyzer.backend=='tqclient': analyzer.plot(analyzer.perf['ic_stats'], kind='table')
        analyzer.plot(analyzer.perf['rank_ic_ser'], title = 'Rank IC', name='rank_ic')
        analyzer.plot(analyzer.perf['ma_rank_ic_ser'], title = '20期移动平均Rank IC', name='ma_rank_ic')
        analyzer.plot(analyzer.perf['ic_cumsum'], title = 'IC累加值')
        analyzer.plot(analyzer.perf['monthly_rank_ic_mean'], title='月度Rank IC', kind='heatmap')
            
    @classmethod
    def reg_plot(cls, analyzer):
        se_return = 100*analyzer.perf['reg_result']['return']
        analyzer.plot(se_return, title = '因子收益', name='factor_return (%)')
        analyzer.plot(se_return.rolling(window=21).mean(), title = '21期移动平均因子收益', name='ma_factor_return (%)')
        analyzer.plot(analyzer.perf['factor_reg_accum_ret'], title = '因子累计收益', name='factor_accum_return')
            
    @classmethod
    def return_plot(cls, analyzer):
        analyzer.plot(analyzer.perf['quantile_mean_return'], kind = 'bar', title = '分层回测平均收益率', name='return')
        analyzer.plot(analyzer.perf['quantile_net_value'], title = '分层回测净值')
        analyzer.plot(analyzer.perf['top_excess_return'], title = '分层回测Top组超额收益', name='excess_return')
        analyzer.plot(analyzer.perf['top_excess_return'].rolling(window=21).mean(), title = '分层回测Top组21期移动平均超额收益', name='ma_excess_return')
        analyzer.plot(analyzer.perf['monthly_excess_return'], title='月度超额收益', kind='heatmap')
        analyzer.plot(analyzer.perf['yearly_top_excess_net'], title = '分层回测Top组分年度超额收益净值')
            
    @classmethod
    def signal_plot(cls, analyzer):
        analyzer.plot(analyzer.perf['se_ic_lag'], kind = 'bar', title = 'IC衰减', name='IC')
        analyzer.plot(analyzer.perf['buy_overlap'], kind = 'bar', title = 'Overlap Analysis')
            
    @classmethod  
    def attribution_plot(cls, analyzer):
        attribution_result = analyzer.perf['attribution_result']
        analyzer.plot(attribution_result['portfolio_barra_exposure'], title = '分层回测Top组Barra因子暴露')
        analyzer.plot(attribution_result['portfolio_barra_exposure'].mean(), title = '分层回测Top组Barra因子暴露均值', kind='bar', showlegend=False)
        analyzer.plot((attribution_result['portfolio_barra_return']+1).cumprod(), title = '分层回测Top组Barra因子收益')
        analyzer.plot(attribution_result['yearly_portfolio_barra_return'].T, kind='bar', title = '分层回测Top组年度Barra因子收益')
