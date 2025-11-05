import os, sys, time
from datetime import datetime
from pathlib import Path
sys.path.append(str(Path(__file__).parents[0]))

import pandas as pd
import numpy as np
from itertools import product
from multiprocessing.dummy import Pool as ThreadPool
from evaluator_helpers.alpha_research_helpers import ResearchHelpers, PlotHelpers
from transmatrix.evaluator.signal import SignalEvaluator
from evaluator_helpers.evaluator_tools.evaluator_helper import panel_concat_nonstock
from evaluator_helpers.evaluator_tools.signal2weights import vec_quantile_custom_weights

class Evaluator(SignalEvaluator):
    
    def init(self):
        # 订阅评价所需数据
        self.subscribe_data(
            'critic_data', ['*','critic_data',self.codes,'ret1d_vwap,ret1d_close,ind,circulating_market_cap', 10]
        )
        barra_flds = 'barra_size,barra_beta,barra_momentum,barra_residual_volatility,barra_non_linear_size,barra_book_to_price_ratio,barra_liquidity,barra_earnings_yield,barra_growth,barra_leverage'
        self.subscribe_data(
            'barra_factor_exposure', ['*','barra_factor_exposure', self.codes, barra_flds, 10]
        )
        self.subscribe_data(
            'benchmark', ['*','stock_index', '000300.SH', 'close', 10]
        )
        self.subscribe_data(
            'barra_factor_return', ['*','barra_factor_return', 'all', barra_flds, 10]
        )
        self.benchmark_code = '000300.SH'
    
    def regist(self):
        pass
    
    def critic(self):
        critic_data = self.critic_data.to_dataframe()
        critic_data.update(self.barra_factor_exposure.to_dataframe())
        critic_data.update({'signal': self.strategy.signal})
        
        self.benchmark_data = panel_concat_nonstock(self.benchmark) # 基准数据
        self.barra_factor_return_data =  panel_concat_nonstock(self.barra_factor_return) # barras因子收益率数据

        self.perf = {}
        self.critic_data = critic_data # 
        for field in ['circulating_market_cap', 'ind']:
            self.critic_data[field].fillna(method='ffill', inplace=True)
        
        self.critic_data['ret1d_vwap'] = self.critic_data['ret1d_vwap'].astype(float)
        self.critic_data['signal'] = self.critic_data['signal'].astype(float)
        self.critic_data['ret1d_vwap'][np.isnan(self.critic_data['signal'])] = np.NaN
        self.critic_data['rank_factor_data'] = self.critic_data['signal'].rank(axis=1, na_option='keep') # 因子横截面排序 
        
        self.critic_data['rank_ret1d_vwap'] = self.critic_data['ret1d_vwap'].rank(axis=1, na_option='keep') # 收益横截面排序   
        self.quantile_weights = vec_quantile_custom_weights(self.critic_data['rank_factor_data'], None, bins=10, ascending=True, universe=None, data_ranked = True) # key为分组，value为权重
        
        lst_args = list(product([self], ['ic', 'return', 'regression', 'decay', 'attribution']))
        pool = ThreadPool(5)
        lst_perf = pool.starmap(ResearchHelpers.run_analysis, lst_args) # 作因子评价
        pool.close();pool.join()
        [self.perf.update(perf) for perf in lst_perf]
    
    def show(self):
        pass
    
    # IC分析
    def ic_analysis(self):
        PlotHelpers.ic_plot(self)
    
    # 回归分析
    def regression_analysis(self):
        PlotHelpers.reg_plot(self)
     
    # 收益分析
    def return_analysis(self):
        PlotHelpers.return_plot(self)
         
    # 信号分析
    def decay_analysis(self):
        PlotHelpers.signal_plot(self)
          
    # 归因分析
    def attribution_analysis(self):
        PlotHelpers.attribution_plot(self)
        
