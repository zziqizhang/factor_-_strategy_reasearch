import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os, sys
from datetime import datetime, timedelta
from pathlib import Path
sys.path.append(str(Path(__file__).parents[0]))

from transmatrix.setting import DEFALUT_DB_NAME
from transmatrix.evaluator.signal import SignalEvaluator
from evaluator_helper import *
from plot_utils import *
from transmatrix.matrix import SignalMatrix 

board_config = {
    'category': ['pv', 'hf', 'gp', 'fundmental', 'consensus', 'news', 'alternative', 'other'], # 因子类别
    'author': 'xwq', # 作者
    'factor_name': 'reverseSignal', # 因子名称
    'universe': '沪深300', # 股票池
    'benchmark': '中证500', # 基准
    'span': ['20190101', '20211230'], # 回测范围
    'portfolio':'ls20p', # 组合构建 top10p, ls10p, top20p, ls20p
    'weighting': 'mkt_cap', # 组合权重 equal, mkt_cap, mkt_cap_float
    'trade': 'close2close', # 成交模式 close2close, open2open, vwap2vwap
    'fees': {'buy_cost_ratio': 0, 'sell_cost_ratio': 0, 'slippage': 0}, # 手续费 [0.001, 0.001]
    'filter': {'skip_paused': True, 'skip_st': True, 'skip_limit': True, 'skip_new': False} # 其他 'skip_paused', 'skip_limit', 'skip_st', 'skip_cixin'
}

# 因子看板类
class FactorBoard(SignalEvaluator):
    def __init__(self, config, matrix: SignalMatrix):
        super().__init__(config, matrix)
        
        # TODO: 先确认universe
        # # 先从critic_data查universe字段，动态拼list
        
        # # 未挂载订阅critic_data
        # if self.subscribe is None:
        #     self.subscribe = {}
        # if 'critic_data' not in self.subscribe:
        #     self.subscribe.update({'critic_data': [DEFALUT_DB_NAME, 'critic_data', self.matrix.codes, '*', 10]})
            
        # if 'barra_factor_exposure' not in self.subscribe: # 风格因子暴露表
        #     self.barra_fields = 'barra_size,barra_beta,barra_momentum,barra_residual_volatility,barra_non_linear_size,barra_book_to_price_ratio,barra_liquidity,barra_earnings_yield,barra_growth,barra_leverage'
        #     self.subscribe.update({'barra_factor_exposure': [DEFALUT_DB_NAME, 'barra_factor_exposure', self.matrix.codes, self.barra_fields, 10]})
        
    def critic(self, critic_data):
        critic_data = self.critic_data.to_dataframe()
        critic_data.update(self.barra_factor_exposure.to_dataframe())
        critic_data.update({'signal': self.strategy.signal})
        benchmark = panel_concat_nonstock(self.benchmark)
        barra_factor_return =  panel_concat_nonstock(self.barra_factor_return)
        
        self.perf = evaluate_factor_default(critic_data['signal'], critic_data, benchmark, barra_factor_return, evaluator = self)
    
    def show(self):
        report_path = os.path.join(Path(self.matrix.config_source).parent.absolute(), 'report')
        print(f'saving report to {report_path}')
        now = datetime.now()
        plt.rcParams['axes.unicode_minus'] = False
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']        
        
        n = 14
        fig, axs = plt.subplots(n,1, figsize = (12, 8*n))
        
        self.perf['cover_count'].plot(title = 'Stock Count with Factor', ax = axs[0])
        self.perf['portfolio_excess_return'].plot(title = 'Excess Return', ax = axs[1])
        self.perf['ma_portfolio_excess_return'].plot(title = 'Avg 20 Period', ax = axs[2])        
        self.perf['rank_ic_ser'].plot(title = 'Rank IC', ax = axs[3])
        self.perf['ma_rank_ic_ser'].plot(title = 'Avg 20 Period', ax = axs[4])
        
        if not os.path.exists(report_path): os.mkdir(report_path)
        example_string = self.perf['ic_stats'].to_string()
        with open(os.path.join(report_path, 'evaluator_full_ic_stats.txt'),'w') as f:
            f.write(example_string) 
        
        self.perf['ic_cumsum'].plot(title = 'IC_cumsum', ax = axs[5])
        
        plot_heatmap_monthly(self.perf['monthly_rank_ic_mean'], title='Rank IC by Month', ax=axs[6])
        plot_heatmap_monthly(self.perf['monthly_excess_return'], title='Excess Return by Month', ax=axs[7])
        plot_heatmap_yearly(self.perf['ind_ic_yearly_mean'], title='Ind IC by Year', ax=axs[8])
        
        self.perf['se_ic_lag'].plot(title = 'IC Decay', ax = axs[9])
        self.perf['yearly_top_excess_net'].plot(title = 'Top Yearly Excess Return', ax = axs[10])
        axs[10].set(ylabel='', xlabel='')
        
        self.perf['yearly_portfolio_barra_return'].plot(kind='bar', title = 'Attribution', ax = axs[11])
        self.perf['barra_corr_daily'].plot(kind = 'box', showfliers=False, title = 'Style Correlation Distribution', ax = axs[12])
        self.perf['barra_corr_daily'].rolling(window = 20, min_periods = 20).mean().plot(title = 'Style Correlation Avg 20 Period', ax = axs[13])
        
        fig.savefig(os.path.join(report_path,f'report_{now}.png'), bbox_inches = 'tight')
        if not self.matrix.in_batch_mode:
            plt.show()
        else:
            plt.close()   
   
    
    def show2(self):
        report_path = os.path.join(Path(self.matrix.config_source).parent.absolute(), 'report')
        print(f'saving report to {report_path}')
        now = datetime.now()
        plt.rcParams['axes.unicode_minus'] = False
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']        
        
        n = 17
        fig, axs = plt.subplots(n,1, figsize = (12, 8*n))
        
        self.perf['quantile_net_value'].plot(title = 'Quantile Return', ax = axs[0])
        self.perf['quantile_excess_net_value'].plot(title = 'Excess Quantile Return', ax = axs[1])
        self.perf['quantile_mean_return'].plot(kind = 'bar', title = 'Quantile Daily Return', ax = axs[2])
        self.perf['portfolio_return'].plot(kind = 'hist', bins = 100, title = 'Portfolio Daily Return', ax = axs[3])
        
        self.perf['portfolio_excess_return'].plot(title = 'Portfolio Excess Return', ax = axs[4])
        self.perf['yearly_top_excess_net'].plot(title = 'Top Yearly Excess Return', ax = axs[5])
        plot_heatmap_monthly(self.perf['monthly_portfolio_excess_return'], title='Portfolio Excess Return by Month', ax=axs[6])
        
        
        self.perf['rank_ic_df'].plot(title = 'Rank IC 1D', ax = axs[7])
        self.perf['rank_ic_3d_df'].plot(title = 'Rank IC 3D', ax = axs[8])
        self.perf['rank_ic_5d_df'].plot(title = 'Rank IC 5D', ax = axs[9])
        self.perf['ic_cumsum'].plot(title = 'IC_cumsum', ax = axs[10])
        plot_heatmap_monthly(self.perf['monthly_rank_ic_mean'], title='Rank IC by Month', ax=axs[11])
        plot_heatmap_yearly(self.perf['ind_ic_yearly_mean'], title='Ind IC by Year', ax=axs[12])
        self.perf['se_ic_lag'].plot(title = 'IC Decay', ax = axs[13])
        self.perf['top_bottom_ic_lag'].plot(kind='bar', title = 'Quantile IC Decay', ax=axs[14])
        
        self.perf['top_bottom_turn_over'].plot(title = 'Turnover', ax=axs[15])
        self.perf['cover_count'].plot(title = 'Coverage', ax = axs[16])
    
        fig.savefig(os.path.join(report_path,f'report_{now}.png'), bbox_inches = 'tight')
        if not self.matrix.in_batch_mode:
            plt.show()
        else:
            plt.close()           