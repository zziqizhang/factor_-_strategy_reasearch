from transmatrix.strategy import SignalStrategy
from transmatrix.event.engine import BaseGenerator
from transmatrix.data_api import create_data_view, NdarrayData, DataView3d

import numpy as np


class factors(SignalStrategy):

    def init(self):        
        self.subscribe_data(
            'pv', ['*', 'stock_bar_1day', self.codes, 'close,open,volume,turnover,vwap', 100]
        )
        self.subscribe_data(
            'capital', ['*', 'critic_data', self.codes, 'market_cap,turnover_ratio,pb_ratio', 1]
        )
        self.subscribe_data(
            'income', ['demo', 'income', self.codes, 'net_profit', '4Q', 'finance-report']
        )
        self.subscribe_data(
            'balance', ['demo', 'balance', self.codes, 'total_assets', '2Q', 'finance-report']
        )
        
        self.add_clock(with_data='pv')
        self.create_factor_table([f'factor{i}' for i in range(1,11)] + ['y'])

    def pre_transform(self):
        pv = self.pv.to_dataframe()
        # 为了获得因子后一个时间戳的收益率作为模型训练的目标，需要将收盘价向前移动一个时间戳
        y = pv['close'].shift(-2) / pv['close'].shift(-1) - 1
        self.y: DataView3d = create_data_view(
            NdarrayData.from_dataframes({'y':y})
        )
        self.y.align_with(self.pv)
        
        # 生成ret
        retdata = pv['close'] / pv['close'].shift(1) - 1
        self.retdata: DataView3d = create_data_view(
            NdarrayData.from_dataframes({'ret': retdata})
        )
        self.retdata.align_with(self.pv)

    def on_clock(self):
        self.update_factor('y', self.y.get('y'))
        
        # factor1: ret20
        close = self.pv.get_window('close', 20)
        factor1 = close[-1] / close[0] - 1
        factor1 = np.where(np.isinf(factor1.astype(np.float64)), np.nan, factor1)
        self.update_factor('factor1', factor1)

        # factor2: ret60
        close = self.pv.get_window('close', 60)
        factor2 = close[-1] / close[0] - 1
        factor2 = np.where(np.isinf(factor2.astype(np.float64)), np.nan, factor2)
        self.update_factor('factor2', factor2)

        # factor3: std20
        ret = self.retdata.get_window('ret', 20)
        factor3 =  np.nanstd(ret, axis=0)
        factor3 = np.where(np.isinf(factor3.astype(np.float64)), np.nan, factor3)
        self.update_factor('factor3', factor3)
        
        # factor4: turnover20
        turnover_ratio = self.capital.get_window('turnover_ratio', 20)
        factor4 =  np.nanmean(turnover_ratio, axis=0)
        factor4 = np.where(np.isinf(factor4.astype(np.float64)), np.nan, factor4)
        self.update_factor('factor4', factor4)
        
        # factor5: tvstd20        
        turnover = self.pv.get_window('turnover', 20)
        factor5 = np.nanstd(turnover, axis=0)
        factor5 = np.where(np.isinf(factor5.astype(np.float64)), np.nan, factor5)
        self.update_factor('factor5', factor5)
        
        # factor6: maxret20 过去20交易日最大3个日收益率均值
        ret = self.retdata.get_window('ret', 20)
        factor6 = np.nanmean(np.sort(ret, axis=0)[-3:], axis=0)
        factor6 = np.where(np.isinf(factor6.astype(np.float64)), np.nan, factor6)
        self.update_factor('factor6', factor6)
        
        # factor7: bp
        pb = self.capital.get('pb_ratio')
        pb = np.where(pb == 0, np.nan, pb)
        factor7 = 1/pb
        factor7 = np.where(np.isinf(factor7.astype(np.float64)), np.nan, factor7)
        self.update_factor('factor7', factor7)

        # factor8: ep_ttm
        ep = self.income.get_fields([f'net_profit_lag{i}Q' for i in range(0,4)])
        ep = np.nansum(ep, axis=0)
        cap = self.capital.get('market_cap') * 1e8
        factor8 = ep / cap
        factor8 = np.where(np.isinf(factor8.astype(np.float64)), np.nan, factor8)
        self.update_factor('factor8', factor8)
        
        # factor9: roe_qfa
        ep = self.income.get('net_profit_lag0Q')
        assets0,assets1 = self.balance.get_fields(['total_assets_lag0Q', 'total_assets_lag1Q'])
        assets = (assets0 + assets1) / 2
        factor9 = np.divide(ep, assets)
        factor9 = np.where(np.isinf(factor9.astype(np.float64)), np.nan, factor9)
        self.update_factor('factor9', factor9)
        
        # factor10: yoy_profit_qfa 单季度归属母公司股东的净利润增长率
        ep0,ep1 = self.income.get_fields(['net_profit_lag0Q', 'net_profit_lag1Q'])
        factor10 = np.divide(ep0 - ep1, ep1)
        factor10 = np.where(np.isinf(factor10.astype(np.float64)), np.nan, factor10)
        self.update_factor('factor10', factor10)
        
        
        
        
            
