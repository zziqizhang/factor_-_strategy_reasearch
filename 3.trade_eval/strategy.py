import numpy as np
import pandas as pd
from transmatrix import BasketStrategy,Strategy

# 策略逻辑组件
class TestStra(Strategy):
    
    def init(self):
        # 订阅策略所需数据
        self.subscribe_data(
            'factor', ['private_db', 'factor_table', self.codes, 'model2signal', 0]
        )
        
    def on_init(self):
        self.cash = self.ini_cash
        self.weights_df = pd.DataFrame(columns = self.codes)
    
    # 回调执行逻辑：行情更新时, 用前一个bar的因子值计算权重，然后调仓
    def on_market_data_update(self, data):
        cut = 100
        
        # 计算权重
        ## 使用query方法的end_time为当前时间-1min，避免用到当前bar的因子
        signal = self.factor.query(self.time - pd.Timedelta('1min'), 1)['model2signal']
        signal = signal.to_numpy().reshape(-1)
        if len(signal)==0:return
        price = data.get('close').astype(np.float64)
        weights = signal2weights(signal, cut, price)
        self.weights_df.loc[self.time] = weights
        
        # 计算仓位
        pos = [self.account.get_netpos(code) for code in self.codes]
        pos = np.array(pos)
        self.pos = pos
        
        delta = weights2pos(weights, self.account.cash, pos, price, self.account.fee_rate)
        np.nan_to_num(delta, copy = False, nan=0)
        
        # 仓位
        buy_delta = delta.copy()
        mask = buy_delta > 0 
        buy_codes = np.array(self.codes)[mask]
        buy_delta = buy_delta[mask]
    
        sell_delta = delta.copy()
        mask = sell_delta < 0
        sell_codes = np.array(self.codes)[mask]
        sell_delta = np.abs(sell_delta[mask])

        for code, vol in zip(sell_codes, sell_delta):
            assert vol>0
            price = data.get('close', code)
            self.sell(price,vol,'close',code,'stock')
        for code, vol in zip(buy_codes, buy_delta):
            assert vol>0
            price = data.get('close', code)
            self.buy(price,vol,'open',code,'stock')
    
                
                
def signal2weights(signal, cut, price):
    """
    信号 -> 权重
    不可交易的股票权重为0
    所有变量均为shape 为 (num_codes,)的numpy数组
    Args:
        signal 原始信号
        cut 每期持仓股票数
    Returns: (num_codes,）权重
    """
    # 信号排序
    # 去除不可交易的股票
    mask1 = np.isnan(price)
    mask2 = np.isnan(signal)
    result = signal.copy()
    result[mask1 | mask2] = -np.inf
    rank = np.argsort(-result).argsort()
    # 选取top cut
    picktop = (rank < cut)
    result[picktop] = 1
    result[~picktop] = 0
    result[mask1 | mask2] = 0
    return result / result.sum()
    

def weights2pos(weights, cash, pos, price, fee_rate):
    """
    权重 -> 仓位
    Args:
        weights (num_codes,): 权重(不可交易的票权重为0)
        pos (num_codes,): 当前仓位
        price (num_codes,): 成交价格 e.g.未来一段时间的vwap
        volume (num_codes,): 未来一段时间的市场交易量 (请确保不可交易的股票交易量为0)
        max_occ (float): 最大市占率
        tradeable (num_codes,): 是否可交易
    Returns:
        target_pos (num_codes,): 调整后仓位
        delta (num_codes,): 交易量
    """
    pos_value = np.nansum(pos * price)
    nav = pos_value + cash # 当前净值 = 持仓价值 + 现金
    target_nav = nav * (1 - fee_rate)/(1 + fee_rate) * 0.9 if pos_value > 0 else nav / (1 + fee_rate) * 0.9 # 目标净值
    target_pos = target_nav * weights / price
    delta = target_pos - pos
    return delta.astype(float)

