import pickle, time
import numpy as np
from transmatrix import SignalStrategy

from evaluator_helpers.transformer import FactorWinsorizeTransformer, FactorScaleTransformer, FactorFillNaTransformer, FactorNeutralizeTransformer, NdarrayDataUtils


class Model2Signal(SignalStrategy):
    
    def init(self):
        self.subscribe_data(
            'factors', ['private_db','factor_table', self.codes, '*', 0]
        )
        self.subscribe_data(
            'ind_cap', ['*','critic_data',self.codes,'ind,circulating_market_cap', 10]
        )
        self.add_clock(with_data = 'factors') # 支持定时，定频，跟随数据，自定义回调
        with open('../2.信号生成与评价/model.pkl','rb') as f: self.model = pickle.load(f)
        with open('../data/factor_columns.pkl','rb') as f: self.factor_columns = pickle.load(f)
        
    def pre_transform(self):
        # 数据清洗
        self.ind_cap = NdarrayDataUtils.panel_fillna(self.ind_cap, method="ffill")    
    
    def on_clock(self):       
        x = self.factors.get_fields(self.factor_columns)
        x = np.array(x).transpose()
        
        y_pred = self.model.predict(x)
        self.update_signal(y_pred)
    
    # 因子预处理
    def post_transform(self):
        t0 = time.time()
        signal = self.signal.to_dataframe()
        self.set_signal(signal)
        # 去极值
        win_transformer = FactorWinsorizeTransformer(multiplier = 5, win_method = 'median_ad')
        win_transformer = win_transformer.fit(self.signal)
        self.set_signal(win_transformer.transform(self.signal))
        t1 = time.time()
        print("因子去极值 {:.4f}秒".format(t1 - t0))
        # 缺失值填充
        fillna_transformer = FactorFillNaTransformer(fill_method = 'market_median')
        fillna_transformer = fillna_transformer.fit(self.signal)
        self.set_signal(fillna_transformer.transform(self.signal))
        t2 = time.time()
        print("因子缺失值填充 {:.4f}秒".format(t2 - t1))
        # 中性化
        neu_transformer = FactorNeutralizeTransformer()
        self.set_signal(neu_transformer.fit_transform(self.ind_cap, self.signal))
        t3 = time.time()
        print("因子正交化 {:.4f}秒".format(t3 - t2))
        # 标准化
        scale_transformer = FactorScaleTransformer()
        scale_transformer = scale_transformer.fit(self.signal)
        self.set_signal(scale_transformer.transform(self.signal))
        t4 = time.time()
        print("因子标准化 {:.4f}秒".format(t4 - t3))