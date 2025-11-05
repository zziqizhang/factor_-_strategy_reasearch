import seaborn as sns
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# 展示月度数据热点图
def plot_heatmap_monthly(monthly_data: pd.DataFrame, title: str, ax: plt.Axes):
    sns.set()
    plt.rcParams['font.sans-serif'] = 'Microsoft YaHei'
    sns.heatmap(monthly_data, ax=ax, vmin=-0.2, vmax=0.2, cmap='vlag', annot=True, fmt='.2f', linewidths=2, linecolor='White', \
        cbar=True, cbar_kws={'ticks':[-0.16,-0.08,0,0.08,0.16]}, xticklabels=True, yticklabels=True)
    # ax.set_xlabel(x_label) #设置横轴标签
    ax.set_title(title)
    ax.set(ylabel='', xlabel='')
    #设置坐标字体方向
    # label_x = ax.get_xticklabels()
    # plt.setp(label_x, rotation=0, horizontalalignment='right') 

# 展示年度数据热点图
def plot_heatmap_yearly(yearly_data: pd.DataFrame, title: str, ax: plt.Axes):
    sns.set()
    plt.rcParams['font.sans-serif'] = 'Microsoft YaHei'
    font = {'size':10, 'color':'#000000'}  #热图以及colorbar的字体
    cbar = {'ticks':[-0.16,-0.08,0,0.08,0.16]}
    sns.heatmap(yearly_data, ax=ax, vmin=-0.2, vmax=0.2, cmap='vlag', annot=True, annot_kws=font, fmt='.3f', \
        linewidths=2, linecolor='White', cbar=True, cbar_kws=cbar, xticklabels=True, yticklabels=True)
    ax.set_title(title)
    ax.set(ylabel='', xlabel='')

def plot_monthly_ic_heatmap(mean_monthly_ic: pd.DataFrame, ax=None, subplot_ncols=3):
    """
    绘制ic或returns的月度热力图
    """

    mean_monthly_ic = mean_monthly_ic.copy()

    num_plots = len(mean_monthly_ic.columns)

    v_spaces = ((num_plots - 1) // 3) + 1

    if ax is None:
        f, ax = plt.subplots(v_spaces, subplot_ncols, figsize=(18, v_spaces * 6))
        ax = ax.flatten() if subplot_ncols > 1 else np.asarray([ax]).flatten()

    new_index_year = []
    new_index_month = []
    for date in mean_monthly_ic.index:
        new_index_year.append(date.year)
        new_index_month.append(date.month)

    mean_monthly_ic.index = pd.MultiIndex.from_arrays(
        [new_index_year, new_index_month],
        names=["year", "month"])

    for a, (colume_name, ic) in zip(ax, mean_monthly_ic.items()):

        sns.heatmap(
            ic.unstack(),
            annot=True,
            alpha=1.0,
            center=0.0,
            annot_kws={"size": 7},
            linewidths=0.01,
            linecolor='white',
            cmap=cm.coolwarm_r,
            cbar=False,
            ax=a)
        a.set(ylabel='', xlabel='')

        a.set_title(colume_name)

    if num_plots < len(ax):
        ax[-1].set_visible(False)

    return ax