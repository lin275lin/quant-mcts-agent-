"""
20 个原始因子的代码、中文名称和 A–F 分组。

原始因子向量按下方字典的顺序输出。MCTS 的搜索参数是六个组系数和偏置。
"""
from __future__ import annotations


# 20 个因子，按分组排列。冒号左边是英文代码，右边是终端显示的中文名称。
# 每个因子的定义见 docs/papers/第x章-(草稿)因子选取与定义.txt §3.4
FACTOR_LABELS = {
    # ---- A 动量与反转（4）----
    "MOM20": "20 日动量",  # F01 = C(t)/C(t-20) - 1
    "MOM60": "60 日动量",  # F02
    "MOM120": "120 日动量",  # F03
    "REV5": "5 日反转",  # F04 = -(C(t)/C(t-5) - 1)

    # ---- B 波动（3）----
    "VOL20": "20 日年化波动率",  # F05
    "VOL60": "60 日年化波动率",  # F06
    "DVOL20": "20 日年化下行波动率",  # F07

    # ---- C 流动性与规模（3）----
    "TURN20": "20 日平均换手率（%）",  # F08
    "AMIHUD20": "20 日非流动性（Amihud）",  # F09
    "SIZE": "总市值的自然对数",  # F10，市值先换成元

    # ---- D 量价形态（3）----
    "INTRA20": "20 日平均日内收益率",  # F11
    "CORR20": "20 日量价相关系数",  # F12
    "VR": "量比（5 日均量 ÷ 20 日均量）",  # F13

    # ---- E 技术指标（2）----
    "RSI14": "14 日相对强弱指数",  # F14，Wilder 平滑
    "AMP20": "20 日平均振幅",  # F15 = mean((H-L)/O, 20)

    # ---- F 基本面（5）----
    "EP": "盈利收益率（市盈率倒数）",  # F16 = 1/PE_TTM
    "BP": "账面市值比（市净率倒数）",  # F17 = 1/PB
    "SP": "营收市值比（市销率倒数）",  # F18 = 1/PS_TTM
    "ROE": "加权净资产收益率",  # F19
    "REVG": "营收同比增速",  # F20，以小数表示
}

# list() 按字典里写下的顺序取出所有英文代码，供原始因子计算和输出共用。
FACTOR_NAMES = list(FACTOR_LABELS)

FACTOR_GROUPS = {
    "A": ("MOM20", "MOM60", "MOM120", "REV5"),
    "B": ("VOL20", "VOL60", "DVOL20"),
    "C": ("TURN20", "AMIHUD20", "SIZE"),
    "D": ("INTRA20", "CORR20", "VR"),
    "E": ("RSI14", "AMP20"),
    "F": ("EP", "BP", "SP", "ROE", "REVG"),
}


# 20 项原始因子的等权对照参数，保留既有配置名。
DEFAULT_WEIGHTS: dict[str, float] = {name: 1.0 / len(FACTOR_NAMES) for name in FACTOR_NAMES}


# 最新因子快照的日线抓取范围，单位是自然日。历史校准另行准备数据。
LOOKBACK_CALENDAR_DAYS = 275


# 单股评分口径见 docs/project-docs/03-个股评分与MCTS系数搜索.html。
# P_t(x) 是同一只股票、同一指标在 t 日之前的历史百分位，等值计半。
# Q_t(x) = 100 * P_t(x) - 50，下面用 Q 简写。
#
# A = sum(w_i * Q(x_i))。用因子原值和未来 5 日收益计算 Spearman IC。
#     abs(IC_i) < 0.03 时置零，再用带符号的 IC 除以绝对值之和。
#     四项权重都为零时，A = 0。
# B = -50 * (1 - min(1, sigma_limit / max(VOL20, VOL60), down_limit / DVOL20))。
# C = -50 * (1 - min(1, TURN20 / turn_floor, illiq_limit / AMIHUD20,
#                    exp(SIZE) / cap_floor))。
# D = 0.5 * s_intra * Q(INTRA20) + 0.5 * s_x * Q(X)。
#     X = MA_10(CORR20 * Skew_20(最高价 - 最低价))。
#     VR >= 1 和 VR < 1 分别使用两种状态下的 INTRA20 训练 IC 符号。
#     s_x 取 X 的全训练段 IC 符号。
# E = min(R, 0) + max(R, 0) * min(1, amp_limit / AMP20)，R = -Q(RSI14)。
# F = (Q(ROE) + V - max(V, 0) * P_t(REVG)) / 2。
#     V = (Q(EP) + Q(BP) + Q(SP)) / 3。
#
# 上限取训练段第 80 百分位，下限取第 20 百分位，确定后冻结。
# sigma_limit 使用每日 max(VOL20, VOL60) 的训练序列。
# 波动、非流动性或振幅明确为零时，对应的上限比取 1。
# 当日缺失组的贡献记 0，缺失状态单独记录，其余系数按原值计算。
# 原始分 = 100 * bias + kA * A + kB * B + kC * C + kD * D + kE * E + kF * F。
# 买卖比较未舍入的原始分，展示分截到 0–100。
# MCTS 只搜索上述六个非负组系数和偏置，共 7 个离散参数。
