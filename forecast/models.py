"""预测模型：按 forecast/forecast_spec_v1_1.yaml 实现（v1.0 的模型都没改），参数事先写死，不调参。

逻辑与 forecast/research/replay_v1.py 里同名函数一致（回放结果就是用那份代码算的）；
这里去掉了 scipy 依赖（正态分布函数用 math.erf），供每日实时运行使用。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

SPEC_VERSION = "1.1"
LAMBDA = 0.94        # EWMA 衰减（RiskMetrics）
REFIT_EVERY = 21     # HAR 每 21 个交易日重估一次
MIN_OBS = 1000       # HAR 至少 1000 个观测才开始预测
VRP_WIN = 1260       # 隐含波动的方差风险溢价校正窗口
MIN_CELL = 30        # 条件基准率每格至少 30 个已结束样本，否则退回无条件频率
MIN_PAST = 100       # 至少 100 个已结束的过去发布周，才发布周度概率和分位数
TAUS = (0.1, 0.5, 0.9)


def ewma_var(r: np.ndarray) -> np.ndarray:
    v = np.empty_like(r)
    v[0] = np.mean(r[:20] ** 2)
    for t in range(1, len(r)):
        v[t] = LAMBDA * v[t - 1] + (1 - LAMBDA) * r[t] ** 2
    return v


def fwd_sum(x: np.ndarray, h: int) -> np.ndarray:
    """out[t] = x[t+1] + ... + x[t+h]；窗口不完整处为 NaN。"""
    c = np.concatenate([[0.0], np.cumsum(x)])
    n = len(x)
    out = np.full(n, np.nan)
    idx = np.arange(max(n - h, 0))
    out[idx] = c[idx + h + 1] - c[idx + 1]
    return out


def fwd_min(p: np.ndarray, h: int) -> np.ndarray:
    """out[t] = min(p[t+1], ..., p[t+h])；窗口不完整处为 NaN。"""
    s = pd.Series(p[::-1]).rolling(h, min_periods=h).min().to_numpy()[::-1]
    out = np.full(len(p), np.nan)
    out[:-1] = s[1:]
    out[max(len(p) - h, 0):] = np.nan
    return out


def har_forecasts(r2: np.ndarray, ew: np.ndarray, h: int) -> np.ndarray:
    """每日的 HAR 方差和预测 F(t,h)；扩展窗口 OLS，每 21 天重估，只用目标已知（t'+h <= t_k）的行。"""
    n = len(r2)
    s = pd.Series(r2 * 1e4)  # 放大数值，便于求解
    m1 = s.to_numpy()
    m5 = s.rolling(5).mean().to_numpy()
    m22 = s.rolling(22).mean().to_numpy()
    X = np.column_stack([np.ones(n), m1, m5, m22])
    y = fwd_sum(r2 * 1e4, h) / h
    valid = ~np.isnan(m22) & ~np.isnan(y)
    Xv = np.where(valid[:, None], X, 0.0)
    yv = np.where(valid, y, 0.0)
    cxx = np.cumsum(Xv[:, :, None] * Xv[:, None, :], axis=0)
    cxy = np.cumsum(Xv * yv[:, None], axis=0)
    cn = np.cumsum(valid)
    out = np.full(n, np.nan)
    beta = None
    for t in range(n):
        if t % REFIT_EVERY == 0:
            k = t - h  # 最后一行目标已知的位置
            if k >= 0 and cn[k] >= MIN_OBS:
                try:
                    beta = np.linalg.solve(cxx[k], cxy[k])
                except np.linalg.LinAlgError:
                    pass
        if beta is not None and not np.isnan(m22[t]):
            daily = float(X[t] @ beta) / 1e4
            out[t] = h * max(daily, 0.1 * ew[t])
    return out


def implied_forecasts(iv: np.ndarray, r2: np.ndarray, h: int) -> np.ndarray:
    n = len(iv)
    raw20 = (iv / 100) ** 2 * 20 / 252
    ratio = fwd_sum(r2, 20) / raw20
    lagged = pd.Series(ratio).shift(20)  # t 时可用的比值：窗口满足 t'+20 <= t
    med = lagged.rolling(VRP_WIN, min_periods=250).median().to_numpy()
    raw = (iv / 100) ** 2 * h / 252
    out = np.full(n, np.nan)
    ok = ~np.isnan(med) & ~np.isnan(raw)
    out[ok] = raw[ok] * med[ok]
    return out


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def first_passage(a: float, mu: float, sig2_daily: float, T: int) -> float:
    """带漂移布朗运动在 T 天内至少下跌到 −a（对数）的概率。"""
    sig = math.sqrt(sig2_daily)
    st = sig * math.sqrt(T)
    e = math.exp(min(max(-2 * mu * a / sig2_daily, -50.0), 50.0))
    p = norm_cdf((-a - mu * T) / st) + e * norm_cdf((-a + mu * T) / st)
    return min(max(p, 0.0), 1.0)


def variance_models(rr: np.ndarray, ivv: np.ndarray | None, horizons) -> dict:
    """{h: {模型: 每日的方差和预测数组}}。

    combo = 可用模型的等权平均，与回放代码相同：
    - ewma 和 har 都有值时才有 combo（har 需要约 4 年历史）；
    - 有隐含波动的标的，当天隐含波动有值时三者平均，没有时用 ewma 和 har 平均。
    """
    r2 = rr ** 2
    ew = ewma_var(rr)
    F = {}
    for h in horizons:
        models = {"ewma": h * ew, "har": har_forecasts(r2, ew, h)}
        combo = (models["ewma"] + models["har"]) / 2  # har 为 NaN 时 combo 也是 NaN
        if ivv is not None:
            models["implied"] = implied_forecasts(ivv, r2, h)
            three = (models["ewma"] + models["har"] + models["implied"]) / 3
            combo = np.where(np.isnan(models["implied"]), combo, three)
        models["combo"] = combo
        F[h] = models
    return F


def weekly_positions(dates: pd.DatetimeIndex) -> np.ndarray:
    """每周最后一个交易日在序列里的位置。"""
    return pd.Series(np.arange(len(dates)), index=dates).groupby(dates.to_period("W-FRI")).last().to_numpy()
