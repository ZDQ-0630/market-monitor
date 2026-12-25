"""在一条价格序列的最后一个交易日 t 发布预测，并给已到期的预测算结果。

计算口径与 forecast/research/replay_v1.py 的 run_series 逐项一致（tests/test_forecast.py 有对照测试）：
同一套模型函数、同一个周度发布网格（每周最后一个交易日）、同样只用 t 之前已经结束的窗口。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import models as M

DAILY_TARGETS = {"vol_1d": 1}
WEEKLY_VOL = {"vol_5d": 5, "vol_20d": 20}
QUANT_TARGETS = {"q_20d": 20, "q_65d": 65}
DD_TARGETS = {"dd5_20d": (20, 0.05), "dd10_20d": (20, 0.10), "dd10_65d": (65, 0.10)}
UP_TARGETS = {"up_5d": 5, "up_20d": 20, "up_65d": 65, "up_250d": 250}                      # 后两个是 v1.1 加的
TAIL_TARGETS = {"dn3_5d": (5, -0.03), "gain3_5d": (5, 0.03), "dn5_20d": (20, -0.05), "gain5_20d": (20, 0.05),
                "dn10_65d": (65, -0.10), "gain10_65d": (65, 0.10), "dn20_250d": (250, -0.20), "gain20_250d": (250, 0.20)}   # v1.1
WEEKLY_TARGETS = [*WEEKLY_VOL, *QUANT_TARGETS, *DD_TARGETS, *UP_TARGETS, *TAIL_TARGETS]
HORIZON = {**DAILY_TARGETS, **WEEKLY_VOL, **QUANT_TARGETS,
           **{k: v[0] for k, v in {**DD_TARGETS, **TAIL_TARGETS}.items()}, **UP_TARGETS}
QFIELDS = ("q10", "q50", "q90")


def log_returns(close: pd.Series) -> pd.Series:
    p = close.dropna().sort_index()
    p = p[p > 0]
    p = p[~p.index.duplicated(keep="last")]
    return np.log(p / p.shift(1)).dropna()


class Path:
    """收益序列的基础量（结算结果只需要这些，不需要跑模型）。"""

    def __init__(self, r: pd.Series):
        r = r.dropna().sort_index()
        self.r = r
        self.dates = r.index
        self.rr = r.to_numpy(dtype=float)
        self.n = len(self.rr)
        self.P = np.exp(np.cumsum(self.rr))


class Prepared(Path):
    """一条以 t 结尾的序列上全部模型的中间量（只依赖 t 及以前的数据）。"""

    def __init__(self, r: pd.Series, iv: pd.Series | None = None):
        super().__init__(r)
        n = self.n
        self.mu = np.cumsum(self.rr) / np.arange(1, n + 1)
        self.ma200 = pd.Series(self.P).rolling(200).mean().to_numpy()
        self.above = self.P > self.ma200
        self.ivv = iv.reindex(self.dates).ffill(limit=3).to_numpy(dtype=float) if iv is not None else None
        self.F = M.variance_models(self.rr, self.ivv, (1, 5, 20, 65))
        self.wk = M.weekly_positions(self.dates)


def _prob_at_last(p: Prepared, tid: str, h: int, event: np.ndarray, x: float | None):
    """回放 prob_targets 在最后一个周度发布日上的取值。返回 ({模型: p}, 说明)。"""
    wk, t = p.wk, p.n - 1
    i = len(wk) - 1
    ev = event[wk]
    fv = p.F[h]["combo"][wk]
    ctx: dict = {}
    past_all = np.where((wk + h <= t) & ~np.isnan(ev))[0]
    if len(past_all) < M.MIN_PAST or np.isnan(fv[i]):
        return {}, {"note": f"已结束的历史发布周只有 {len(past_all)} 个，不足 {M.MIN_PAST} 个"}
    base = float(ev[past_all].mean())
    out = {"uncond": base}
    ctx["n_hist"] = int(len(past_all))
    past = past_all[~np.isnan(fv[past_all])]
    pv = fv[past]
    is_dd = x is not None
    if is_dd:
        a = -math.log(1 - x)
        out["first_passage"] = M.first_passage(a, float(p.mu[t]), float(fv[i] / h), h)
    if len(past) < M.MIN_PAST:
        out["cond_base_rate"] = base
        ctx["cell"] = "有波动预测的历史太短，用无条件频率"
        return out, ctx
    if is_dd:
        edges = np.quantile(pv, np.linspace(0.1, 0.9, 9))
        b = int(np.searchsorted(edges, fv[i]))
        inb = np.searchsorted(edges, pv) == b
        ctx.update(vol_decile=b + 1, cell_n=int(inb.sum()))
        out["cond_base_rate"] = float(ev[past][inb].mean()) if inb.sum() >= M.MIN_CELL else base
    else:
        if np.isnan(p.ma200[t]):
            out["cond_base_rate"] = base
            return out, ctx
        edges = np.quantile(pv, [1 / 3, 2 / 3])
        b = int(np.searchsorted(edges, fv[i]))
        cell = (np.searchsorted(edges, pv) == b) & (p.above[wk[past]] == p.above[t]) & ~np.isnan(p.ma200[wk[past]])
        ctx.update(vol_tercile=b + 1, above_ma200=bool(p.above[t]), cell_n=int(cell.sum()))
        out["cond_base_rate"] = float(ev[past][cell].mean()) if cell.sum() >= M.MIN_CELL else base
    return out, ctx


def _quantiles_at_last(p: Prepared, h: int):
    wk, t = p.wk, p.n - 1
    i = len(wk) - 1
    R = M.fwd_sum(p.rr, h)[wk]
    fv = p.F[h]["combo"][wk]
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (R - p.mu[wk] * h) / np.sqrt(fv)
    past = np.where((wk + h <= t) & ~np.isnan(z) & ~np.isnan(R))[0]
    if len(past) < M.MIN_PAST or np.isnan(fv[i]):
        return {}
    qz = np.quantile(z[past], M.TAUS)
    zc = (R[past] - p.mu[t] * h) / np.sqrt(fv[past])                      # v1.2：均值用发布日的，不用当年的
    return {"fhs": p.mu[t] * h + np.sqrt(fv[i]) * qz, "uncond": np.quantile(R[past], M.TAUS),
            "fhs_c": p.mu[t] * h + np.sqrt(fv[i]) * np.quantile(zc, M.TAUS)}


def _hit(R, x: float):
    """期末收益有没有越过门槛：x = 0 是上涨，x < 0 是跌超，x > 0 是涨超。"""
    thr = math.log1p(x)
    return R > thr if x == 0 else (R <= thr if x < 0 else R >= thr)


def _end_probs_at_last(p: Prepared, h: int, x: float) -> dict:
    """期末收益越过门槛的概率：uncond 是历史频率；fhs_c 和收益区间出自同一个分布（250 日不发布）。"""
    wk, t = p.wk, p.n - 1
    R = M.fwd_sum(p.rr, h)[wk]
    past = np.where((wk + h <= t) & ~np.isnan(R))[0]
    if len(past) < M.MIN_PAST:
        return {}
    out = {"uncond": float(np.mean(_hit(R[past], x)))}
    if h in p.F:
        fv = p.F[h]["combo"][wk]
        z = (R[past] - p.mu[t] * h) / np.sqrt(fv[past])
        z = z[~np.isnan(z)]
        if len(z) >= M.MIN_PAST and np.isfinite(fv[-1]):
            out["fhs_c"] = float(np.mean(_hit(p.mu[t] * h + math.sqrt(fv[-1]) * z, x)))
    return out


NOW_TARGETS = {**{k: (h, 0.0) for k, h in UP_TARGETS.items() if h <= 20}, **{k: v for k, v in TAIL_TARGETS.items() if v[0] <= 20}}


def nowcast(r: pd.Series, iv: pd.Series | None) -> dict:
    """1 周、1 个月的涨跌概率，每个交易日都算（只展示；账本仍然每周记一次）。prev 是前一个交易日的值，用来看出事前后变了多少。"""
    out = {}
    for k, x in (("now", r), ("prev", r.iloc[:-1])):
        p = Prepared(x, iv)
        out[k] = {tid: {m: round(v, 4) for m, v in _end_probs_at_last(p, h, thr).items()} for tid, (h, thr) in NOW_TARGETS.items()}
    return {"data_date": r.index[-1].date().isoformat(), "prev_date": r.index[-2].date().isoformat(), **out}


def forecasts_at_end(p: Prepared, weekly: bool) -> tuple[list[tuple], dict]:
    """返回 (账本行 [(target, horizon, model, field, value)], 展示用说明)。"""
    t = p.n - 1
    rows: list[tuple] = []
    ctx: dict = {}
    for m, f in p.F[1].items():
        if np.isfinite(f[t]):
            rows.append(("vol_1d", 1, m, "var", float(f[t])))
    if not weekly:
        return rows, ctx
    if p.wk[-1] != t:
        raise ValueError("最后一个数据日不是本周最后一个交易日，不能发布周度预测")
    for tid, h in WEEKLY_VOL.items():
        for m, f in p.F[h].items():
            if np.isfinite(f[t]):
                rows.append((tid, h, m, "var", float(f[t])))
    for tid, h in QUANT_TARGETS.items():
        for m, q in _quantiles_at_last(p, h).items():
            rows += [(tid, h, m, fld, float(v)) for fld, v in zip(QFIELDS, q)]
    for tid, (h, x) in DD_TARGETS.items():
        fmin = M.fwd_min(p.P, h)
        ev = np.where(np.isnan(fmin), np.nan, (fmin <= p.P * (1 - x)).astype(float))
        res, c = _prob_at_last(p, tid, h, ev, x)
        rows += [(tid, h, m, "p", float(v)) for m, v in res.items()]
        ctx[tid] = c
    for tid, h in UP_TARGETS.items():
        res = _end_probs_at_last(p, h, 0.0)
        if tid in ("up_5d", "up_20d"):                          # v1.0 的条件基准率照旧发布
            R = M.fwd_sum(p.rr, h)
            ev = np.where(np.isnan(R), np.nan, (R > 0).astype(float))
            old, ctx[tid] = _prob_at_last(p, tid, h, ev, None)
            res = {**old, **{k: v for k, v in res.items() if k not in old}}
        rows += [(tid, h, m, "p", float(v)) for m, v in res.items()]
    for tid, (h, x) in TAIL_TARGETS.items():
        rows += [(tid, h, m, "p", float(v)) for m, v in _end_probs_at_last(p, h, x).items()]
    if np.isfinite(p.ma200[t]):
        ctx["vs_ma200_pct"] = round(float(p.P[t] / p.ma200[t] - 1) * 100, 2)
    return rows, ctx


def outcome(p: Path, data_date: pd.Timestamp, target: str):
    """预测窗口 (t, t+h] 结束后的实际结果；未结束返回 None。返回 (结算日, 字段, 数值)。"""
    h = HORIZON[target]
    try:
        pos = p.dates.get_loc(data_date)
    except KeyError:
        return None
    if not isinstance(pos, (int, np.integer)) or pos + h > p.n - 1:
        return None
    seg = p.rr[pos + 1: pos + h + 1]
    resolved = p.dates[pos + h]
    if target.startswith("vol_"):
        return resolved, "rv", float(np.sum(seg ** 2))
    if target.startswith("q_"):
        return resolved, "R", float(np.sum(seg))
    if target.startswith("up_"):
        return resolved, "y", float(np.sum(seg) > 0)
    if target in TAIL_TARGETS:
        return resolved, "y", float(_hit(np.sum(seg), TAIL_TARGETS[target][1]))
    x = DD_TARGETS[target][1]
    return resolved, "y", float(np.min(p.P[pos + 1: pos + h + 1]) <= p.P[pos] * (1 - x))
