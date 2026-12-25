"""实时记录的打分（按规格的 scoring 部分）。

- 只用已结算的预测；正式结论只用不重叠的发布日（每隔 STEP 个发布日取一个，与回放相同）。
- 面板里各标的同一天高度相关，所以报告的样本数是"独立日期数"，不是行数。
- 达到规格里的最少样本之前，只显示进度，不下结论。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import engine as E

BASE = {"vol_1d": "ewma", "vol_5d": "ewma", "vol_20d": "ewma", "q_20d": "uncond", "q_65d": "uncond",
        "dd5_20d": "uncond", "dd10_20d": "uncond", "dd10_65d": "uncond", "up_5d": "uncond", "up_20d": "uncond"}
STEP = {"vol_1d": 1, "vol_5d": 1, "vol_20d": 4, "q_20d": 4, "q_65d": 13, "dd5_20d": 4, "dd10_20d": 4,
        "dd10_65d": 13, "up_5d": 1, "up_20d": 4}
MIN_DATES = {"vol_1d": 250, "vol_5d": 52, "vol_20d": 26, "q_20d": 26, "q_65d": 12, "dd5_20d": 26,
             "dd10_20d": 26, "dd10_65d": 12, "up_5d": 52, "up_20d": 26}  # up 两项规格未写，按同周期取值
for _t, _h in {"up_65d": 65, "up_250d": 250, "dn3_5d": 5, "gain3_5d": 5, "dn5_20d": 20, "gain5_20d": 20,
               "dn10_65d": 65, "gain10_65d": 65, "dn20_250d": 250, "gain20_250d": 250}.items():                 # v1.1
    BASE[_t], STEP[_t], MIN_DATES[_t] = "uncond", max(1, _h // 5), {5: 52, 20: 26, 65: 12, 250: 5}[_h]
NAMES = {"vol_1d": "次日波动", "vol_5d": "5 日波动", "vol_20d": "20 日波动", "q_20d": "20 日收益区间",
         "q_65d": "65 日收益区间", "dd5_20d": "20 日内跌 5%", "dd10_20d": "20 日内跌 10%",
         "dd10_65d": "65 日内跌 10%", **{k: f"{h} 日上涨" for k, h in E.UP_TARGETS.items()},
         **{k: f"{h} 日后{'跌' if x < 0 else '涨'}超 {abs(x):.0%}" for k, (h, x) in E.TAIL_TARGETS.items()}}
TAUS = {"q10": 0.1, "q50": 0.5, "q90": 0.9}


def _qlike(rv, f):
    x = rv / f
    return x - np.log(x) - 1


def _losses(tid: str, fc: pd.DataFrame, oc: pd.DataFrame) -> pd.DataFrame:
    """每个 (data_date, ticker, model) 一行损失；附带 cover（分位数）或 p、y（概率）。"""
    key = ["data_date", "ticker"]
    o = oc[oc["target"] == tid][key + ["outcome"]]
    f = fc[fc["target"] == tid]
    if f.empty or o.empty:
        return pd.DataFrame()
    if tid.startswith("vol_"):
        d = f[f["field"] == "var"].merge(o, on=key)
        d = d[(d["outcome"] > 0) & (d["value"] > 0)]
        d["loss"] = _qlike(d["outcome"].to_numpy(), d["value"].to_numpy())
        return d[key + ["model", "loss"]]
    if tid.startswith("q_"):
        w = f.pivot_table(index=key + ["model"], columns="field", values="value", aggfunc="last").reset_index()
        d = w.merge(o, on=key).dropna(subset=list(TAUS))
        R = d["outcome"].to_numpy()
        d["loss"] = np.mean([(tau - (R < d[k].to_numpy())) * (R - d[k].to_numpy()) for k, tau in TAUS.items()], axis=0)
        d["cover"] = ((R >= d["q10"]) & (R <= d["q90"])).astype(float)
        return d[key + ["model", "loss", "cover"]]
    d = f[f["field"] == "p"].merge(o, on=key)
    p = d["value"].clip(0.001, 0.999).to_numpy()
    y = d["outcome"].to_numpy()
    d["loss"] = (d["value"].to_numpy() - y) ** 2
    d["log_loss"] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = d.rename(columns={"value": "p", "outcome": "y"})
    return d[key + ["model", "loss", "log_loss", "p", "y"]]


def scored_model(tid: str) -> str:
    """成绩单看哪个模型。"""
    if tid.startswith("vol_"):
        return "combo"
    return "cond_base_rate" if tid.startswith("dd") else ("uncond" if tid.endswith("_250d") else "fhs_c")


def shown_model(tid: str) -> str:
    """网页和消息显示哪个模型：涨跌概率在 3 个月以上直接用历史频率（检验里没有算法稳定好过它）。"""
    return "uncond" if tid.startswith(("up_", "dn", "gain")) and tid.endswith("_65d") else scored_model(tid)


def scoreboard(ledger: pd.DataFrame, outcomes: pd.DataFrame) -> dict:
    out = {}
    for tid, base in BASE.items():
        rec = {"min_independent_dates": MIN_DATES[tid], "independent_dates": 0, "models": {}}
        d = _losses(tid, ledger, outcomes) if len(ledger) and len(outcomes) else pd.DataFrame()
        if not d.empty:
            dates = np.sort(d["data_date"].unique())[::STEP[tid]]
            d = d[d["data_date"].isin(dates)]
            rec["independent_dates"] = int(d["data_date"].nunique())
            b = d[d["model"] == base].set_index(["data_date", "ticker"])
            for m, g in d.groupby("model"):
                g = g.set_index(["data_date", "ticker"])
                common = g.index.intersection(b.index)
                if len(common) == 0:
                    continue
                lm, lb = g.loc[common, "loss"].mean(), b.loc[common, "loss"].mean()
                mr = {"rows": int(len(common)), "mean_loss": float(lm),
                      "skill_vs_" + base: (float(1 - lm / lb) if lb > 0 else None)}
                if "cover" in g:
                    mr["cover_10_90"] = float(g.loc[common, "cover"].mean())
                if "p" in g:
                    lm2, lb2 = g.loc[common, "log_loss"].mean(), b.loc[common, "log_loss"].mean()
                    mr["log_skill_vs_" + base] = float(1 - lm2 / lb2) if lb2 > 0 else None
                    mr["mean_p"] = float(g.loc[common, "p"].mean())
                    mr["event_freq"] = float(g.loc[common, "y"].mean())
                rec["models"][m] = mr
        rec["ready"] = rec["independent_dates"] >= rec["min_independent_dates"]
        out[tid] = rec
    return _clean(out)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else round(o, 6)
    return o
