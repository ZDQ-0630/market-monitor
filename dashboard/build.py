"""生成决策卡的数据文件 docs/dashboard.json，供 GitHub Pages 上的页面（docs/index.html）读取。

用法：python -m dashboard.build [--force]

- 输入：config/ips.yaml、reports/latest.json（规则监控）、reports/forecast_latest.json（预测引擎）。
- 历史图需要的价格和宏观序列单独抓取，来源链与 monitor/fetch.py 相同。
- 只整理规则状态和统计事实，不产生任何交易信号，不读写 IPS 规则。
- 输入没有变化、上次也完整生成时直接跳过（不抓数据、不重写文件）。
- 政策一项读 latest.json 里 GitHub Action 从 Kalshi 算出的结果；主线由 Claude 定时任务判断，不在仓库里，
  页面如实标出“以复核为准”（政策读不到时也是）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
import yaml

from forecast import calendar as cal
from forecast.score import NAMES, scored_model, shown_model

ROOT = Path(__file__).resolve().parents[1]
OUT = "docs/dashboard.json"
VERSION = 1
HISTORY_DAYS = 520      # 回撤图约两年
MA_DAYS = 260           # QQQ 与 200 日线约一年
MONTHS = 24             # 两把钥匙看最近 24 个完整月
PROXY = {"QQQM": "QQQ", "VOO": "SPY"}   # 预测引擎用跟踪同一指数、历史更长的 ETF

# 历史回放 v1 的结论（forecast/research/README.md），页面上作为可信度标签
CREDIBILITY = [
    {"key": "vol", "name": "波动", "grade": "good", "text": "可信：三个年代都好于 EWMA 基准，2010 年后 20 日目标好 27%"},
    {"key": "range", "name": "收益区间", "grade": "fair", "text": "略好于历史分位数（2%–8%），80% 区间的实际覆盖率 75%–87%"},
    {"key": "drawdown", "name": "回撤概率", "grade": "weak", "text": "2010 年前好于平时频率；2010 年后两项 10% 回撤目标反而更差"},
    {"key": "tail", "name": "大跌、大涨", "grade": "good", "text": "1 周可信：16 项检验全部好于平时频率；1 个月大体可信：14 项里 13 项更好"},
    {"key": "direction", "name": "涨跌方向", "grade": "none", "text": "11 种算法没有一种能稳定地明显更准，所以上涨概率总在平时水平附近"},
]
# 涨跌概率表：期限名称、交易日数、跌超或涨超的门槛
UPDOWN = [("1 周", 5, 0.03), ("1 个月", 20, 0.05), ("3 个月", 65, 0.10), ("1 年", 250, 0.20)]
DIM_NAMES = {"price": "价格", "panic": "恐慌", "credit": "信用", "macro": "宏观", "policy": "政策", "theme": "主线"}


def log(msg: str) -> None:
    print(msg, flush=True)


def _num(x, nd=4):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, nd)


def _clean(o):
    """转成可写 JSON 的纯 Python 类型（numpy 的 bool、整数、浮点；NaN 写成 null）。"""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        o = o.item()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def _load_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------- 建仓执行计划
def _add_sessions(d: dt.date, n: int) -> dt.date:
    for _ in range(n):
        d = cal.next_session(d)
    return d


def _roll_to_session(d: dt.date) -> dt.date:
    while not cal.is_session(d):
        d += dt.timedelta(days=1)
    return d


def entry_section(cfg: dict, latest: dict, today: dt.date, data_date: dt.date | None = None) -> dict | None:
    plan = cfg.get("entry_plan") or {}
    if plan.get("status") != "active":
        return None
    fh = plan.get("first_half") or {}
    fw_cfg = plan.get("framework") or {}
    fw = latest.get("framework") or {}
    split = plan.get("split") or {}
    out: dict = {"split": split, "two_key_override": plan.get("two_key_override"),
                 "confirmed": str(plan.get("confirmed")) if plan.get("confirmed") else None}
    trig, bought = fh.get("triggered_on"), fh.get("bought_on")
    if trig or bought:                         # 第一半已触发：第二半的日程从实际买入日算起，还没买就先按触发日预排
        t0 = dt.date.fromisoformat(str(bought or trig))
        sh = plan.get("second_half") or {}
        months, n_bought = sh.get("months_after_first", [1, 2, 3]), len(sh.get("bought") or [])
        # 到期日落在周一时，周二才有下一次运行；所以下一个交易日到期的也算到期，周六就能看到
        horizon = max(today, cal.next_session(data_date)) if data_date else today
        sched = []
        for i, k in enumerate(months):
            d = _roll_to_session((pd.Timestamp(t0) + pd.DateOffset(months=int(k))).date())
            sched.append({"date": d.isoformat(), "weight": round(sh["weight"] / len(months), 4),
                          "due": d <= horizon, "bought": i < n_bought})
        out["second_half"] = sched
        if bought:
            out["first_half"] = {"triggered_on": str(trig) if trig else None, "bought_on": t0.isoformat()}
            return out

    dims = fw.get("dims") or {}
    data_keys = ["price", "panic", "credit", "macro"]
    data_score = sum(1 for k in data_keys if dims.get(k) == 1)
    missing = [k for k in data_keys if dims.get(k) is None]
    need = int(fh.get("trigger_score", 4))
    pc, pn, cr, mc = (fw_cfg.get(k) or {} for k in ("price", "panic", "credit", "macro"))
    detail = []
    # 价格：本轮最低收盘之后满 N 个交易日，且反弹 ≥ x
    ds, rb, low = fw.get("days_since_low"), fw.get("rebound_from_low"), fw.get("episode_low")
    item = {"key": "price", "name": "价格", "ok": dims.get("price"),
            "now": None, "need": None, "eta": None}
    if ds is not None and rb is not None and low is not None:
        nd, nr = int(pc.get("min_days_since_low", 20)), float(pc.get("min_rebound_from_low", 0.05))
        item["now"] = f"本轮低点 {low:.2f}（{fw.get('episode_low_date')}）之后 {ds} 个交易日，已反弹 {rb:+.1%}"
        item["need"] = f"低点之后满 {nd} 个交易日，且反弹 ≥ {nr:.0%}（收盘 ≥ {low * (1 + nr):.2f}）"
        if dims.get("price") != 1 and ds < nd and latest.get("framework", {}).get("as_of"):
            eta = _add_sessions(dt.date.fromisoformat(fw["as_of"]), nd - ds)
            item["eta"] = f"不创新低、反弹保持 ≥ {nr:.0%} 的话，最快 {eta.isoformat()} 满足"
    detail.append(item)
    vmax = fw.get("vix_max_in_episode")
    macro = latest.get("macro") or {}
    detail.append({"key": "panic", "name": "恐慌", "ok": dims.get("panic"),
                   "now": (f"本轮 VIX 最高 {vmax:.1f}；现在 VIX {macro.get('vix'):.1f}，VIX3M {macro.get('vix3m'):.1f}"
                           if vmax is not None and macro.get("vix") is not None and macro.get("vix3m") is not None else None),
                   "need": f"本轮 VIX 曾 ≥ {pn.get('vix_spike', 30)}，且最新 VIX < VIX3M", "eta": None})
    peak, off = fw.get("hy_peak_in_episode"), fw.get("hy_off_peak_pp")
    item = {"key": "credit", "name": "信用", "ok": dims.get("credit"), "now": None, "need": None, "eta": None}
    if peak is not None and off is not None:
        thr = float(cr.get("hy_off_peak_pp", 0.30))
        item["now"] = f"高收益债利差 {peak - off:.2f}%，本轮最高 {peak:.2f}%"
        item["need"] = f"比本轮最高低 ≥ {thr:.2f} 个百分点（利差 ≤ {peak - thr:.2f}%）"
    detail.append(item)
    sahm, yoy = fw.get("sahm"), fw.get("icsa_4w_yoy")
    detail.append({"key": "macro", "name": "宏观", "ok": dims.get("macro"),
                   "now": (f"Sahm {sahm:.2f}；首次申领 4 周均值同比 {yoy:+.1%}"
                           if sahm is not None and yoy is not None else None),
                   "need": f"Sahm < {mc.get('sahm_below', 0.5)}，且首次申领 4 周均值不高于一年前", "eta": None})
    # 政策：GitHub Action 每天读 Kalshi（monitor/policy.py）；读不到时仍以 18:23 复核为准
    pol = fw.get("policy") or {}
    item = {"key": "policy", "name": DIM_NAMES["policy"], "ok": dims.get("policy"),
            "now": "今天没读到 Kalshi，以 Claude 18:23 的复核为准", "need": str(fw_cfg.get("policy", "")).split("（")[0],
            "eta": None, "source": None}
    if pol and dims.get("policy") is not None:
        hikes = "，".join(f"{b.get('label_zh') or b.get('label')} {b['prob']:.0%}" for b in pol.get("bins") or [] if b.get("kind") == "hike")
        item["now"] = f"Kalshi：{pol['meeting_date']} 会议加息概率 {pol['hike_prob']:.0%}（{hikes}）"
        item["source"] = {"name": "Kalshi", "url": pol.get("url"), "read_at_utc": pol.get("read_at_utc"),
                          "meeting_date": pol.get("meeting_date"), "hike_prob": _num(pol.get("hike_prob"))}
    detail.append(item)
    detail.append({"key": "theme", "name": DIM_NAMES["theme"], "ok": None, "now": "Claude 每个交易日 18:23 复核，这页看不到结果",
                   "need": str(fw_cfg.get("theme", "")).split("（")[0], "eta": None})

    et = fw.get("early_trigger") or {}
    etf_q = (latest.get("etf") or {}).get((fh.get("early_trigger") or {}).get("ticker", "QQQ")) or {}
    close, ma200 = etf_q.get("close"), etf_q.get("ma200")
    early = {"ticker": (fh.get("early_trigger") or {}).get("ticker", "QQQ"),
             "days_above": et.get("days_above_ma200"), "required": et.get("required"), "met": bool(et.get("met")),
             "close": _num(close, 2), "ma200": _num(ma200, 2),
             "vs_ma200": _num(close / ma200 - 1) if close and ma200 else None,
             "rise_needed": _num(ma200 / close - 1) if close and ma200 and close < ma200 else 0.0}
    deadline = dt.date.fromisoformat(str(fh.get("deadline")))
    # data_score 保持原义：4 个数据维度的得分。auto_score：程序能算的 5 项（另加政策）的得分。
    # 页面的实心格、“需要 N 格”和今日结论都按 auto_score 算；政策读不到时它和 data_score 相同，政策回到待复核。
    policy_ok = dims.get("policy")
    auto_score = data_score + (1 if policy_ok == 1 else 0)
    review = ["theme"] + (["policy"] if policy_ok is None else [])
    out["first_half"] = {
        "triggered_on": str(trig) if trig else None, "bought_on": None,
        "weight": fh.get("weight"), "trigger_score": need,
        "data_score": data_score, "data_missing": missing,
        "auto_score": auto_score, "policy": policy_ok, "review_dims": review,
        "max_possible": auto_score + len(missing) + len(review),   # 缺失的数据维度和待复核的项全部满足时的最高分
        "need_from_judgment": max(0, need - auto_score),
        "dims": detail, "early_trigger": early,
        "deadline": deadline.isoformat(), "deadline_reached": today >= deadline,
    }
    return out


# ---------------------------------------------------------------- 抄底阶梯
def ladder_section(cfg: dict, latest: dict) -> list[dict]:
    lad = cfg["drawdown_ladder"]
    state = (latest.get("state") or {}).get("ladder") or {}
    rows = []
    for t in lad["tickers"]:
        p = (latest.get("etf") or {}).get(t)
        if not p or p.get("close") is None or p.get("high") is None:
            continue
        close, high = float(p["close"]), float(p["high"])
        hit = int(state.get(t, -1)) if state.get(t) is not None else -1
        rungs = []
        for i, lv in enumerate(lad["levels"]):
            price = high * (1 + lv["drawdown"])
            rungs.append({"n": i + 1, "drawdown": lv["drawdown"], "multiple": lv["extra_multiple"],
                          "price": round(price, 2), "hit": i <= hit,
                          "further": None if i <= hit else _num(price / close - 1)})
        nxt = next((r for r in rungs if not r["hit"]), None)
        rows.append({"ticker": t, "as_of": p.get("as_of"), "close": round(close, 2), "high": round(high, 2),
                     "drawdown": _num(p.get("drawdown")), "hit": hit, "rungs": rungs,
                     "next": nxt, "reset_within": lad.get("reset_within_pct_of_high"),
                     "reset_price": round(high * (1 - lad.get("reset_within_pct_of_high", 0.02)), 2)})
    return rows


# ---------------------------------------------------------------- 两把钥匙
def two_key_section(cfg: dict, latest: dict) -> dict:
    tk = cfg["two_key"]
    p = (latest.get("etf") or {}).get(tk["trend_ticker"]) or {}
    macro = latest.get("macro") or {}
    state = latest.get("state") or {}
    vs = p.get("close_vs_ma_month")
    close = p.get("close")
    ma = close / (1 + vs) if close is not None and vs is not None else None
    gap, sahm = macro.get("hy_oas_vs_12m_mean"), macro.get("sahm")
    credit_on = gap is not None and gap >= tk["hy_oas_above_12m_mean_pp"]
    sahm_on = sahm is not None and sahm >= tk["sahm_threshold"]
    return {
        "active": bool(state.get("two_key_active")),
        "action": tk["action"], "resume": tk["resume"],
        "sell_fraction": tk.get("core_sell_fraction"), "sold_on": str(tk["sold_on"]) if tk.get("sold_on") else None,
        "trend": {"ticker": tk["trend_ticker"], "on": p.get("trend_below_ma_month_end"),
                  "month": p.get("last_month_end"), "ma_months": tk["ma_months"],
                  "ma": _num(ma, 2), "close": _num(close, 2), "close_vs_ma": _num(vs)},
        "credit": {"on": credit_on, "value": _num(gap, 3), "threshold": tk["hy_oas_above_12m_mean_pp"],
                   "hy": _num(macro.get("hy_oas"), 2), "mean12": _num(macro.get("hy_oas_12m_mean"), 2),
                   "history_days": macro.get("hy_oas_history_days"), "as_of": (macro.get("as_of") or {}).get("BAMLH0A0HYM2")},
        "sahm": {"on": sahm_on, "value": _num(sahm, 2), "threshold": tk["sahm_threshold"],
                 "as_of": (macro.get("as_of") or {}).get("SAHMREALTIME")},
        "macro_on": bool(credit_on or sahm_on),
    }


# ---------------------------------------------------------------- 预测引擎
def _ann(v):
    return None if v is None else round(float(v), 1)


def updown_rows(w: dict, nc: dict | None = None) -> list[dict]:
    """涨跌概率：base 是历史频率；p 在 1 周、1 个月用和收益区间同源的 fhs_c，3 个月和 1 年就是历史频率。
    nc 是每天更新的 1 周、1 个月概率，比每周发布的新；prev 是前一个交易日的值。"""
    rows, nc = [], nc or {}
    w = {**w, **(nc.get("now") or {})}
    for label, h, x in UPDOWN:
        k = round(x * 100)
        tids = {"up": f"up_{h}d", "dn": f"dn{k}_{h}d", "gain": f"gain{k}_{h}d"}
        cells = {n: w.get(t) or {} for n, t in tids.items()}
        if all(c.get("uncond") is not None for c in cells.values()):
            rows.append({"label": label, "h": h, "x": x,
                         **{n: {"p": _num(c.get(shown_model(tids[n]), c["uncond"])), "base": _num(c["uncond"])} for n, c in cells.items()}})
            old = {n: ((nc.get("prev") or {}).get(t) or {}).get(shown_model(t)) for n, t in tids.items()}
            if all(v is not None for v in old.values()):
                rows[-1]["prev"] = {n: _num(v) for n, v in old.items()}
    return rows


def engine_section(fc: dict, ladder: list[dict]) -> dict:
    daily, weekly = fc.get("daily") or {}, fc.get("weekly") or {}
    tickers = []
    for t in ("QQQ", "SPY"):
        d, w = daily.get(t) or {}, weekly.get(t) or {}
        rec = {"ticker": t, "proxy_for": next((k for k, v in PROXY.items() if v == t), None),
               "daily_date": d.get("data_date"), "weekly_date": w.get("data_date"),
               "vol_1d": _ann((d.get("vol_1d_ann_pct") or {}).get("combo")),
               "vol_20d": _ann((w.get("vol_20d_ann_pct") or {}).get("combo"))}
        for tid in ("q_20d", "q_65d"):
            x = w.get(f"{tid}_pct") or {}
            q = x.get("fhs_c") or x.get("fhs") or {}
            rec[tid] = {k: _num(q.get(k), 2) for k in ("q10", "q50", "q90")} if q else None
        for tid in ("dd5_20d", "dd10_20d", "dd10_65d"):
            x = w.get(tid) or {}
            rec[tid] = ({"p": _num(x.get("cond_base_rate")), "base": _num(x.get("uncond")),
                         "first_passage": _num(x.get("first_passage"))} if x.get("cond_base_rate") is not None else None)
        nc = (fc.get("nowcast") or {}).get(t) or {}
        rec["updown"] = updown_rows(w, nc)
        rec["updown_date"] = nc.get("data_date") or w.get("data_date")
        tickers.append(rec)
    by = {r["ticker"]: r for r in tickers}
    mapping = []
    for row in ladder:
        nxt = row.get("next")
        proxy = PROXY.get(row["ticker"])
        if not nxt or nxt.get("further") is None or proxy not in by:
            continue
        x = -nxt["further"]
        if x <= 0:
            continue
        cands = [("dd5_20d", 0.05, 20)] if x <= 0.075 else ([("dd10_20d", 0.10, 20), ("dd10_65d", 0.10, 65)] if x <= 0.15 else [])
        for tid, thr, h in cands:
            r = by[proxy].get(tid)
            diff = x - thr
            if abs(diff) < 0.005:
                note = "门槛基本一致"
            elif diff > 0:
                note = f"第 {nxt['n']} 档要再跌 {x:.1%}，比这个目标深 {diff * 100:.1f} 个百分点，所以这个概率偏高"
            else:
                note = f"第 {nxt['n']} 档只要再跌 {x:.1%}，比这个目标浅 {-diff * 100:.1f} 个百分点，所以这个概率偏低"
            mapping.append({"ticker": row["ticker"], "rung": nxt["n"], "further": _num(-x), "proxy": proxy,
                            "target": tid, "threshold": thr, "horizon": h,
                            "p": r["p"] if r else None, "base": r["base"] if r else None, "note": note})
        if not cands:
            mapping.append({"ticker": row["ticker"], "rung": nxt["n"], "further": _num(-x), "proxy": proxy,
                            "target": None, "note": f"要再跌 {x:.1%}，没有对应的已登记预测目标（最深是 10%）"})
    board = []
    for tid, rec in (fc.get("scoreboard") or {}).items():
        mm = (rec.get("models") or {}).get(scored_model(tid)) or {}
        skill = next((v for k, v in mm.items() if k.startswith("skill_vs_")), None)
        board.append({"target": tid, "name": NAMES.get(tid, tid), "n": rec.get("independent_dates", 0),
                      "need": rec.get("min_independent_dates"), "ready": bool(rec.get("ready")),
                      "skill": _num(skill), "auxiliary": tid.startswith("up_")})
    status = "live" if weekly else ("daily_only" if daily else "awaiting")
    return {"status": status, "data_date": fc.get("data_date"), "generated_at_utc": fc.get("generated_at_utc"),
            "tickers": tickers, "mapping": mapping, "credibility": CREDIBILITY, "scoreboard": board,
            "late_not_issued": fc.get("late_not_issued") or [], "issues": fc.get("data_issues") or []}


# ---------------------------------------------------------------- 今日结论
def verdict(entry: dict | None, ladder: list[dict], keys: dict, latest: dict, today: dt.date) -> dict:
    actions, notes, standing = [], [], []
    pending = None
    for a in latest.get("alerts") or []:
        if a.get("level") == "red":
            actions.append(a["msg"] + ("（沿用上次，数据未更新）" if a.get("repeat") else ""))
    if entry and not entry["first_half"].get("bought_on"):
        fh = entry["first_half"]
        buy = f"买入计划总额的 {fh['weight']:.0%}（QQQM {entry['split'].get('QQQM', 0):.0%} / VOO {entry['split'].get('VOO', 0):.0%}）"
        if keys.get("active"):
            buy += "；两把钥匙处于触发状态，这笔钱全部买 VOO"
        if fh.get("triggered_on"):
            actions.append(f"建仓第一半：{fh['triggered_on']} 已触发，还没有记录买入 → {buy}")
        elif fh["early_trigger"]["met"]:
            actions.append(f"建仓第一半：{fh['early_trigger']['ticker']} 已连续 {fh['early_trigger']['days_above']} 个交易日站上 200 日线 → {buy}")
        elif fh["deadline_reached"]:
            actions.append(f"建仓第一半：已到截止日 {fh['deadline']} → 照买，{buy}")
        elif fh["auto_score"] >= fh["trigger_score"]:
            actions.append(f"建仓第一半：程序算出的得分已有 {fh['auto_score']} 分（≥ {fh['trigger_score']}）→ {buy}")
        else:
            parts = (["缺失的数据维度"] if fh["data_missing"] else []) + (["政策"] if "policy" in fh["review_dims"] else []) + ["主线"]
            rv = parts[0] if len(parts) == 1 else "、".join(parts[:-1]) + "和" + parts[-1]
            pol = "" if fh["policy"] is None else f"，政策{'满足' if fh['policy'] == 1 else '未满足'}"
            have = f"数据维度 {fh['data_score']}/4{pol}，共 {fh['auto_score']} 分"
            if fh["max_possible"] >= fh["trigger_score"]:
                gap = fh["trigger_score"] - fh["auto_score"]
                pending = (f"建仓第一半要看复核：{have}，{rv}还要再满足 {gap} 项才到 "
                           f"{fh['trigger_score']} 分，以 Claude 18:23 的复核为准")
            else:
                notes.append(f"建仓第一半：{have}，就算{rv}{'都' if len(parts) > 1 else ''}满足也只有 {fh['max_possible']} 分，今天不会因为得分触发")
    elif entry and entry.get("second_half"):
        for i, s in enumerate(entry["second_half"], 1):
            if s["due"] and not s["bought"]:
                actions.append(f"建仓第二半第 {i} 次：{s['date']} 到期，还没有记录买入 → 买入计划总额的 {s['weight']:.1%}"
                               + ("；两把钥匙处于触发状态，这笔钱全部买 VOO" if keys.get("active") else ""))
    for r in ladder:
        if r["hit"] >= 0 and r["next"]:
            notes.append(f"抄底阶梯 {r['ticker']}：已触发到第 {r['hit'] + 1} 档，第 {r['next']['n']} 档在 {r['next']['price']}（再跌 {-r['next']['further']:.1%}）")
        elif r["next"]:
            notes.append(f"抄底阶梯 {r['ticker']}：第 {r['next']['n']} 档在 {r['next']['price']}（再跌 {-r['next']['further']:.1%}）")
    if keys.get("active"):
        standing.append(f"降风险状态持续中：{keys['action']}")
    else:
        turned = [n for n, on in (("趋势", keys["trend"]["on"]), ("宏观/信用", keys["macro_on"])) if on]
        notes.append("两把钥匙：" + ("都没有转动" if not turned else f"只转动了{turned[0]}钥匙，不行动"))
    watch = [a["msg"] + ("（沿用上次，价格数据未更新）" if a.get("repeat") else "")
             for a in (latest.get("alerts") or []) if a.get("level") == "yellow" and a.get("code") != "ONE_KEY"]
    if actions:
        status, headline = "act", "今天按规则：需要操作"
    elif pending:
        status, headline = "pending", "今天按规则：不用操作"
    elif watch or standing:
        status, headline = "watch", "今天按规则：不用操作"
    else:
        status, headline = "quiet", "今天按规则：不用操作"
    return {"status": status, "headline": headline, "actions": actions, "pending": pending,
            "standing": standing, "notes": notes, "watch": watch}


# ---------------------------------------------------------------- 历史序列
def default_fetcher(tickers: list[str], series: list[str]):
    from monitor import fetch

    prices, fred, issues = {}, {}, []
    for t in tickers:
        s, _, errs = fetch._run_chain(t, [("yfinance", fetch.fetch_price_yf)])
        if s is None:
            issues.append(f"{t} 历史价格缺失：{'; '.join(errs)[:160]}")
        else:
            prices[t] = s
    for sid in series:
        s, _, errs = fetch._run_chain(sid, fetch.CHAINS.get(sid, fetch.DEFAULT_CHAIN))
        if s is None:
            issues.append(f"{sid} 缺失：{'; '.join(errs)[:160]}")
        else:
            fred[sid] = s
    return prices, fred, issues


def _clip(s: pd.Series, end: pd.Timestamp) -> pd.Series:
    s = s.dropna().sort_index()
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")]
    return s[s.index <= end]


def history_section(prices: dict, fred: dict, cfg: dict, end: pd.Timestamp) -> dict:
    out: dict = {}
    lad_t = [t for t in cfg["drawdown_ladder"]["tickers"] if t in prices]
    if lad_t:
        dd = pd.DataFrame({t: (lambda c: c / c.cummax() - 1)(_clip(prices[t], end)) for t in lad_t}).iloc[-HISTORY_DAYS:]
        out["drawdown"] = {"dates": [d.strftime("%Y-%m-%d") for d in dd.index],
                           "series": {t: [_num(v) for v in dd[t]] for t in lad_t},
                           "levels": [lv["drawdown"] for lv in cfg["drawdown_ladder"]["levels"]],
                           "multiples": [lv["extra_multiple"] for lv in cfg["drawdown_ladder"]["levels"]]}
    tk = cfg["two_key"]
    q = prices.get(tk["trend_ticker"])
    if q is not None:
        c = _clip(q, end)
        ma = c.rolling(200).mean()
        tail = pd.DataFrame({"close": c, "ma200": ma}).iloc[-MA_DAYS:]
        out["ma200"] = {"ticker": tk["trend_ticker"], "dates": [d.strftime("%Y-%m-%d") for d in tail.index],
                        "close": [_num(v, 2) for v in tail["close"]], "ma200": [_num(v, 2) for v in tail["ma200"]]}
        monthly = c.resample("ME").last()
        if len(monthly) and monthly.index[-1].to_period("M") == c.index[-1].to_period("M"):
            monthly = monthly.iloc[:-1]                       # 只用已完成的月份，与监控程序一致
        mam = monthly.rolling(tk["ma_months"]).mean()
        hy = _clip(fred["BAMLH0A0HYM2"], end) if "BAMLH0A0HYM2" in fred else None
        sahm = _clip(fred["SAHMREALTIME"], end) if "SAHMREALTIME" in fred else None
        rows = []
        for m in monthly.index[-MONTHS:]:
            vs = monthly[m] / mam[m] - 1 if not math.isnan(mam[m]) else None
            gap = None
            if hy is not None:
                h = hy[hy.index <= m]
                if len(h) >= 252:                              # 12 个月均值至少要一年历史，否则不画
                    gap = float(h.iloc[-1] - h.iloc[-252:].mean())
            sv = None
            if sahm is not None:
                s = sahm[sahm.index <= m]
                sv = float(s.iloc[-1]) if len(s) else None
            rows.append({"month": m.strftime("%Y-%m"), "trend_vs_ma": _num(vs), "trend_on": None if vs is None else bool(vs < 0),
                         "credit_gap": _num(gap, 3), "sahm": _num(sv, 2)})
        out["two_key"] = {"months": rows, "credit_threshold": tk["hy_oas_above_12m_mean_pp"],
                          "sahm_threshold": tk["sahm_threshold"], "ma_months": tk["ma_months"]}
    return out


# ---------------------------------------------------------------- 组装
def fingerprint(latest: dict, fc: dict, ips_text: str) -> str:
    key = json.dumps([VERSION, latest.get("run_at_utc"), fc.get("generated_at_utc"), ips_text], ensure_ascii=False)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def build(root: Path = ROOT, fetcher=None, now: dt.datetime | None = None, force: bool = False) -> dict | None:
    now = now or dt.datetime.now(dt.timezone.utc)
    ips_text = (root / "config/ips.yaml").read_text(encoding="utf-8")
    cfg = yaml.safe_load(ips_text)
    latest = _load_json(root / "reports/latest.json")
    fc = _load_json(root / "reports/forecast_latest.json")
    if not latest.get("etf"):
        raise SystemExit("reports/latest.json 缺失或没有价格数据，不生成决策卡")
    fp = fingerprint(latest, fc, ips_text)
    prev = _load_json(root / OUT)
    if not force and prev.get("fingerprint") == fp and prev.get("complete"):
        log("决策卡输入没有变化，跳过")
        return None

    data_date = max(p["as_of"] for p in latest["etf"].values() if isinstance(p, dict) and p.get("as_of"))
    today_sgt = (now.astimezone(dt.timezone.utc) + dt.timedelta(hours=8)).date()
    entry = entry_section(cfg, latest, today_sgt, dt.date.fromisoformat(data_date))
    ladder = ladder_section(cfg, latest)
    keys = two_key_section(cfg, latest)
    issues = []
    tickers = list(dict.fromkeys(list(cfg["drawdown_ladder"]["tickers"]) + [cfg["two_key"]["trend_ticker"]]))
    prices, fred, issues = (fetcher or default_fetcher)(tickers, ["BAMLH0A0HYM2", "SAHMREALTIME"])
    history = history_section(prices, fred, cfg, pd.Timestamp(data_date))
    complete = not issues and {"drawdown", "ma200", "two_key"} <= set(history)

    dd0 = dt.date.fromisoformat(data_date)
    sessions_after, d = [], dd0
    for _ in range(10):
        d = cal.next_session(d)
        sessions_after.append(d.isoformat())
    out = {
        "schema": VERSION,
        "fingerprint": fp,
        "complete": bool(complete),
        "generated_at_utc": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "monitor_run_at_utc": latest.get("run_at_utc"),
        "data_date": data_date,
        "sessions_after": sessions_after,
        "level": latest.get("level"),
        "verdict": verdict(entry, ladder, keys, latest, today_sgt),
        "entry_plan": entry,
        "ladder": ladder,
        "two_key": keys,
        "watch": {"vix": _num((latest.get("macro") or {}).get("vix"), 2),
                  "vix_term_ratio": _num((latest.get("macro") or {}).get("vix_term_ratio"), 3),
                  "hy_chg_20d": _num((latest.get("macro") or {}).get("hy_oas_chg_20d"), 2),
                  "nfci": _num((latest.get("macro") or {}).get("nfci"), 3)},
        "engine": engine_section(fc, ladder),
        "history": history,
        "data_issues": (latest.get("data_issues") or []) + issues,
        "links": {"repo": "https://github.com/ZDQ-0630/market-monitor",
                  "rules": "https://github.com/ZDQ-0630/market-monitor/blob/main/config/ips.yaml",
                  "forecast_spec": "https://github.com/ZDQ-0630/market-monitor/blob/main/forecast/forecast_spec_v1_2.yaml",
                  "replay": "https://github.com/ZDQ-0630/market-monitor/blob/main/forecast/research/README.md"},
    }
    out = _clean(out)
    p = root / OUT
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    strip = lambda d: {k: v for k, v in d.items() if k != "generated_at_utc"}  # noqa: E731
    if prev and strip(prev) == strip(json.loads(text)):
        log("决策卡内容没有变化，不重写")
        return out
    p.write_text(text, encoding="utf-8")
    log(f"决策卡已生成：数据日 {data_date}，结论 {out['verdict']['status']}，历史 {sorted(history)}，问题 {len(issues)}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Build docs/dashboard.json")
    ap.add_argument("--force", action="store_true", help="输入没变也重新生成")
    args = ap.parse_args()
    build(ROOT, force=args.force)


if __name__ == "__main__":
    main()
