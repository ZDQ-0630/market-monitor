"""买卖信号：每个交易日收盘后，把规则状态、预测引擎和历史检验合成一句话——买 / 持有 / 防守。

用法：python -m signals.build

输入：docs/dashboard.json（规则状态、引擎、QQQ 历史价格）、reports/latest.json、config/ips.yaml、config/events.yaml、
      signals/playbook.json（历史统计，由 signals/research/signal_study.py 生成）、data/snapshots.csv、data/signal_log.csv
输出：docs/signal.json（网页和 signals/notify.py 读）、reports/signal_latest.md（人看）、data/signal_log.csv（每个数据日一行）

信号只有三种，全部由 config/ips.yaml 里已有的规则推出，不新增交易规则：
- buy      有一笔按规则该买、还没有记录买入
- hold     没有到期要买的，也没有卖出信号；手上有新钱照常买
- protect  两把钥匙同时转动：卖掉一半核心仓换成短期美债，新钱只买 VOO，暂停纳指和卫星仓；趋势钥匙解除后买回
没有“清仓”信号：规则只卖一半（2026-12-25 用户确认），依据见 signals/research/README.md。
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from forecast import calendar as cal

ROOT = Path(__file__).resolve().parents[1]
OUT, OUT_MD, LOG = "docs/signal.json", "reports/signal_latest.md", "data/signal_log.csv"
SCHEMA = 1
NY, SGT = ZoneInfo("America/New_York"), ZoneInfo("Asia/Singapore")
HORIZON = 65                       # 判断题的期限：65 个交易日，约一个季度（和预测引擎的长期限一致）
NEAR_CREDIT = 0.10                 # 趋势钥匙已转动时，信用离阈值不到 0.10 个百分点就提前提醒
SHOCK_GAP = 20                     # 同一种冲击 20 个交易日内只报第一次
VIX_GAP = 60
PROXY = {"QQQ": "QQQM", "SPY": "VOO"}
LOG_FIELDS = ["data_date", "run_at_utc", "signal", "items", "trend_on", "macro_on", "protect", "credit_gap",
              "vix", "QQQ", "QQQM", "VOO", "events"]
LABEL = {"buy": "买", "hold": "持有", "protect": "防守"}
NOT_ADVICE = "规则和历史统计，不是持牌投资建议"


# ---------------------------------------------------------------- 小工具
def _d(s) -> dt.date:
    return dt.date.fromisoformat(str(s))


def md(d) -> str:
    d = _d(d) if not isinstance(d, dt.date) else d
    return f"{d.month}-{d.day}"


def pct(x: float, nd: int = 0, sign: bool = False) -> str:
    return f"{x * 100:{'+' if sign else ''}.{nd}f}%"


def et_to_sgt(day: dt.date, hhmm: str) -> dt.datetime:
    h, m = map(int, hhmm.split(":"))
    return dt.datetime.combine(day, dt.time(h, m), tzinfo=NY).astimezone(SGT)


def last_session_of_month(d: dt.date) -> dt.date:
    x = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
    while not cal.is_session(x):
        x -= dt.timedelta(days=1)
    return x


def add_sessions(d: dt.date, n: int) -> dt.date:
    for _ in range(n):
        d = cal.next_session(d)
    return d


def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _rows(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- 买：有没有到期、还没买的
def buy_items(dash: dict, latest: dict, cfg: dict, data_date: dt.date, log: list[dict]) -> list[dict]:
    items = []
    e = dash.get("entry_plan") or {}
    fh = e.get("first_half") or {}
    split = "，".join(f"{t} {pct(w)}" for t, w in (e.get("split") or {}).items())
    nxt = cal.next_session(data_date)
    if fh and not fh.get("bought_on"):
        size = f"计划总额的 {pct(fh.get('weight') or 0.5)}（{split}）"
        early = fh.get("early_trigger") or {}
        if fh.get("triggered_on"):
            items.append({"key": "entry_1", "since": fh["triggered_on"], "title": "建仓第一半",
                          "status": f"{md(fh['triggered_on'])} 已触发，还没有记录买入", "size": size})
        elif fh.get("deadline_reached") or early.get("met") or (fh.get("auto_score") or 0) >= (fh.get("trigger_score") or 4):
            items.append({"key": "entry_1", "since": data_date.isoformat(), "title": "建仓第一半",
                          "status": "条件已满足", "size": size})
    elif fh.get("bought_on"):
        for k, s in enumerate(e.get("second_half") or [], 1):
            if not s.get("bought") and _d(s["date"]) <= nxt:          # 下一个交易日到期就提醒，周一到期的周六就能看到
                items.append({"key": f"entry_2_{k}", "since": s["date"], "title": f"建仓第二半第 {k} 次",
                              "status": f"{md(s['date'])} 到期", "size": f"计划总额的 {pct(s['weight'], 1)}（{split}）"})
    # 抄底阶梯：触发当天和之后 4 个交易日内都列出来
    # 键的格式：LADDER_标的_档位*倍数@触发日；一次跳过几档时倍数是合计，从报警原文里读
    levels = cfg["drawdown_ladder"]["levels"]
    hits: dict[str, tuple[str, dt.date]] = {}
    for a in latest.get("alerts") or []:
        if str(a.get("code", "")).startswith("LADDER_") and not a.get("repeat"):
            m = re.search(r"([\d.]+)× 月定投额", a.get("msg", ""))
            hits[a["code"]] = (m.group(1) if m else str(levels[int(a["code"].split("_")[2])]["extra_multiple"]), data_date)
    for r in [r for r in log if r["data_date"] < data_date.isoformat()][-4:]:
        for x in (r.get("items") or "").split(";"):
            m = re.fullmatch(r"(LADDER_[^_]+_\d+)\*([\d.]+)@(\d{4}-\d\d-\d\d)", x)
            if m and len(_sessions_between(_d(m.group(3)), data_date)) <= 4:
                hits.setdefault(m.group(1), (m.group(2), _d(m.group(3))))
    for code, (mult, day) in hits.items():
        _, t, i = code.split("_")
        items.append({"key": f"{code}*{mult}@{day.isoformat()}", "since": day.isoformat(), "title": f"{t} 抄底阶梯第 {int(i) + 1} 档",
                      "status": f"{md(day)} 触发（距高点 {pct(levels[int(i)]['drawdown'])}）", "size": f"额外 {mult}× 月定投额（来自储备）"})
    return items


def _sessions_between(a: dt.date, b: dt.date) -> list[dt.date]:
    out, d = [], a
    while d < b:
        d = cal.next_session(d)
        if d <= b:
            out.append(d)
    return out


# ---------------------------------------------------------------- 卖：离防守还有多远
def month_gate(dash: dict, data_date: dt.date, trend_on: bool | None) -> dict | None:
    """趋势钥匙只看月末收盘。月末收盘 ≥ 前 9 个月月末收盘的平均值，就等于站上 10 个月均线。"""
    h = (dash.get("history") or {}).get("ma200") or {}
    n = int((dash.get("two_key") or {}).get("trend", {}).get("ma_months") or 10)
    ends: dict[str, float] = {}
    for d, c in zip(h.get("dates") or [], h.get("close") or []):
        if c is not None and d <= data_date.isoformat():
            ends[d[:7]] = c
    cur = data_date.isoformat()[:7]
    if cur not in ends or trend_on is None:
        return None
    done = [v for k, v in ends.items() if k < cur]
    if len(done) < n:                                              # 最早一个月可能不完整，所以多留一个月
        return None
    gate, close = sum(done[-(n - 1):]) / (n - 1), ends[cur]
    month_end = last_session_of_month(data_date)
    closed = data_date >= month_end
    will_on = close < gate
    return {"date": month_end.isoformat(), "price": round(gate, 2), "close": round(close, 2),
            "gap": round(gate / close - 1, 4), "closed": closed, "trend_on": bool(trend_on),
            "flips": bool(closed and will_on != bool(trend_on))}


def sell_section(dash: dict, book: dict) -> dict:
    k = dash["two_key"]
    c = k["credit"]
    active, trend_on, macro_on = bool(k["active"]), k["trend"].get("on"), bool(k["macro_on"])
    m = book["sell"]["main"]
    gap = None if c.get("value") is None else round(c["threshold"] - c["value"], 2)
    sold = k.get("sold_on")
    fh = (dash.get("entry_plan") or {}).get("first_half")
    due = active and not sold and not (fh and not fh.get("bought_on"))                  # 还没建仓就没有东西可卖
    back = "等 QQQ 月末收盘回到 10 个月均线上方再买回"
    if due:
        text = f"卖掉一半核心仓（QQQM、VOO 各卖一半），换成短期美债；{back}"
    elif active:
        text = f"{md(sold)} 已卖掉一半核心仓，{back}" if sold else "两把钥匙同时转动，但还没有核心仓可卖"
    else:
        a = "趋势已转动" if trend_on else "趋势没有转动"
        b = ("信用或就业已转动" if macro_on else f"信用还差 {gap:.2f} 个百分点" if gap is not None else "信用数据缺失")
        text = f"没有卖出信号。两把钥匙同时转动时才卖一半核心仓：{a}，{b}"
    p = m["perf"]["1987-2026"]
    return {"active": active, "trend_on": trend_on, "macro_on": macro_on, "credit_gap_to_go": gap, "text": text,
            "due": due, "sold_on": sold,
            "evidence": (f"1987 年以来触发 {m['n']} 次，事后看只有 {m['right']} 次该卖。卖一半换来的是最大回撤从 "
                         f"{pct(p['hold']['max_drawdown'])} 降到 {pct(p['sell_half']['max_drawdown'])}，全期年化差不多"
                         f"（{pct(p['hold']['cagr'], 1)} 和 {pct(p['sell_half']['cagr'], 1)}）；好处主要来自 2000–03 年那种长熊")}


# ---------------------------------------------------------------- 预测
def touch_prob(book: dict, drop: float) -> float:
    """65 个交易日内跌到这个深度的历史比例，在 playbook 的格点之间线性插值。
    不用引擎的回撤概率：回放里 2010 年以后它比平时频率还差（forecast/research/README.md）。"""
    pts = sorted((float(k), v) for k, v in book["touch_65"].items())
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= drop <= x1:
            return round(y0 + (y1 - y0) * (drop - x0) / (x1 - x0), 3)
    return pts[-1][1] if drop > pts[-1][0] else pts[0][1]


def updown_reading(rows: list[dict]) -> str:
    """一句话读法。5 个百分点、±20% 是事先定的分界，不是检验出来的。"""
    d = max((r["up"]["p"] - r["up"]["base"] for r in rows if r["h"] <= 65), key=abs, default=0)
    m = next((r for r in rows if r["h"] == 20), None)
    ratio = (m["dn"]["p"] + m["gain"]["p"]) / max(m["dn"]["base"] + m["gain"]["base"], 1e-9) if m else 1
    way = "方向上和平时差不多" if abs(d) < 0.05 else f"方向上比平时{'好' if d > 0 else '差'}一些"
    return f"{way}，" + ("大涨和大跌都比平时更可能" if ratio >= 1.2 else "大涨和大跌都比平时少见" if ratio <= 0.8 else "波动和平时差不多")


def updown_table(fc: dict) -> list[str]:
    """涨跌概率表（Markdown），网页以外的地方用。"""
    out = []
    cell = lambda c: f"{pct(c['p'])}（{pct(c['base'])}）"                 # noqa: E731
    for tk, rows in (fc.get("updown") or {}).items():
        out += [f"| {tk}（对应 {PROXY[tk]}） | 涨 | 跌 | 大跌 | 大涨 |", "|---|---|---|---|---|"]
        for r in rows:
            down = {k: 1 - v for k, v in r["up"].items()}
            out.append(f"| {r['label']}后（±{pct(r['x'])}） | **{pct(r['up']['p'])}**（{pct(r['up']['base'])}） | {cell(down)} | "
                       f"{cell(r['dn'])} | {cell(r['gain'])} |")
        out.append("")
    return out


def forecast_section(dash: dict, book: dict, sell: dict) -> dict:
    g = dash.get("engine") or {}
    q = next((t for t in g.get("tickers") or [] if t["ticker"] == "QQQ"), {})
    lad = next((x for x in dash.get("ladder") or [] if x["ticker"] == "QQQM"), {})
    nxt = lad.get("next")
    p_rung = touch_prob(book, -nxt["further"]) if nxt and nxt.get("further") is not None else None
    state = {(True, True): "both", (True, False): "trend_only", (False, True): "macro_only"}.get(
        (bool(sell["trend_on"]), sell["macro_on"]), "none")
    out = {"ticker": "QQQ", "data_date": g.get("data_date"), "weekly_date": q.get("weekly_date"),
           "q_20d": q.get("q_20d"), "q_65d": q.get("q_65d"), "vol_20d": q.get("vol_20d"),
           "next_rung": nxt, "rung_65d": p_rung, "state": state, "state_stats": book["state"][state]}
    ud = {t["ticker"]: t["updown"] for t in g.get("tickers") or [] if t.get("updown") and t["ticker"] in PROXY}
    out["updown"] = ud
    out["updown_date"] = q.get("updown_date") or q.get("weekly_date")
    m = next((r for r in ud.get("QQQ") or [] if r["h"] == 20 and r.get("prev")), None)
    out["odds"] = {k: [m["prev"][k], m[k]["p"]] for k in ("up", "dn", "gain")} if m else None      # 前一个交易日 → 现在，一个月后
    out["updown_text"] = ("QQQ 上涨概率：" + "、".join(f"{r['label']} {pct(r['up']['p'])}" for r in ud["QQQ"])
                          + "。" + updown_reading(ud["QQQ"])) if ud.get("QQQ") else None
    parts = []
    if q.get("q_65d"):
        parts.append(f"QQQ 未来约 3 个月，八成可能落在 {q['q_65d']['q10']:+.0f}% 到 {q['q_65d']['q90']:+.0f}%")
    if p_rung is not None:
        parts.append(f"期间跌到 QQQM 下一档 {nxt['price']:.2f}（再跌 {pct(-nxt['further'], 1)}）的可能约 {pct(p_rung)}")
    out["text"] = "；".join(parts) if parts else "预测引擎本周还没有发布区间"
    return out


def history_text(kind: str, book: dict) -> str:
    b = book["baseline"]
    if kind == "entry_1":
        x = book["buy_trigger"]
        return (f"1990 年以来同样的买入信号有 {x['n']} 次：3 个月后 {pct(x['3m']['up'])} 上涨（平时 {pct(b['3m']['up'])}），"
                f"12 个月后 {pct(x['12m']['up'])}（平时 {pct(b['12m']['up'])}）；"
                f"{pct(x['loss5_12m'])} 的情况一年内浮亏超过 5%，最差 {pct(x['worst_12m'])}")
    if kind.startswith("LADDER_"):
        q = {"0": "10", "1": "20", "2": "30"}[re.match(r"LADDER_[^_]+_(\d)", kind).group(1)]
        x = book["ladder"][q]
        return (f"1990 年以来纳指 100 第一次跌到距高点 −{q}% 有 {x['n']} 次：12 个月后 {pct(x['12m']['up'])} 上涨"
                f"（平时 {pct(b['12m']['up'])}），最差 {pct(x['12m']['min'])}")
    x = book["shock"][kind]
    return (f"1990 年以来类似的有 {x['n']} 次：1 个月后 {pct(x['1m']['up'])} 上涨（平时 {pct(b['1m']['up'])}），"
            f"跌超 5% 的 {pct(x['1m']['dn5'])}（{pct(b['1m']['dn5'])}），涨超 5% 的 {pct(x['1m']['gain5'])}（{pct(b['1m']['gain5'])}）；"
            f"12 个月后 {pct(x['12m']['up'])} 上涨（{pct(b['12m']['up'])}）")


# ---------------------------------------------------------------- 大事
def shocks(dash: dict, latest: dict, snaps: list[dict], data_date: dt.date, book: dict) -> list[dict]:
    h = (dash.get("history") or {}).get("ma200") or {}
    c = [x for d, x in zip(h.get("dates") or [], h.get("close") or []) if x is not None and d <= data_date.isoformat()]
    out = []

    def add(code, title):
        out.append({"code": code, "title": title, "history": history_text(code, book)})

    if len(c) > SHOCK_GAP + 6:
        r1 = [c[i] / c[i - 1] - 1 for i in range(len(c) - SHOCK_GAP - 1, len(c))]
        r5 = [c[i] / c[i - 5] - 1 for i in range(len(c) - SHOCK_GAP - 1, len(c))]
        if r1[-1] <= -0.03 and min(r1[:-1]) > -0.03:
            add("day_down_3", f"大跌：QQQ 单日 {pct(r1[-1], 1, True)}")
        if r1[-1] >= 0.03 and max(r1[:-1]) < 0.03:
            add("day_up_3", f"大涨：QQQ 单日 {pct(r1[-1], 1, True)}")
        if r5[-1] <= -0.07 and min(r5[:-1]) > -0.07:
            add("week_down_7", f"大跌：QQQ 5 个交易日 {pct(r5[-1], 1, True)}")
        if r5[-1] >= 0.07 and max(r5[:-1]) < 0.07:
            add("week_up_7", f"大涨：QQQ 5 个交易日 {pct(r5[-1], 1, True)}")
    vix = (latest.get("macro") or {}).get("vix")
    if vix is not None and vix >= 30:
        before = [float(r["vix"]) for r in snaps if r.get("vix") and (r.get("QQQ_asof") or "") < data_date.isoformat()][-VIX_GAP:]
        if before and max(before) < 30:
            add("vix_30", f"恐慌：VIX 升到 {vix:.0f}（≥ 30）")
    return out


def releases(ev_cfg: dict, prev_date: dt.date | None, data_date: dt.date) -> tuple[list[dict], list[dict]]:
    """上一个数据日之后到本数据日之间公布的，和接下来 21 天内排期的一级数据、议息结果。"""
    lo = prev_date or data_date - dt.timedelta(days=1)
    done, nxt = [], []
    for code, days in (ev_cfg.get("events") or {}).items():
        t = ev_cfg["types"][code]
        for s in days:
            d = _d(s)
            row = {"code": code, "name": t["name"], "url": t["url"], "date_et": s, "sgt": et_to_sgt(d, t["time_et"]).strftime("%Y-%m-%d %H:%M")}
            if lo < d <= data_date:
                done.append(row)
            elif data_date < d <= data_date + dt.timedelta(days=21):
                nxt.append(row)
    return sorted(done, key=lambda r: r["sgt"]), sorted(nxt, key=lambda r: r["sgt"])


# ---------------------------------------------------------------- 合成
def evaluate(dash: dict, latest: dict, cfg: dict, ev_cfg: dict, book: dict, log: list[dict], snaps: list[dict],
             now: dt.datetime) -> tuple[dict, dict]:
    data_date = _d(dash["data_date"])
    iso = data_date.isoformat()
    past = [r for r in log if r["data_date"] < iso]
    prev = past[-1] if past else None
    items = buy_items(dash, latest, cfg, data_date, log)
    sell = sell_section(dash, book)
    if sell["sold_on"] and not sell["active"]:                                           # 防守解除，卖掉的一半还没买回
        since = iso
        for r in reversed(past):
            if "core_back" not in (r.get("items") or "").split(";"):
                break
            since = r["data_date"]
        items.append({"key": "core_back", "since": since, "title": "核心仓", "status": "趋势钥匙已解除，该买回卖掉的一半",
                      "size": f"回 {md(sell['sold_on'])} 卖掉的一半（用短期美债换回，恢复 65/35）"})
    fc = forecast_section(dash, book, sell)
    gate = month_gate(dash, data_date, sell["trend_on"])
    code = "protect" if sell["active"] else "buy" if items else "hold"
    voo_only = "；两把钥匙处于触发状态，这笔钱全部买 VOO" if sell["active"] else ""
    opens = et_to_sgt(cal.next_session(data_date), "09:30")
    open_txt = f"下一个开盘 {md(opens.date())} {opens:%H:%M}（新加坡时间）"

    # 一句话结论和“怎么做”
    if code == "protect":
        headline = ("防守：卖掉一半核心仓，换成短期美债" if sell["due"] else "防守中：已卖一半核心仓，等买回" if sell["sold_on"]
                    else "防守：两把钥匙同时转动，新钱只买 VOO")
    elif len(items) == 1:
        headline = f"买：{items[0]['title']}，{items[0]['status']}"
    elif items:
        headline = f"买：有 {len(items)} 笔按规则该买、还没有记录买入"
    else:
        headline = "持有：没有到期要买的，也没有卖出信号"
    todo = ["卖掉一半核心仓（QQQM、VOO 各卖一半），换成短期美债"] if sell["due"] else []
    todo += [f"{x['title']}买{x['size']}" for x in items]
    if todo:
        do = "按你的规则：" + "；".join(todo) + (voo_only if items else "；新钱只买 VOO，暂停 QQQM 和卫星仓") + f"。用限价单，{open_txt}"
    elif code == "protect":
        do = "手上有新钱：只买 VOO。暂停买 QQQM 和卫星仓"
    else:
        do = "手上有新钱就照常按 65/35 买，不用等更低的价格；没有新钱就什么都不做"

    since = min(x["since"] for x in items) if code == "buy" else iso
    if code != "buy":
        for r in reversed(past):
            if r["signal"] != code:
                break
            since = r["data_date"]
    closes = {d: c for d, c in zip(((dash.get("history") or {}).get("ma200") or {}).get("dates") or [],
                                   ((dash.get("history") or {}).get("ma200") or {}).get("close") or [])}
    moved = None
    if code == "buy" and items[0]["key"] == "entry_1":
        base = [c for d, c in sorted(closes.items()) if d < items[0]["since"] and c is not None]   # 触发时看到的那个收盘价
        if base and closes.get(iso):
            moved = round(closes[iso] / base[-1] - 1, 4)

    # QQQ 当天和本周的涨跌（本周 = 和上周最后一个交易日比）；用复权价，所以含分红
    monday = (data_date - dt.timedelta(days=data_date.weekday())).isoformat()
    seq = [(d, c) for d, c in sorted(closes.items()) if c is not None and d <= iso]
    before = [c for d, c in seq if d < monday]
    market = {"day": round(seq[-1][1] / seq[-2][1] - 1, 4) if len(seq) > 1 else None,
              "week": round(seq[-1][1] / before[-1] - 1, 4) if before else None}

    # 接下来看什么
    done, nxt = releases(ev_cfg, _d(prev["data_date"]) if prev else None, data_date)
    watch = []
    if gate and not gate["closed"]:
        if gate["trend_on"]:
            need = f"还差 {pct(gate['gap'], 1)}" if gate["gap"] > 0 else "现在已经满足"
            watch.append(f"{md(gate['date'])} 月末收盘 QQQ ≥ {gate['price']:.2f}（{need}）→ 趋势钥匙解除")
        else:
            room = f"还有 {pct(-gate['gap'], 1)} 的距离" if gate["gap"] < 0 else "现在已经低于"
            watch.append(f"{md(gate['date'])} 月末收盘 QQQ < {gate['price']:.2f}（{room}）→ 趋势钥匙转动")
    e2 = [s for s in (dash.get("entry_plan") or {}).get("second_half") or [] if not s.get("bought") and _d(s["date"]) > cal.next_session(data_date)]
    if e2 and ((dash.get("entry_plan") or {}).get("first_half") or {}).get("bought_on"):
        watch.append(f"{md(e2[0]['date'])} 建仓第二半的下一次（计划总额的 {pct(e2[0]['weight'], 1)}）")
    for r in nxt[:3]:
        t = dt.datetime.strptime(r["sgt"], "%Y-%m-%d %H:%M")
        watch.append(f"{md(t.date())} {t:%H:%M} {r['name']}")

    # 要不要提醒
    reasons = []
    if prev and prev["signal"] != code:
        reasons.append({"code": "signal_change", "title": f"信号变了：{LABEL[prev['signal']]} → {LABEL[code]}" + ("，卖掉一半核心仓" if sell["due"] else ""), "history": sell["evidence"] if code == "protect" else None})
    elif prev:
        old = set(filter(None, (prev.get("items") or "").split(";")))
        fresh = [x for x in items if x["key"] not in old]
        if fresh:
            reasons.append({"code": "new_item", "title": "又有一笔到期：" + "、".join(x["title"] for x in fresh), "history": None})
    if gate and gate["flips"]:
        reasons.append({"code": "month_gate", "title": f"月末收盘确认：趋势钥匙下个交易日{'转动' if not gate['trend_on'] else '解除'}"
                        f"（QQQ {gate['close']:.2f}，门槛 {gate['price']:.2f}）", "history": None})
    if (prev and prev.get("trend_on") in ("True", "False") and (prev["trend_on"] == "True") != bool(sell["trend_on"])
            and "月末收盘确认" not in (prev.get("events") or "")):                # 月末那天没报过（例如那天的数据没到）才补报
        reasons.append({"code": "trend_key", "title": f"趋势钥匙{'转动' if sell['trend_on'] else '解除'}", "history": None})
    if prev and prev.get("macro_on") in ("True", "False") and (prev["macro_on"] == "True") != sell["macro_on"]:
        reasons.append({"code": "macro_key", "title": f"信用/就业钥匙{'转动' if sell['macro_on'] else '解除'}", "history": None})
    left = sell["credit_gap_to_go"]
    if not sell["active"] and sell["trend_on"] and left is not None and 0 < left < NEAR_CREDIT:
        was = float(prev["credit_gap"]) if prev and prev.get("credit_gap") else None
        thr = dash["two_key"]["credit"]["threshold"]
        if was is None or thr - was >= NEAR_CREDIT:
            reasons.append({"code": "near_protect", "title": f"离防守只差 {left:.2f} 个百分点（信用钥匙）", "history": None})
    hits = shocks(dash, latest, snaps, data_date, book)
    reasons += hits
    reasons += [{"code": f"release_{r['code']}", "title": f"{r['name']}已公布", "history": None, "url": r["url"]} for r in done]

    lo_week = (data_date - dt.timedelta(days=6)).isoformat()
    week = [{"date": r["data_date"], "events": r["events"]} for r in past if r["data_date"] >= lo_week and r.get("events")]
    due = add_sessions(data_date, HORIZON)
    questions = [{"id": "up_65", "due": due.isoformat(), "text": f"{due.isoformat()} QQQ 收盘高于 {closes.get(iso)}",
                  "base": book["baseline"]["3m"]["up"], "base_note": "1990 年以来任意一天起算 3 个月后上涨的比例"}]
    if fc["rung_65d"] is not None:
        r = fc["next_rung"]
        questions.append({"id": "rung_65", "due": due.isoformat(),
                          "text": f"{due.isoformat()} 及之前 QQQM 有任何一天收盘 ≤ {r['price']:.2f}（再跌 {pct(-r['further'], 1)}）",
                          "base": fc["rung_65d"], "base_note": "1990 年以来任意一天起算，纳指 100 在 65 个交易日内跌到这个深度的比例"})

    known = [x["key"] for x in items if x["key"] == "entry_1" or x["key"].startswith("LADDER_QQQM_")]   # 统计的是纳指 100，不套用到 VOO
    hist = history_text(known[0], book) if known else None
    if hist is None:
        a, b = book["state"][fc["state"]]["12m"], book["state"]["none"]["12m"]
        name = {"none": "两把钥匙都没转动", "trend_only": "只有趋势钥匙转动", "macro_only": "只有信用/就业钥匙转动", "both": "两把都转动"}[fc["state"]]
        hist = f"{name}时，1987 年以来 12 个月后 {pct(a['up'])} 上涨" + ("" if fc["state"] == "none" else f"（都没转动时 {pct(b['up'])}）")

    out = {
        "schema": SCHEMA, "generated_at_utc": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_date": iso, "send_on_sgt": (data_date + dt.timedelta(days=1)).isoformat(),
        "sessions_after": [add_sessions(data_date, k).isoformat() for k in range(1, 6)],
        "signal": code, "label": LABEL[code], "since": since, "headline": headline,
        "brief": {"do": do, "sell": sell["text"], "updown": fc["updown_text"], "forecast": fc["text"], "history": hist, "watch": watch},
        "market": market, "moved_since_trigger": moved, "items": items, "sell": sell, "forecast": fc, "month_gate": gate,
        "alert": {"notify": bool(reasons), "reasons": reasons}, "week": week,
        "calendar": {"released": done, "next": nxt, "covers_until": str(ev_cfg.get("covers_until"))},
        "questions": questions, "data_issues": dash.get("data_issues") or [], "disclaimer": NOT_ADVICE,
    }
    etf = latest.get("etf") or {}
    px = lambda t: (etf.get(t) or {}).get("close")                      # noqa: E731
    row = {"data_date": iso, "run_at_utc": out["generated_at_utc"], "signal": code, "items": ";".join(x["key"] for x in items),
           "trend_on": sell["trend_on"], "macro_on": sell["macro_on"], "protect": sell["active"],
           "credit_gap": dash["two_key"]["credit"].get("value"), "vix": (latest.get("macro") or {}).get("vix"),
           "QQQ": px("QQQ") and round(px("QQQ"), 2), "QQQM": px("QQQM") and round(px("QQQM"), 2),
           "VOO": px("VOO") and round(px("VOO"), 2),
           "events": "；".join(r["title"] for r in reasons)}
    return out, row


def to_markdown(s: dict) -> str:
    b = s["brief"]
    icon = {"buy": "🟢", "hold": "⚪", "protect": "🔴"}[s["signal"]]
    lines = [f"# {icon} {s['headline']}", "", f"数据：美东 {s['data_date']} 收盘", "",
             f"- 怎么做：{b['do']}", f"- 卖：{b['sell']}", *([f"- 涨跌：{b['updown']}"] if b.get("updown") else []),
             f"- 区间：{b['forecast']}", f"- 历史：{b['history']}"]
    if b["watch"]:
        lines.append("- 接下来看：" + "；".join(b["watch"]))
    if s["alert"]["reasons"]:
        lines += ["", "## 这个数据日的大事", *[f"- {r['title']}" + (f"。{r['history']}" if r.get("history") else "") for r in s["alert"]["reasons"]]]
    if s["forecast"].get("updown"):
        lines += ["", f"## 涨跌概率（截至 {s['forecast']['updown_date']}，括号里是平时）", "", *updown_table(s["forecast"])[:-1]]
    lines += ["", "## 为什么只卖一半、不清仓", f"{s['sell']['evidence']}。详见 `signals/research/README.md`。", "", f"> {s['disclaimer']}。"]
    return "\n".join(lines) + "\n"


def write_log(p: Path, row: dict) -> None:
    """每个数据日一行。同一数据日重跑且内容有变（例如刚记录了买入）时改写最后一行，旧版本在 git 历史里；
    run_at_utc 保留第一次的时间，也就是这个数据日的数据什么时候到的。"""
    rows = _rows(p)
    row = {k: "" if row.get(k) is None else str(row[k]) for k in LOG_FIELDS}
    if rows and rows[-1]["data_date"] == row["data_date"]:
        if all((rows[-1].get(k) or "") == row[k] for k in LOG_FIELDS if k != "run_at_utc"):
            return
        rows[-1] = row | {"run_at_utc": rows[-1]["run_at_utc"]}
    elif rows and rows[-1]["data_date"] > row["data_date"]:
        return
    else:
        rows.append(row)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in LOG_FIELDS} for r in rows)


def build(root: Path = ROOT, now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    dash, latest = _json(root / "docs/dashboard.json"), _json(root / "reports/latest.json")
    cfg = yaml.safe_load((root / "config/ips.yaml").read_text(encoding="utf-8"))
    ev_cfg = yaml.safe_load((root / "config/events.yaml").read_text(encoding="utf-8"))
    book = _json(root / "signals/playbook.json")
    out, row = evaluate(dash, latest, cfg, ev_cfg, book, _rows(root / LOG), _rows(root / "data/snapshots.csv"), now)
    p = root / OUT
    try:
        old = _json(p)
    except (OSError, ValueError):
        old = {}
    strip = lambda d: {k: v for k, v in d.items() if k != "generated_at_utc"}      # noqa: E731
    if strip(old) != strip(json.loads(json.dumps(out, ensure_ascii=False))):
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (root / OUT_MD).write_text(to_markdown(out), encoding="utf-8")
    write_log(root / LOG, row)
    print(f"买卖信号：{out['data_date']} {out['headline']}｜提醒 {len(out['alert']['reasons'])} 条", flush=True)
    return out


if __name__ == "__main__":
    build()
