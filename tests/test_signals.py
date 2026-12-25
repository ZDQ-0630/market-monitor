"""买卖信号的离线测试（合成数据，不访问网络）。运行：python -m pytest -q tests/test_signals.py"""
import copy
import csv
import datetime as dt
import json
from pathlib import Path

import pytest
import yaml

from forecast import calendar as cal
from signals import build as S
from signals import notify as N

ROOT = Path(__file__).resolve().parents[1]
NOW = dt.datetime(2026, 12, 24, 22, 0, tzinfo=dt.timezone.utc)
BOOK = json.loads((ROOT / "signals/playbook.json").read_text(encoding="utf-8"))
CFG = yaml.safe_load((ROOT / "config/ips.yaml").read_text(encoding="utf-8"))
EVENTS = yaml.safe_load((ROOT / "config/events.yaml").read_text(encoding="utf-8"))


def _sessions(end: str, n: int) -> list[str]:
    d, out = dt.date.fromisoformat(end), []
    while len(out) < n:
        if cal.is_session(d):
            out.append(d.isoformat())
        d -= dt.timedelta(days=1)
    return out[::-1]


def _dash(end="2026-12-24", closes=None, trend_on=True, macro_on=False, active=False, credit=0.57, first=None, second=None):
    dates = _sessions(end, 260)
    closes = closes or [600.0] * 260
    fh = {"triggered_on": "2026-12-22", "bought_on": None, "weight": 0.5, "trigger_score": 4, "auto_score": 4,
          "early_trigger": {"met": False}, "deadline_reached": False}
    fh.update(first or {})
    sched = second if second is not None else [{"date": d, "weight": 0.1667, "due": False, "bought": False}
                                               for d in ("2027-01-22", "2027-02-22", "2027-03-22")]
    return {
        "data_date": end, "data_issues": [],
        "entry_plan": {"split": {"QQQM": 0.65, "VOO": 0.35}, "first_half": fh, "second_half": sched},
        "ladder": [{"ticker": "QQQM", "next": {"n": 2, "price": 249.77, "further": -0.1092}},
                   {"ticker": "VOO", "next": {"n": 2, "price": 571.21, "further": -0.1608}}],
        "two_key": {"active": active, "macro_on": macro_on, "trend": {"on": trend_on, "ma_months": 10},
                    "credit": {"value": credit, "threshold": 1.0}, "sahm": {"value": -0.03, "threshold": 0.5}},
        "engine": {"data_date": end, "tickers": [{"ticker": "QQQ", "weekly_date": end, "vol_20d": 26.5,
                                                  "q_20d": {"q10": -7.1, "q50": 3.0, "q90": 9.8},
                                                  "q_65d": {"q10": -8.9, "q50": 8.0, "q90": 20.2}, "updown": UPDOWN}],
                   "mapping": [{"ticker": "QQQM", "horizon": 20, "p": 0.07, "base": 0.11, "note": "x"},
                               {"ticker": "QQQM", "horizon": 65, "p": 0.27, "base": 0.24, "note": "x"}]},
        "history": {"ma200": {"dates": dates, "close": closes}},
    }


def _latest(vix=15.7, alerts=()):
    return {"alerts": list(alerts), "macro": {"vix": vix},
            "etf": {"QQQ": {"close": 680.84}, "QQQM": {"close": 280.38}, "VOO": {"close": 680.68}}}


def _ud(label, h, x, up, dn, gain):
    return {"label": label, "h": h, "x": x, **{k: dict(zip(("p", "base"), v)) for k, v in (("up", up), ("dn", dn), ("gain", gain))}}


UPDOWN = [_ud("1 周", 5, 0.03, (0.56, 0.57), (0.16, 0.13), (0.22, 0.17)), _ud("1 个月", 20, 0.05, (0.61, 0.62), (0.18, 0.14), (0.32, 0.25))]


def _eval(dash=None, latest=None, log=(), snaps=()):
    return S.evaluate(dash or _dash(), latest or _latest(), CFG, EVENTS, BOOK, list(log), list(snaps), NOW)


BOUGHT = {"bought_on": "2026-12-28"}


# ---------------------------------------------------------------- 三种信号
def test_triggered_but_not_bought_stays_a_buy_signal():
    out, row = _eval()
    assert out["signal"] == "buy" and out["since"] == "2026-12-22"
    assert "建仓第一半" in out["headline"] and "计划总额的 50%（QQQM 65%，VOO 35%）" in out["brief"]["do"]
    assert "12-28 22:30" in out["brief"]["do"]                       # 圣诞和周末之后的第一个开盘
    assert "没有卖出信号" in out["brief"]["sell"] and "信用还差 0.43" in out["brief"]["sell"]
    assert "1990 年以来同样的买入信号有 25 次" in out["brief"]["history"]
    # 得分回落也不取消
    out, _ = _eval(_dash(first={"auto_score": 1}))
    assert out["signal"] == "buy"


def test_forecast_uses_the_historical_frequency_for_the_actual_rung():
    out, _ = _eval()
    t = BOOK["touch_65"]
    assert t["0.125"] < out["forecast"]["rung_65d"] < t["0.100"]                  # 再跌 10.92%，在两个格点之间
    assert "八成可能落在 -9% 到 +20%" in out["brief"]["forecast"] and "249.77（再跌 10.9%）" in out["brief"]["forecast"]
    q = {x["id"]: x for x in out["questions"]}
    assert q["rung_65"]["base"] == out["forecast"]["rung_65d"] and q["up_65"]["due"] == "2027-04-01"
    assert S.touch_prob(BOOK, 0.9) == t["0.400"]


def test_hold_after_buying_and_second_half_due_one_session_early():
    out, _ = _eval(_dash(first=BOUGHT))
    assert out["signal"] == "hold" and not out["items"] and "照常按 65/35 买" in out["brief"]["do"]
    assert "只有趋势钥匙转动时" in out["brief"]["history"]
    # 2027-02-22 是周一：周五收盘后的数据（新加坡周六早上）就要提醒
    out, _ = _eval(_dash(end="2027-02-19", first=BOUGHT))
    assert [x["key"] for x in out["items"]] == ["entry_2_1", "entry_2_2"]
    sched = [{"date": "2027-01-22", "weight": 0.1667, "bought": True}, {"date": "2027-02-22", "weight": 0.1667, "bought": False}]
    out, _ = _eval(_dash(end="2027-02-19", first=BOUGHT, second=sched))
    assert [x["key"] for x in out["items"]] == ["entry_2_2"] and "计划总额的 16.7%" in out["brief"]["do"]


def _keys(d, **k):
    d["two_key"].update(k)
    return d


def test_protect_sells_half_then_waits_then_buys_back():
    on = {"active": True, "macro_on": True, "credit": 1.2}
    out, _ = _eval(_dash(**on))                                         # 还没建仓：没有东西可卖，第一半全部买 VOO
    assert out["signal"] == "protect" and not out["sell"]["due"] and "全部买 VOO" in out["brief"]["do"]
    assert "还没有核心仓可卖" in out["brief"]["sell"] and "卖掉一半" not in out["brief"]["do"]

    out, row = _eval(_dash(first=BOUGHT, **on), log=[_row(signal="hold", items="")])
    assert out["headline"] == "防守：卖掉一半核心仓，换成短期美债" and "QQQM、VOO 各卖一半" in out["brief"]["do"] and "新钱只买 VOO" in out["brief"]["do"]
    r = out["alert"]["reasons"]
    assert r[0]["title"] == "信号变了：持有 → 防守，卖掉一半核心仓" and "触发 20 次" in r[0]["history"] and "-74% 降到 -50%" in r[0]["history"]
    title, body = N.compose(out, r, False, "o")
    assert title.startswith("🔴 信号变了") and "成交以后告诉 Claude 日期" in body

    out, _ = _eval(_keys(_dash(first=BOUGHT, **on), sold_on="2026-12-23"))
    assert out["headline"].startswith("防守中：已卖一半") and out["brief"]["do"] == "手上有新钱：只买 VOO。暂停买 QQQM 和卫星仓" and "12-23 已卖掉一半" in out["brief"]["sell"]

    out, row = _eval(_keys(_dash(first=BOUGHT), sold_on="2026-11-10"))   # 钥匙解除，还没买回
    assert out["signal"] == "buy" and [x["key"] for x in out["items"]] == ["core_back"] and "买回 11-10 卖掉的一半" in out["brief"]["do"]
    out2, _ = _eval(_keys(_dash(end="2026-12-28", first=BOUGHT), sold_on="2026-11-10"), log=[row])
    assert out2["items"][0]["since"] == "2026-12-24" and not out2["alert"]["notify"]      # 没买回之前一直是“买”，但不天天打扰


def test_rule_text_matches_the_config():
    tk = yaml.safe_load((ROOT / "config/ips.yaml").read_text(encoding="utf-8"))["two_key"]
    assert tk["core_sell_fraction"] == 0.5 and "卖掉一半核心仓" in tk["action"] and "买回" in tk["resume"]


# ---------------------------------------------------------------- 月末门槛
def test_month_gate_equals_the_ten_month_average_rule():
    dates = _sessions("2026-12-24", 260)
    closes = [500 + 20 * int(d[5:7]) if d[:4] == "2026" else 480.0 for d in dates]
    g = S.month_gate(_dash(closes=closes), dt.date(2026, 12, 24), True)
    nine = [500 + 20 * m for m in range(3, 12)]                       # 3 月到 11 月的月末收盘
    assert g["price"] == pytest.approx(sum(nine) / 9) and g["date"] == "2026-12-31" and not g["closed"]
    x = g["price"]                                                    # 恰好在门槛上 = 恰好等于 10 个月均线
    assert x == pytest.approx((sum(nine) + x) / 10)


def test_month_end_close_confirms_the_flip_once():
    dates = _sessions("2026-12-31", 260)
    closes = [600.0 if d < "2026-12-31" else 650.0 for d in dates]
    out, row = _eval(_dash(end="2026-12-31", closes=closes, first=BOUGHT))
    assert out["month_gate"]["closed"] and any(r["code"] == "month_gate" and "解除" in r["title"] for r in out["alert"]["reasons"])
    # 下一个交易日趋势钥匙真的解除，不再重复报
    out, _ = _eval(_dash(end="2027-01-04", closes=[650.0] * 260, trend_on=False, first=BOUGHT), log=[{k: str(v) for k, v in row.items()}])
    assert not any(r["code"] == "trend_key" for r in out["alert"]["reasons"])
    # 如果月末那天没报过，就补报
    lost = {k: str(v) for k, v in row.items()} | {"events": ""}
    out, _ = _eval(_dash(end="2027-01-04", closes=[650.0] * 260, trend_on=False, first=BOUGHT), log=[lost])
    assert any(r["code"] == "trend_key" for r in out["alert"]["reasons"])


# ---------------------------------------------------------------- 大事提醒
def _row(**kw):
    base = {"data_date": "2026-12-23", "signal": "buy", "items": "entry_1", "trend_on": "True", "macro_on": "False",
            "protect": "False", "credit_gap": "0.6", "vix": "17", "events": ""}
    return {k: str(v) for k, v in (base | kw).items()}


def test_quiet_day_does_not_notify():
    out, _ = _eval(log=[_row()])
    assert out["alert"] == {"notify": False, "reasons": []}


def test_signal_change_shock_vix_release_and_near_protect_notify():
    out, _ = _eval(_dash(first=BOUGHT), log=[_row()])
    assert [r["title"] for r in out["alert"]["reasons"]] == ["信号变了：买 → 持有"]

    closes = [600.0] * 259 + [570.0]                                  # 单日 -5%
    out, _ = _eval(_dash(closes=closes), log=[_row()])
    r = out["alert"]["reasons"]
    assert [x["code"] for x in r] == ["day_down_3"] and "-5.0%" in r[0]["title"] and "1990 年以来类似的有" in r[0]["history"] and "跌超 5% 的" in r[0]["history"]
    closes = [600.0] * 250 + [570.0] + [571.0] * 8 + [545.0]          # 20 个交易日内第二次大跌：单日那条不再报
    out, _ = _eval(_dash(closes=closes), log=[_row()])
    assert "day_down_3" not in [x["code"] for x in out["alert"]["reasons"]]

    snaps = [{"vix": "18", "QQQ_asof": d} for d in _sessions("2026-12-23", 30)]
    out, _ = _eval(latest=_latest(vix=31.2), log=[_row()], snaps=snaps)
    assert [x["code"] for x in out["alert"]["reasons"]] == ["vix_30"]
    out, _ = _eval(latest=_latest(vix=31.2), log=[_row()], snaps=snaps + [{"vix": "30.5", "QQQ_asof": "2026-12-23"}])
    assert not out["alert"]["notify"]

    out, _ = _eval(_dash(end="2027-01-08"), log=[_row(data_date="2027-01-07")])
    r = out["alert"]["reasons"]
    assert r[0]["code"] == "release_NFP" and r[0]["url"].startswith("https://www.bls.gov/") and out["calendar"]["released"][0]["sgt"] == "2027-01-08 21:30"

    out, _ = _eval(_dash(credit=0.93), log=[_row(credit_gap="0.85")])
    assert [x["code"] for x in out["alert"]["reasons"]] == ["near_protect"]
    out, _ = _eval(_dash(credit=0.95), log=[_row(credit_gap="0.93")])
    assert not out["alert"]["notify"]


def test_ladder_item_lasts_a_week_and_keeps_the_combined_multiple():
    alert = {"level": "red", "code": "LADDER_QQQM_1", "msg": "QQQM 越过抄底阶梯第 1–2 档 → 按规则额外投入 1.5× 月定投额（限价单分批执行）"}
    out, row = _eval(_dash(first=BOUGHT), _latest(alerts=[alert]), log=[_row(signal="hold", items="")])
    assert out["signal"] == "buy" and "额外 1.5× 月定投额" in out["brief"]["do"] and "距高点 −20%" in out["brief"]["history"]
    log = [{k: str(v) for k, v in row.items()}]
    out, _ = _eval(_dash(end="2026-12-30", first=BOUGHT), log=log)
    assert out["signal"] == "buy" and not out["alert"]["notify"]
    out, _ = _eval(_dash(end="2027-01-05", first=BOUGHT), log=log)
    assert out["signal"] == "hold"
    out, _ = _eval(_dash(first=BOUGHT), _latest(alerts=[alert | {"repeat": True}]))      # 休市沿用的旧报警不算
    assert out["signal"] == "hold"


# ---------------------------------------------------------------- 日历、日志、整体运行
def test_event_calendar_is_valid_and_not_running_out():
    n = {k: len(v) for k, v in EVENTS["events"].items()}
    assert n == {"FOMC": 7, "CPI": 12, "NFP": 12, "PCE": 12}
    for days in EVENTS["events"].values():
        assert days == sorted(days) and all(cal.is_session(dt.date.fromisoformat(d)) for d in days)
    assert S.et_to_sgt(dt.date(2027, 1, 27), "14:00").strftime("%m-%d %H:%M") == "01-28 03:00"      # 冬令时
    assert S.et_to_sgt(dt.date(2027, 7, 14), "08:30").strftime("%m-%d %H:%M") == "07-14 20:30"      # 夏令时


def test_build_writes_files_and_one_log_row_per_data_date(tmp_path):
    for d in ("docs", "reports", "config", "data", "signals"):
        (tmp_path / d).mkdir()
    (tmp_path / "config/ips.yaml").write_text(yaml.safe_dump(CFG, allow_unicode=True), encoding="utf-8")
    (tmp_path / "config/events.yaml").write_text(yaml.safe_dump(EVENTS, allow_unicode=True), encoding="utf-8")
    (tmp_path / "signals/playbook.json").write_text(json.dumps(BOOK), encoding="utf-8")
    (tmp_path / "reports/latest.json").write_text(json.dumps(_latest()), encoding="utf-8")

    def go(dash, now=NOW):
        (tmp_path / "docs/dashboard.json").write_text(json.dumps(dash), encoding="utf-8")
        return S.build(tmp_path, now=now)

    go(_dash())
    first = (tmp_path / S.OUT).read_text(encoding="utf-8")
    go(_dash(), NOW + dt.timedelta(hours=1))
    assert (tmp_path / S.OUT).read_text(encoding="utf-8") == first       # 内容没变就不重写，不产生空提交
    go(_dash(first=BOUGHT))                                              # 同一数据日记录了买入：改写当天那一行
    go(_dash(end="2026-12-28", first=BOUGHT))
    with (tmp_path / S.LOG).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["data_date"], r["signal"]) for r in rows] == [("2026-12-24", "hold"), ("2026-12-28", "hold")]
    assert rows[0]["run_at_utc"] == "2026-12-24T22:00:00Z"
    text = (tmp_path / S.OUT_MD).read_text(encoding="utf-8")
    assert text.startswith("# ⚪ 持有") and "不是持牌投资建议" in text


class _Resp:
    def raise_for_status(self):
        pass

    def json(self):
        return {"html_url": "https://github.com/o/r/issues/7"}


def test_notify_sends_weekly_and_each_event_once(tmp_path, monkeypatch):
    posts = []
    monkeypatch.setattr(N.requests, "post", lambda url, **k: posts.append((url, k["json"])) or _Resp())
    env = {"GITHUB_TOKEN": "t", "GITHUB_REPOSITORY": "o/r", "GITHUB_REPOSITORY_OWNER": "o"}
    (tmp_path / "docs").mkdir()
    (tmp_path / "data").mkdir()

    def go(out, e=env):
        (tmp_path / "docs/signal.json").write_text(json.dumps(out), encoding="utf-8")
        return N.run(tmp_path, e)

    week, _ = _eval(log=[_row()])                                       # 12-24 是那一周最后一个交易日（周五休市）
    assert go(week, {}) is None and not posts                           # 本地没有令牌：只打印，不记成已发
    assert go(week) and go(week) is None and len(posts) == 1            # 重跑不重复发
    title, body = posts[0][1]["title"], posts[0][1]["body"]
    assert title.startswith("🟢 买：建仓第一半") and body.startswith("@o ") and "**区间**" in body and "**本周**：QQQ" in body and "（含分红）" in body

    calm, _ = _eval(_dash(end="2026-12-28"), log=[_row(data_date="2026-12-24")])
    assert go(calm) is None and len(posts) == 1                         # 平常日子不发
    drop, _ = _eval(_dash(end="2026-12-29", closes=[600.0] * 259 + [570.0], first=BOUGHT), log=[_row(data_date="2026-12-28", signal="hold", items="")])
    assert go(drop) and "大跌：QQQ 单日 -5.0%｜信号不变：持有" in posts[1][1]["title"] and "**区间**" not in posts[1][1]["body"]
    assert title.endswith("｜QQQ 一个月后上涨概率 61%") and "QQQ 上涨概率：1 周 56%、1 个月 61%。方向上和平时差不多，大涨和大跌都比平时更可能" in body
    assert "| 1 个月后（±5%） | **61%**（62%） | 39%（38%） | 18%（14%） | 32%（25%） |" in body and "大跌 |" not in posts[1][1]["body"]
    drop["alert"]["reasons"].append({"code": "macro_key", "title": "晚到的数据", "history": None})
    assert go(drop) and "晚到的数据" in posts[2][1]["title"] and "大跌" not in posts[2][1]["body"]   # 同一天晚到的新事件补发，旧的不重复
    assert go(drop) is None
    jobs, _ = _eval(_dash(end="2027-01-08", first=BOUGHT), log=[_row(data_date="2027-01-07", signal="hold", items="")])
    assert go(jobs) and posts[3][1]["title"].startswith("⚪ 持有") and len(posts) == 4   # 周五碰上非农：合成一条周报
    assert "非农就业已公布，数字见[官方发布](https://www.bls.gov/" in posts[3][1]["body"]
    assert json.loads((tmp_path / N.STATE).read_text()) == {"weekly": "2027-01-08", "alert": {"date": "2027-01-08", "codes": ["release_NFP"]}}


def test_shock_message_shows_how_the_odds_moved():
    for move, word in ((-0.032, "大跌"), (0.031, "大涨")):                 # 好消息和坏消息一样报
        d = _dash(end="2026-12-29", closes=[600.0] * 259 + [600.0 * (1 + move)], first=BOUGHT)
        rows = [dict(UPDOWN[1], prev={"up": 0.64, "dn": 0.12, "gain": 0.24})]
        d["engine"]["tickers"][0].update(updown=rows, updown_date="2026-12-29")
        out, _ = _eval(d, log=[_row(data_date="2026-12-28", signal="hold", items="")])
        title, body = N.compose(out, out["alert"]["reasons"], False, "o")
        assert title.startswith(f"⚪ {word}：QQQ 单日") and "｜一个月后上涨概率 64% → 61%｜信号不变：持有" in title
        assert "上涨 64% → 61%，跌超 5% 12% → 18%，涨超 5% 24% → 32%" in body
    out, _ = _eval(_dash(end="2026-12-31", closes=[600.0] * 259 + [570.0], first=BOUGHT), log=[_row(data_date="2026-12-30", signal="hold", items="")])
    assert "大跌" in N.compose(out, out["alert"]["reasons"], True, "o")[0]      # 周报那天出大事：标题写大事


def test_updown_reading_and_missing_probabilities():
    calm = [_ud("1 个月", 20, 0.05, (0.66, 0.62), (0.05, 0.14), (0.12, 0.25))]
    assert S.updown_reading(calm) == "方向上和平时差不多，大涨和大跌都比平时少见"
    assert S.updown_reading([_ud("3 个月", 65, 0.1, (0.58, 0.70), (0.2, 0.1), (0.3, 0.3))]).startswith("方向上比平时差一些")
    d = _dash()
    d["engine"]["tickers"][0].pop("updown")                               # 预测引擎还没发布：消息照发，只是没有这张表
    out, _ = _eval(d)
    assert out["brief"]["updown"] is None and "上涨概率" not in N.compose(out, [], True, "o")[1] and "涨跌概率" not in S.to_markdown(out)


def test_playbook_matches_what_the_messages_quote():
    b = BOOK["buy_trigger"]
    assert b["n"] == 25 and b["3m"]["up"] == pytest.approx(0.80) and BOOK["baseline"]["3m"]["up"] == pytest.approx(0.70, abs=0.01)
    m = BOOK["sell"]["main"]
    assert (m["n"], m["right"], m["n_2010"], m["right_2010"]) == (20, 5, 11, 2)
    for k in ("day_down_3", "day_up_3", "week_down_7", "week_up_7", "vix_30"):
        assert BOOK["shock"][k]["1m"].keys() >= {"up", "dn5", "gain5"}
    html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    assert 'RAW + "signal.json"' in html and "renderSignal(sig, d) : renderVerdict(d)" in html
