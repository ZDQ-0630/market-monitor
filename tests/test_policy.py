"""政策维度（Kalshi 下一次 FOMC 加息概率）的离线测试。运行：python -m pytest -q tests/test_policy.py

样例数据的结构照 Kalshi 公开接口 2026-12-16 的实际返回（KXFEDDECISION，GET /events?with_nested_markets=true）。"""
import copy
import datetime as dt
import json
import shutil
from pathlib import Path

from monitor import policy, run

ROOT = Path(__file__).resolve().parents[1]
UTC = dt.timezone.utc


def _m(ev, code, label, bid, ask, last, close):
    return {"ticker": f"{ev}-{code}", "yes_sub_title": label, "status": "active", "yes_bid_dollars": bid,
            "yes_ask_dollars": ask, "last_price_dollars": last, "close_time": close}


def _event(ev, strike, close, h0, h25, h26, c25=("0.0000", "0.0100", "0.0100"), c26=("0.0000", "0.0100", "0.0100")):
    return {"event_ticker": ev, "title": "Fed decision", "strike_date": strike, "markets": [
        _m(ev, "C26", "Cut >25bps", *c26, close), _m(ev, "C25", "Cut 25bps", *c25, close),
        _m(ev, "H0", "Fed maintains rate", *h0, close),
        _m(ev, "H25", "Hike 25bps", *h25, close), _m(ev, "H26", "Hike >25bps", *h26, close)]}


EVENTS = [
    _event("KXFEDDECISION-27MAR", "2027-03-17T18:00:00Z", "2027-03-17T17:59:00Z",
           ("0.3700", "0.3800", "0.3700"), ("0.5600", "0.5700", "0.5600"), ("0.0100", "0.0200", "0.0200"),
           c25=("0.0400", "0.0500", "0.0500"), c26=("0.0200", "0.0300", "0.0300")),
    _event("KXFEDDECISION-27JAN", "2027-01-27T19:00:00Z", "2027-01-27T18:59:00Z",
           ("0.1900", "0.2000", "0.2000"), ("0.7800", "0.7900", "0.7900"), ("0.0100", "0.0200", "0.0100")),
]
NOW = dt.datetime(2026, 12, 17, 22, 47, tzinfo=UTC)


def test_next_meeting_hike_prob_sums_hike_bins():
    d, issues = policy.evaluate(EVENTS, NOW)
    assert not issues
    assert d["event_ticker"] == "KXFEDDECISION-27JAN" and d["meeting_date"] == "2027-01-27"
    assert abs(d["hike_prob"] - (0.785 + 0.015)) < 1e-9       # 中间价：加息 25bp 0.785 + 超过 25bp 0.015
    assert d["met"] is False and d["threshold"] == 0.5
    assert {b["kind"] for b in d["bins"]} == {"cut", "hold", "hike"}
    assert d["url"].startswith("https://kalshi.com/")


def test_after_decision_moves_to_following_meeting():
    after = dt.datetime(2027, 1, 27, 19, 0, 1, tzinfo=UTC)   # 1 月会议结果已公布
    d, _ = policy.evaluate(EVENTS, after)
    assert d["meeting_date"] == "2027-03-17" and abs(d["hike_prob"] - 0.58) < 1e-9 and d["met"] is False


def test_below_threshold_scores_one():
    ev = copy.deepcopy(EVENTS)
    jan = ev[1]["markets"]
    jan[2].update(yes_bid_dollars="0.6000", yes_ask_dollars="0.6100", last_price_dollars="0.6000")   # 维持
    jan[3].update(yes_bid_dollars="0.3500", yes_ask_dollars="0.3600", last_price_dollars="0.3500")   # 加息 25bp
    d, _ = policy.evaluate(ev, NOW)
    assert d["met"] is True and abs(d["hike_prob"] - 0.37) < 1e-9


def test_wide_spread_or_missing_quote_uses_last_price():
    assert policy.market_prob({"yes_bid_dollars": "0.10", "yes_ask_dollars": "0.40", "last_price_dollars": "0.30"}) == 0.30
    assert policy.market_prob({"yes_bid_dollars": None, "yes_ask_dollars": "0.40", "last_price_dollars": "0.33"}) == 0.33
    assert abs(policy.market_prob({"yes_bid_dollars": "0.20", "yes_ask_dollars": "0.22"}) - 0.21) < 1e-9


def test_bad_data_is_none_not_guessed():
    ev = copy.deepcopy(EVENTS)
    ev[1]["markets"][3].update(yes_bid_dollars="abc", yes_ask_dollars=None, last_price_dollars=None)
    d, issues = policy.evaluate(ev, NOW)
    assert d is None and "以复核为准" in issues[0]
    ev = copy.deepcopy(EVENTS)
    ev[1]["markets"] = ev[1]["markets"][3:]                    # 只剩加息档位：加总明显不是 100%
    d, issues = policy.evaluate(ev, NOW)
    assert d is None and "加总" in issues[0]
    d, issues = policy.evaluate([], NOW)
    assert d is None and "没有找到" in issues[0]


def test_fetch_failure_does_not_break_run_and_does_not_force_reruns():
    def boom():
        raise RuntimeError("connection refused")
    d, issues = policy.policy_dimension(NOW, fetcher=boom)
    assert d is None and "Kalshi 读取失败" in issues[0]
    assert "缺失" not in issues[0]   # 否则 ran_today 会让每小时的定时重跑一整天


def test_full_run_writes_policy_into_framework(tmp_path):
    from tests.test_pipeline import _fake_fetch
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/ips.yaml", tmp_path / "config/ips.yaml")
    (tmp_path / "data").mkdir()
    now = dt.datetime(2026, 11, 17, 23, 37, tzinfo=UTC)
    out = run.run(tmp_path, fetcher=_fake_fetch, now=now, policy_fetcher=lambda: EVENTS)
    fw = out["framework"]
    assert fw["dims"]["policy"] == 0 and fw["policy"]["meeting_date"] == "2027-01-27"
    assert fw["auto_score"] == fw["data_score"] + 0
    assert set(k for k in fw["dims"]) == {"price", "panic", "credit", "macro", "policy", "theme"}
    assert fw["dims"]["theme"] is None
    latest = json.loads((tmp_path / "reports/latest.json").read_text())
    assert latest["framework"]["policy"]["hike_prob"] == fw["policy"]["hike_prob"]
    head = (tmp_path / "data/snapshots.csv").read_text().splitlines()[0]
    assert "fw_policy" in head and "fw_auto_score" in head and "fw_policy_hike_prob" in head
    md = (tmp_path / "reports/daily/2026-11-18.md").read_text()
    assert "政策✗：Kalshi 2027-01-27 会议加息概率 80%" in md

    # Kalshi 读不到：政策回到“以复核为准”，其余照常
    out = run.run(tmp_path, fetcher=_fake_fetch, now=now + dt.timedelta(days=1))
    assert out["framework"]["dims"]["policy"] is None and out["framework"]["policy"] is None
    assert out["framework"]["auto_score"] == out["framework"]["data_score"]
    assert any("Kalshi 读取失败" in i for i in out["data_issues"])
