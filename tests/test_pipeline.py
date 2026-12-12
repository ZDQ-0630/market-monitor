"""离线测试：用合成数据跑完整流程，不访问网络。运行：python -m pytest -q"""
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from monitor import indicators, report, rules, run

ROOT = Path(__file__).resolve().parents[1]


def _prices(end="2026-11-17", crash=0.0, n=900, seed=0):
    idx = pd.bdate_range(end=end, periods=n)
    rng = np.random.default_rng(seed)
    p = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n)))
    if crash:  # 最后 120 天线性下跌 crash 比例
        p[-120:] = p[-121] * np.linspace(1, 1 - crash, 120)
    return pd.Series(p, idx)


def _fred(end="2026-11-17", hy_jump=0.0, sahm=0.2):
    idx = pd.bdate_range(end=end, periods=400)
    hy = pd.Series(3.0, idx)
    if hy_jump:
        hy.iloc[-30:] = 3.0 + hy_jump
    const = lambda v: pd.Series(v, idx)  # noqa: E731
    return {"VIXCLS": const(18.0), "VXVCLS": const(20.0), "BAMLH0A0HYM2": hy, "T10Y3M": const(0.5),
            "DFII10": const(1.8), "DGS10": const(4.2), "NFCI": const(-0.4),
            "SAHMREALTIME": const(sahm), "DTWEXBGS": const(120.0), "BAA10Y": const(1.6)}


def _cfg():
    import yaml
    return yaml.safe_load((ROOT / "config/ips.yaml").read_text(encoding="utf-8"))


def test_month_end_trend_uses_completed_month_only():
    s = _prices()
    p = indicators.price_indicators(s, 10)
    assert p["last_month_end"] == "2026-10"  # 11 月未走完，不参与趋势判断
    assert -1 < p["drawdown"] <= 0


def test_ladder_fires_once_then_silent():
    cfg = _cfg()
    px = {"QQQM": indicators.price_indicators(_prices(crash=0.25), 10)}
    macro = indicators.macro_indicators(_fred())
    a1, st = rules.evaluate(px, macro, cfg, {})
    assert any(a["code"].startswith("LADDER_QQQM") for a in a1)
    a2, _ = rules.evaluate(px, macro, cfg, st)
    assert not any(a["code"].startswith("LADDER_QQQM") for a in a2)  # 同一档不重复报警


def test_two_key_requires_both():
    cfg = _cfg()
    crash = {"QQQ": indicators.price_indicators(_prices(crash=0.3), 10)}
    calm = indicators.macro_indicators(_fred())
    stress = indicators.macro_indicators(_fred(hy_jump=1.5))
    a, _ = rules.evaluate(crash, calm, cfg, {})
    assert not any(x["code"] == "TWO_KEY_ON" for x in a)
    assert any(x["code"] == "ONE_KEY" for x in a)
    a, st = rules.evaluate(crash, stress, cfg, {})
    assert any(x["code"] == "TWO_KEY_ON" for x in a) and st["two_key_active"]


def test_full_run_offline(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/ips.yaml", tmp_path / "config/ips.yaml")
    (tmp_path / "data").mkdir()

    def fake_fetch(cfg):
        u = cfg["universe"]
        tick = u["core"] + u["satellite"] + u["reference"]
        return _fred(), {t: _prices(seed=i) for i, t in enumerate(tick)}, []

    now = dt.datetime(2026, 11, 17, 23, 37, tzinfo=dt.timezone.utc)
    out = run.run(tmp_path, fetcher=fake_fetch, now=now)
    assert out["run_date_sgt"] == "2026-11-18"
    assert (tmp_path / "reports/latest.json").exists()
    assert (tmp_path / "reports/daily/2026-11-18.md").exists()
    latest = json.loads((tmp_path / "reports/latest.json").read_text())
    assert latest["framework"]["ticker"] == "QQQ" and set(latest["framework"]["dims"]) == {
        "price", "panic", "credit", "macro", "policy", "theme"}
    assert latest["technical"]["rsi14"] is not None
    et = latest["framework"]["early_trigger"]
    assert et["required"] == 5 and et["met"] == (et["days_above_ma200"] >= 5)
    assert "fw_data_score" in (tmp_path / "data/snapshots.csv").read_text().splitlines()[0]
    md = (tmp_path / "reports/daily/2026-11-18.md").read_text()
    assert "抄底框架" in md and "- 抄底阶梯：" in md and "{'" not in md
    assert "信用备用读数（只显示，不触发规则）：Baa−10Y 1.60%" in md
    assert not any("高收益债利差只有" in i for i in latest["data_issues"])  # 400 天历史，不提示
    # 第二次运行：数据日期未变 → 不重复报警，并记录数据问题
    out2 = run.run(tmp_path, fetcher=fake_fetch, now=now + dt.timedelta(days=1))
    assert all(a.get("repeat") for a in out2["alerts"]) and any("未更新" in i for i in out2["data_issues"])
    assert len(out2["alerts"]) == len(out["alerts"])  # 同日重跑不会吞掉报警
    assert len((tmp_path / "data/snapshots.csv").read_text().strip().splitlines()) == 3


def _setup(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/ips.yaml", tmp_path / "config/ips.yaml")
    (tmp_path / "data").mkdir()


def _fake_fetch(cfg):
    u = cfg["universe"]
    tick = u["core"] + u["satellite"] + u["reference"]
    return _fred(), {t: _prices(seed=i) for i, t in enumerate(tick)}, []


def test_same_day_rerun_keeps_one_snapshot_row(tmp_path):
    _setup(tmp_path)

    def crash_fetch(cfg):  # 让阶梯报警真的触发，检验同日重跑时报警原样保留
        u = cfg["universe"]
        return _fred(), {t: _prices(seed=i, crash=0.25) for i, t in enumerate(u["core"] + u["satellite"] + u["reference"])}, []

    now = dt.datetime(2026, 11, 17, 23, 37, tzinfo=dt.timezone.utc)  # 新加坡 11-18 07:37
    out1 = run.run(tmp_path, fetcher=crash_fetch, now=now)
    assert any(a["code"].startswith("LADDER_") for a in out1["alerts"])
    out2 = run.run(tmp_path, fetcher=crash_fetch, now=now + dt.timedelta(hours=5))  # 同一新加坡日期重跑
    assert any("同日重跑" in i for i in out2["data_issues"])
    assert not any("日期未更新" in i for i in out2["data_issues"])
    assert out2["alerts"] == out1["alerts"] and not any(a.get("repeat") for a in out2["alerts"])  # 报警原样保留
    assert len((tmp_path / "data/snapshots.csv").read_text().strip().splitlines()) == 2  # 表头 + 1 行


def test_skip_if_done_only_after_complete_run_today(tmp_path):
    _setup(tmp_path)
    now = dt.datetime(2026, 11, 17, 23, 37, tzinfo=dt.timezone.utc)
    assert not run.ran_today(tmp_path, now)  # 还没有 latest.json
    run.run(tmp_path, fetcher=_fake_fetch, now=now)
    assert run.ran_today(tmp_path, now + dt.timedelta(hours=4))  # 同日备用定时 → 跳过
    assert not run.ran_today(tmp_path, now + dt.timedelta(days=1))  # 第二天 → 照常运行
    p = tmp_path / "reports/latest.json"
    d = json.loads(p.read_text())
    d["data_issues"] = ["QQQ 价格缺失：timeout"]
    p.write_text(json.dumps(d, ensure_ascii=False))
    assert not run.ran_today(tmp_path, now + dt.timedelta(hours=4))  # 上次有缺失 → 允许补跑


def test_expected_data_date():
    # 新加坡周六 07:37 = 美东周五 18:37，应有周五收盘
    assert run.expected_data_date(dt.datetime(2026, 12, 11, 23, 37, tzinfo=dt.timezone.utc)) == "2026-12-11"
    # 新加坡周六 03:26 = 美东周五 14:26（盘中），应有的只是周四收盘
    assert run.expected_data_date(dt.datetime(2026, 12, 11, 19, 26, tzinfo=dt.timezone.utc)) == "2026-12-10"
    # 新加坡周一 11:17 = 美东周日，应有周五收盘
    assert run.expected_data_date(dt.datetime(2026, 12, 14, 3, 17, tzinfo=dt.timezone.utc)) == "2026-12-11"


def test_skip_if_done_reruns_when_data_is_behind(tmp_path):
    """推迟到美股盘中的运行被记成今天，但数据只到前一天：后面的定时不能跳过。"""
    _setup(tmp_path)
    p = tmp_path / "reports/latest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    late = dt.datetime(2026, 12, 11, 19, 26, tzinfo=dt.timezone.utc)  # 新加坡 12-12 03:26
    d = {"run_date_sgt": "2026-12-12", "data_issues": [],
         "etf": {"QQQ": {"as_of": "2026-12-10"}, "VOO": {"as_of": "2026-12-10"}}}
    p.write_text(json.dumps(d))
    assert run.ran_today(tmp_path, late + dt.timedelta(minutes=5))       # 盘中再触发：数据已是应有的，跳过
    assert not run.ran_today(tmp_path, dt.datetime(2026, 12, 11, 23, 37, tzinfo=dt.timezone.utc))  # 07:37 主运行
    assert not run.ran_today(tmp_path, dt.datetime(2026, 12, 12, 3, 17, tzinfo=dt.timezone.utc))   # 11:17 备用
    d["etf"]["QQQ"]["as_of"] = d["etf"]["VOO"]["as_of"] = "2026-12-11"
    p.write_text(json.dumps(d))
    assert run.ran_today(tmp_path, dt.datetime(2026, 12, 12, 3, 17, tzinfo=dt.timezone.utc))       # 补到周五收盘后才跳过


def test_unfinished_us_session_bar_is_dropped():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-01"]))
    during = dt.datetime(2026, 12, 1, 16, 0, tzinfo=dt.timezone.utc)  # 美东 11:00，盘中
    after = dt.datetime(2026, 12, 1, 21, 30, tzinfo=dt.timezone.utc)  # 美东 16:30，已收盘
    backup = dt.datetime(2026, 12, 2, 3, 17, tzinfo=dt.timezone.utc)  # 新加坡 12-02 11:17 备用运行
    assert run.drop_unfinished_bar(s, during).index[-1] == pd.Timestamp("2026-11-30")
    assert run.drop_unfinished_bar(s, after).index[-1] == pd.Timestamp("2026-12-01")
    assert len(run.drop_unfinished_bar(s, backup)) == 3


def test_backup_credit_reading_never_changes_rules():
    cfg = _cfg()
    px = {"QQQ": indicators.price_indicators(_prices(crash=0.3), 10)}
    calm = _fred()
    calm["BAA10Y"] = calm["BAA10Y"].copy()
    calm["BAA10Y"].iloc[-30:] = 4.0  # Baa 利差大幅走阔，但它只是备用读数
    macro = indicators.macro_indicators(calm)
    assert macro["baa10y"] == 4.0 and macro["baa10y_vs_12m_mean"] > 0
    assert macro["hy_oas_history_days"] == 400
    a, st = rules.evaluate(px, macro, cfg, {})
    assert not any(x["code"] == "TWO_KEY_ON" for x in a) and st["keys"]["macro"] is False


def test_short_hy_history_is_flagged(tmp_path):
    _setup(tmp_path)

    def short_hy_fetch(cfg):
        fred = _fred()
        fred["BAMLH0A0HYM2"] = fred["BAMLH0A0HYM2"].iloc[-200:]  # 只剩 200 个交易日
        u = cfg["universe"]
        return fred, {t: _prices(seed=i) for i, t in enumerate(u["core"] + u["satellite"] + u["reference"])}, []

    now = dt.datetime(2026, 11, 17, 23, 37, tzinfo=dt.timezone.utc)
    out = run.run(tmp_path, fetcher=short_hy_fetch, now=now)
    assert any("高收益债利差只有 200 个交易日" in i for i in out["data_issues"])


def test_rule_status_is_readable():
    st = {"keys": {"trend": True, "macro": False}, "two_key_active": False, "ladder": {"QQQM": 0, "VOO": -1}}
    md = report.to_markdown("2026-12-02", "yellow", [], {}, {}, st, [], ladder_levels=[-0.10, -0.20, -0.30])
    assert "趋势 已转动｜宏观 未转动" in md and "降风险状态：未触发" in md
    assert "QQQM 已触发到第 1 档（-10%）" in md and "VOO 未触发" in md
    assert "{'" not in md  # 不再输出原始字典
