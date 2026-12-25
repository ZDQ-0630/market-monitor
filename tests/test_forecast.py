"""预测引擎的离线测试（合成数据，不访问网络）。运行：python -m pytest -q tests/test_forecast.py"""
import datetime as dt
import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from forecast import calendar as cal
from forecast import engine as E
from forecast import models as M
from forecast import run as R
from forecast import score as S

ROOT = Path(__file__).resolve().parents[1]
UTC = dt.timezone.utc
NY = cal.NY


def _sessions(end: str, n: int) -> pd.DatetimeIndex:
    days = [d for d in pd.bdate_range(end=end, periods=int(n * 1.06) + 30) if cal.is_session(d.date())]
    return pd.DatetimeIndex(days[-n:])


def _returns(n=2600, end="2026-12-11", seed=1) -> pd.Series:
    """GARCH(1,1) + t 分布的合成日收益：有波动聚集，偶有大跌。"""
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    v = 1e-4
    prev = 0.0
    for i in range(n):
        v = 2e-6 + 0.09 * prev ** 2 + 0.89 * v
        prev = 0.0003 + math.sqrt(v) * rng.standard_t(5) / math.sqrt(5 / 3)
        r[i] = prev
    return pd.Series(r, index=_sessions(end, n))


def _extend(r: pd.Series, n: int, seed: int) -> pd.Series:
    """在 r 之后接 n 个交易日的新收益。"""
    days, d = [], r.index[-1].date()
    while len(days) < n:
        d = cal.next_session(d)
        days.append(pd.Timestamp(d))
    ext = _returns(n, seed=seed)
    return pd.concat([r, pd.Series(ext.to_numpy(), index=pd.DatetimeIndex(days))])


def _close(r: pd.Series) -> pd.Series:
    first = r.index[0] - pd.Timedelta(days=1)
    return pd.Series(np.concatenate([[100.0], 100 * np.exp(np.cumsum(r.to_numpy()))]),
                     index=pd.DatetimeIndex([first, *r.index]))


def _iv(r: pd.Series, seed=2) -> pd.Series:
    """类似 VIX：EWMA 年化波动 × 1.15，加一点噪声。"""
    ew = M.ewma_var(r.to_numpy())
    noise = np.random.default_rng(seed).normal(1.0, 0.05, len(r))
    return pd.Series(np.sqrt(ew * 252) * 100 * 1.15 * noise, index=r.index)


def _workdir(tmp_path: Path, panel: list[str] | None = None) -> Path:
    (tmp_path / "forecast").mkdir()
    spec = yaml.safe_load((ROOT / R.SPEC).read_text(encoding="utf-8"))
    if panel is not None:
        spec["panel"]["live"] = {"test": panel}
    (tmp_path / R.SPEC).write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")
    (tmp_path / "data").mkdir()
    for f, cols in (("forecast_ledger.csv", R.LEDGER_COLS), ("forecast_outcomes.csv", R.OUTCOME_COLS)):
        (tmp_path / "data" / f).write_text(",".join(cols) + "\n", encoding="utf-8")   # 空账本，不用仓库里的真实记录
    (tmp_path / "reports").mkdir()
    return tmp_path


def _fetcher(rets: dict[str, pd.Series], with_iv=True, extra_bar: pd.Timestamp | None = None):
    def f(tickers, implied, need):
        prices = {}
        for t in tickers:
            c = _close(rets[t])
            if extra_bar is not None:  # 盘中未完成的日线
                c.loc[extra_bar] = c.iloc[-1] * 1.05
            prices[t] = c
        ivs = {t: _iv(rets[t]) for t in implied} if with_iv else {}
        return prices, ivs, {t: "synthetic" for t in tickers}, []
    return f


def _ledger(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "data/forecast_ledger.csv", dtype={"data_date": str})


def _outcomes(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "data/forecast_outcomes.csv", dtype={"data_date": str, "resolved_date": str})


# ---------------------------------------------------------------- 交易日历
def test_calendar_holidays_deadlines_and_week_end():
    d = dt.date
    assert not cal.is_session(d(2026, 12, 25))                 # 圣诞（周五）
    assert cal.is_week_end_session(d(2026, 12, 24))            # 所以周四是本周最后一个交易日
    assert cal.issue_deadline(d(2026, 12, 24)) == dt.datetime(2026, 12, 28, 9, 30, tzinfo=NY)
    assert not cal.is_session(d(2027, 3, 26))                  # 2027 耶稣受难日
    assert not cal.is_session(d(2027, 6, 18))                  # 六月节落在周六，周五补休
    assert not cal.is_session(d(2027, 7, 5))                   # 独立日落在周日，周一补休
    assert cal.is_session(d(2021, 12, 31))                     # 元旦落在周六时纽交所不补休
    assert cal.is_week_end_session(d(2026, 12, 11)) and not cal.is_week_end_session(d(2026, 12, 10))
    assert cal.issue_deadline(d(2026, 12, 11)) == dt.datetime(2026, 12, 14, 9, 30, tzinfo=NY)
    assert cal.last_closed_session(dt.datetime(2026, 12, 14, 9, 41, tzinfo=NY)) == d(2026, 12, 11)
    assert cal.last_closed_session(dt.datetime(2026, 12, 14, 16, 20, tzinfo=NY)) == d(2026, 12, 14)
    assert cal.friday_of(d(2026, 12, 12)) == d(2026, 12, 18)  # 周六属于下一周（W-FRI）


# ---------------------------------------------------------------- 模型
def test_first_passage_matches_reflection_principle():
    a, s2, T = -math.log(0.9), 1e-4, 20
    expect = 2 * M.norm_cdf(-a / math.sqrt(s2 * T))          # 无漂移时 P = 2Φ(−a/(σ√T))
    assert M.first_passage(a, 0.0, s2, T) == pytest.approx(expect, abs=1e-12)
    assert M.first_passage(a, 0.001, s2, T) < expect < M.first_passage(a, -0.001, s2, T)


def test_forecasts_use_only_data_up_to_t():
    r = _returns(1800)
    iv = _iv(r)
    k = 1500
    full = E.Prepared(r, iv)
    cut = E.Prepared(r.iloc[:k + 1], iv)
    for h in (1, 5, 20, 65):
        for m in full.F[h]:
            a, b = full.F[h][m][k], cut.F[h][m][k]
            assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, rel=1e-12), (h, m)


def _load_replay(tmp_path: Path):
    pytest.importorskip("scipy")
    src = tmp_path / "replay_copy.py"                      # 回放代码导入时会建 results/ 目录，放到临时目录里
    shutil.copy(ROOT / "forecast/research/replay_v1.py", src)
    spec = importlib.util.spec_from_file_location("replay_copy", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_live_engine_matches_replay(tmp_path):
    """实时引擎在某个过去的周度发布日给出的预测，与回放代码在同一天的预测完全一致。"""
    rp = _load_replay(tmp_path)
    r = _returns(2600, seed=5)
    iv = _iv(r, seed=6)
    rows = rp.run_series("X", r, iv)
    wk_dates = r.index[M.weekly_positions(r.index)]
    checked = 0
    for d in wk_dates[[-120, -60, -30]]:                     # 三个已结算的过去周度发布日
        pos = r.index.get_loc(d)
        prep = E.Prepared(r.iloc[:pos + 1], iv)
        live, _ = E.forecasts_at_end(prep, weekly=True)
        val = {(tg, m, f): v for tg, h, m, f, v in live}
        full = E.Path(r)
        for rw in rows:
            if d not in rw["dates"]:
                continue
            j = rw["dates"].get_loc(d)
            tg, m = rw["target"], rw["model"]
            if "p" in rw:                                    # 概率：直接比较
                assert val[(tg, m, "p")] == pytest.approx(rw["p"][j], abs=1e-9), (d, tg, m)
                checked += 1
            elif tg.startswith("q_"):                        # 分位数：比较同一结果下的 pinball 损失
                h = E.HORIZON[tg]
                Rr = float(np.sum(r.to_numpy()[pos + 1: pos + h + 1]))
                q = [val[(tg, m, f)] for f in E.QFIELDS]
                loss = np.mean([(tau - (Rr < qq)) * (Rr - qq) for qq, tau in zip(q, M.TAUS)])
                assert loss == pytest.approx(rw["loss"][j], rel=1e-9), (d, tg, m)
                checked += 1
            elif tg in ("vol_5d", "vol_20d"):                # 方差：比较同一结果下的 QLIKE 损失
                _, _, rv = E.outcome(full, d, tg)
                f = val[(tg, m, "var")]
                assert rv / f - math.log(rv / f) - 1 == pytest.approx(rw["loss"][j], rel=1e-9), (d, tg, m)
                checked += 1
    assert checked > 60


# ---------------------------------------------------------------- 完整流程
def test_issue_weekly_on_friday_idempotent_and_resolve_later(tmp_path):
    root = _workdir(tmp_path, ["SPY", "QQQ", "XLE"])
    rets = {t: _returns(2600, seed=i) for i, t in enumerate(["SPY", "QQQ", "XLE"])}
    now = dt.datetime(2026, 12, 11, 22, 30, tzinfo=UTC)          # 新加坡周六 06:30，数据到周五
    out = R.run(root, fetcher=_fetcher(rets), now=now)
    led = _ledger(root)
    assert out["complete"] and out["data_date"] == "2026-12-11" and not out["late_not_issued"]
    assert set(led["data_date"]) == {"2026-12-11"} and set(led["spec_version"].astype(str)) == {"1.2"}
    assert set(led["target"]) == {"vol_1d", *E.WEEKLY_TARGETS}
    spy = led[led["ticker"] == "SPY"]
    assert set(spy[spy["target"] == "vol_1d"]["model"]) == {"ewma", "har", "implied", "combo"}
    assert set(led[(led["ticker"] == "XLE") & (led["target"] == "vol_1d")]["model"]) == {"ewma", "har", "combo"}
    assert set(spy[spy["target"] == "dd10_65d"]["model"]) == {"uncond", "cond_base_rate", "first_passage"}
    assert len(spy[spy["target"] == "q_20d"]) == 9
    combo = spy[(spy["target"] == "vol_1d") & (spy["model"] == "combo")]["value"].iloc[0]
    parts = spy[(spy["target"] == "vol_1d") & spy["model"].isin(["ewma", "har", "implied"])]["value"]
    assert combo == pytest.approx(parts.mean(), rel=1e-9)

    j = json.loads((root / R.LATEST_JSON).read_text(encoding="utf-8"))
    q = j["weekly"]["SPY"]["q_20d_pct"]["fhs"]
    assert q["q10"] < q["q50"] < q["q90"]
    assert 0 <= j["weekly"]["SPY"]["dd5_20d"]["cond_base_rate"] <= 1
    assert "vol_decile" in j["weekly"]["SPY"]["context"]["dd5_20d"]
    assert "SPY" in (root / R.LATEST_MD).read_text(encoding="utf-8")

    n = len(led)
    R.run(root, fetcher=_fetcher(rets), now=now + dt.timedelta(hours=1))   # 同一数据再跑：不重复写
    assert len(_ledger(root)) == n
    assert R.done(root, now + dt.timedelta(hours=2))

    more = {t: _extend(s, 24, seed=50 + i) for i, (t, s) in enumerate(rets.items())}
    assert more["SPY"].index[-1] == pd.Timestamp("2027-01-19")           # 中间有圣诞、元旦、马丁路德金日
    now2 = dt.datetime(2027, 1, 19, 22, 30, tzinfo=UTC)
    assert not R.done(root, now2)
    out2 = R.run(root, fetcher=_fetcher(more), now=now2)
    oc = _outcomes(root)
    assert set(oc["data_date"]) == {"2026-12-11"}
    assert set(oc["target"]) == {"vol_1d", "vol_5d", "vol_20d", "q_20d", "dd5_20d", "dd10_20d", "up_5d", "up_20d",
                                 "dn3_5d", "gain3_5d", "dn5_20d", "gain5_20d"}
    rr = more["SPY"]
    pos = rr.index.get_loc(pd.Timestamp("2026-12-11"))
    got = oc[(oc["ticker"] == "SPY") & (oc["target"] == "vol_20d")].iloc[0]
    assert got["outcome"] == pytest.approx(float(np.sum(rr.to_numpy()[pos + 1: pos + 21] ** 2)), rel=1e-8)
    assert got["resolved_date"] == rr.index[pos + 20].date().isoformat()
    assert out2["data_date"] == "2027-01-19"
    assert out2["scoreboard"]["vol_1d"]["independent_dates"] == 1
    R.run(root, fetcher=_fetcher(more), now=now2 + dt.timedelta(hours=1))
    assert len(_outcomes(root)) == len(oc)                               # 结果也不重复写


def test_late_forecasts_are_not_issued(tmp_path):
    root = _workdir(tmp_path, ["SPY"])
    rets = {"SPY": _returns(2600)}
    now = dt.datetime(2026, 12, 14, 9, 45, tzinfo=NY)                   # 周一开盘后才跑：周五的预测已过截止
    out = R.run(root, fetcher=_fetcher(rets), now=now)
    assert len(_ledger(root)) == 0
    assert out["late_not_issued"] and "SPY 2026-12-11" in out["late_not_issued"][0]


def test_unfinished_bar_is_ignored(tmp_path):
    root = _workdir(tmp_path, ["SPY"])
    rets = {"SPY": _returns(2600)}
    now = dt.datetime(2026, 12, 14, 5, 0, tzinfo=NY)                    # 周一盘前，数据里却有一根周一的日线
    out = R.run(root, fetcher=_fetcher(rets, extra_bar=pd.Timestamp("2026-12-14")), now=now)
    assert out["data_date"] == "2026-12-11"
    assert set(_ledger(root)["data_date"]) == {"2026-12-11"}


def test_holiday_friday_week_issues_weekly_on_thursday(tmp_path):
    root = _workdir(tmp_path, ["XLE"])
    rets = {"XLE": _returns(2600, end="2026-12-24")}
    now = dt.datetime(2026, 12, 24, 17, 30, tzinfo=NY)                  # 圣诞前一天收盘后
    R.run(root, fetcher=_fetcher(rets), now=now)
    led = _ledger(root)
    assert set(led["data_date"]) == {"2026-12-24"} and "vol_20d" in set(led["target"])


def test_missing_implied_vol_falls_back_to_ewma_har(tmp_path):
    root = _workdir(tmp_path, ["SPY"])
    rets = {"SPY": _returns(2600)}
    now = dt.datetime(2026, 12, 11, 22, 30, tzinfo=UTC)
    out = R.run(root, fetcher=_fetcher(rets, with_iv=False), now=now)
    led = _ledger(root)
    v = led[led["target"] == "vol_1d"].set_index("model")["value"]
    assert "implied" not in v.index
    assert v["combo"] == pytest.approx((v["ewma"] + v["har"]) / 2, rel=1e-9)
    assert any("隐含波动" in x for x in out["data_issues"])


def test_scoreboard_skill_and_coverage():
    led = pd.DataFrame([
        ["2027-01-04", "SPY", "vol_1d", "ewma", "var", 2e-4],
        ["2027-01-04", "SPY", "vol_1d", "combo", "var", 1e-4],
        ["2027-01-04", "SPY", "q_20d", "fhs", "q10", -0.05], ["2027-01-04", "SPY", "q_20d", "fhs", "q50", 0.0],
        ["2027-01-04", "SPY", "q_20d", "fhs", "q90", 0.05],
        ["2027-01-04", "SPY", "q_20d", "uncond", "q10", -0.02], ["2027-01-04", "SPY", "q_20d", "uncond", "q50", 0.0],
        ["2027-01-04", "SPY", "q_20d", "uncond", "q90", 0.02],
        ["2027-01-04", "SPY", "dd5_20d", "uncond", "p", 0.5], ["2027-01-04", "SPY", "dd5_20d", "cond_base_rate", "p", 0.9],
    ], columns=["data_date", "ticker", "target", "model", "field", "value"])
    oc = pd.DataFrame([["2027-01-04", "SPY", "vol_1d", 1e-4], ["2027-01-04", "SPY", "q_20d", 0.03],
                       ["2027-01-04", "SPY", "dd5_20d", 1.0]],
                      columns=["data_date", "ticker", "target", "outcome"])
    sb = S.scoreboard(led, oc)
    assert sb["vol_1d"]["models"]["combo"]["skill_vs_ewma"] == pytest.approx(1.0)
    assert sb["q_20d"]["models"]["fhs"]["cover_10_90"] == 1.0 and sb["q_20d"]["models"]["uncond"]["cover_10_90"] == 0.0
    assert sb["dd5_20d"]["models"]["cond_base_rate"]["skill_vs_uncond"] == pytest.approx(1 - 0.01 / 0.25)
    assert sb["vol_1d"]["independent_dates"] == 1 and not sb["vol_1d"]["ready"]


def test_full_spec_panel_runs(tmp_path):
    root = _workdir(tmp_path)
    spec = yaml.safe_load((root / R.SPEC).read_text(encoding="utf-8"))
    panel = [t for g in spec["panel"]["live"].values() for t in g]
    assert len(panel) == 13
    rets = {t: _returns(1700, seed=i) for i, t in enumerate(panel)}
    out = R.run(root, fetcher=_fetcher(rets), now=dt.datetime(2026, 12, 11, 22, 30, tzinfo=UTC))
    assert out["complete"] and set(_ledger(root)["ticker"]) == set(panel)


# ---------------------------------------------------------------- v1.1：涨跌概率
def test_end_probabilities_match_research_and_are_coherent():
    from forecast.research import updown_study as U
    r = _returns(2600, seed=8)
    r = r.iloc[:int(M.weekly_positions(r.index)[-2]) + 1]                 # 停在某一周的最后一个交易日
    iv = _iv(r, seed=9)
    want = U.run(r, iv, {}, iv).query("date == @r.index[-1]").set_index("h")
    live = {(tg, m): v for tg, h, m, f, v in E.forecasts_at_end(E.Prepared(r, iv), weekly=True)[0] if f == "p"}
    for h, x in ((5, 3), (20, 5), (65, 10), (250, 20)):
        for ev, tg in (("up", f"up_{h}d"), ("dn", f"dn{x}_{h}d"), ("bg", f"gain{x}_{h}d")):
            assert live[(tg, "uncond")] == pytest.approx(want.loc[h, f"base_{ev}"], abs=1e-12), tg
            if h == 250:
                assert (tg, "fhs_c") not in live
            else:
                assert live[(tg, "fhs_c")] == pytest.approx(want.loc[h, f"fhsc_{ev}"], abs=1e-12), tg
        m = "uncond" if h == 250 else "fhs_c"
        assert live[(f"gain{x}_{h}d", m)] <= live[(f"up_{h}d", m)] <= 1 - live[(f"dn{x}_{h}d", m)]


def test_week_issued_by_the_old_version_is_topped_up_before_the_deadline(tmp_path):
    root = _workdir(tmp_path, ["QQQ"])
    rets = {"QQQ": _returns(2600, seed=3)}
    now = dt.datetime(2026, 12, 11, 22, 30, tzinfo=UTC)
    R.run(root, fetcher=_fetcher(rets), now=now)
    full = _ledger(root)
    old = full[~full["target"].isin([*E.TAIL_TARGETS, "up_65d", "up_250d"]) & ~((full["target"].str.startswith("up_")) & (full["model"] == "fhs_c")) & ~(full["target"].str.startswith("q_") & (full["model"] == "fhs_c"))]
    old.to_csv(root / R.LEDGER, index=False)                             # 假装这一周是 v1.0 发的
    out = R.run(root, fetcher=_fetcher(rets), now=now + dt.timedelta(hours=5))
    key = ["target", "model", "field"]
    assert out["issued_rows_this_run"] == len(full) - len(old) and not out["late_not_issued"]
    assert _ledger(root).sort_values(key)["value"].tolist() == pytest.approx(full.sort_values(key)["value"].tolist())
    old.to_csv(root / R.LEDGER, index=False)
    late = R.run(root, fetcher=_fetcher(rets), now=dt.datetime(2026, 12, 14, 15, 0, tzinfo=UTC))   # 过了开盘：不补，也不报迟到
    assert late["issued_rows_this_run"] == 0 and not late["late_not_issued"]


def test_tail_outcomes():
    r = pd.Series([0.0, *[math.log(0.99)] * 5, *[0.0] * 20], index=_returns(26, seed=1).index)
    p, d = E.Path(r), r.index[0]
    assert E.outcome(p, d, "dn3_5d")[2] == 1.0 and E.outcome(p, d, "gain3_5d")[2] == 0.0
    assert E.outcome(p, d, "dn5_20d")[2] == 0.0 and E.outcome(p, d, "up_5d")[2] == 0.0      # 5 天跌 4.9%，不到 5%


def test_early_crash_does_not_inflate_todays_odds():
    """历史从大跌开始时（QQQ 从 1999 年起就是这样），fhs 把漂移算了两遍；fhs_c 贴近历史中位数。"""
    r = _returns(3000, seed=12)
    r = r - r.mean() + 0.0004
    r.iloc[:500] -= 0.0025                                                # 开头两年一路跌
    q = E._quantiles_at_last(E.Prepared(r.iloc[:int(M.weekly_positions(r.index)[-2]) + 1]), 65)
    med = {m: v[1] for m, v in q.items()}
    assert abs(med["fhs_c"] - med["uncond"]) < 0.01 and med["fhs"] - med["uncond"] > 0.015, med


def test_three_month_odds_are_shown_as_history_but_still_scored():
    from forecast.score import scored_model, shown_model
    assert [shown_model(t) for t in ("up_5d", "dn5_20d", "up_65d", "gain10_65d", "up_250d", "q_65d", "dd10_65d")] == \
        ["fhs_c", "fhs_c", "uncond", "uncond", "uncond", "fhs_c", "cond_base_rate"]
    assert scored_model("up_65d") == "fhs_c"


def test_nowcast_runs_midweek_and_reacts_to_a_crash():
    r = _returns(2600, seed=8)
    pos = next(i for i in range(len(r) - 1, 0, -1) if r.index[i].weekday() == 1)      # 停在某个周二
    r = r.iloc[:pos + 1].copy()
    r.iloc[-1] = -0.08
    n = E.nowcast(r, _iv(r, seed=9))
    assert n["data_date"] == r.index[-1].date().isoformat() and n["prev_date"] == r.index[-2].date().isoformat()
    assert n["now"]["dn5_20d"]["fhs_c"] > n["prev"]["dn5_20d"]["fhs_c"] + 0.03 and n["now"]["gain5_20d"]["fhs_c"] > n["prev"]["gain5_20d"]["fhs_c"]
    last_week = E.Prepared(r.iloc[:int(M.weekly_positions(r.index)[-2]) + 1], _iv(r, seed=9))
    weekly = {(t, m): v for t, h, m, f, v in E.forecasts_at_end(last_week, weekly=True)[0]}
    same = E.nowcast(last_week.r, _iv(r, seed=9))["now"]                   # 每周最后一天，两种算法一样
    assert same["up_20d"]["fhs_c"] == pytest.approx(weekly[("up_20d", "fhs_c")], abs=1e-4)
