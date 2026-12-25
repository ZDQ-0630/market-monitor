"""决策卡数据生成的离线测试（合成数据，不访问网络）。运行：python -m pytest -q tests/test_dashboard.py"""
import copy
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dashboard import build as B
from forecast import calendar as cal

ROOT = Path(__file__).resolve().parents[1]
UTC = dt.timezone.utc
NOW = dt.datetime(2026, 12, 14, 23, 0, tzinfo=UTC)          # 新加坡 12-15 07:00


def _latest(**over):
    d = {
        "run_at_utc": "2026-12-14T22:40:00Z", "level": "yellow",
        "alerts": [{"level": "yellow", "code": "ONE_KEY", "msg": "只有一把钥匙转动（趋势钥匙），不行动，继续观察"}],
        "etf": {
            "QQQM": {"as_of": "2026-12-11", "close": 263.72, "high": 312.76, "drawdown": 263.72 / 312.76 - 1},
            "VOO": {"as_of": "2026-12-11", "close": 648.43, "high": 716.2, "drawdown": 648.43 / 716.2 - 1},
            "QQQ": {"as_of": "2026-12-11", "close": 640.57, "high": 759.66, "drawdown": -0.1568, "ma200": 685.27,
                    "last_month_end": "2026-11", "trend_below_ma_month_end": True, "close_vs_ma_month": -0.0596},
        },
        "macro": {"vix": 23.25, "vix3m": 24.22, "vix_term_ratio": 0.96, "hy_oas": 3.76, "hy_oas_12m_mean": 2.94,
                  "hy_oas_vs_12m_mean": 0.82, "hy_oas_history_days": 786, "hy_oas_chg_20d": 0.56, "sahm": -0.03,
                  "nfci": -0.42, "as_of": {"BAMLH0A0HYM2": "2026-12-10", "SAHMREALTIME": "2026-11-01"}},
        "framework": {"as_of": "2026-12-11", "episode_low": 608.45, "episode_low_date": "2026-11-20", "days_since_low": 14,
                      "rebound_from_low": 0.0528, "vix_max_in_episode": 35.89, "hy_peak_in_episode": 3.77,
                      "hy_off_peak_pp": 0.01, "sahm": -0.03, "icsa_4w_yoy": -0.139,
                      "dims": {"price": 0, "panic": 1, "credit": 0, "macro": 1, "policy": None, "theme": None},
                      "data_score": 2, "early_trigger": {"days_above_ma200": 0, "required": 5, "met": False}},
        "state": {"ladder": {"QQQM": 0, "VOO": 0}, "two_key_active": False, "keys": {"trend": True, "macro": False}},
        "data_issues": [],
    }
    for k, v in over.items():
        d[k] = v
    return d


def _sessions(end: str, n: int) -> pd.DatetimeIndex:
    days = [x for x in pd.bdate_range(end=end, periods=int(n * 1.06) + 30) if cal.is_session(x.date())]
    return pd.DatetimeIndex(days[-n:])


def _fetcher(calls=None):
    def f(tickers, series):
        if calls is not None:
            calls.append(tuple(tickers))
        idx = _sessions("2026-12-11", 900)
        rng = np.random.default_rng(3)
        path = np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(idx))))
        prices = {}
        for t, last in (("QQQ", 640.57), ("QQQM", 263.72), ("VOO", 648.43)):
            s = pd.Series(path / path[-1] * last, index=idx)
            prices[t] = s if t in tickers else None
        prices = {k: v for k, v in prices.items() if v is not None}
        hy_idx = _sessions("2026-12-11", 600)                  # 约 2.4 年：窗口前几个月不足一年历史
        fred = {"BAMLH0A0HYM2": pd.Series(np.linspace(3.0, 3.8, len(hy_idx)), index=hy_idx),
                "SAHMREALTIME": pd.Series(0.1, index=pd.date_range("2023-01-01", "2026-11-01", freq="MS"))}
        return prices, {k: v for k, v in fred.items() if k in series}, []
    return f


def _root(tmp_path: Path, latest=None, fc=None, ips_edit=None) -> Path:
    (tmp_path / "config").mkdir(parents=True)
    cfg = yaml.safe_load((ROOT / "config/ips.yaml").read_text(encoding="utf-8"))
    cfg["entry_plan"]["first_half"].update(triggered_on=None, bought_on=None)     # 测试从“还没触发”开始，不受真实进度影响
    cfg["entry_plan"]["second_half"]["bought"] = []
    if ips_edit:
        ips_edit(cfg)
    (tmp_path / "config/ips.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/latest.json").write_text(json.dumps(latest or _latest(), ensure_ascii=False), encoding="utf-8")
    if fc is not None:
        (tmp_path / "reports/forecast_latest.json").write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def _build(root, **kw):
    return B.build(root, fetcher=_fetcher(kw.pop("calls", None)), now=kw.pop("now", NOW), **kw)


# ---------------------------------------------------------------- 现在这种状态
def test_current_state_needs_review_and_distances_are_right(tmp_path):
    root = _root(tmp_path)
    out = _build(root)
    v = out["verdict"]
    assert v["status"] == "pending" and v["headline"] == "今天按规则：不用操作" and not v["actions"]
    assert "政策和主线还要再满足 2 项" in v["pending"]
    fh = out["entry_plan"]["first_half"]
    assert fh["data_score"] == 2 and fh["max_possible"] == 4 and not fh["deadline_reached"]
    price = next(d for d in fh["dims"] if d["key"] == "price")
    assert "2026-12-21" in price["eta"]                                  # 再过 6 个交易日满 20 天
    assert fh["early_trigger"]["rise_needed"] == pytest.approx(685.27 / 640.57 - 1, abs=1e-4)
    q = next(r for r in out["ladder"] if r["ticker"] == "QQQM")
    assert q["hit"] == 0 and q["next"]["n"] == 2
    assert q["next"]["price"] == pytest.approx(312.76 * 0.8, abs=0.01)
    assert q["next"]["further"] == pytest.approx(312.76 * 0.8 / 263.72 - 1, abs=1e-4)
    k = out["two_key"]
    assert k["trend"]["on"] is True and not k["macro_on"] and k["credit"]["value"] == pytest.approx(0.82)
    assert out["engine"]["status"] == "awaiting"
    assert out["sessions_after"][0] == "2026-12-14" and len(out["sessions_after"]) == 10
    saved = json.loads((root / B.OUT).read_text(encoding="utf-8"))
    assert saved["data_date"] == "2026-12-11" and saved["complete"]


def test_history_matches_rules_and_skips_when_inputs_unchanged(tmp_path):
    root = _root(tmp_path)
    calls = []
    out = _build(root, calls=calls)
    h = out["history"]
    assert len(h["drawdown"]["dates"]) == B.HISTORY_DAYS and h["drawdown"]["dates"][-1] == "2026-12-11"
    assert set(h["drawdown"]["series"]) == {"QQQM", "VOO"}
    assert max(x for x in h["drawdown"]["series"]["QQQM"] if x is not None) <= 0
    assert len(h["ma200"]["dates"]) == B.MA_DAYS
    months = h["two_key"]["months"]
    assert len(months) == B.MONTHS and months[-1]["month"] == "2026-11"   # 12 月还没走完，不算
    assert months[0]["credit_gap"] is None and months[-1]["credit_gap"] is not None   # 利差历史不足一年时不画
    assert _build(root, calls=calls) is None and len(calls) == 1          # 输入没变：跳过，不再抓数据
    assert _build(root, calls=calls, force=True) is not None and len(calls) == 2


# ---------------------------------------------------------------- 结论的各种情况
def test_early_trigger_deadline_and_score_each_produce_an_action(tmp_path):
    lt = _latest()
    lt["framework"]["early_trigger"] = {"days_above_ma200": 5, "required": 5, "met": True}
    v = _build(_root(tmp_path / "a", latest=lt))["verdict"]
    assert v["status"] == "act" and "连续 5 个交易日站上 200 日线" in v["actions"][0]

    v = _build(_root(tmp_path / "b"), now=dt.datetime(2027, 2, 26, 1, 0, tzinfo=UTC))["verdict"]
    assert v["status"] == "act" and "截止日" in v["actions"][0]

    lt = _latest()
    lt["framework"]["dims"].update(price=1, credit=1)
    lt["state"]["two_key_active"] = True
    v = _build(_root(tmp_path / "c", latest=lt))["verdict"]
    assert v["status"] == "act" and "得分已有 4 分" in v["actions"][0] and "全部买 VOO" in v["actions"][0]
    assert v["standing"] and "降风险状态持续中" in v["standing"][0]


def test_red_alert_is_an_action_and_low_score_cannot_trigger(tmp_path):
    lt = _latest(alerts=[{"level": "red", "code": "LADDER_QQQM_1", "msg": "QQQM 越过抄底阶梯第 2 档", "repeat": True}])
    lt["framework"]["dims"].update(panic=0)                               # 数据维度只剩 1 分
    v = _build(_root(tmp_path, latest=lt))["verdict"]
    assert v["status"] == "act" and v["actions"][0].endswith("（沿用上次，数据未更新）")
    assert any("今天不会因为得分触发" in n for n in v["notes"]) and v["pending"] is None


def test_missing_framework_data_means_review_not_no_trigger(tmp_path):
    lt = _latest()
    lt["framework"]["dims"].update(credit=None, macro=None)
    out = _build(_root(tmp_path, latest=lt))
    assert out["entry_plan"]["first_half"]["data_missing"] == ["credit", "macro"]
    assert out["verdict"]["status"] == "pending" and "缺失的数据维度" in out["verdict"]["pending"]


def test_triggered_first_half_stays_an_action_until_bought(tmp_path):
    def edit(cfg):
        cfg["entry_plan"]["first_half"]["triggered_on"] = "2026-12-22"
    out = _build(_root(tmp_path, ips_edit=edit))                          # 得分只有 2 分：触发过就不取消
    fh = out["entry_plan"]["first_half"]
    assert fh["triggered_on"] == "2026-12-22" and fh["bought_on"] is None and fh["auto_score"] == 2 and fh["dims"]
    assert [s["date"] for s in out["entry_plan"]["second_half"]] == ["2027-01-22", "2027-02-22", "2027-03-22"]
    v = out["verdict"]
    assert v["status"] == "act" and "还没有记录买入" in v["actions"][0] and len(v["actions"]) == 1


def test_second_half_schedule_follows_the_actual_purchase(tmp_path):
    def edit(cfg):
        cfg["entry_plan"]["first_half"].update(triggered_on="2026-12-15", bought_on="2026-12-21")
    out = _build(_root(tmp_path / "a", ips_edit=edit), now=dt.datetime(2027, 1, 25, 1, 0, tzinfo=UTC))
    sched = out["entry_plan"]["second_half"]
    assert [s["date"] for s in sched] == ["2027-01-21", "2027-02-22", "2027-03-22"]   # 从买入日算起；周日顺延到周一
    assert [s["due"] for s in sched] == [True, False, False]
    assert out["verdict"]["status"] == "act" and "建仓第二半第 1 次" in out["verdict"]["actions"][0]   # 过了当天也一直提醒

    def done(cfg):
        edit(cfg)
        cfg["entry_plan"]["second_half"]["bought"] = ["2027-01-21"]
    out = _build(_root(tmp_path / "b", ips_edit=done), now=dt.datetime(2027, 1, 25, 1, 0, tzinfo=UTC))
    assert out["entry_plan"]["second_half"][0]["bought"] and not out["verdict"]["actions"]


def _with_policy(lt, met: bool, prob: float):
    lt["framework"]["dims"]["policy"] = int(met)
    lt["framework"]["policy"] = {"meeting_date": "2027-01-27", "hike_prob": prob, "threshold": 0.5, "met": met,
                                 "read_at_utc": "2026-12-14T22:40:00Z", "url": "https://kalshi.com/markets/kxfeddecision",
                                 "bins": [{"label": "Hike 25bps", "kind": "hike", "prob": prob}]}
    return lt


def test_policy_from_kalshi_counts_in_score_and_cells(tmp_path):
    # 政策未满足：程序算出 2 分，只剩主线待复核，最多 3 分，今天不会因为得分触发
    out = _build(_root(tmp_path / "a", latest=_with_policy(_latest(), False, 0.80)))
    fh = out["entry_plan"]["first_half"]
    assert fh["data_score"] == 2 and fh["auto_score"] == 2 and fh["policy"] == 0
    assert fh["review_dims"] == ["theme"] and fh["max_possible"] == 3 and fh["need_from_judgment"] == 2
    pol = next(d for d in fh["dims"] if d["key"] == "policy")
    assert pol["ok"] == 0 and "2027-01-27 会议加息概率 80%" in pol["now"] and pol["source"]["name"] == "Kalshi"
    v = out["verdict"]
    assert v["pending"] is None and any("政策未满足，共 2 分" in n and "就算主线满足也只有 3 分" in n for n in v["notes"])

    # 政策满足：3 分 + 主线待复核
    out = _build(_root(tmp_path / "b", latest=_with_policy(_latest(), True, 0.30)))
    fh = out["entry_plan"]["first_half"]
    assert fh["auto_score"] == 3 and fh["max_possible"] == 4 and fh["need_from_judgment"] == 1
    assert out["verdict"]["status"] == "pending" and "主线还要再满足 1 项" in out["verdict"]["pending"]

    # 数据 3 分 + 政策 1 分 = 4 分：直接触发
    lt = _with_policy(_latest(), True, 0.30)
    lt["framework"]["dims"].update(price=1)
    v = _build(_root(tmp_path / "c", latest=lt))["verdict"]
    assert v["status"] == "act" and "得分已有 4 分" in v["actions"][0]


def test_policy_unreadable_falls_back_to_review(tmp_path):
    out = _build(_root(tmp_path, latest=_latest()))          # 旧格式：没有 policy 字段
    fh = out["entry_plan"]["first_half"]
    assert fh["auto_score"] == fh["data_score"] == 2 and fh["policy"] is None
    assert fh["review_dims"] == ["theme", "policy"] and fh["max_possible"] == 4
    assert out["verdict"]["status"] == "pending" and "政策和主线还要再满足 2 项" in out["verdict"]["pending"]
    pol = next(d for d in fh["dims"] if d["key"] == "policy")
    assert pol["ok"] is None and "以 Claude 18:23 的复核为准" in pol["now"]


# ---------------------------------------------------------------- 引擎参考
def test_engine_numbers_map_to_the_next_ladder_rung(tmp_path):
    fc = {"data_date": "2026-12-11", "generated_at_utc": "2026-12-12T00:00:00Z",
          "daily": {"QQQ": {"data_date": "2026-12-11", "vol_1d_ann_pct": {"combo": 34.6}},
                    "SPY": {"data_date": "2026-12-11", "vol_1d_ann_pct": {"combo": 22.4}}},
          "weekly": {t: {"data_date": "2026-12-11", "vol_20d_ann_pct": {"combo": 30.0},
                         "q_20d_pct": {"fhs": {"q10": -10.5, "q50": 1.9, "q90": 12.3}},
                         "q_65d_pct": {"fhs": {"q10": -16.7, "q50": 5.9, "q90": 24.2}},
                         "dd5_20d": {"cond_base_rate": 0.41, "uncond": 0.27, "first_passage": 0.57},
                         "dd10_20d": {"cond_base_rate": 0.16, "uncond": 0.09},
                         "dd10_65d": {"cond_base_rate": 0.30, "uncond": 0.23},
                         "up_5d": {"uncond": 0.57, "cond_base_rate": 0.55, "fhs": 0.60, "fhs_c": 0.56}, "dn3_5d": {"uncond": 0.13, "fhs_c": 0.16},
                         "gain3_5d": {"uncond": 0.17, "fhs_c": 0.22}, "up_250d": {"uncond": 0.79},
                         "dn20_250d": {"uncond": 0.12}, "gain20_250d": {"uncond": 0.45}} for t in ("QQQ", "SPY")},
          "scoreboard": {"vol_1d": {"independent_dates": 3, "min_independent_dates": 250, "ready": False, "models": {}}}}
    out = _build(_root(tmp_path, fc=fc))
    g = out["engine"]
    assert g["status"] == "live" and g["tickers"][0]["q_20d"]["q10"] == -10.5
    qm = [m for m in g["mapping"] if m["ticker"] == "QQQM"]
    assert [m["target"] for m in qm] == ["dd5_20d"] and qm[0]["note"] == "门槛基本一致" and qm[0]["p"] == 0.41
    voo = [m for m in g["mapping"] if m["ticker"] == "VOO"]
    assert [m["target"] for m in voo] == ["dd10_20d", "dd10_65d"] and "偏高" in voo[0]["note"]
    assert g["scoreboard"][0] == {"target": "vol_1d", "name": "次日波动", "n": 3, "need": 250, "ready": False,
                                  "skill": None, "auxiliary": False}
    assert [c["grade"] for c in g["credibility"]] == ["good", "fair", "weak", "good", "none"]
    ud = g["tickers"][0]["updown"]                                        # 没发布的期限不显示；1 年期只有历史频率
    assert [r["label"] for r in ud] == ["1 周", "1 年"]
    assert ud[0]["up"] == {"p": 0.56, "base": 0.57} and ud[0]["dn"]["p"] == 0.16 and ud[1]["up"] == {"p": 0.79, "base": 0.79}


def test_no_mapping_when_next_rung_is_too_far(tmp_path):
    lt = _latest()
    lt["state"]["ladder"]["VOO"] = -1                                    # VOO 第 1 档还没触发：只差 0.6%
    lt["etf"]["QQQM"] = dict(lt["etf"]["QQQM"], close=312.76 * 0.98, drawdown=-0.02)
    lt["state"]["ladder"]["QQQM"] = 0                                     # 第 2 档还要再跌约 18%
    out = _build(_root(tmp_path, latest=lt))
    qm = [m for m in out["engine"]["mapping"] if m["ticker"] == "QQQM"]
    assert qm[0]["target"] is None and "没有对应的已登记预测目标" in qm[0]["note"]
    voo = next(r for r in out["ladder"] if r["ticker"] == "VOO")
    assert voo["next"]["n"] == 1 and voo["next"]["further"] == pytest.approx(716.2 * 0.9 / 648.43 - 1, abs=1e-4)


# ---------------------------------------------------------------- 页面
def test_page_reads_the_generated_file():
    html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    assert "raw.githubusercontent.com/ZDQ-0630/market-monitor/main/docs/dashboard.json" in html
    assert "./dashboard.json" in html and (ROOT / "docs/vendor/chart.umd.min.js").exists()
    assert (ROOT / "docs/.nojekyll").exists()
