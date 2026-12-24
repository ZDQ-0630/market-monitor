"""数据源解析函数的离线测试（样本格式取自各官方源的真实返回）。"""
import json

import pandas as pd

from monitor import fetch

TREASURY = (
    'Date,"1 Mo","1.5 Month","2 Mo","3 Mo","4 Mo","6 Mo","1 Yr","2 Yr","3 Yr","5 Yr","7 Yr","10 Yr","20 Yr","30 Yr"\n'
    "11/17/2026,4.09,4.24,4.26,4.33,4.32,4.41,4.60,4.80,4.84,4.90,4.99,5.10,5.50,5.46\n"
    "11/16/2026,4.10,4.19,4.27,4.34,4.33,4.42,4.62,4.83,4.87,4.93,5.01,5.12,5.51,5.46\n"
)
REAL = 'Date,"5 YR","7 YR","10 YR","20 YR","30 YR"\n11/17/2026,2.64,2.76,2.89,3.14,3.28\n'
CBOE = "DATE,OPEN,HIGH,LOW,CLOSE\n11/14/2026,15.1,16.0,14.9,15.5\n11/17/2026,15.5,17.2,15.2,16.8\n"


def test_treasury_parse_and_spread():
    df = fetch.parse_treasury([TREASURY])
    assert df.index.is_monotonic_increasing
    assert df.loc["2026-11-17", "10 YR"] == 5.10
    assert round(df.loc["2026-11-17", "10 YR"] - df.loc["2026-11-17", "3 MO"], 2) == 0.77
    assert fetch.parse_treasury([REAL]).loc["2026-11-17", "10 YR"] == 2.89


def test_cboe_parse():
    s = fetch.parse_cboe(CBOE)
    assert s.iloc[-1] == 16.8 and s.index[-1] == pd.Timestamp("2026-11-17")


def test_fred_parsers():
    s = fetch.parse_fred_csv("observation_date,VIXCLS\n2026-11-16,15.0\n2026-11-17,.\n")
    assert len(s) == 1
    api = json.dumps({"observations": [{"date": "2026-11-16", "value": "3.10"}, {"date": "2026-11-17", "value": "."}]})
    assert fetch.parse_fred_api(api).iloc[-1] == 3.10


def test_bls_and_sahm():
    data = [{"year": "2026", "period": f"M{m:02d}", "value": str(v)}
            for m, v in zip(range(1, 11), [4.0, 4.0, 4.0, 4.1, 4.1, 4.2, 4.4, 4.6, 4.7, 4.8])]
    data += [{"year": "2025", "period": f"M{m:02d}", "value": "4.0"} for m in range(1, 13)]
    data[5]["value"] = "-"  # BLS 缺失月份（如政府停摆期间）用 "-" 表示
    u = fetch.parse_bls(json.dumps({"Results": {"series": [{"data": data}]}}))
    assert u.index[-1] == pd.Timestamp("2026-10-01")
    sahm = fetch.sahm_from_unrate(u)
    # 2026-10 的 3 个月均值 = 4.7，此前 12 个月 3 个月均值最低 = 4.0 → 0.7
    assert round(sahm.iloc[-1], 2) == 0.70


def test_adjusted_close_fills_recent_gaps():
    """当天的 Adj Close 还是空的：用当天原始收盘价；中间的空值：原始收盘价 × 后一天的复权系数。"""
    idx = pd.to_datetime(["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"])
    h = pd.DataFrame({"Close": [100.0, 101.0, 102.0, 103.0],
                      "Adj Close": [99.0, float("nan"), 101.5, float("nan")]}, index=idx)
    s = fetch.adjusted_close(h)
    assert s.iloc[-1] == 103.0            # 当天：用原始收盘价补上
    assert abs(s.iloc[1] - 101.0 * 101.5 / 102.0) < 1e-9
    assert s.iloc[2] == 101.5 and s.iloc[0] == 99.0


def test_adjusted_close_without_adj_column():
    idx = pd.to_datetime(["2026-12-17", "2026-12-18"])
    h = pd.DataFrame({"Close": [15.0, 16.0]}, index=idx)
    assert fetch.adjusted_close(h).tolist() == [15.0, 16.0]


def test_adjusted_close_gap_before_ex_dividend_day():
    """漏掉的那天后面紧跟除息日：系数要扣掉股息，和 Yahoo 的复权算法一致。"""
    idx = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23"])
    h = pd.DataFrame({"Close": [100.0, 100.0, 99.0], "Adj Close": [99.0, float("nan"), 99.0],
                      "Dividends": [0.0, 0.0, 1.0]}, index=idx)
    assert abs(fetch.adjusted_close(h).iloc[1] - 99.0) < 1e-9


def test_missing_day_filled_from_snapshots(tmp_path):
    """2026-12-23 的真实数字：12-22 漏掉时 SOXX 单日算成 -3.0%，补上后是 +1.8%。整行缺失和空值两种都要补。"""
    from monitor.indicators import price_indicators
    snap = tmp_path / "snapshots.csv"
    snap.write_text("run_at_utc,SOXX_asof,SOXX_close\n"
                    "2026-12-21T21:31:26Z,2026-12-21,147.52\n"
                    "2026-12-22T15:00:00Z,2026-12-22,999\n"      # 盘中记下的，不能用
                    "2026-12-22T21:31:25Z,2026-12-22,140.61\n", encoding="utf-8")
    known = fetch.snapshot_closes("SOXX", snap)
    assert known.loc["2026-12-22"] == 140.61
    nan = float("nan")
    idx = pd.to_datetime(["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23"])
    blank = pd.DataFrame({"Close": [148.74, 147.52, nan, 143.13], "Adj Close": [148.74, 147.52, nan, 143.13],
                          "Dividends": 0.0, "Stock Splits": 0.0}, index=idx)
    for h in (blank, blank.drop(idx[2])):
        before = price_indicators(fetch.adjusted_close(h.copy()))["ret_1d"]
        after = price_indicators(fetch.adjusted_close(fetch.fill_missing_closes(h.copy(), known)))["ret_1d"]
        assert round(before, 3) == -0.030 and round(after, 3) == 0.018


def test_missing_day_not_filled_across_split_or_without_records(tmp_path):
    idx = pd.to_datetime(["2026-12-21", "2026-12-23"])
    h = pd.DataFrame({"Close": [100.0, 50.0], "Adj Close": [100.0, 50.0], "Stock Splits": [0.0, 2.0]}, index=idx)
    known = pd.Series([99.0], index=pd.to_datetime(["2026-12-22"]))
    assert len(fetch.fill_missing_closes(h.copy(), known)) == 2
    assert fetch.snapshot_closes("SOXX", tmp_path / "none.csv").empty
