"""일봉으로 진짜 100일·200일 이동평균선과 월 거래량을 계산해 월말 값만 저장
work/ma100.csv : 각 달 마지막 거래일의 100일 이동평균(수정주가, 그날까지의 과거 100거래일만 사용)
work/ma200.csv : 같은 방식의 200일 이동평균
work/vol.csv   : 각 달 거래량 합계
work/jump.csv  : 각 달 하루 최대 상승률(수정주가 기준)
월봉(adj.csv)과 같은 형식(행=월, 열=티커). 실패하면 분석은 5개월선 근사로 넘어감
"""
import os, sys, time
import pandas as pd
import yfinance as yf

WORK = "work"
START = "2015-03-01"  # 2016년 초부터 200거래일이 쌓이도록
os.makedirs(os.path.join(WORK, "yfcache"), exist_ok=True)
yf.set_tz_cache_location(os.path.join(WORK, "yfcache"))


def to_month(x, how):
    x.index = x.index.to_period("M").to_timestamp()
    g = x.groupby(level=0)
    if how == "last":
        return g.last()
    if how == "max":
        return g.max()
    return g.sum(min_count=1)


def monthly(px, vol):
    idx = pd.to_datetime(px.index)
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    px.index = idx
    px = px.astype(float).sort_index()
    out = {}
    for w in (100, 200):
        ma = px.rolling(w, min_periods=w).mean().where(px.notna())  # 그날 거래가 없으면 값 없음
        out[w] = to_month(ma, "last")
    ret = px.pct_change(fill_method=None)
    out["jump"] = to_month(ret, "max")
    if vol is not None:
        vol = vol.astype(float)
        vol.index = idx
        out["vol"] = to_month(vol.sort_index(), "sum")
    return out


def main():
    adj = pd.read_csv(os.path.join(WORK, "adj.csv"), index_col=0, nrows=1)
    tickers = list(adj.columns)
    print("tickers:", len(tickers), flush=True)
    res, B = {100: [], 200: [], "vol": [], "jump": []}, 120
    t0 = time.time()
    for i in range(0, len(tickers), B):
        chunk = tickers[i:i + B]
        for attempt in range(3):
            try:
                df = yf.download(chunk, start=START, interval="1d", auto_adjust=False, actions=False,
                                 progress=False, threads=True, group_by="column")
                if isinstance(df.columns, pd.MultiIndex):
                    lv = df.columns.get_level_values(0)
                    px = df["Adj Close"] if "Adj Close" in lv else None
                    vol = df["Volume"] if "Volume" in lv else None
                else:
                    px = df[["Adj Close"]].rename(columns={"Adj Close": chunk[0]}) if "Adj Close" in df else None
                    vol = df[["Volume"]].rename(columns={"Volume": chunk[0]}) if "Volume" in df else None
                if px is not None and len(px):
                    for k, v in monthly(px, vol).items():
                        res[k].append(v)
                break
            except Exception as ex:
                print("retry", i, ex, flush=True)
                time.sleep(15)
        print(f"{min(i + B, len(tickers))}/{len(tickers)} {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > 3600:
            print("시간 초과 — 받은 만큼만 저장")
            break
    if not res[100]:
        sys.exit("일봉을 받지 못함")
    for k, fn in ((100, "ma100.csv"), (200, "ma200.csv"), ("vol", "vol.csv"), ("jump", "jump.csv")):
        if not res[k]:
            continue
        x = pd.concat(res[k], axis=1)
        x = x.T.groupby(level=0).last().T
        ok = int(x.notna().any().sum())
        print(fn, "tickers with data:", ok, "/", len(tickers))
        if ok < 0.7 * len(tickers):
            print("받은 종목이 너무 적어 저장 안 함:", fn)
            continue
        x.to_csv(os.path.join(WORK, fn))
        print("saved", fn, x.shape)


if __name__ == "__main__":
    main()
