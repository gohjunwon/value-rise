"""일봉으로 진짜 100일 이동평균선을 계산해 월말 값만 저장
work/ma100.csv : 각 달 마지막 거래일의 100일 이동평균(수정주가 기준, 그날까지의 과거 100거래일만 사용)
월봉(adj.csv)과 같은 형식(행=월, 열=티커). 실패하면 분석은 5개월선 근사로 넘어감
"""
import os, sys, time
import pandas as pd
import yfinance as yf

WORK = "work"
START = "2015-06-01"  # 2016년 초부터 100거래일이 쌓이도록
WIN = 100
os.makedirs(os.path.join(WORK, "yfcache"), exist_ok=True)
yf.set_tz_cache_location(os.path.join(WORK, "yfcache"))


def monthly_ma(px):
    idx = pd.to_datetime(px.index)
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    px.index = idx
    px = px.astype(float).sort_index()
    ma = px.rolling(WIN, min_periods=WIN).mean()
    ma = ma.where(px.notna())  # 그날 거래가 없으면 값 없음
    ma.index = ma.index.to_period("M").to_timestamp()
    return ma.groupby(level=0).last()


def main():
    adj = pd.read_csv(os.path.join(WORK, "adj.csv"), index_col=0, nrows=1)
    tickers = list(adj.columns)
    print("tickers:", len(tickers), flush=True)
    out, B = [], 120
    t0 = time.time()
    for i in range(0, len(tickers), B):
        chunk = tickers[i:i + B]
        for attempt in range(3):
            try:
                df = yf.download(chunk, start=START, interval="1d", auto_adjust=False, actions=False,
                                 progress=False, threads=True, group_by="column")
                if isinstance(df.columns, pd.MultiIndex):
                    px = df["Adj Close"] if "Adj Close" in df.columns.get_level_values(0) else None
                else:
                    px = df[["Adj Close"]].rename(columns={"Adj Close": chunk[0]}) if "Adj Close" in df else None
                if px is not None and len(px):
                    out.append(monthly_ma(px))
                break
            except Exception as ex:
                print("retry", i, ex, flush=True)
                time.sleep(15)
        print(f"{min(i + B, len(tickers))}/{len(tickers)} {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > 3600:
            print("시간 초과 — 받은 만큼만 저장")
            break
    if not out:
        sys.exit("일봉을 받지 못함")
    ma = pd.concat(out, axis=1)
    ma = ma.T.groupby(level=0).last().T
    ok = int(ma.notna().any().sum())
    print("ma100 tickers with data:", ok, "/", len(tickers))
    if ok < 0.7 * len(tickers):
        sys.exit("일봉 받은 종목이 너무 적음 — 저장 안 함(5개월선 근사 사용)")
    ma.to_csv(os.path.join(WORK, "ma100.csv"))
    print("saved ma100.csv", ma.shape)


if __name__ == "__main__":
    main()
