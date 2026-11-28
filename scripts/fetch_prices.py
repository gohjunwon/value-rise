"""재무 데이터가 있는 모든 종목의 월봉을 약 11년치 받기
work/adj.csv    : 배당·분할 수정주가 (수익률 계산용)
work/close.csv  : 분할만 반영된 종가 (시가총액 계산용)
work/splits.csv : 월별 주식분할 비율
"""
import gzip, json, os, time
import pandas as pd
import yfinance as yf

WORK = "work"
START = "2015-06-01"


def col(df, name, chunk):
    if isinstance(df.columns, pd.MultiIndex):
        if name in df.columns.get_level_values(0):
            return df[name]
        return pd.DataFrame(index=df.index)
    if name in df.columns:
        return df[[name]].rename(columns={name: chunk[0]})
    return pd.DataFrame(index=df.index)


def main():
    with gzip.open(os.path.join(WORK, "fundamentals.json.gz"), "rt") as f:
        comps = json.load(f)
    tickers = sorted({c["tickers"][0].replace(".", "-") for c in comps}) + ["SPY"]
    print("tickers:", len(tickers))
    A, C, S = [], [], []
    B = 150
    for i in range(0, len(tickers), B):
        chunk = tickers[i:i + B]
        for attempt in range(3):
            try:
                df = yf.download(chunk, start=START, interval="1mo", auto_adjust=False, actions=True,
                                 progress=False, threads=True, group_by="column")
                A.append(col(df, "Adj Close", chunk))
                C.append(col(df, "Close", chunk))
                S.append(col(df, "Stock Splits", chunk))
                break
            except Exception as ex:
                print("retry", i, ex)
                time.sleep(15)
        print(f"{min(i + B, len(tickers))}/{len(tickers)}", flush=True)
        time.sleep(1)
    for frames, fn in ((A, "adj.csv"), (C, "close.csv"), (S, "splits.csv")):
        px = pd.concat(frames, axis=1)
        px = px.loc[:, ~px.columns.duplicated()]
        idx = pd.to_datetime(px.index)
        if idx.tz is not None:
            idx = idx.tz_convert(None)
        px.index = idx.to_period("M").to_timestamp()
        px = px.groupby(level=0).last() if fn != "splits.csv" else px.replace(0, pd.NA).groupby(level=0).prod(min_count=1)
        px.to_csv(os.path.join(WORK, fn))
        print("saved", fn, px.shape)


if __name__ == "__main__":
    main()
