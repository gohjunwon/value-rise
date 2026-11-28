"""Yahoo Finance의 현재 발행주식수를 받아 SEC 주식수 오류(ADR 비율·단위 오류)를 잡는 데 씀
결과는 work/universe_meta.json 의 "yahoo_shares" {티커: 주식수} 에 저장(저장 데이터 목록을 바꾸지 않으려고)"""
import json, os, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import yfinance as yf

WORK = "work"
os.makedirs(os.path.join(WORK, "yfcache"), exist_ok=True)
yf.set_tz_cache_location(os.path.join(WORK, "yfcache"))


def one(tk):
    for attempt in range(2):
        try:
            info = yf.Ticker(tk).info or {}
            mc, px = info.get("marketCap"), info.get("currentPrice") or info.get("regularMarketPrice")
            if mc and px and px > 0:
                return tk, float(mc) / float(px)  # Yahoo 시총과 맞는 주식수(ADR은 ADS 기준)
            sh = info.get("sharesOutstanding")
            return tk, float(sh) if sh else None
        except Exception:
            time.sleep(2)
    return tk, None


def main():
    tickers = [t for t in pd.read_csv(os.path.join(WORK, "adj.csv"), index_col=0, nrows=1).columns if t != "SPY"]
    t0, out = time.time(), {}
    with ThreadPoolExecutor(8) as ex:
        for n, (tk, sh) in enumerate(ex.map(one, tickers)):
            if sh:
                out[tk] = sh
            if n % 500 == 0:
                print(n, len(out), f"{time.time() - t0:.0f}s", flush=True)
    print("yahoo shares:", len(out), "/", len(tickers))
    p = os.path.join(WORK, "universe_meta.json")
    meta = json.load(open(p)) if os.path.exists(p) else {}
    if len(out) > 0.5 * len(tickers):
        meta["yahoo_shares"] = out
        meta["yahoo_shares_date"] = time.strftime("%Y-%m-%d")
        json.dump(meta, open(p, "w"), ensure_ascii=False)
        print("saved")


if __name__ == "__main__":
    main()
