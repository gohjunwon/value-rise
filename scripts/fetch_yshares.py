"""Yahoo Finance의 현재 시가총액·주가로 '시총과 맞는 주식수'를 받아 SEC 주식수 오류(ADR 비율·단위 오류)를 잡는 데 씀
- 한 번에 100종목씩 묶어 요청(빠름). 결과는 work/universe_meta.json 의 "yahoo_shares" {티커: 주식수}
  (저장 데이터 목록을 바꾸지 않으려고 기존 파일에 넣음). 실패해도 시도 표시를 남겨 매번 다시 받지 않음"""
import json, os, time
import pandas as pd
import yfinance as yf
from yfinance.data import YfData

WORK = "work"
os.makedirs(os.path.join(WORK, "yfcache"), exist_ok=True)
yf.set_tz_cache_location(os.path.join(WORK, "yfcache"))
URL = "https://query1.finance.yahoo.com/v7/finance/quote"


def main():
    tickers = [t for t in pd.read_csv(os.path.join(WORK, "adj.csv"), index_col=0, nrows=1).columns if t != "SPY"]
    yd, out, t0 = YfData(), {}, time.time()
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        for attempt in range(3):
            try:
                j = yd.get_raw_json(URL, params={"symbols": ",".join(chunk), "formatted": "false"})
                for q in (j.get("quoteResponse") or {}).get("result") or []:
                    mc, px = q.get("marketCap"), q.get("regularMarketPrice")
                    if mc and px and px > 0:
                        out[q["symbol"]] = float(mc) / float(px)
                    elif q.get("sharesOutstanding"):
                        out[q["symbol"]] = float(q["sharesOutstanding"])
                break
            except Exception as ex:
                print("retry", i, ex, flush=True)
                time.sleep(5 * (attempt + 1))
        time.sleep(0.5)
        if time.time() - t0 > 900:
            break
    print("yahoo shares:", len(out), "/", len(tickers), f"{time.time() - t0:.0f}s")
    p = os.path.join(WORK, "universe_meta.json")
    meta = json.load(open(p)) if os.path.exists(p) else {}
    meta["yahoo_shares_tried"] = time.strftime("%Y-%m-%d")
    if len(out) > 0.5 * len(tickers):
        meta["yahoo_shares"] = out
    json.dump(meta, open(p, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
