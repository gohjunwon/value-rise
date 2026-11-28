"""SEC 회사 정보에서 업종 코드(SIC)만 받아 저장 → work/sic.json {티커: SIC}
업종 안에서의 백분위 순위(업종 중립)를 계산하는 데 씀. 실패해도 분석은 '월 전체 순위'로 진행"""
import gzip, json, os, time
import pandas as pd
import requests

WORK = "work"
UA = os.environ.get("SEC_UA") or "ValueRise Research gohjunwon@users.noreply.github.com"


def main():
    with gzip.open(os.path.join(WORK, "fundamentals.json.gz"), "rt") as f:
        comps = json.load(f)
    cols = set(pd.read_csv(os.path.join(WORK, "adj.csv"), index_col=0, nrows=1).columns)
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
    out, t0 = {}, time.time()
    todo = [c for c in comps if c["tickers"][0].replace(".", "-") in cols]
    print("companies:", len(todo), flush=True)
    for n, c in enumerate(todo):
        tk = c["tickers"][0].replace(".", "-")
        for attempt in range(3):
            try:
                r = s.get(f"https://data.sec.gov/submissions/CIK{int(c['cik']):010d}.json", timeout=30)
                if r.status_code == 200:
                    sic = r.json().get("sic")
                    if sic:
                        out[tk] = int(sic)
                    break
                time.sleep(2 * (attempt + 1))
            except Exception:
                time.sleep(2 * (attempt + 1))
        time.sleep(0.12)  # SEC 초당 10회 제한
        if n % 500 == 0:
            print(n, len(out), f"{time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > 1800:
            break
    print("sic:", len(out))
    if len(out) > 0.7 * len(todo):
        with open(os.path.join(WORK, "sic.json"), "w") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
