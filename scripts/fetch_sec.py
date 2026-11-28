"""SEC EDGAR에서 미국 상장사 전체의 재무 데이터를 받아 '시점 기준(point-in-time)' TTM 시계열로 정리.

- 각 값은 실제로 공시된 날짜(filed)를 함께 저장 → 과거 시점에 '그때 알 수 있었던' 정보만 사용 (미래 정보 누설 방지)
- 같은 기간 값이 나중에 정정되어도 최초 공시값을 사용
출력: work/fundamentals.json.gz
"""
import gzip, io, json, os, sys, time, zipfile
from datetime import date, timedelta
import requests

UA = os.environ.get("SEC_UA") or "ValueRise Research gohjunwon@users.noreply.github.com"
H = {"User-Agent": UA, "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"}
WORK = "work"
os.makedirs(WORK, exist_ok=True)

FLOW = {  # 기간형(손익·현금흐름) → TTM
    "rev": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
            "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense"],
    "ni": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "op": ["OperatingIncomeLoss"],
    "gp": ["GrossProfit"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
}
INSTANT = {  # 시점형(재무상태표)
    "eq": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "assets": ["Assets"],
    "liab": ["Liabilities"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
}
SHARES_DEI = ["EntityCommonStockSharesOutstanding"]
SHARES_GAAP = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
START = "2013-01-01"
EXCH_OK = {"NYSE", "Nasdaq", "NYSE American", "NYSE Arca", "Cboe BZX"}


def d(s):
    return date.fromisoformat(s)


def near(a, b, tol=12):
    return abs((a - b).days) <= tol


def first_filed(units):
    """(start,end) → (val, filed) 최초 공시값만 유지"""
    out = {}
    for u in units:
        if "end" not in u or "filed" not in u or u["end"] < START:
            continue
        key = (u.get("start"), u["end"])
        if key not in out or u["filed"] < out[key][1]:
            out[key] = (u["val"], u["filed"])
    return out


def ttm_series(units):
    """기간형 값 → [(end, filed, ttm)]"""
    pts = first_filed(units)
    annual, ytd = {}, {}
    for (s, e), (v, f) in pts.items():
        if not s:
            continue
        dur = (d(e) - d(s)).days
        if 350 <= dur <= 380:
            annual[e] = (v, f, s)
        elif 80 <= dur <= 290:
            ytd[(s, e)] = (v, f)
    res = {}
    for e, (v, f, s) in annual.items():
        res[e] = (f, v)
    # 분기 TTM = 직전 연간 + 올해 누적 - 작년 같은 기간 누적
    for (s, e), (v, f) in ytd.items():
        if e in res:
            continue
        S, E = d(s), d(e)
        ann = next(((av, af) for ae, (av, af, _s) in annual.items() if near(d(ae), S - timedelta(days=1))), None)
        if not ann:
            continue
        prior = next(((pv, pf) for (ps, pe), (pv, pf) in ytd.items()
                      if near(d(ps), S - timedelta(days=365)) and near(d(pe), E - timedelta(days=365))), None)
        if not prior:
            continue
        res[e] = (max(f, ann[1], prior[1]), ann[0] + v - prior[0])
    return sorted([(e, f, v) for e, (f, v) in res.items()])


def instant_series(units):
    pts = first_filed(units)
    return sorted([(e, f, v) for (s, e), (v, f) in pts.items() if not s])


def dei_shares(units):
    """표지 주식수: 같은 공시(accn)의 여러 주식 클래스는 합산, 기간별 최초 공시 사용"""
    acc = {}
    for u in units:
        if u.get("end", "") < START or "filed" not in u:
            continue
        k = (u["end"], u.get("accn", u["filed"]))
        a = acc.setdefault(k, [0, u["filed"]])
        a[0] += u["val"]
    best = {}
    for (e, _), (v, f) in acc.items():
        if e not in best or f < best[e][1]:
            best[e] = (v, f)
    return sorted([(e, f, v) for e, (v, f) in best.items()])


def dur_as_instant(units):
    """가중평균 주식수(기간형)를 기간 말 시점값으로 사용"""
    pts = first_filed(units)
    best = {}
    for (s, e), (v, f) in pts.items():
        if s and 80 <= (d(e) - d(s)).days <= 380:
            if e not in best or f < best[e][1]:
                best[e] = (v, f)
    return sorted([(e, f, v) for e, (v, f) in best.items()])


def pick(facts, ns, names, fn, unit_pref=("USD",)):
    """여러 태그 중 데이터가 가장 많은 것 + 나머지로 빈 기간 보충"""
    merged = {}
    for nm in names:
        c = facts.get(ns, {}).get(nm)
        if not c:
            continue
        units = None
        for up in unit_pref:
            if up in c["units"]:
                units = c["units"][up]
                break
        if units is None:
            continue
        for e, f, v in fn(units):
            if e not in merged:
                merged[e] = (e, f, v)
    return sorted(merged.values())


def get(url, **kw):
    for i in range(5):
        try:
            r = requests.get(url, headers=H, timeout=120, **kw)
            if r.status_code == 200:
                return r
            print("HTTP", r.status_code, url)
        except Exception as ex:
            print("retry", ex)
        time.sleep(5 * (i + 1))
    raise SystemExit("download failed: " + url)


def delisted_check(j):
    """지금 상장 목록에 없는 회사 중, 분석 기간에 일정 규모 이상이었다가 공시가 끊긴 회사인지"""
    facts = j.get("facts", {})
    best, last = 0, ""
    for nm in FLOW["rev"]:
        c = facts.get("us-gaap", {}).get(nm)
        if not c or "USD" not in c["units"]:
            continue
        for u in c["units"]["USD"]:
            f = u.get("filed", "")
            last = max(last, f)
            if u.get("start") and "2016-01-01" <= f <= "2023-12-31" and 350 <= (d(u["end"]) - d(u["start"])).days <= 380:
                best = max(best, u["val"])
    for c in facts.get("dei", {}).values():
        for us in c.get("units", {}).values():
            for u in us:
                last = max(last, u.get("filed", ""))
    if best >= 3e8 and last and last < "2024-01-01":
        return {"name": j.get("entityName", ""), "rev": best, "last_filed": last}
    return None


def main():
    tick = get("https://www.sec.gov/files/company_tickers_exchange.json").json()
    f = tick["fields"]
    rows = [dict(zip(f, r)) for r in tick["data"]]
    by_cik = {}
    for r in rows:
        if r["exchange"] not in EXCH_OK or not r["ticker"]:
            continue
        by_cik.setdefault(int(r["cik"]), []).append(r)
    print("companies on exchanges:", len(by_cik))

    zpath = os.path.join(WORK, "companyfacts.zip")
    if not os.path.exists(zpath):
        print("downloading companyfacts.zip ...")
        with requests.get("https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
                          headers={"User-Agent": UA}, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(zpath, "wb") as fo:
                for chunk in r.iter_content(1 << 20):
                    fo.write(chunk)
    out = []
    gone = []  # 생존편향 점검: 지금 상장 목록에 없는(상장폐지·인수 추정) 회사
    with zipfile.ZipFile(zpath) as z:
        for n, name in enumerate(z.namelist()):
            try:
                cik = int(name.replace("CIK", "").replace(".json", ""))
            except ValueError:
                continue
            if cik not in by_cik:
                try:
                    j = json.loads(z.read(name))
                except Exception:
                    continue
                g = delisted_check(j)
                if g:
                    gone.append(g)
                continue
            try:
                j = json.loads(z.read(name))
            except Exception:
                continue
            facts = j.get("facts", {})
            rec = {"cik": cik, "name": j.get("entityName", ""),
                   "tickers": [r["ticker"] for r in by_cik[cik]],
                   "exchange": by_cik[cik][0]["exchange"]}
            for k, names in FLOW.items():
                rec[k] = pick(facts, "us-gaap", names, ttm_series)
            for k, names in INSTANT.items():
                rec[k] = pick(facts, "us-gaap", names, instant_series)
            sh = pick(facts, "dei", SHARES_DEI, dei_shares, ("shares",))
            if len(sh) < 4:
                sh = pick(facts, "us-gaap", SHARES_GAAP, dur_as_instant, ("shares",))
            rec["shares"] = sh
            if rec["rev"] or rec["ni"]:
                out.append(rec)
            if n % 2000 == 0:
                print(n, "files scanned,", len(out), "kept")
    with gzip.open(os.path.join(WORK, "fundamentals.json.gz"), "wt") as fo:
        json.dump(out, fo)
    gone.sort(key=lambda g: -g["rev"])
    meta = {"listed_now": len(by_cik), "kept": len(out), "delisted_count": len(gone),
            "delisted_examples": gone[:30],
            "rule": "2016~2023년에 연매출 3억 달러 이상을 공시했고 2024년 이후 공시가 끊긴 회사"}
    with open(os.path.join(WORK, "universe_meta.json"), "w") as fo:
        json.dump(meta, fo, ensure_ascii=False)
    print("saved", len(out), "companies; delisted-like", len(gone))


if __name__ == "__main__":
    main()
