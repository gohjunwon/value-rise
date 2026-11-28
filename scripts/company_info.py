"""후보 종목의 회사 설명 자동 채우기 → data/company_auto.json {티커: {sector, industry, summary_en, summary_ko}}
- 사람이 쓴 설명(data/company_kr.json)이 있으면 사이트는 그걸 먼저 보여 주고, 없을 때만 이 자동 설명을 씀
- Yahoo 회사 소개(assetProfile)의 업종·세부 업종·첫 문장을 받아 무료 번역(실패하면 영어 그대로)
- 이미 받은 종목은 다시 받지 않음(새 후보만), 10분 넘으면 중단"""
import json, os, re, time
import requests
from yfinance.data import YfData

OUT = "data"
QS = "https://query2.finance.yahoo.com/v10/finance/quoteSummary/"


def tickers():
    tk = set()
    try:
        r = json.load(open(os.path.join(OUT, "results.json")))
        tk |= {p["tk"] for p in r.get("picks", [])}
    except Exception:
        pass
    try:
        m = json.load(open(os.path.join(OUT, "m18.json")))
        tk |= {p["tk"] for p in m.get("combo_picks", []) + m.get("score_picks", [])}
    except Exception:
        pass
    try:
        o = json.load(open(os.path.join(OUT, "obs1.json")))
        for w in ("6", "18"):
            tk |= {p["tk"] for p in (o.get(w) or {}).get("picks", [])}
    except Exception:
        pass
    return sorted(tk)


def first_sentence(t):
    t = (t or "").strip()
    m = re.search(r"^(.+?[a-z0-9\)]\.)\s+[A-Z]", t)
    return (m.group(1) if m else t)[:400]


def translate(text):
    try:
        r = requests.get("https://translate.googleapis.com/translate_a/single",
                         params={"client": "gtx", "sl": "en", "tl": "ko", "dt": "t", "q": text}, timeout=15)
        if r.status_code == 200:
            return "".join(seg[0] for seg in r.json()[0] if seg and seg[0])
    except Exception:
        pass
    try:  # 두 번째 무료 번역(MyMemory)
        r = requests.get("https://api.mymemory.translated.net/get", params={"q": text[:480], "langpair": "en|ko"}, timeout=15)
        if r.status_code == 200:
            t = (r.json().get("responseData") or {}).get("translatedText")
            if t and "MYMEMORY WARNING" not in t:
                return t
    except Exception:
        pass
    return None


def main():
    p = os.path.join(OUT, "company_auto.json")
    auto = json.load(open(p)) if os.path.exists(p) else {}
    try:
        manual = json.load(open(os.path.join(OUT, "company_kr.json")))
    except Exception:
        manual = {}
    yd, t0, done = YfData(), time.time(), 0
    for tk in tickers():
        if tk in auto and auto[tk].get("industry"):
            rec = auto[tk]
            if tk not in manual and rec.get("summary_en") and not rec.get("summary_ko") and time.time() - t0 < 600:
                rec["summary_ko"] = translate(rec["summary_en"])  # 지난번 번역 실패분 다시 시도
            continue
        if time.time() - t0 > 600:
            break
        try:
            j = yd.get_raw_json(QS + tk, params={"modules": "assetProfile"})
            ap = (((j or {}).get("quoteSummary") or {}).get("result") or [{}])[0].get("assetProfile") or {}
        except Exception as ex:
            print("fail", tk, ex)
            continue
        en = first_sentence(ap.get("longBusinessSummary"))
        rec = {"sector": ap.get("sector"), "industry": ap.get("industry"), "summary_en": en}
        if en and tk not in manual:  # 사람이 쓴 설명이 있으면 번역은 생략
            rec["summary_ko"] = translate(en)
        auto[tk] = rec
        done += 1
        time.sleep(0.3)
    json.dump(auto, open(p, "w"), ensure_ascii=False, indent=0)
    print("company info:", done, "new,", len(auto), "total")


if __name__ == "__main__":
    main()
