"""10년 분석: '상승한 종목(승자)'을 먼저 찾고, 그 상승의 시작점에 공통된 재무 특징을 찾기 → data/results.json

1단계 — 승자: 시작 달 뒤 6개월 동안
  (가) 일봉으로 계산한 100일 이동평균선이 월말 기준 6개월 모두(6/6) 전달보다 높고(참고: 5/6 이상도 표시)
  (나) 6개월 수익률(배당 포함 수정주가)이 같은 기간 S&P500(SPY)보다 높음
  상승의 시작점 = 이런 6개월 구간이 시작되는 첫 달(직전 6개월 안에 다른 승자 구간이 없을 때만) → 상승 1번은 1번만 셈
2단계 — 공통점: 시작 달 전에 공시된 재무만(시점 기준) 써서, 승자 시작점 vs 전체 종목·월(기준선)을 지표별로 비교
  업종 중립 백분위(같은 달·같은 업종 안 순위) 상위/하위 20% 구간에 든 비율, 배수(lift), 앞 기간(시작 2016.6~2020.6)·뒤 기간(2021.1~) 따로 — 6개월 구간이 서로 겹치지 않게 2020.7~12 시작은 비교에서 뺌
  상위 특징 2~3개 조합의 '승자가 될 확률'(독립 표본, 윌슨 90% 신뢰구간)과 기준선 비교
"""
import gzip, json, math, os
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from itertools import combinations
import numpy as np
import pandas as pd

WORK, OUT = "work", "data"
os.makedirs(OUT, exist_ok=True)
H = 6    # 승자 판정 기간(개월)
HP = 12  # 월별 표·고점 시기를 볼 기간(7~12개월은 참고)
UP_MIN = 6   # 100일선이 6개월 중 6개월 모두 올라야 승자(참고: 5개월 이상)
REF_MIN = 5
GAP = 6  # 같은 종목을 다시 셀 최소 간격(개월) — 독립 표본
EARLY_SIG_END = pd.Timestamp("2020-06-01")  # 앞 기간 시작 달 ~2020.6(6개월 구간이 2020.12에 끝남)
LATE_SIG_START = pd.Timestamp("2021-01-01")  # 뒤 기간 시작 달 2021.1~ (두 기간의 6개월 구간이 겹치지 않음)
FEAT_START = pd.Timestamp("2016-06-01")
MIN_MCAP, MIN_PX = 3e8, 3.0
BAND = 0.2  # 상위/하위 20%
TOP_TRAITS = 6  # 조합에 쓰는 상위 특징 수

FEATURES = {  # key: (한국어 이름, 단위)
    "rev_g": ("매출 성장률(전년비)", "%"),
    "rev_accel": ("매출 성장 가속(직전 분기 대비)", "%p"),
    "ni_g": ("순이익 성장률(전년비)", "%"),
    "gp_m": ("매출총이익률", "%"),
    "op_m": ("영업이익률", "%"),
    "op_m_chg": ("영업이익률 개선(전년비)", "%p"),
    "fcf_m": ("FCF 마진", "%"),
    "roe": ("ROE", "%"),
    "roic": ("ROIC(세후 영업이익/투하자본)", "%"),
    "de": ("부채비율(부채/자본)", "배"),
    "debt_chg": ("장기차입 비중 변화(전년비)", "%p"),
    "sh_chg": ("주식수 변화(전년비)", "%"),
    "accr": ("발생액(순이익-영업현금)/총자산", "%"),
    "ps": ("PSR(시총/매출)", "배"),
    "pb": ("PBR", "배"),
    "ebit_ev": ("영업이익/기업가치(EV/EBIT 역수, 높을수록 쌈)", "%"),
    "lmcap": ("시가총액", ""),
    "mom6": ("최근 6개월 주가 수익률", "%"),
    "mom12": ("최근 12개월 주가 수익률", "%"),
    "hi52": ("52주 고점 대비 위치(0에 가까울수록 고점 근처)", "%"),
}
PCT = {"rev_g", "rev_accel", "ni_g", "gp_m", "op_m", "op_m_chg", "fcf_m", "roe", "roic", "debt_chg", "sh_chg",
       "accr", "ebit_ev", "mom6", "mom12", "hi52"}
SECTORS = [  # (SIC 시작, 끝, 업종)
    (100, 999, "소재"), (1000, 1299, "소재"), (1300, 1399, "에너지"), (1400, 1499, "소재"),
    (1500, 1799, "산업재"), (2000, 2199, "필수소비재"), (2200, 2599, "경기소비재"), (2600, 2699, "소재"),
    (2700, 2799, "커뮤니케이션"), (2800, 2829, "소재"), (2830, 2839, "헬스케어"), (2840, 2849, "필수소비재"),
    (2850, 2899, "소재"), (2900, 2999, "에너지"), (3000, 3299, "소재"), (3300, 3399, "소재"),
    (3400, 3569, "산업재"), (3570, 3579, "IT"), (3580, 3599, "산업재"), (3600, 3699, "IT"),
    (3700, 3710, "산업재"), (3711, 3716, "경기소비재"), (3717, 3799, "산업재"), (3800, 3839, "IT"),
    (3840, 3851, "헬스케어"), (3852, 3999, "경기소비재"), (4000, 4799, "산업재"), (4800, 4899, "커뮤니케이션"),
    (4900, 4999, "유틸리티"), (5000, 5199, "산업재"), (5200, 5410, "경기소비재"), (5411, 5499, "필수소비재"),
    (5500, 5999, "경기소비재"), (6000, 6499, "금융"), (6500, 6599, "부동산"), (6600, 6797, "금융"),
    (6798, 6798, "부동산"), (6799, 6999, "금융"), (7000, 7369, "경기소비재"), (7370, 7379, "IT"),
    (7380, 7999, "산업재"), (8000, 8099, "헬스케어"), (8100, 8999, "산업재"), (9000, 9999, "기타")]


class Series:
    """(end, filed, val) 시점 기준 조회"""

    def __init__(self, pts):
        pts = [(pd.Timestamp(e), pd.Timestamp(f), v) for e, f, v in pts if v is not None]
        self.by_end = sorted(pts)
        self.ends = [p[0] for p in self.by_end]
        bf = sorted(pts, key=lambda p: p[1])
        self.filed = [p[1] for p in bf]
        best, self.latest = None, []
        for p in bf:  # 공시 순서대로 '가장 최근 기간' 누적
            if best is None or p[0] > best[0]:
                best = p
            self.latest.append(best)

    def asof(self, t, fresh=430):
        i = bisect_right(self.filed, t)
        if i == 0:
            return None
        p = self.latest[i - 1]
        if (t - p[0]).days > fresh:
            return None
        return p

    def at(self, end, t, tol=25):
        """특정 기간말 근처 값 (t 이전에 공시된 것만)"""
        i = bisect_right(self.ends, end + timedelta(days=tol))
        while i > 0:
            p = self.by_end[i - 1]
            if p[0] < end - timedelta(days=tol):
                return None
            if p[1] <= t:
                return p
            i -= 1
        return None


def g(a, b):
    if a is None or b is None or b[2] is None or b[2] <= 0:
        return None
    return a[2] / b[2] - 1


FIX = {"shares_rejected": 0, "shares_tickers": [], "implausible_rows": 0, "implausible_tickers": {}, "rescaled": {}, "excluded": {}}
YSH = {}  # Yahoo 현재 주식수(교차 점검용)


def clean_shares(pts, split_after):
    """주식수 이상값 제거(시점 기준: 앞서 공시된 값만 보고 판단).
    분할을 보정한 주식수가 직전 정상값 3개의 중앙값 대비 5배 넘게 늘거나 1/5 아래로 줄면 버리고 직전 정상값을 계속 씀.
    다만 버린 값이 3번 연속 서로 비슷하면(1.5배 이내) 실제 변화로 보고 받아들임"""
    pts = sorted([p for p in pts if p[2] is not None and p[2] > 0], key=lambda p: (p[1], p[0]))
    ok, pend, bad = [], [], 0
    for e, f, v in pts:
        adjv = v * split_after(pd.Timestamp(e))
        if len(ok) == 0:
            ok.append((e, f, v, adjv))
            continue
        med = float(np.median([q[3] for q in ok[-3:]]))
        r = adjv / med if med > 0 else 1
        if 0.2 <= r <= 5:
            ok.append((e, f, v, adjv))
            pend = []
            continue
        pend.append((e, f, v, adjv))
        bad += 1
        if len(pend) >= 3 and max(q[3] for q in pend[-3:]) <= 1.5 * min(q[3] for q in pend[-3:]):
            ok.extend(pend[-3:])
            bad -= 3
            pend = []
    # 첫 값이 이상값인 경우: 첫 값이 그다음 정상값들(최대 3개) 중앙값과 5배 넘게 차이 나면 버림
    if len(ok) >= 3:
        med = float(np.median([q[3] for q in ok[1:4]]))
        if med > 0 and not (0.2 <= ok[0][3] / med <= 5):
            ok = ok[1:]
            bad += 1
    return [(e, f, v) for e, f, v, _ in ok], bad


def build_rows(comps, adj, close, splits, spy, ma):
    months = adj.index
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    asof_dates = [min(m + pd.offsets.MonthEnd(0), today) for m in months]
    spl = splits.reindex(index=months).astype(float).fillna(1.0).replace(0, 1.0)
    # 미래 누적 분할 배수: F[i] = i월 이후(포함X) ~ 현재까지 분할 곱
    rows = []
    n = len(months)
    for c in comps:
        tk = c["tickers"][0].replace(".", "-")
        if tk not in adj.columns:
            continue
        a = adj[tk].values.astype(float)
        mv = ma[tk].values.astype(float) if tk in ma.columns else np.full(n, np.nan)
        cl = close[tk].values.astype(float) if tk in close.columns else a
        sp = spl[tk].values if tk in spl.columns else np.ones(n)
        fut = np.ones(n)  # fut[i] = prod(sp[i+1:])
        for i in range(n - 2, -1, -1):
            fut[i] = fut[i + 1] * sp[i + 1]
        S = {k: Series(c.get(k, [])) for k in ("rev", "ni", "op", "gp", "ocf", "capex", "eq", "liab",
                                                   "assets", "debt", "cash")}

        def split_after(date):  # date 이후 현재까지 분할 배수
            j = months.searchsorted(date, side="right")
            return fut[j - 1] if j > 0 else fut[0] * sp[0]
        sh_pts, nbad = clean_shares(c.get("shares", []), split_after)
        if nbad:
            FIX["shares_rejected"] += nbad
            FIX["shares_tickers"].append(tk)
        # Yahoo 현재 주식수와 비교: SEC 최근 주식수(분할 보정)가 1.8배 넘게 많거나 0.55배 미만이면
        # ADR 비율(예: 1 ADS = 4주)·단위 오류로 보고 전체 주식수를 그 비율로 나눔
        ys = YSH.get(tk)
        if ys and sh_pts:
            e_, f_, v_ = max(sh_pts, key=lambda q: q[0])
            ratio = v_ * split_after(pd.Timestamp(e_)) / ys
            if ratio > 60 or ratio < 1 / 60:
                # 60배 넘게 어긋나면(분할·단위 자료가 엉킨 경우) 어느 쪽이 맞는지 알 수 없어 종목을 통째로 뺌
                FIX["excluded"][tk] = float(f"{ratio:.3g}")
                continue
            if ratio > 2.5 or ratio < 0.4:
                # 2.5배 넘게 어긋나면 ADR 비율(예: 1 ADS = 4주)·단위 오류로 보고 전체 주식수를 그 비율로 나눔
                # (2.5배 이하는 2종 주식 등 정상 차이일 수 있어 그대로 둠)
                sh_pts = [(e, f, v / ratio) for e, f, v in sh_pts]
                FIX["rescaled"][tk] = float(f"{ratio:.3g}")
        S["shares"] = Series(sh_pts)

        for i in range(n):
            m = months[i]
            if m < FEAT_START or i < 12 or not np.isfinite(a[i]) or not np.isfinite(a[i - 12]):
                continue
            t = asof_dates[i]
            rev = S["rev"].asof(t)
            sh = S["shares"].asof(t, fresh=500)
            if rev is None or sh is None or not np.isfinite(cl[i]):
                continue
            # 분할 보정 시가총액 = (분할반영 종가 × 현재까지 분할배수) × (공시 당시 주식수 × 공시 이후 분할배수) / 현재까지 분할배수
            sh_now_basis = sh[2] * split_after(sh[0])          # 현재 기준 주식수
            px_now_basis = cl[i]                                # Yahoo 종가는 이미 현재 기준
            mcap = px_now_basis * sh_now_basis
            raw_px = cl[i] * fut[i]
            if not (mcap >= MIN_MCAP and raw_px >= MIN_PX):
                continue
            # 시가총액이 말이 안 되는 경우(주식수 자료 오류 추정): 매출의 100배 넘고 자본의 100배도 넘으면 그 달 제외
            eq0 = S["eq"].asof(t, fresh=500)
            if mcap > 1e10 and rev[2] > 0 and mcap / rev[2] > 100 and (eq0 is None or eq0[2] <= 0 or mcap / eq0[2] > 100):
                FIX["implausible_rows"] += 1
                FIX["implausible_tickers"][tk] = FIX["implausible_tickers"].get(tk, 0) + 1
                continue
            E = rev[0]
            ly = E - timedelta(days=365)
            r = {"tk": tk, "i": i}
            rev_ly = S["rev"].at(ly, t)
            r["rev_g"] = g(rev, rev_ly)
            pq = S["rev"].at(E - timedelta(days=91), t)
            if pq is not None and r["rev_g"] is not None:
                pg = g(pq, S["rev"].at(pq[0] - timedelta(days=365), t))
                r["rev_accel"] = None if pg is None else r["rev_g"] - pg
            ni = S["ni"].at(E, t) or S["ni"].asof(t)
            op = S["op"].at(E, t)
            gp = S["gp"].at(E, t)
            ocf = S["ocf"].at(E, t) or S["ocf"].asof(t)
            cap = S["capex"].at(E, t) or S["capex"].asof(t)
            eq = S["eq"].asof(t, fresh=500)
            li = S["liab"].asof(t, fresh=500)
            R = rev[2] if rev[2] and rev[2] > 0 else None
            if ni:
                r["ni_pos"] = ni[2] > 0
                ni_ly = S["ni"].at(ni[0] - timedelta(days=365), t)
                r["ni_g"] = g(ni, ni_ly)
                r["ey"] = ni[2] / mcap
                if eq and eq[2] > 0:
                    r["roe"] = ni[2] / eq[2]
            if op and R:
                r["op_m"] = op[2] / R
                op_ly = S["op"].at(op[0] - timedelta(days=365), t)
                if op_ly and rev_ly and rev_ly[2] and rev_ly[2] > 0:
                    r["op_m_chg"] = r["op_m"] - op_ly[2] / rev_ly[2]
            if gp and R:
                r["gp_m"] = gp[2] / R
            if ocf:
                r["ocf_pos"] = ocf[2] > 0
                fcf = ocf[2] - (cap[2] if cap else 0)
                r["fcf_pos"] = fcf > 0
                r["fcf_y"] = fcf / mcap
                if R:
                    r["fcf_m"] = fcf / R
            if R:
                r["ps"] = mcap / R
            at = S["assets"].asof(t, fresh=500)
            if at and at[2] > 0:
                A_ = at[2]
                if gp:
                    r["gpa"] = gp[2] / A_
                if ni and ocf:
                    r["accr"] = (ni[2] - ocf[2]) / A_
                db = S["debt"].asof(t, fresh=500)
                db_ly_a = S["assets"].at(at[0] - timedelta(days=365), t, tol=60)
                db_ly = S["debt"].at(at[0] - timedelta(days=365), t, tol=60)
                dv = db[2] if db and (at[0] - db[0]).days < 120 else (0.0 if li else None)
                if db and db_ly and (at[0] - db[0]).days < 120 and db_ly_a and db_ly_a[2] > 0:
                    r["debt_chg"] = db[2] / A_ - db_ly[2] / db_ly_a[2]
                ca = S["cash"].asof(t, fresh=500)
                cv = ca[2] if ca else 0.0
                if op:
                    ic = (eq[2] if eq else 0) + (dv or 0) - cv
                    if ic > 0.05 * A_:
                        r["roic"] = op[2] * 0.79 / ic
                    ev = mcap + (dv or 0) - cv
                    if ev > 0:
                        r["ebit_ev"] = op[2] / ev
            if rev_ly:
                r["rev_up"] = rev[2] > rev_ly[2]
            if eq and eq[2] > 0:
                r["pb"] = mcap / eq[2]
                if li:
                    r["de"] = li[2] / eq[2]
            sh_ly = S["shares"].at(sh[0] - timedelta(days=365), t, tol=60)
            if sh_ly and sh_ly[2] > 0:
                r["sh_chg"] = sh_now_basis / (sh_ly[2] * split_after(sh_ly[0])) - 1
            r["mom12"] = a[i] / a[i - 12] - 1
            r["mom6"] = a[i] / a[i - 6] - 1 if np.isfinite(a[i - 6]) else None
            w = a[i - 11:i + 1]
            r["hi52"] = a[i] / np.nanmax(w) - 1
            rets = np.diff(np.log(w[np.isfinite(w)]))
            r["vol12"] = float(np.std(rets) * math.sqrt(12)) if len(rets) > 6 else None
            r["lmcap"] = math.log10(mcap)
            r["mcap"] = mcap
            # 라벨 — 100일선 6개월치(신호 달 포함 7개 월말값)가 모두 있어야 붙임. 신호 시점 100일선은 과거 주가만 사용
            mw = mv[i:i + H + 1]
            if i + H < n - 1 and np.isfinite(a[i + H]) and len(mw) == H + 1 and np.isfinite(mw).all() and mw[0] > 0:
                r6 = a[i + H] / a[i] - 1
                r["r6"] = r6
                r["spy6"] = spy[i + H] / spy[i] - 1
                r["beat"] = r6 > r["spy6"]
                ups = int((np.diff(mw) > 0).sum())
                r["ma_ups"] = ups
                r["win"] = bool(ups >= UP_MIN and r["beat"])          # 승자: 6/6 + S&P500 초과
                r["win_ref"] = bool(ups >= REF_MIN and r["beat"])     # 참고: 5/6 이상 + S&P500 초과
                # 1~12개월 경로(12개월이 안 지난 신호는 뒤쪽이 빈칸) — 월별 표·고점 시기용
                fw = np.full(HP, np.nan)
                sw = np.full(HP, np.nan)
                mm = np.full(HP + 1, np.nan)
                k = min(HP, n - 2 - i)
                fw[:k], sw[:k] = a[i + 1:i + 1 + k], spy[i + 1:i + 1 + k]
                mm[:k + 1] = mv[i:i + k + 1]
                r["pathr"] = fw / a[i] - 1
                r["paths"] = sw / spy[i] - 1
                d_ = np.diff(mm)
                r["pathm"] = np.where(np.isfinite(d_), (d_ > 0).astype(float), np.nan)
                if np.isfinite(fw).all():
                    r["peak_m"] = int(np.argmax(fw)) + 1           # 12개월 안 최고가까지 개월
                    r["peak_r"] = float(fw.max() / a[i] - 1)
            rows.append(r)
    df = pd.DataFrame(rows)
    df["month"] = months[df["i"].values]
    return df


def wilson(k, n, z=1.64):
    if n == 0:
        return 0
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def wilson_hi(k, n, z=1.64):
    if n == 0:
        return 1
    p = k / n
    return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def dedup(sub, gap=GAP):
    """같은 종목의 신호는 직전에 센 신호와 gap개월 이상 떨어졌을 때만 다시 셈 → 독립 표본"""
    if len(sub) == 0:
        return sub
    s = sub.sort_values(["tk", "i"])
    keep, last_tk, last_i = [], None, -10 ** 9
    for idx, tk, i in zip(s.index, s["tk"].values, s["i"].values):
        if tk != last_tk:
            last_tk, last_i = tk, -10 ** 9
        if i - last_i >= gap:
            keep.append(idx)
            last_i = i
    return s.loc[keep]


def sector_of(sic):
    if sic is None:
        return "미상"
    for lo, hi, nm in SECTORS:
        if lo <= sic <= hi:
            return nm
    return "기타"


def add_ranks(df, sic):
    """후보 지표를 '같은 달·같은 업종' 안의 백분위 순위(0~1)로 바꿈 (업종이 15종목 미만이면 같은 달 전체 순위)
    → 기준값이 시기·업종에 따라 흔들리지 않게 해 과최적화를 줄임. 같은 달 정보만 쓰므로 미래 정보 없음"""
    df["sec"] = [sector_of(sic.get(t)) for t in df["tk"].values]
    for f in FEATURES:
        r_all = df.groupby("month")[f].rank(pct=True)
        if sic:
            gs = df.groupby(["month", "sec"])[f]
            r_sec, cnt = gs.rank(pct=True), gs.transform("count")
            df[f + "_r"] = r_sec.where(cnt >= 15, r_all)
        else:
            df[f + "_r"] = r_all
    return df


def peak_dist(sub, no_dedup=False):
    """신호 뒤 12개월 안 최고가까지 걸린 개월 수 분포 (6개월 판정 구간 안·밖 비율 포함)"""
    lab = sub if no_dedup else dedup(sub[sub["win"].notna()])
    x = lab["peak_m"].dropna()
    if len(x) < 20:
        return {"n": int(len(x))}
    pr = lab["peak_r"].dropna()
    return {"n": int(len(x)), "p25": float(x.quantile(0.25)), "med": float(x.median()), "p75": float(x.quantile(0.75)),
            "share_in6": float((x <= H).mean()), "peak_r_med": float(pr.median()) if len(pr) else None}


def monthly(sub):
    """신호 뒤 1~12개월 각 달(7~12개월은 참고): 주가가 신호 때보다 높은 비율·S&P500보다 더 오른 비율·평균/중앙값 수익률,
    그달 100일선이 오른 비율, 신호 뒤 그달까지 100일선이 한 번도 안 꺾인 비율 (독립 표본)"""
    lab = dedup(sub[sub["win"].notna()])
    if len(lab) < 20:
        return {"n": int(len(lab))}
    R = np.vstack(lab["pathr"].values).astype(float)
    S = np.vstack(lab["paths"].values).astype(float)
    M = np.vstack(lab["pathm"].values).astype(float)
    out = []
    for k in range(HP):
        x, sp, mk = R[:, k], S[:, k], M[:, k]
        ok = np.isfinite(x) & np.isfinite(sp) & np.isfinite(mk)
        if ok.sum() < 10:
            break
        Mall = np.all(M[ok][:, :k + 1] == 1, axis=1)
        x, sp, mk = x[ok], sp[ok], mk[ok]
        out.append({"m": k + 1, "n": int(len(x)), "up": float((x > 0).mean()), "beat": float((x > sp).mean()),
                    "mean": float(x.mean()), "med": float(np.median(x)), "spy_med": float(np.median(sp)),
                    "ma_up": float(mk.mean()), "ma_all": float(Mall.mean())})
    return {"n": int(len(lab)), "months": out}


def survivorship(df):
    """생존편향 정보: 분석에서 빠진 상장폐지·인수 추정 회사 수 (fetch_sec.py가 기록)"""
    p = os.path.join(WORK, "universe_meta.json")
    meta = {}
    if os.path.exists(p):
        with open(p) as f:
            meta = json.load(f)
    meta.pop("yahoo_shares", None)
    meta.pop("yahoo_shares_tried", None)
    meta["analyzed_tickers"] = int(df["tk"].nunique())
    meta["note"] = ("Yahoo Finance는 상장폐지 종목의 주가를 주지 않아, SEC에는 재무가 남아 있어도 분석에 넣을 수 없습니다. "
                    "그래서 모든 확률이 실제보다 높게 나옵니다.")
    return meta


def hit(sub, col="win", gap=GAP):
    """'승자가 될 확률': 독립 표본(같은 종목 6개월 간격)으로 센 비율 + 윌슨 90% 신뢰구간"""
    lab = dedup(sub[sub[col].notna()], gap)
    n = len(lab)
    if n == 0:
        return {"n": 0}
    k = float(lab[col].sum())
    p = k / n
    # 같은 종목의 표본끼리는 서로 닮을 수 있어, 종목 단위로 묶은(클러스터) 분산으로 90% 신뢰구간 계산
    g_ = lab.groupby("tk")[col].agg(["sum", "count"])
    var = float(((g_["sum"] - p * g_["count"]) ** 2).sum()) / n ** 2
    var = var * len(g_) / max(1, len(g_) - 1)
    se = math.sqrt(max(var, 0))
    lo, hi = max(0.0, p - 1.645 * se), min(1.0, p + 1.645 * se)
    return {"n": int(n), "tickers": int(lab["tk"].nunique()), "rate": p, "lo": lo, "hi": hi,
            "w_lo": wilson(k, n), "w_hi": wilson_hi(k, n),
            **({"ref": float(lab["win_ref"].mean()), "beat": float(lab["beat"].mean()),
                "med_r6": float(lab["r6"].median()), "mean_r6": float(lab["r6"].mean())} if "win_ref" in lab else {})}


def band_mask(d, f, side):
    x = d[f + "_r"]
    return ((x >= 1 - BAND) if side == "hi" else (x <= BAND)).fillna(False).values


def trait_text(f, side):
    nm = FEATURES[f][0]
    return f"{nm} 업종 내 {'상위' if side == 'hi' else '하위'} {int(BAND * 100)}%"


RESEARCH_WINDOWS = (3, 6, 9, 12, 18, 24)


M18 = 18  # '18개월' 탭: 18개월 분석으로 지금 후보 찾기


def path_monthly(sub, A, up, spy, col, W, gap):
    """신호 뒤 1~W개월 각 달: 그달 100일선 상승 비율·S&P500보다 더 오른 비율·평균/중앙값 수익률 (독립 표본)"""
    lab = dedup(sub, gap)
    if len(lab) < 20:
        return {"n": int(len(lab))}
    ii = lab["i"].values
    jj = np.array([col[t] for t in lab["tk"].values])
    out = []
    for k in range(1, W + 1):
        a0, ak = A[ii, jj], A[ii + k, jj]
        r = ak / a0 - 1
        sr = spy[ii + k] / spy[ii] - 1
        u = up[ii + k, jj]
        ok = np.isfinite(r) & np.isfinite(u)
        out.append({"m": k, "n": int(ok.sum()), "ma_up": float(u[ok].mean()), "beat": float((r[ok] > sr[ok]).mean()),
                    "up": float((r[ok] > 0).mean()), "mean": float(r[ok].mean()), "med": float(np.median(r[ok])),
                    "spy_med": float(np.median(sr[ok]))})
    return {"n": int(len(lab)), "months": out}


def peak_arr(sub, A, col, W):
    """신호 뒤 W개월 안 최고가까지 걸린 개월 수 분포"""
    if len(sub) < 20:
        return {"n": int(len(sub))}
    ii = sub["i"].values
    jj = np.array([col[t] for t in sub["tk"].values])
    pm, pr = [], []
    for i, j in zip(ii, jj):
        w = A[i + 1:i + W + 1, j]
        if np.isfinite(w).all():
            pm.append(int(np.argmax(w)) + 1)
            pr.append(float(w.max() / A[i, j] - 1))
    x = pd.Series(pm)
    if len(x) < 20:
        return {"n": int(len(x))}
    return {"n": int(len(x)), "p25": float(x.quantile(0.25)), "med": float(x.median()), "p75": float(x.quantile(0.75)),
            "peak_r_med": float(np.median(pr)), "share_last3": float((x > W - 3).mean())}


def m18_section(df, lab, P, S_, base, traits, combos, A, up, spy, col, gap, names):
    """18개월 탭: 18개월 1위 조합·상위 특징 5개로 지금 종목 찾기 → data/m18.json (매주 자동 갱신)"""
    W = M18
    now = df[df["i"] == df["i"].max()].reset_index(drop=True)
    top5 = traits[:5]
    best = next((c for c in combos if c["both_above"]), combos[0] if combos else None)
    starts = lab[lab["start"]]
    res = {"window": W, "asof_month": now["month"].iloc[0].strftime("%Y-%m"), "base": base,
           "top5": [{k: t[k] for k in ("key", "side", "text", "early", "late", "min")} for t in top5],
           "winners": int(len(starts)), "combo": None, "score_groups": [], "combo_picks": [], "score_picks": []}
    feat = lambda r: {k: (None if pd.isna(r.get(k)) else float(r[k])) for k in
                      ("rev_g", "op_m", "roe", "debt_chg", "sh_chg", "mom12", "hi52", "mcap")}
    res["peak_all_winners"] = peak_arr(starts, A, col, W)
    res["monthly_base"] = path_monthly(lab[lab["period"] != ""], A, up, spy, col, W, gap)
    if best:
        m_lab = np.ones(len(lab), bool)
        m_now = np.ones(len(now), bool)
        for f, side in best["traits"]:
            m_lab &= band_mask(lab, f, side)
            m_now &= band_mask(now, f, side)
        cw = starts[m_lab[lab["start"].values]]
        res["combo"] = {**{k: best[k] for k in ("text", "traits", "early", "late", "lift_early", "lift_late", "both_above")},
                        "now_count": int(m_now.sum()), "winners": int(len(cw)),
                        "peak": peak_arr(cw, A, col, W) if len(cw) >= 20 else res["peak_all_winners"],
                        "peak_src": "조합 승자" if len(cw) >= 20 else "18개월 승자 전체",
                        "monthly": path_monthly(lab[m_lab & (lab["period"] != "").values], A, up, spy, col, W, gap)}
        for _, r in now[m_now].sort_values("mcap", ascending=False).iterrows():
            res["combo_picks"].append({"tk": r["tk"], "name": names.get(r["tk"], ""), "sec": r["sec"], "f": feat(r)})
    # 특징 점수: 상위 특징 5개 중 몇 개를 가졌나
    cnt_lab = sum(band_mask(lab, t["key"], t["side"]).astype(int) for t in top5) if top5 else np.zeros(len(lab), int)
    has_now = {t["key"]: band_mask(now, t["key"], t["side"]) for t in top5}
    cnt_now = sum(v.astype(int) for v in has_now.values()) if top5 else np.zeros(len(now), int)
    for kmin in (2, 3, 4, 5):
        if kmin > len(top5):
            break
        g = {p: hit(P[p][(cnt_lab >= kmin)[(lab["period"] == p).values]], gap=gap) for p in P}
        sw = starts[(cnt_lab >= kmin)[lab["start"].values]]
        res["score_groups"].append({"kmin": kmin, **{p: {x: g[p].get(x) for x in ("n", "tickers", "rate", "lo", "hi")} for p in P},
                                    "now_count": int((cnt_now >= kmin).sum()),
                                    "peak": peak_arr(sw, A, col, W) if len(sw) >= 20 else res["peak_all_winners"],
                                    "monthly": path_monthly(lab[(cnt_lab >= kmin) & (lab["period"] != "").values], A, up, spy, col, W, gap)})
    sel = now[cnt_now >= 3].assign(_k=cnt_now[cnt_now >= 3]).sort_values(["_k", "mcap"], ascending=[False, False]).head(150)
    for _, r in sel.iterrows():
        res["score_picks"].append({"tk": r["tk"], "name": names.get(r["tk"], ""), "sec": r["sec"], "score": int(r["_k"]),
                                   "has": [t["key"] for t in top5 if bool(band_mask(sel.loc[[_]], t["key"], t["side"])[0])],
                                   "f": feat(r)})

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            o = o.item()
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o
    with open(os.path.join(OUT, "m18.json"), "w") as f:
        json.dump(clean(res), f, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    print("M18 combo", res["combo"] and res["combo"]["text"], len(res["combo_picks"]), "score picks", len(res["score_picks"]))


def research_windows(df, adj, ma, spy, names=None):
    """연구용(사이트 정의는 안 바꿈): 승자 판정 기간을 3·6·9·12·18·24개월로 바꿔 가며
    '상승 시작점의 재무 특징이 얼마나 뚜렷한지' 비교 → data/research_windows.json
    승자(W개월) = W개월 동안 월말 일봉 100일선이 매달 전달보다 높고 + W개월 수익률 > S&P500
    재상승은 따로 셈, 앞 기간 = W개월 구간이 2020.12 안에 끝나는 시작 달, 뒤 기간 = 2021.1~"""
    n = len(adj.index)
    tks = list(adj.columns)
    A = adj.values.astype(float)
    M = ma.reindex(columns=tks).values.astype(float)
    up = np.full_like(M, np.nan)
    up[1:] = np.where(np.isfinite(M[1:]) & np.isfinite(M[:-1]), (M[1:] > M[:-1]).astype(float), np.nan)
    col = {t: j for j, t in enumerate(tks)}
    ii, jj = df["i"].values, np.array([col.get(t, -1) for t in df["tk"].values])
    out = []
    for W in RESEARCH_WINDOWS:
        win = np.full(len(df), np.nan)
        ok = (jj >= 0) & (ii + W < n - 1)
        for r in np.where(ok)[0]:
            i, j = ii[r], jj[r]
            u = up[i + 1:i + W + 1, j]
            if not np.isfinite(u).all() or not (np.isfinite(A[i, j]) and np.isfinite(A[i + W, j])):
                continue
            beat = A[i + W, j] / A[i, j] > spy[i + W] / spy[i]
            win[r] = float(u.all() and beat)
        d = df.assign(win=win)
        lab = d[d["win"].notna()].sort_values(["tk", "i"]).reset_index(drop=True)
        early_end = pd.Timestamp("2020-12-01") - pd.DateOffset(months=W)
        per = np.where(lab["month"] <= early_end, "early", np.where(lab["month"] >= LATE_SIG_START, "late", ""))
        lab["period"] = per
        start = np.zeros(len(lab), bool)
        epno = np.zeros(len(lab), int)
        prev_tk, prev_i, prev_w, cnt = None, -99, 0, 0
        for k, (tk, i, w) in enumerate(zip(lab["tk"].values, lab["i"].values, lab["win"].values)):
            if tk != prev_tk:
                cnt, prev_i, prev_w = 0, -99, 0
            if w == 1 and not (prev_w == 1 and prev_i == i - 1):
                cnt += 1
                start[k], epno[k] = True, cnt
            prev_tk, prev_i, prev_w = tk, i, w
        lab["start"], lab["epno"] = start, epno
        P = {"early": lab[lab["period"] == "early"], "late": lab[lab["period"] == "late"]}
        S_ = {k: v[v["start"]] for k, v in P.items()}
        gap = max(3, W)
        base = {k: hit(v, gap=gap) for k, v in P.items()}
        traits = []
        for f in FEATURES:
            best = None
            for side in ("hi", "lo"):
                row = {"key": f, "side": side, "text": trait_text(f, side)}
                good = True
                for p in ("early", "late"):
                    b_ = P[p][P[p][f + "_r"].notna()]
                    w_ = S_[p][S_[p][f + "_r"].notna()]
                    if len(w_) < 30 or len(b_) < 300:
                        good = False
                        break
                    sb = float(band_mask(b_, f, side).mean())
                    row[p] = float(band_mask(w_, f, side).mean()) / sb if sb else None
                if not good or row["early"] is None or row["late"] is None:
                    continue
                row["min"] = min(row["early"], row["late"])
                if best is None or row["min"] > best["min"]:
                    best = row
            if best:
                traits.append(best)
        traits.sort(key=lambda r: -r["min"])
        top = traits[:TOP_TRAITS]
        combos = []
        for kk in (2, 3):
            for cb in combinations(top, kk):
                row = {"text": [t["text"] for t in cb], "traits": [[t["key"], t["side"]] for t in cb]}
                for p in P:
                    m = np.ones(len(P[p]), bool)
                    for t in cb:
                        m &= band_mask(P[p], t["key"], t["side"])
                    h_ = hit(P[p][m], gap=gap)
                    row[p] = {x: h_.get(x) for x in ("n", "tickers", "rate", "lo", "hi")}
                    row["lift_" + p] = (h_.get("rate") or 0) / base[p]["rate"] if base[p].get("rate") else None
                okn = all((row[p]["n"] or 0) >= 100 for p in P)
                row["min_lift"] = min(row["lift_early"] or 0, row["lift_late"] or 0) if okn else 0
                row["both_above"] = bool(okn and row["early"]["lo"] > base["early"]["rate"] and row["late"]["lo"] > base["late"]["rate"])
                combos.append(row)
        combos.sort(key=lambda r: -r["min_lift"])
        starts = lab[lab["start"]]
        res = {"window": W, "episodes": int(len(starts)), "tickers": int(starts["tk"].nunique()),
               "rerise": int((starts["epno"] >= 2).sum()),
               "episodes_early": int(len(S_["early"])), "episodes_late": int(len(S_["late"])),
               "early_end": early_end.strftime("%Y-%m"), "base": base,
               "traits_top": traits[:5], "strong_traits": int(sum(t["min"] >= 1.2 for t in traits)),
               "mid_traits": int(sum(t["min"] >= 1.1 for t in traits)),
               "best_combo": combos[0] if combos else None, "combos": combos[:5],
               "score": combos[0]["min_lift"] if combos else 0}
        print("WINDOW", W, res["episodes"], json.dumps({k: res[k] for k in ("strong_traits", "mid_traits", "score")}),
              [(t["text"], round(t["min"], 2)) for t in traits[:5]], flush=True)
        out.append(res)
        if W == M18:
            m18_section(df, lab, P, S_, base, traits, combos, A, up, spy, col, gap, names)
    # 가장 뚜렷한 기간: 1위 조합이 두 기간 모두 기준선보다 확실히 높은(신뢰구간 하한 > 기준선) 기간 중 점수(두 기간 중 낮은 배수)가 가장 큰 것
    best = max(out, key=lambda r: (bool(r["best_combo"] and r["best_combo"]["both_above"]), r["score"], r["strong_traits"]))
    rj = {"updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "windows": out,
          "most_distinct": best["window"],
          "note": "연구용 비교 — 사이트의 승자 정의(6개월)는 바꾸지 않음. 특징·조합은 같은 자료에서 고른 것이라 별도 검증이 아님"}

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            o = o.item()
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o
    with open(os.path.join(OUT, "research_windows.json"), "w") as f:
        json.dump(clean(rj), f, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


OBS_TECH = {  # 상승 1개월 뒤에 볼 수 있는 주가·기술 지표
    "ret1_x": ("최근 1개월 S&P500 대비 초과수익", "%p"),
    "ma_slope1": ("100일선 1개월 기울기", "%"),
    "d100": ("주가의 100일선 위 거리", "%"),
    "d200": ("주가의 200일선 위 거리", "%"),
    "mom3": ("최근 3개월 주가 수익률", "%"),
    "vratio": ("1개월 거래량 ÷ 직전 6개월 평균", "배"),
    "vol12": ("12개월 변동성", "%"),
}
OBS_BOOL = {"new52": "그달 52주 신고가", "earn": "그달 실적(분기보고서) 공시"}


def obs_mask(d, key, side):
    if side == "yes":
        return (d[key] == 1).fillna(False).values
    return band_mask(d, key, side)


def obs_text(key, side):
    if side == "yes":
        return OBS_BOOL[key]
    nm = OBS_TECH[key][0] if key in OBS_TECH else FEATURES[key][0]
    return f"{nm} 업종 내 {'상위' if side == 'hi' else '하위'} {int(BAND * 100)}%"


def obs1_analysis(df, comps, adj, ma, spy, names, sic):
    """'상승 1개월 후 특징': 시작 달 s의 다음 달(o = s+1)에 보이는 모습으로 '그 W개월 구간이 승자인지' 맞히기 → data/obs1.json
    기준선 = 그달(o) 100일선이 올랐고 그달 수익률이 S&P500보다 높았던 모든 종목·월(1개월 뒤 투자자가 볼 수 있는 상태)"""
    n = len(adj.index)
    tks = list(adj.columns)
    col = {t: j for j, t in enumerate(tks)}
    A = adj.values.astype(float)
    M = ma.reindex(columns=tks).values.astype(float)
    rd = lambda fn: pd.read_csv(os.path.join(WORK, fn), index_col=0, parse_dates=True).reindex(index=adj.index, columns=tks)
    M2 = rd("ma200.csv").values.astype(float) if os.path.exists(os.path.join(WORK, "ma200.csv")) else np.full_like(A, np.nan)
    V = rd("vol.csv").values.astype(float) if os.path.exists(os.path.join(WORK, "vol.csv")) else np.full_like(A, np.nan)
    up = np.full_like(M, np.nan)
    up[1:] = np.where(np.isfinite(M[1:]) & np.isfinite(M[:-1]), (M[1:] > M[:-1]).astype(float), np.nan)
    # 실적 공시 달: 매출(TTM) 자료의 공시일이 있는 달
    months = adj.index
    filed = {}
    for c in comps:
        tk = c["tickers"][0].replace(".", "-")
        fm = set()
        for e, f, v in c.get("rev", []):
            k = months.searchsorted(pd.Timestamp(f).to_period("M").to_timestamp())
            fm.add(int(k))
        filed[tk] = fm
    d = df.copy()
    o = d["i"].values
    j = np.array([col.get(t, -1) for t in d["tk"].values])
    okj = j >= 0
    jj = np.where(okj, j, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a0, a1 = A[o, jj], A[o - 1, jj]
        ret1 = a0 / a1 - 1
        sret1 = spy[o] / spy[o - 1] - 1
        d["ret1_x"] = ret1 - sret1
        d["ma_slope1"] = M[o, jj] / M[o - 1, jj] - 1
        d["d100"] = a0 / M[o, jj] - 1
        d["d200"] = a0 / M2[o, jj] - 1
        d["mom3"] = a0 / A[o - 3, jj] - 1
        vprev = np.vstack([V[o - k, jj] for k in range(1, 7)])
        d["vratio"] = V[o, jj] / np.nanmean(vprev, axis=0)
    d["new52"] = (d["hi52"] >= -1e-9).astype(float)
    d["earn"] = [float(i in filed.get(t, ())) for t, i in zip(d["tk"].values, o)]
    d["cond"] = okj & (up[o, jj] == 1) & (ret1 > sret1)
    # 새 기술 지표의 업종 내 순위
    for f in OBS_TECH:
        if f + "_r" in d:
            continue
        x = d[f].replace([np.inf, -np.inf], np.nan)
        d[f] = x
        r_all = d.groupby("month")[f].rank(pct=True)
        if sic:
            gs = d.groupby(["month", "sec"])[f]
            d[f + "_r"] = gs.rank(pct=True).where(gs.transform("count") >= 15, r_all)
        else:
            d[f + "_r"] = r_all
    now = d[(d["i"] == d["i"].max()) & d["cond"]]
    trait_keys = [(k, side) for k in list(FEATURES) + list(OBS_TECH) for side in ("hi", "lo")] + [(k, "yes") for k in OBS_BOOL]
    out = {}
    for W in (6, M18):
        s_ = o - 1
        win = np.full(len(d), np.nan)
        ok = d["cond"].values & (s_ + W < n - 1)
        for r in np.where(ok)[0]:
            sv, jv = s_[r], jj[r]
            u = up[sv + 1:sv + W + 1, jv]
            if not np.isfinite(u).all() or not (np.isfinite(A[sv, jv]) and np.isfinite(A[sv + W, jv])):
                continue
            win[r] = float(u.all() and A[sv + W, jv] / A[sv, jv] > spy[sv + W] / spy[sv])
        lab = d.assign(win=win)
        lab = lab[lab["win"].notna()].reset_index(drop=True)
        smonth = months[lab["i"].values - 1]
        early_end = pd.Timestamp("2020-12-01") - pd.DateOffset(months=W)
        lab["period"] = np.where(smonth <= early_end, "early", np.where(smonth >= LATE_SIG_START, "late", ""))
        P = {"early": lab[lab["period"] == "early"], "late": lab[lab["period"] == "late"]}
        gap = W
        base = {k: hit(v, gap=gap) for k, v in P.items()}
        raw_base = {k: float(v["win"].mean()) for k, v in P.items()}
        traits = []
        for key, side in trait_keys:
            if side != "yes" and key + "_r" not in lab:
                continue
            row = {"key": key, "side": side, "text": obs_text(key, side)}
            good = True
            for p in P:
                m = obs_mask(P[p], key, side)
                if m.sum() < 200:
                    good = False
                    break
                row[p] = float(P[p]["win"].values[m].mean()) / raw_base[p] if raw_base[p] else None
                row["n_" + p] = int(m.sum())
            if not good or not row["early"] or not row["late"]:
                continue
            row["min"] = min(row["early"], row["late"])
            row["tech"] = key in OBS_TECH or key in OBS_BOOL
            traits.append(row)
        # 같은 지표의 상위·하위 중 더 나은 쪽만
        best_by = {}
        for t in traits:
            if t["key"] not in best_by or t["min"] > best_by[t["key"]]["min"]:
                best_by[t["key"]] = t
        traits = sorted(best_by.values(), key=lambda r: -r["min"])
        top = traits[:TOP_TRAITS]
        combos = []
        for kk in (2, 3):
            for cb in combinations(top, kk):
                row = {"text": [t["text"] for t in cb], "traits": [[t["key"], t["side"]] for t in cb]}
                for p in P:
                    m = np.ones(len(P[p]), bool)
                    for t in cb:
                        m &= obs_mask(P[p], t["key"], t["side"])
                    h_ = hit(P[p][m], gap=gap)
                    row[p] = {x: h_.get(x) for x in ("n", "tickers", "rate", "lo", "hi")}
                    row["lift_" + p] = (h_.get("rate") or 0) / base[p]["rate"] if base[p].get("rate") else None
                okn = all((row[p]["n"] or 0) >= 100 for p in P)
                row["min_lift"] = min(row["lift_early"] or 0, row["lift_late"] or 0) if okn else 0
                row["both_above"] = bool(okn and row["early"]["lo"] > base["early"]["rate"] and row["late"]["lo"] > base["late"]["rate"])
                combos.append(row)
        combos.sort(key=lambda r: (not r["both_above"], -r["min_lift"]))
        best = combos[0] if combos else None
        picks = []
        if best:
            m = np.ones(len(now), bool)
            for k_, sd in best["traits"]:
                m &= obs_mask(now, k_, sd)
            for _, r in now[m].sort_values("mcap", ascending=False).iterrows():
                picks.append({"tk": r["tk"], "name": names.get(r["tk"], ""), "sec": r["sec"],
                              "f": {k: (None if pd.isna(r.get(k)) else float(r[k])) for k in
                                    ("ret1_x", "ma_slope1", "d100", "mom6", "rev_g", "op_m", "mcap")}})
        out[str(W)] = {"window": W, "base": base, "n_cond_now": int(len(now)), "traits": traits[:12],
                       "combos": combos[:8], "best": best, "picks": picks,
                       "has_vol": bool(np.isfinite(V).any()), "has_ma200": bool(np.isfinite(M2).any())}
        print("OBS1", W, json.dumps({k: base[k].get("rate") for k in base}), [(t["text"], round(t["min"], 2)) for t in traits[:5]],
              best and best["text"], best and best["min_lift"], len(picks), flush=True)

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            x = x.item()
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x
    with open(os.path.join(OUT, "obs1.json"), "w") as f:
        json.dump(clean({"updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                         "asof_month": months[-1].strftime("%Y-%m"), **out}), f, allow_nan=False, ensure_ascii=False,
                  separators=(",", ":"))


def main():
    with gzip.open(os.path.join(WORK, "fundamentals.json.gz"), "rt") as f:
        comps = json.load(f)
    rd = lambda fn: pd.read_csv(os.path.join(WORK, fn), index_col=0, parse_dates=True)
    adj, close = rd("adj.csv"), rd("close.csv")
    splits = rd("splits.csv") if os.path.exists(os.path.join(WORK, "splits.csv")) else pd.DataFrame(index=adj.index)
    spy = adj["SPY"].values.astype(float)
    names = {c["tickers"][0].replace(".", "-"): c["name"] for c in comps}
    # 100일선: 일봉으로 계산한 진짜 100일선(work/ma100.csv). 없으면 월봉 5개월 평균으로 근사(사이트에 표시)
    ma, ma_method = None, "5m"
    if os.path.exists(os.path.join(WORK, "ma100.csv")):
        ma = rd("ma100.csv").reindex(index=adj.index)
        if ma.notna().any().sum() >= 0.7 * adj.shape[1]:
            ma_method = "daily100"
        else:
            ma = None
    if ma is None:
        ma = adj.rolling(5, min_periods=5).mean()
    print("MA method", ma_method)
    sic = {}
    if os.path.exists(os.path.join(WORK, "sic.json")):
        with open(os.path.join(WORK, "sic.json")) as f:
            sic = json.load(f)
    mp_ = os.path.join(WORK, "universe_meta.json")
    if os.path.exists(mp_):
        with open(mp_) as f:
            YSH.update(json.load(f).get("yahoo_shares", {}))
    print("SIC", len(sic), "Yahoo shares", len(YSH))
    df = build_rows(comps, adj, close, splits, spy, ma)
    print("rows", len(df), "tickers", df["tk"].nunique())
    for b in ("win", "win_ref", "beat"):
        df[b] = df[b].astype(float)
    for f in ("rev_g", "ni_g", "rev_accel", "sh_chg"):
        df.loc[df[f] > 10, f] = np.nan
    df.loc[df["ps"] > 200, "ps"] = np.nan
    df.loc[df["pb"] > 200, "pb"] = np.nan
    for f in ("accr", "roic", "debt_chg", "ebit_ev"):
        df.loc[df[f].abs() > 5, f] = np.nan
    df = add_ranks(df, sic)

    lab = df[df["win"].notna()].sort_values(["tk", "i"]).reset_index(drop=True)
    lab["period"] = np.where(lab["month"] <= EARLY_SIG_END, "early",
                             np.where(lab["month"] >= LATE_SIG_START, "late", ""))
    now = df[df["i"] == df["i"].max()].reset_index(drop=True)

    # 1단계: 상승의 시작점(에피소드) — 승자 조건을 만족하는 달이 연속되면 한 번의 상승(첫 달만 셈).
    # 연속이 끊긴 뒤(바로 전달이 승자 조건을 만족하지 않음) 다시 만족하면, 간격과 상관없이 새 상승(재상승)으로 셈
    start, epno = np.zeros(len(lab), bool), np.zeros(len(lab), int)
    prev_tk, prev_i, prev_w, cnt = None, -99, 0, 0
    for j, (tk, i, w) in enumerate(zip(lab["tk"].values, lab["i"].values, lab["win"].values)):
        if tk != prev_tk:
            cnt, prev_i, prev_w = 0, -99, 0
        if w == 1 and not (prev_w == 1 and prev_i == i - 1):
            cnt += 1
            start[j], epno[j] = True, cnt
        prev_tk, prev_i, prev_w = tk, i, w
    lab["start"], lab["epno"] = start, epno
    starts = lab[lab["start"]]
    P = {"all": lab, "early": lab[lab["period"] == "early"], "late": lab[lab["period"] == "late"]}
    S_ = {k: v[v["start"]] for k, v in P.items()}
    base = {k: hit(v) for k, v in P.items()}
    print("BASE", json.dumps(base))
    winners = {"episodes": int(len(starts)), "tickers": int(starts["tk"].nunique()),
               "by_year": {int(y): int(c) for y, c in starts.groupby(starts["month"].dt.year).size().items()},
               "early": int(len(S_["early"])), "late": int(len(S_["late"])),
               "peak": peak_dist(starts, no_dedup=True),
               "med_r6": float(starts["r6"].median()), "med_spy6": float(starts["spy6"].median()),
               "first": int((starts["epno"] == 1).sum()), "rerise": int((starts["epno"] >= 2).sum()),
               "rerise_tickers": int(starts.loc[starts["epno"] >= 2, "tk"].nunique()),
               "max_ep": int(starts["epno"].max()) if len(starts) else 0,
               "ep_dist": {str(k): int(v) for k, v in starts["epno"].clip(upper=5).value_counts().sort_index().items()}}
    ex = starts.sort_values("r6", ascending=False)
    winners["examples"] = [{"tk": r["tk"], "name": names.get(r["tk"], ""), "start": r["month"].strftime("%Y-%m"),
                            "r6": float(r["r6"]), "spy6": float(r["spy6"]), "sec": r["sec"],
                            "mcap": float(r["mcap"])} for _, r in ex.head(150).iterrows()]
    big = starts[starts["mcap"] >= 1e10].sort_values("month", ascending=False)  # 대형주 최근 사례
    winners["recent_large"] = [{"tk": r["tk"], "name": names.get(r["tk"], ""), "start": r["month"].strftime("%Y-%m"),
                                "r6": float(r["r6"]), "spy6": float(r["spy6"]), "sec": r["sec"]}
                               for _, r in big.head(40).iterrows()]

    # 2단계: 공통점 — 승자 시작점 중 업종 내 상위/하위 20%에 든 비율 vs 전체 종목·월 비율
    traits = []
    for f, (nm, unit) in FEATURES.items():
        best = None
        for side in ("hi", "lo"):
            row = {"key": f, "side": side, "name": nm, "text": trait_text(f, side)}
            ok = True
            for p in ("all", "early", "late"):
                b_ = P[p][P[p][f + "_r"].notna()]
                w_ = S_[p][S_[p][f + "_r"].notna()]
                if len(w_) < 30 or len(b_) < 300:
                    ok = False
                    break
                sw, sb = float(band_mask(w_, f, side).mean()), float(band_mask(b_, f, side).mean())
                row[p] = {"win_share": sw, "base_share": sb, "lift": sw / sb if sb else None, "n_win": int(len(w_))}
            if not ok:
                continue
            row["min_lift"] = min(row["early"]["lift"], row["late"]["lift"])
            row["consistent"] = bool(row["early"]["lift"] >= 1.1 and row["late"]["lift"] >= 1.1)
            # 처음 오른 경우 vs 재상승(같은 종목 2번째 이후) — 시작점 특징이 다른지
            for nm_, sub_ in (("first", starts[starts["epno"] == 1]), ("rerise", starts[starts["epno"] >= 2])):
                w_ = sub_[sub_[f + "_r"].notna()]
                b_ = lab[lab[f + "_r"].notna()]
                if len(w_) >= 30:
                    sw = float(band_mask(w_, f, side).mean())
                    sb = float(band_mask(b_, f, side).mean())
                    row[nm_] = {"win_share": sw, "lift": sw / sb if sb else None, "n_win": int(len(w_))}
            row["med_win"] = float(starts[f].median()) if starts[f].notna().any() else None
            row["med_all"] = float(lab[f].median()) if lab[f].notna().any() else None
            row["pct"] = f in PCT
            if best is None or row["min_lift"] > best["min_lift"]:
                best = row
        if best:
            traits.append(best)
    traits.sort(key=lambda r: -r["min_lift"])
    sectors = []
    for sec in sorted(lab["sec"].unique()):
        row = {"sec": sec}
        for p in ("all", "early", "late"):
            sb = float((P[p]["sec"] == sec).mean())
            sw = float((S_[p]["sec"] == sec).mean()) if len(S_[p]) else 0
            row[p] = {"win_share": sw, "base_share": sb, "lift": sw / sb if sb else None}
        row["min_lift"] = min(row["early"]["lift"] or 0, row["late"]["lift"] or 0)
        sectors.append(row)
    sectors.sort(key=lambda r: -r["min_lift"])

    # 조합: 앞·뒤 기간 모두에서 배수 1.1 이상이던 상위 특징(최대 6개)으로 2~3개 조합
    top = [t for t in traits if t["consistent"]][:TOP_TRAITS]
    weak = len(top) < 2  # 두 기간 모두 1.1배 넘는 특징이 2개 미만이면 배수가 가장 큰 특징으로 대신(약함 표시)
    if weak:
        top = traits[:4]
    combos = []
    for kk in (2, 3):
        for cb in combinations(top, kk):
            m = {p: np.ones(len(P[p]), bool) for p in P}
            mnow = np.ones(len(now), bool)
            for t in cb:
                for p in P:
                    m[p] &= band_mask(P[p], t["key"], t["side"])
                mnow &= band_mask(now, t["key"], t["side"])
            row = {"traits": [[t["key"], t["side"]] for t in cb], "text": [t["text"] for t in cb],
                   **{p: hit(P[p][m[p]]) for p in P}, "now_count": int(mnow.sum())}
            ok = all(row[p].get("n", 0) >= 100 for p in ("early", "late"))
            row["ok_n"] = ok
            row["lift_early"] = row["early"].get("rate", 0) / base["early"]["rate"] if base["early"].get("rate") else None
            row["lift_late"] = row["late"].get("rate", 0) / base["late"]["rate"] if base["late"].get("rate") else None
            # 두 기간 모두 신뢰구간 하한이 기준선보다 높아야 '양쪽 모두 높음'
            row["both_above"] = bool(ok and row["early"]["lo"] > base["early"]["rate"] and row["late"]["lo"] > base["late"]["rate"])
            row["score"] = min(row["lift_early"] or 0, row["lift_late"] or 0) if ok else 0
            combos.append(row)
    combos.sort(key=lambda r: (not r["both_above"], -r["score"]))
    combos = combos[:15]
    for j, c in enumerate(combos):
        c["id"] = f"C{j + 1}"
    # 후보: 상위 조합 3개에 지금 해당하는 종목 + 각 조합의 고점 시기·월별 표
    picks = []
    for c in combos[:3]:
        m_all = np.ones(len(lab), bool)
        m_now = np.ones(len(now), bool)
        for f, side in c["traits"]:
            m_all &= band_mask(lab, f, side)
            m_now &= band_mask(now, f, side)
        sub = lab[m_all]
        c["peak_win"] = peak_dist(sub[sub["start"]], no_dedup=True)  # 이 조합으로 시작한 승자들의 고점 시기
        c["peak_all"] = peak_dist(sub)                               # 이 조합 신호 전체
        c["monthly"] = {p: monthly(sub[sub["period"] == p] if p != "all" else sub) for p in ("all", "early", "late")}
        for _, r in now[m_now].sort_values("mcap", ascending=False).iterrows():
            picks.append({"combo": c["id"], "tk": r["tk"], "name": names.get(r["tk"], ""), "sec": r["sec"],
                          "f": {k: (None if pd.isna(r.get(k)) else float(r[k])) for k in
                                ("rev_g", "op_m", "roe", "mom6", "mom12", "hi52", "ps", "mcap")}})
    monthly_base = {p: monthly(P[p]) for p in ("all", "early", "late")}
    data_fix = {"shares_rejected": FIX["shares_rejected"], "shares_tickers": len(FIX["shares_tickers"]),
                "implausible_rows": FIX["implausible_rows"], "yahoo_checked": len(YSH),
                "rescaled_count": len(FIX["rescaled"]), "excluded_count": len(FIX["excluded"]),
                "rescaled": FIX["rescaled"], "excluded": FIX["excluded"],
                "implausible_tickers": dict(sorted(FIX["implausible_tickers"].items(), key=lambda z: -z[1])[:40]),
                "top_mcap_now": [[r_["tk"], float(r_["mcap"])] for _, r_ in now.sort_values("mcap", ascending=False).head(25).iterrows()]}
    res = {"updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
           "asof_month": now["month"].iloc[0].strftime("%Y-%m") if len(now) else None,
           "period": {"from": FEAT_START.strftime("%Y-%m"), "early_end": EARLY_SIG_END.strftime("%Y-%m"),
                      "late_from": LATE_SIG_START.strftime("%Y-%m"), "last_label": lab["month"].max().strftime("%Y-%m")},
           "def": {"ma_method": ma_method, "window": H, "up_min": UP_MIN, "ref_min": REF_MIN, "gap": GAP, "band": BAND,
                   "ma_label": "100일 이동평균(일봉)" if ma_method == "daily100" else "100일선 ≈ 5개월선 근사(월봉 5개월 평균)"},
           "universe": {"rows": int(len(df)), "tickers": int(df["tk"].nunique()), "now": int(len(now)),
                        "labeled": int(len(lab))},
           "base": base, "winners": winners, "traits_weak": weak, "top_traits": [[t["key"], t["side"]] for t in top], "traits": traits, "sectors": sectors, "combos": combos,
           "picks": picks, "monthly_base": monthly_base, "data_fix": data_fix,
           "survivorship": survivorship(df),
           "features": {k: {"name": v[0], "unit": v[1], "pct": k in PCT} for k, v in FEATURES.items()}}

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            o = o.item()
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(clean(res), f, allow_nan=False, ensure_ascii=False, separators=(",", ":"), default=lambda o: None)
    print("done. winners", len(starts), "traits", len(traits), "combos", len(combos), "picks", len(picks))
    research_windows(df, adj, ma, spy, names)
    obs1_analysis(df, comps, adj, ma, spy, names, sic)


if __name__ == "__main__":
    main()
