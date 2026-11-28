"""10년 백테스트: '200일 이동평균선이 2년 내내 오른' 종목의 상승 초입 재무 공통점 찾기 → data/results.json

목표(성공) 정의 — 2026-11-28 사용자 요청으로 변경(2안 선택)
- 신호 뒤 24개월 중 22개월 이상 매달 말 200일선이 전달 말보다 높고, 24개월 뒤 200일선이 신호 때보다 +20% 이상
- 참고(엄격) 정의: 24개월 내내(24/24) 200일선 상승
- 200일선은 일봉(work/ma200.csv)으로 계산, 없으면 월봉 10개월 평균으로 근사(사이트에 표시)
- 신호 시점 200일선은 그날까지의 과거 주가만 사용

원칙
- 시점 기준: 매월 말, 그날까지 SEC에 공시된 재무만 사용 (미래 정보 금지)
- 학습(신호 2016-06~2018-12, 2년 결과는 2020-12까지)에서 조건을 찾고, 검증(2021-01~)에서 실제 적중률을 따로 측정
- 사이트에는 검증 기간의 실제 확률을 그대로 표시 (부풀리지 않음)
- 목표: '2년 꾸준히 상승'(아래 steady 정의) 확률. 보조로 S&P500보다 더 오른 비율도 함께 계산
- 표본 중복 제거: 같은 종목은 신호 사이 12개월 이상 간격일 때만 다시 셈(독립 표본) + 윌슨 90% 신뢰구간
- 과최적화 방지: 학습 기간을 앞·뒤 절반으로 나눠 두 구간 모두에서 좋았던 조건만 고름
"""
import gzip, json, math, os
from statistics import NormalDist
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

WORK, OUT = "work", "data"
os.makedirs(OUT, exist_ok=True)
TRAIN_END = pd.Timestamp("2020-12-01")
H = 24  # 2년(개월)
# 학습 신호는 2년 결과(라벨)가 TRAIN_END 안에서 끝나는 달까지만 사용(퍼지) →
# 학습 라벨이 검증 기간(2021.1~) 주가를 쓰지 않도록 함. 2019~2020 신호는 학습·검증 어디에도 안 씀
TRAIN_SIG_END = TRAIN_END - pd.DateOffset(months=H)  # 2018-12
TRAIN_MID = pd.Timestamp("2017-09-01")  # 학습 신호 기간(2016.6~2018.12) 앞·뒤 절반 경계
GAP = 12  # 같은 종목 신호를 다시 셀 최소 간격(개월)
# 고치기 전(2026-11-28 이전) 사이트가 쓰던 검증 통과 규칙 — 같은 기준으로 다시 재서 새 규칙과 비교
OLD_RULES = {
    "옛R1": [("pb", ">=", 10.768497718454457), ("ps", ">=", 3.804709290335918), ("sh_chg", "<=", -0.010753856108689064)],
    "옛R10": [("hi52", "<=", -0.24214056325778416), ("lmcap", ">=", 10.197955894218383)],
    "옛R4": [("de", ">=", 2.327665510296452), ("op_m", ">=", 0.2766059610817982)],
    "옛R11": [("roe", ">=", 0.32043291024478693)],
}
FEAT_START = pd.Timestamp("2016-06-01")
REF_UP_MIN, REF_GAIN = 22, 0.20  # 주 정의: 24개월 중 22개월 이상 상승 + 200일선 +20% 이상
MIN_MCAP, MIN_PX = 3e8, 3.0

FEATURES = {  # key: (한국어 이름, 단위, 좋은 방향 설명용)
    "rev_g": ("매출 성장률(전년비)", "%"),
    "rev_accel": ("매출 성장 가속(직전 분기 대비)", "%p"),
    "ni_g": ("순이익 성장률(전년비)", "%"),
    "op_m": ("영업이익률", "%"),
    "op_m_chg": ("영업이익률 개선(전년비)", "%p"),
    "gp_m": ("매출총이익률", "%"),
    "roe": ("ROE", "%"),
    "fcf_m": ("FCF 마진", "%"),
    "fcf_y": ("FCF 수익률(FCF/시총)", "%"),
    "ey": ("이익수익률(1/PER)", "%"),
    "ps": ("PSR(시총/매출)", "배"),
    "pb": ("PBR", "배"),
    "de": ("부채비율(부채/자본)", "배"),
    "sh_chg": ("주식수 변화(전년비)", "%"),
    "mom12": ("최근 12개월 주가 수익률", "%"),
    "mom6": ("최근 6개월 주가 수익률", "%"),
    "hi52": ("52주 고점 대비 위치", "%"),
    "vol12": ("12개월 변동성", "%"),
    "lmcap": ("시가총액", ""),
    "gpa": ("매출총이익/총자산", "%"),
    "accr": ("발생액(순이익-영업현금)/총자산", "%"),
    "roic": ("ROIC(세후 영업이익/투하자본)", "%"),
    "debt_chg": ("부채(장기차입) 비중 변화(전년비)", "%p"),
    "ebit_ev": ("영업이익/기업가치(EV/EBIT 역수)", "%"),
    "px_ma": ("주가의 200일선 대비 위치", "%"),
    "ma_slope": ("200일선 3개월 기울기", "%"),
}
# 미리 정한 후보 조건(가설 방향 1개씩, 크기·52주 위치만 양방향). 업종 안 백분위 순위로 판단
CANDS = [("rev_g", "hi"), ("rev_accel", "hi"), ("op_m_chg", "hi"), ("fcf_m", "hi"), ("roic", "hi"),
         ("roe", "hi"), ("debt_chg", "lo"), ("sh_chg", "lo"), ("accr", "lo"), ("gpa", "hi"),
         ("mom6", "hi"), ("mom12", "hi"), ("hi52", "hi"), ("hi52", "lo"), ("ebit_ev", "hi"),
         ("ps", "lo"), ("pb", "lo"), ("lmcap", "hi"), ("lmcap", "lo"), ("px_ma", "hi"), ("ma_slope", "hi")]
RANK_LEVELS = (0.7, 0.8)  # 상위 30%·20% (낮을수록 좋은 지표는 하위 30%·20%)
TOP_K = 10  # 검증에 넘기는 새 후보 수(다중 검정 보정에 사용)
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
PCT = {"rev_g", "rev_accel", "ni_g", "op_m", "op_m_chg", "gp_m", "roe", "fcf_m", "fcf_y", "ey",
       "sh_chg", "mom12", "mom6", "hi52", "vol12", "gpa", "accr", "roic", "debt_chg", "ebit_ev", "px_ma", "ma_slope"}
BOOLS = {"ni_pos": "순이익 흑자", "ocf_pos": "영업현금흐름 흑자", "fcf_pos": "FCF 흑자",
         "rev_up": "매출 증가"}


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
            if np.isfinite(mv[i]) and mv[i] > 0:  # 그달 말까지의 과거 주가로만 계산된 200일선
                r["px_ma"] = a[i] / mv[i] - 1
                if np.isfinite(mv[i - 3]) and mv[i - 3] > 0:
                    r["ma_slope"] = mv[i] / mv[i - 3] - 1
            # 라벨 (2년 뒤) — 200일선 24개월이 모두 있어야 라벨을 붙임
            mw = mv[i:i + H + 1]
            if i + H < n - 1 and np.isfinite(a[i + H]) and len(mw) == H + 1 and np.isfinite(mw).all() and mw[0] > 0:
                fw = a[i + 1:i + H + 1]
                r24 = a[i + H] / a[i] - 1
                r["r24"] = r24
                r["up2"] = r24 > 0
                r["spy24"] = spy[i + H] / spy[i] - 1
                r["beat"] = r24 > r["spy24"]
                r["pathr"] = fw / a[i] - 1                      # 1~24개월 뒤 수익률
                r["paths"] = spy[i + 1:i + H + 1] / spy[i] - 1   # 같은 기간 S&P500(SPY)
                r["peak_m"] = int(np.nanargmax(fw)) + 1 if np.isfinite(fw).any() else None  # 2년 안 최고가까지 개월
                r["peak_r"] = float(np.nanmax(fw) / a[i] - 1) if np.isfinite(fw).any() else None
                ups = int((np.diff(mw) > 0).sum())
                r["ma_ups"] = ups
                r["pathm"] = np.diff(mw) > 0                      # 1~24개월 각 달 200일선 상승 여부
                # 2026-11-28 사용자 선택(2안): 주 정의 = 24개월 중 22개월 이상 상승 + 24개월 뒤 200일선 +20% 이상
                r["steady"] = bool(ups >= REF_UP_MIN and mw[-1] / mw[0] - 1 >= REF_GAIN)
                r["steady_ref"] = bool(ups == H)                    # 참고: 24개월 내내 200일선 상승(24/24)
                r["ma_gain"] = float(mw[-1] / mw[0] - 1)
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


def stats(sub):
    lab = sub[sub["up2"].notna()]
    if len(lab) == 0:
        return {"n": 0}
    raw = len(lab)
    lab = dedup(lab)
    n, k = len(lab), float(lab["steady"].sum())
    return {"n": int(n), "raw_n": int(raw), "tickers": int(lab["tk"].nunique()),
            "steady": k / n, "steady_lo": wilson(k, n), "steady_hi": wilson_hi(k, n),
            "up2": float(lab["up2"].mean()), "beat": float(lab["beat"].mean()),
            "med_r24": float(lab["r24"].median()), "spy_r24": float(lab["spy24"].median()),
            "p10_r24": float(lab["r24"].quantile(0.1)),
            "ref": float(lab["steady_ref"].mean()), "ma_gain_med": float(lab["ma_gain"].median()),
            "k_beat": float(lab["beat"].sum())}


def perf(sub):
    lab = sub[sub["up2"].notna()]
    if len(lab) == 0:
        return {"n": 0}
    lab = dedup(lab)
    med = float(lab["r24"].median())
    return {"n": int(len(lab)), "tickers": int(lab["tk"].nunique()), "up2": float(lab["up2"].mean()),
            "steady": float(lab["steady"].mean()),
            "beat": float(lab["beat"].mean()), "mean_r24": float(lab["r24"].mean()), "med_r24": med,
            "med_ann": (1 + med) ** 0.5 - 1, "spy_r24": float(lab["spy24"].mean())}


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
    for f in sorted({f for f, _ in CANDS}):
        r_all = df.groupby("month")[f].rank(pct=True)
        if sic:
            gs = df.groupby(["month", "sec"])[f]
            r_sec, cnt = gs.rank(pct=True), gs.transform("count")
            df[f + "_r"] = r_sec.where(cnt >= 15, r_all)
        else:
            df[f + "_r"] = r_all
    return df


def cand_conditions():
    out = []
    for f, d in CANDS:
        for lv in RANK_LEVELS:
            out.append((f + "_r", ">=", lv) if d == "hi" else (f + "_r", "<=", round(1 - lv, 2)))
    return out


def cond_mask(df, c):
    f, op, v = c
    x = df[f]
    if op == ">=":
        return (x >= v).fillna(False).values
    if op == "<=":
        return (x <= v).fillna(False).values
    return (x.astype(float) == v).fillna(False).values


def search(train, min_n=150, min_tk=50, min_half=60, beam_pairs=15):
    """미리 정한 후보(지표 21개 × 2단계)만 검사: 1개 조건 전부, 2개 조합 전부, 3개 조합은 상위 2개 조합 15개에만 1개를 더함.
    학습 표본은 분기 1회(3·6·9·12월). 학습 앞·뒤 절반 각각에서
      - '200일선 상승' 확률 윌슨 하한이 그 절반의 전체 평균보다 높아야 하고
      - S&P500 초과 비율도 그 절반의 전체 평균보다 높아야 함
    점수 = 두 절반 중 낮은 쪽의 (윌슨 하한 - 절반 평균). 반환: (상위 TOP_K 규칙, 검사한 조합 수)"""
    train = train[train["month"].dt.month.isin((3, 6, 9, 12))].reset_index(drop=True)
    y = train["steady"].astype(float).values
    bt = train["beat"].astype(float).values
    tk = train["tk"].values
    h1 = (train["month"] <= TRAIN_MID).values
    hs = [h1, ~h1]
    base_y = [y[h].mean() for h in hs]
    base_b = [bt[h].mean() for h in hs]
    conds = cand_conditions()
    cm = {c: cond_mask(train, c) for c in conds}
    tested = [0]

    def score(m):
        tested[0] += 1
        n = int(m.sum())
        if n < min_n or len(np.unique(tk[m])) < min_tk:
            return None
        sc = []
        for h, by, bb in zip(hs, base_y, base_b):
            mh = m & h
            nh = int(mh.sum())
            if nh < min_half or bt[mh].mean() <= bb:
                return None
            sc.append(wilson(float(y[mh].sum()), nh) - by)
        return min(sc)

    fam = lambda c: c[0]
    res = {}
    for c in conds:
        s_ = score(cm[c])
        if s_ is not None:
            res[(c,)] = s_
    pairs = {}
    for a_ in range(len(conds)):
        for b_ in range(a_ + 1, len(conds)):
            c1, c2 = conds[a_], conds[b_]
            if fam(c1) == fam(c2):
                continue
            s_ = score(cm[c1] & cm[c2])
            if s_ is not None:
                key = tuple(sorted((c1, c2)))
                pairs[key] = s_
    res.update(pairs)
    for key, _ in sorted(pairs.items(), key=lambda z: -z[1])[:beam_pairs]:
        m0 = cm[key[0]] & cm[key[1]]
        used = {fam(c) for c in key}
        for c in conds:
            if fam(c) in used:
                continue
            k3 = tuple(sorted(key + (c,)))
            if k3 in res:
                continue
            s_ = score(m0 & cm[c])
            if s_ is not None:
                res[k3] = s_
    ranked = sorted([(v, k) for k, v in res.items() if v > 0], key=lambda z: -z[0])
    picked = []
    for s_, k in ranked:  # 다양성: 이미 고른 규칙과 지표가 거의 겹치면 건너뜀
        fs = {c[0] for c in k}
        if all(len(fs & {c[0] for c in pk}) < max(1, len(fs) - 1) for _, pk in picked):
            picked.append((s_, k))
        if len(picked) >= TOP_K:
            break
    return [k for _, k in picked], tested[0], len(ranked)


def fmt_cond(c):
    f, op, v = c
    if op == "==":
        return BOOLS[f]
    if f.endswith("_r"):
        name = FEATURES[f[:-2]][0]
        return f"{name} 업종 내 {'상위' if op == '>=' else '하위'} {round((1 - v if op == '>=' else v) * 100)}%"
    name, unit = FEATURES[f]
    val = v * 100 if f in PCT else v
    s = f"{val:.1f}{unit}" if f != "lmcap" else f"${10 ** v / 1e9:.1f}B"
    return f"{name} {'≥' if op == '>=' else '≤'} {s}"


def rule_mask(df, rule):
    m = np.ones(len(df), bool)
    for c in rule:
        m &= cond_mask(df, c)
    return m


def by_year(df, m):
    out = {}
    sub = dedup(df[m & df["up2"].notna().values])
    for y, gg in sub.groupby(sub["month"].dt.year):
        out[int(y)] = {"n": int(len(gg)), "up2": float(gg["up2"].mean()), "steady": float(gg["steady"].mean()),
                       "beat": float(gg["beat"].mean())}
    return out


def peak_dist(sub):
    """신호 뒤 2년 안 최고가까지 걸린 개월 수 분포 (독립 표본 기준)"""
    lab = dedup(sub[sub["up2"].notna()])
    x = lab["peak_m"].dropna()
    if len(x) < 20:
        return {"n": int(len(x))}
    pr = lab["peak_r"].dropna()
    return {"n": int(len(x)), "p25": float(x.quantile(0.25)), "med": float(x.median()), "p75": float(x.quantile(0.75)),
            "share_last6": float((x >= 19).mean()), "peak_r_med": float(pr.median()) if len(pr) else None}


def monthly(sub):
    """신호 뒤 1~24개월 각 달: 오를 확률·S&P500 초과 확률·평균·중앙값 수익률 (독립 표본)"""
    lab = dedup(sub[sub["up2"].notna()])
    if len(lab) < 20:
        return {"n": int(len(lab))}
    R = np.vstack(lab["pathr"].values).astype(float)
    S = np.vstack(lab["paths"].values).astype(float)
    M = np.vstack(lab["pathm"].values).astype(bool)
    Mall = np.cumprod(M, axis=1).astype(bool)  # 신호 뒤 그달까지 한 번도 안 꺾임
    out = []
    for k in range(H):
        x, sp = R[:, k], S[:, k]
        ok = np.isfinite(x) & np.isfinite(sp)
        x, sp = x[ok], sp[ok]
        out.append({"m": k + 1, "n": int(len(x)), "up": float((x > 0).mean()), "beat": float((x > sp).mean()),
                    "mean": float(x.mean()), "med": float(np.median(x)), "spy_med": float(np.median(sp)),
                    "ma_up": float(M[:, k].mean()), "ma_all": float(Mall[:, k].mean())})
    return {"n": int(len(lab)), "months": out}


def mon_sum(m):
    if not m or "months" not in m:
        return None
    return {str(k): {f: m["months"][k - 1][f] for f in ("up", "beat", "med", "n", "ma_all")} for k in (6, 12, 24)}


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


def main():
    with gzip.open(os.path.join(WORK, "fundamentals.json.gz"), "rt") as f:
        comps = json.load(f)
    rd = lambda fn: pd.read_csv(os.path.join(WORK, fn), index_col=0, parse_dates=True)
    adj, close = rd("adj.csv"), rd("close.csv")
    splits = rd("splits.csv") if os.path.exists(os.path.join(WORK, "splits.csv")) else pd.DataFrame(index=adj.index)
    spy = adj["SPY"].values.astype(float)
    names = {c["tickers"][0].replace(".", "-"): c["name"] for c in comps}
    # 200일선: 일봉으로 계산한 진짜 200일선이 있으면 사용, 없으면 월봉 10개월 평균으로 근사
    mp = os.path.join(WORK, "ma200.csv")
    ma, ma_method = None, "10m"
    if os.path.exists(mp):
        ma = rd("ma200.csv").reindex(index=adj.index)
        if ma.notna().any().sum() >= 0.7 * adj.shape[1]:
            ma_method = "daily200"
        else:
            ma = None
    if ma is None:
        ma = adj.rolling(10, min_periods=10).mean()
    print("MA method", ma_method)
    sic = {}
    sp_ = os.path.join(WORK, "sic.json")
    if os.path.exists(sp_):
        with open(sp_) as f:
            sic = json.load(f)
    print("SIC", len(sic))
    mp_ = os.path.join(WORK, "universe_meta.json")
    if os.path.exists(mp_):
        with open(mp_) as f:
            YSH.update(json.load(f).get("yahoo_shares", {}))
    print("Yahoo shares", len(YSH))
    df = build_rows(comps, adj, close, splits, spy, ma)
    print("rows", len(df), "tickers", df["tk"].nunique())
    for tk in ("AAPL", "NVDA", "MSFT", "TSLA"):
        chk = df[(df["tk"] == tk) & df["month"].isin(pd.to_datetime(["2016-06-01", "2020-06-01", "2024-06-01"]))]
        print("CHECK mcap", tk, [(m.strftime("%Y-%m"), round(v / 1e9)) for m, v in zip(chk["month"], chk["mcap"])])
    for b in BOOLS:
        if b in df:
            df[b] = df[b].astype(float)
    for b in ("up2", "steady", "beat", "steady_ref"):
        df[b] = df[b].astype(float)
    # 극단값 정리
    for f in ("rev_g", "ni_g", "rev_accel", "sh_chg"):
        df.loc[df[f] > 10, f] = np.nan
    df.loc[df["ps"] > 200, "ps"] = np.nan
    df.loc[df["pb"] > 200, "pb"] = np.nan
    for f in ("gpa", "accr", "roic", "debt_chg", "ebit_ev"):
        df.loc[df[f].abs() > 5, f] = np.nan
    df = add_ranks(df, sic)

    lab = df[df["up2"].notna()]
    train = lab[lab["month"] <= TRAIN_SIG_END].reset_index(drop=True)
    test = lab[lab["month"] > TRAIN_END].reset_index(drop=True)
    last_i = df["i"].max()
    now = df[df["i"] == last_i].reset_index(drop=True)

    # 1) 상승 초입(에피소드 시작) 찾기
    lab = lab.sort_values(["tk", "i"])
    prev = lab.groupby("tk")["steady"].shift(1)
    prev_i = lab.groupby("tk")["i"].shift(1)
    lab["start"] = (lab["steady"] == 1) & ~((prev == 1) & (prev_i == lab["i"] - 1))
    starts = lab[lab["start"]]

    # 2) 공통점: 상승 초입 vs 전체
    common = []
    for f, (nm, unit) in FEATURES.items():
        x_all, x_st = lab[f].dropna(), starts[f].dropna()
        if len(x_all) < 1000 or len(x_st) < 50:
            continue
        sub_all = lab[lab[f].notna()]
        qb = pd.qcut(sub_all[f].rank(method="first"), 5, labels=False)
        buckets = []
        for b in range(5):
            sub = sub_all[qb == b]
            buckets.append({"lo": None if b == 0 else float(sub[f].min()), "hi": None if b == 4 else float(sub[f].max()),
                            "n": int(len(sub)), "up2": float(sub["up2"].mean()), "steady": float(sub["steady"].mean())})
        st_rates = [bk["steady"] for bk in buckets]
        common.append({"key": f, "name": nm, "unit": unit, "pct": f in PCT,
                       "med_all": float(x_all.median()), "med_start": float(x_st.median()),
                       "share_above_med": float((x_st > x_all.median()).mean()),
                       "buckets": buckets, "lift": float(max(st_rates) / max(1e-9, lab["steady"].mean())),
                       "spread": float(max(st_rates) - min(st_rates))})
    for b, nm in BOOLS.items():
        if b not in lab:
            continue
        common.append({"key": b, "name": nm, "bool": True,
                       "share_start": float(starts[b].mean()), "share_all": float(lab[b].mean()),
                       "steady_if": float(lab[lab[b] == 1]["steady"].mean()),
                       "steady_ifnot": float(lab[lab[b] == 0]["steady"].mean())})
    common.sort(key=lambda z: -z.get("spread", abs(z.get("steady_if", 0) - z.get("steady_ifnot", 0))))

    # 3) 규칙 찾기(학습) → 검증
    rules, seen_rules = [], set()
    found, n_tested, n_ok = search(train)
    print("SEARCH tested", n_tested, "train-ok", n_ok, "finalists", len(found))
    for target, label in (("steady", "200일선 2년 상승(22/24·+20%) + S&P500 초과"),):
        for rule in found:
            if rule in seen_rules:
                continue
            seen_rules.add(rule)
            rm_tr, rm_te, rm_now = rule_mask(train, rule), rule_mask(test, rule), rule_mask(now, rule)
            rules.append({"id": f"R{len(rules) + 1}", "goal": label, "target": target,
                          "conds": [list(c) for c in rule], "text": [fmt_cond(c) for c in rule],
                          "train": stats(train[rm_tr]), "test": stats(test[rm_te]),
                          "years": by_year(pd.concat([train, test]), np.concatenate([rm_tr, rm_te])),
                          "now_count": int(rm_now.sum())})
    base_test = stats(test)
    n_now = max(1, len(now))
    bs = base_test.get("steady", 0)
    bb = base_test.get("beat", 0)
    # 다중 검정 보정: 검증에 넣은 규칙 수(새 후보 + 고치기 전 4개)로 본페로니 → 한쪽 90%를 (1-0.10/K)로
    K_TEST = max(1, len(rules) + len(OLD_RULES))
    Z_ADJ = NormalDist().inv_cdf(1 - 0.10 / K_TEST)

    base_train = stats(train)

    def judge(r):  # 새 규칙·고치기 전 규칙 모두 같은 기준으로 판정
        t, tr = r["test"], r["train"]
        lift = t.get("steady", 0) - bs
        r["lift"] = lift
        r["beat_lift"] = t.get("beat", 0) - base_test.get("beat", 0)
        # 과최적화 의심: 학습보다 검증 확률이 크게(8%p 이상이면서 40% 이상) 떨어짐
        drop = tr.get("steady", 0) - t.get("steady", 0)
        r["overfit"] = bool(drop >= max(0.08, 0.4 * tr.get("steady", 0)))
        # 통과: 독립 표본 100개·50종목 이상, 검증 '꾸준상승' 확률이 평균보다 3%p 이상 높고
        #       신뢰구간 하한도 평균보다 높으며, 지금 전체의 15% 이하만 해당(너무 넓은 조건 제외), 과최적화 의심 아님
        basic = bool(t.get("n", 0) >= 100 and t.get("tickers", 0) >= 50 and lift >= 0.03
                     and t.get("steady_lo", 0) > bs and r["now_count"] <= 0.15 * n_now
                     and not r["overfit"])
        # 추가 기준(완화 없음, 더 엄격): 다중 검정 보정 하한도 평균 위 + S&P500 초과 비율이 평균보다 3%p 이상,
        # 그 보정 하한도 평균 위
        n_ = t.get("n", 0)
        t["steady_lo_adj"] = wilson(t.get("steady", 0) * n_, n_, Z_ADJ) if n_ else 0
        t["beat_lo_adj"] = wilson(t.get("k_beat", 0), n_, Z_ADJ) if n_ else 0
        r["checks"] = {"basic": basic, "mt": bool(t["steady_lo_adj"] > bs),
                       "beat": bool(r["beat_lift"] >= 0.03 and t["beat_lo_adj"] > bb),
                       "train_beat": bool(tr.get("beat", 0) > base_train.get("beat", 0))}
        r["passed"] = bool(all(r["checks"].values()))
        return r

    for r in rules:
        judge(r)
    rules.sort(key=lambda r: (not r["passed"], -(r["test"].get("steady_lo", 0))))
    for j, r in enumerate(rules):
        r["id"] = f"R{j + 1}"

    # 3-0) 고치기 전 규칙 vs 새 규칙 — 같은 검증 기간·같은 중복 제거로 비교, 새 규칙이 나쁘면 옛 규칙 유지
    allr = pd.concat([train, test]).reset_index(drop=True)
    def union_mask(d, rs):
        m = np.zeros(len(d), bool)
        for rr in rs:
            m |= rule_mask(d, rr)
        return m
    compare = []
    for nm, rr in OLD_RULES.items():
        cr = judge({"test": stats(test[rule_mask(test, rr)]), "train": stats(train[rule_mask(train, rr)]),
                    "now_count": int(rule_mask(now, rr).sum())})
        compare.append({"group": "고치기 전", "id": nm, "text": [fmt_cond(c) for c in rr],
                        "test": cr["test"], "train": cr["train"], "overfit": cr["overfit"], "passed": cr["passed"],
                        "checks": cr["checks"]})
    new_pass = [[tuple(c) for c in r["conds"]] for r in rules if r["passed"]]
    shown = [r for r in rules if r["passed"]] or rules[:3]  # 통과 규칙이 없으면 새 후보 상위 3개를 비교용으로
    for r in shown:
        compare.append({"group": "새 규칙" if r["passed"] else "새 후보(미통과)", "id": r["id"], "text": r["text"],
                        "test": r["test"], "train": r["train"], "overfit": r["overfit"], "passed": r["passed"],
                        "checks": r["checks"]})
    old_pass = [rr for (nm, rr), c in zip(OLD_RULES.items(), compare) if c["passed"]]
    old_u = stats(test[union_mask(test, old_pass or OLD_RULES.values())])
    new_u = stats(test[union_mask(test, new_pass)]) if new_pass else {"n": 0}
    adopt_new = bool(new_pass and new_u.get("n", 0) >= 100 and (not old_pass or new_u.get("steady", 0) >= old_u.get("steady", 0))
                     and new_u.get("steady_lo", 0) >= old_u.get("steady_lo", 0) - 0.01)
    compare_sum = {"old": old_u, "new": new_u, "base": base_test, "adopted": "new" if adopt_new else "old"}
    print("COMPARE", json.dumps(compare_sum, ensure_ascii=False))
    if not adopt_new:  # 새 규칙이 옛 규칙보다 못하면 옛 규칙을 같은 기준으로 다시 잰 값으로 사용
        for r in rules:
            r["passed"] = False
        for nm, rr in OLD_RULES.items():
            rm_tr, rm_te, rm_now = rule_mask(train, rr), rule_mask(test, rr), rule_mask(now, rr)
            t = stats(test[rm_te])
            rules.insert(0, judge({"id": nm, "goal": "고치기 전 규칙(같은 기준으로 다시 잼)", "target": "steady",
                                   "conds": [list(c) for c in rr], "text": [fmt_cond(c) for c in rr],
                                   "train": stats(train[rm_tr]), "test": t,
                                   "years": by_year(allr, np.concatenate([rm_tr, rm_te])),
                                   "now_count": int(rm_now.sum()), "legacy": True}))
    rules.sort(key=lambda r: (not r["passed"], -(r["test"].get("steady_lo", 0))))
    for r in rules:  # 고점 시기 분포 + 월별 확률(통과 규칙)
        rr_ = [tuple(c) for c in r["conds"]]
        r["peak"] = peak_dist(allr[rule_mask(allr, rr_)])
        if r["passed"]:
            r["monthly"] = {"train": monthly(train[rule_mask(train, rr_)]), "test": monthly(test[rule_mask(test, rr_)])}
            r["mon_sum"] = mon_sum(r["monthly"]["test"])
    monthly_base = {"train": monthly(train), "test": monthly(test)}
    # 통과 규칙이 하나도 없으면: 가장 나았던 후보 1개를 '참고용'으로만 표시 (검증 결과를 보고 고른 것이라 낙관적)
    ref_rule, ref_picks = None, []
    if not any(r["passed"] for r in rules) and rules:
        cands = rules + [judge({"id": nm, "goal": "고치기 전 규칙", "target": "steady", "legacy": True,
                                "conds": [list(c) for c in rr], "text": [fmt_cond(c) for c in rr],
                                "train": stats(train[rule_mask(train, rr)]), "test": stats(test[rule_mask(test, rr)]),
                                "now_count": int(rule_mask(now, rr).sum())}) for nm, rr in OLD_RULES.items()
                         if not any(r["id"] == nm for r in rules)]
        cands = [r for r in cands if r["test"].get("n", 0) >= 100 and not r["overfit"]] or cands
        best = max(cands, key=lambda r: (r["test"].get("steady_lo", 0) - bs) + (r["test"].get("beat", 0) - bb))
        rr_ = [tuple(c) for c in best["conds"]]
        ref_rule = {k: best[k] for k in ("id", "text", "train", "test", "overfit", "checks", "lift", "beat_lift", "now_count")}
        ref_rule["peak"] = peak_dist(allr[rule_mask(allr, rr_)])
        ref_rule["monthly"] = {"train": monthly(train[rule_mask(train, rr_)]), "test": monthly(test[rule_mask(test, rr_)])}
        ref_rule["mon_sum"] = mon_sum(ref_rule["monthly"]["test"])
        sub = now[rule_mask(now, rr_)].sort_values("mcap", ascending=False).head(60)
        ref_picks = [{"tk": row["tk"], "name": names.get(row["tk"], ""), "sec": row["sec"],
                      "f": {k: (None if pd.isna(row.get(k)) else float(row[k]))
                            for k in ("rev_g", "op_m", "roe", "ey", "fcf_y", "ps", "de", "mom12", "mcap", "px_ma")}}
                     for _, row in sub.iterrows()]
        print("REF", best["id"], best["text"], json.dumps(best["test"]))

    # 3-1) 기간별 성과 (코로나 제외 등)
    labr = lab.reset_index(drop=True)
    ym = labr["month"].dt.strftime("%Y-%m")
    periods = []
    for pname, lo, hi, ex in (("최근 5년 (2020년 매수 제외)", "2019-11", "2024-10", ("2020-01", "2020-12")),
                              ("최근 5년 (전체)", "2019-11", "2024-10", None),
                              ("10년 전체", "2016-06", "2024-10", None)):
        pm = ((ym >= lo) & (ym <= hi)).values.copy()
        if ex:
            pm &= ~((ym >= ex[0]) & (ym <= ex[1])).values
        any_pass = np.zeros(len(labr), bool)
        rows_p = []
        for r in rules:
            if not r["passed"]:
                continue
            rm = rule_mask(labr, [tuple(c) for c in r["conds"]])
            any_pass |= rm
            rows_p.append({"id": r["id"], "text": r["text"], **perf(labr[pm & rm])})
        periods.append({"name": pname, "from": lo, "to": hi, "exclude": ex, "market": perf(labr[pm]),
                        "strategy": perf(labr[pm & any_pass]), "rules": rows_p})
        print("PERIOD", pname, json.dumps({"market": perf(labr[pm]), "strategy": perf(labr[pm & any_pass]),
                                           "rules": rows_p}, ensure_ascii=False))

    # 4) 현재 후보 (검증 통과 조건만 사용)
    picks = {}
    for r in rules:
        if not r["passed"]:
            continue
        m = rule_mask(now, [tuple(c) for c in r["conds"]])
        for _, row in now[m].iterrows():
            p = picks.setdefault(row["tk"], {"tk": row["tk"], "name": names.get(row["tk"], ""), "rules": [],
                                             "best_up2": 0, "best_steady": 0, "best_beat": 0, "best_lo": 0,
                                             "f": {k: (None if pd.isna(row.get(k)) else float(row[k]))
                                                   for k in ("rev_g", "op_m", "roe", "ey", "fcf_y", "ps", "de", "mom12", "mcap")}})
            p["rules"].append(r["id"])
            if r["test"]["steady"] > p["best_steady"]:  # 모든 확률은 같은 조건(근거 조건) 기준으로 표시
                p["best_up2"], p["best_steady"], p["best_rule"] = r["test"]["up2"], r["test"]["steady"], r["id"]
                p["best_beat"], p["best_lo"] = r["test"]["beat"], r["test"]["steady_lo"]
                p["peak"] = r.get("peak")
                p["mon"] = r.get("mon_sum")
    picks = sorted(picks.values(), key=lambda p: (-p["best_steady"], -len(p["rules"])))[:300]

    # 5) 대표 사례: 10년간 크게 꾸준히 오른 종목의 초입
    ex = starts.sort_values("r24", ascending=False).drop_duplicates("tk").head(40)
    examples = [{"tk": r["tk"], "name": names.get(r["tk"], ""), "start": r["month"].strftime("%Y-%m"),
                 "r24": float(r["r24"]),
                 "f": {k: (None if pd.isna(r.get(k)) else float(r[k])) for k in ("rev_g", "op_m", "roe", "ey", "ps", "mom12")}}
                for _, r in ex.iterrows()]

    res = {"updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
           "asof_month": now["month"].iloc[0].strftime("%Y-%m") if len(now) else None,
           "period": {"features_from": FEAT_START.strftime("%Y-%m"), "train_end": TRAIN_END.strftime("%Y-%m"),
                      "train_sig_end": TRAIN_SIG_END.strftime("%Y-%m"), "test_from": "2021-01",
                      "last_label": lab["month"].max().strftime("%Y-%m")},
           "universe": {"rows": int(len(df)), "tickers": int(df["tk"].nunique()), "now": int(len(now))},
           "base": {"all": stats(lab), "train": stats(train), "test": base_test},
           "method": {"gap_months": GAP, "train_mid": TRAIN_MID.strftime("%Y-%m"), "target": "steady"},
           "survivorship": survivorship(df),
           "compare": compare, "compare_sum": compare_sum, "peak_base": peak_dist(allr),
           "monthly_base": monthly_base, "ref_rule": ref_rule, "ref_picks": ref_picks,
           "target_def": {"ma_method": ma_method,
                          "ma_label": "200일 이동평균(일봉)" if ma_method == "daily200" else "200일선 ≈ 10개월선 근사(월봉 10개월 평균)",
                          "main": f"신호 뒤 24개월 중 {REF_UP_MIN}개월 이상 매달 말 200일선이 전달보다 높고, 24개월 뒤 200일선이 신호 때보다 +{int(REF_GAIN * 100)}% 이상",
                          "ref": "참고(엄격): 24개월 내내(24/24) 200일선 상승"},
           "data_fix": {"shares_rejected": FIX["shares_rejected"], "shares_tickers": len(FIX["shares_tickers"]),
                        "shares_examples": FIX["shares_tickers"][:40], "implausible_rows": FIX["implausible_rows"],
                        "yahoo_checked": len(YSH), "rescaled_count": len(FIX["rescaled"]),
                        "rescaled": dict(sorted(FIX["rescaled"].items(), key=lambda z: -abs(math.log(max(z[1], 1e-12))))),
                        "excluded_count": len(FIX["excluded"]), "excluded": FIX["excluded"],
                        "implausible_tickers": dict(sorted(FIX["implausible_tickers"].items(), key=lambda z: -z[1])[:40]),
                        "top_mcap_now": [[r_["tk"], float(r_["mcap"]), float(r_["ps"]) if pd.notna(r_.get("ps")) else None]
                                         for _, r_ in now.sort_values("mcap", ascending=False).head(25).iterrows()]},
           "search": {"cands": [[f, d] for f, d in CANDS], "levels": list(RANK_LEVELS), "tested": n_tested,
                      "train_ok": n_ok, "finalists": len(found), "k_test": K_TEST, "z_adj": Z_ADJ,
                      "sector_neutral": bool(sic), "sic_count": len(sic)},
           "passed_rules": int(sum(r["passed"] for r in rules)),
           "periods": periods,
           "episodes": {"count": int(len(starts)), "tickers": int(starts["tk"].nunique())},
           "base_by_year": by_year(lab.reset_index(drop=True), np.ones(len(lab), bool)),
           "features": {k: {"name": v[0], "unit": v[1], "pct": k in PCT} for k, v in FEATURES.items()},
           "common": common, "rules": rules, "picks": picks, "examples": examples}
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(clean(res), f, allow_nan=False, ensure_ascii=False, separators=(",", ":"), default=lambda o: None)
    print("done. rules", len(rules), "picks", len(picks))


if __name__ == "__main__":
    main()
