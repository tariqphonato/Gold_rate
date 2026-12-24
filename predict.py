"""7-day gold (18K/22K/24K) and silver rate forecast for Varanasi, INR. Stdlib only.

Today's rates are taken from goodreturns.in (Varanasi); the 7-day move comes from
international gold/silver futures x USD/INR (trend + market factors + season + news).

Usage:
  python3 predict.py
  python3 predict.py --test
"""
import argparse, json, math, re, statistics, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone

OZ = 31.1035  # grams per troy ounce
PURITY = ("24K", "22K", "18K")
GR = "https://www.goodreturns.in/{}-rates/varanasi.html"
# symbol, name, which way a rise usually pushes gold
FACTORS = [("DX-Y.NYB", "US dollar index", "down"), ("^TNX", "US 10Y yield", "down"),
           ("^VIX", "Fear index (VIX)", "up"), ("CL=F", "Crude oil", "up"), ("INR=X", "USD/INR", "up (in INR)")]
IST = timezone(timedelta(hours=5, minutes=30))
# Akshaya Tritiya and Dhanteras: the two big gold-buying days. ponytail: add new years by hand.
FESTIVALS = [date(*d) for d in ((2022, 5, 3), (2022, 10, 22), (2023, 4, 22), (2023, 11, 10), (2024, 5, 10), (2024, 10, 29),
             (2025, 4, 30), (2025, 10, 18), (2026, 4, 19), (2026, 11, 6), (2027, 5, 9), (2027, 10, 27))]
# Decision/release days. ponytail: hand-kept; add 2028, and RBI after Feb 2027 once RBI publishes it.
EVENTS = {"US Fed decision": "2027-01-27 2027-03-17 2027-04-28 2027-06-09 2027-07-28 2027-09-15 2027-10-27 2027-11-17",
          "RBI decision": "2027-02-05",
          "US inflation (CPI)": "2027-01-13 2027-02-11 2027-03-10 2027-04-13 2027-05-12 2027-06-10 2027-07-14 "
                                "2027-08-11 2027-09-14 2027-10-14 2027-11-10 2027-12-10"}
EVENT_WIDEN = 1.1  # judgement, not fitted: range is 10% wider from an event day onwards
NEWS_CAP = 0.003   # judgement: headlines can move the day-7 forecast by less than 0.3%
NEWS_UP = r"\bwars?\b|conflict|tension|attack|escalat|rate cut|safe.haven|recession|duty hike|raises? import duty|weak(er)? (dollar|rupee)"
NEWS_DOWN = r"ceasefire|peace|truce|de-escalat|rate hike|duty cut|cuts? import duty|(strong|firm)(er)? dollar|strong(er)? rupee"
NEWS_Q = "gold price (Fed OR dollar OR tariff OR war OR inflation OR \"import duty\" OR RBI) when:3d"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore")


def parse_gr(gold_html, silver_html):
    """GoodReturns page HTML -> {"24K": per 10 g, "22K": .., "18K": .., "Silver": per kg}."""
    num = lambda x: float(x.replace(",", ""))
    out = {k: num(v) * 10 for k, v in re.findall(r'id="(\d\dK)-price">&#x20b9;([\d,]+)', gold_html)}
    out["Silver"] = num(re.search(r'id="silver-1kg-price">&#x20b9;([\d,]+)', silver_html).group(1))
    if set(out) != {"24K", "22K", "18K", "Silver"}:
        raise ValueError(f"GoodReturns layout changed, got {sorted(out)}")
    return out


def fetch(symbol, rng="6mo"):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range={rng}&interval=1d"
    r = json.loads(get(url))["chart"]["result"][0]
    days = [datetime.fromtimestamp(t, timezone.utc).date() for t in r["timestamp"]]
    return {d: c for d, c in zip(days, r["indicators"]["quote"][0]["close"]) if c}


def to_inr(metal, fx):
    """USD/oz series x USD/INR -> INR per gram, on dates both have (fx carried forward)."""
    out, last_fx = {}, None
    for d in sorted(set(metal) | set(fx)):
        last_fx = fx.get(d, last_fx)
        if d in metal and last_fx:
            out[d] = metal[d] * last_fx / OZ
    return out


def forecast(prices, days=7, window=30, z=1.28, tilt=0.0, widen=None):
    """Drift + volatility of log returns over `window` -> list of (low, mid, high), ~80% band.
    tilt: extra log move reached by the last day. widen: per-day band multipliers.
    ponytail: random walk with drift; swap for ARIMA/Prophet only if a backtest shows it beats this."""
    p = prices[-(window + 1):]
    rets = [math.log(b / a) for a, b in zip(p, p[1:])]
    mu, sd = statistics.mean(rets) * 0.5, statistics.stdev(rets)  # drift halved: trends fade
    out = []
    for h in range(1, days + 1):
        mid, w = mu * h + tilt * h / days, z * sd * math.sqrt(h) * (widen[h - 1] if widen else 1)
        out.append(tuple(prices[-1] * math.exp(x) for x in (mid - w, mid, mid + w)))
    return out


def season(d):
    """(run-up to a gold-buying festival, wedding season) as 0/1. Wedding months are approximate."""
    md = (d.month, d.day)
    return [float(any(0 <= (f - d).days <= 14 for f in FESTIVALS)),
            float((11, 15) <= md <= (12, 15) or (1, 15) <= md <= (3, 14) or (4, 15) <= md <= (6, 30))]


def features(dates, series):
    """Per date: 5-day log change of each factor (last known value carried forward), then season flags."""
    cols = []
    for s in series:
        ks, i, col = sorted(s), 0, []
        for d in dates:
            while i + 1 < len(ks) and ks[i + 1] <= d:
                i += 1
            col.append(math.log(s[ks[i]]))
        cols.append(col)
    return [[c[i] - c[max(i - 5, 0)] for c in cols] + season(d) for i, d in enumerate(dates)]


def add_row(M, x, y):
    v = [1.0, *x, y]
    for i, a in enumerate(v):
        for j, b in enumerate(v):
            M[i][j] += a * b


def contributions(M, x, lam=1.0):
    """Ridge regression from the summed products in M -> each feature's push on the next-week log return."""
    n, k = M[0][0], len(x)
    mean = [m / n for m in M[0]]
    cov = lambda i, j: M[i][j] / n - mean[i] * mean[j]
    sd = [math.sqrt(max(cov(j, j), 0)) for j in range(1, k + 1)]
    sd = [v if v > 1e-9 else math.inf for v in sd]  # constant feature: no effect
    A = [[cov(i + 1, j + 1) / sd[i] / sd[j] + (lam if i == j else 0) for j in range(k)] + [cov(i + 1, k + 1) / sd[i]]
         for i in range(k)]
    for i in range(k):  # Gauss-Jordan; lam > 0 keeps the pivots positive
        A[i] = [v / A[i][i] for v in A[i]]
        for r in range(k):
            if r != i:
                A[r] = [a - A[r][i] * b for a, b in zip(A[r], A[i])]
    return [A[j][k] * (x[j] - mean[j + 1]) / sd[j] for j in range(k)]


def model(series, factor_series, step=5, warmup=500):
    """Fit on all history for today's contributions, and walk forward for an honest accuracy check:
    each past forecast uses only prices known on that day. 7 calendar days = 5 trading days."""
    dates, p = [d for d, _ in series], [v for _, v in series]
    X, k = features(dates, factor_series), len(factor_series) + 2
    M = [[0.0] * (k + 2) for _ in range(k + 2)]
    err, base, flat, hit, inside = [], [], [], 0, 0
    for t in range(30, len(p)):
        if t - step >= 30:  # this outcome has just become known
            add_row(M, X[t - step], math.log(p[t] / p[t - step]))
        if t >= warmup and (t - warmup) % step == 0 and t + step < len(p):
            hist, real = p[t - 30:t + 1], p[t + step]
            lo, mid, hi = forecast(hist, tilt=sum(contributions(M, X[t])))[-1]
            err.append(abs(mid / real - 1))
            base.append(abs(forecast(hist)[-1][1] / real - 1))
            flat.append(abs(p[t] / real - 1))
            hit += (mid > p[t]) == (real > p[t])
            inside += lo <= real <= hi
    n = len(err)
    return contributions(M, X[-1]), {"weeks": n, "error": statistics.mean(err) * 100, "error_trend_only": statistics.mean(base) * 100,
                                     "error_no_change": statistics.mean(flat) * 100, "direction": hit / n, "in_range": inside / n}


def news_tilt(titles):
    """Keyword score -> small log move. ponytail: crude and untested (no headline archive), hence NEWS_CAP."""
    up = sum(bool(re.search(NEWS_UP, t, re.I)) for t in titles)
    down = sum(bool(re.search(NEWS_DOWN, t, re.I)) for t in titles)
    return NEWS_CAP * (up - down) / (up + down + 4), up, down


def upcoming(today, days):
    """Scheduled events and festivals in the next `days` days."""
    ev = [(date.fromisoformat(d), name) for name, ds in EVENTS.items() for d in ds.split()]
    ev += [(f, "Akshaya Tritiya" if f.month < 7 else "Dhanteras") for f in FESTIVALS]
    return sorted(e for e in ev if 0 <= (e[0] - today).days <= days)


def headlines(n=30):
    """Recent news that moves gold, newest matches first. Scored by news_tilt()."""
    try:
        url = "https://news.google.com/rss/search?q=" + urllib.parse.quote(NEWS_Q) + "&hl=en-IN&gl=IN&ceid=IN:en"
        return [{"date": i.findtext("pubDate")[5:16], "title": i.findtext("title"), "link": i.findtext("link")}
                for i in list(ET.fromstring(get(url)).iter("item"))[:n]]
    except Exception:
        return []


def p_lower(lo_mid_hi, z=1.28):
    """Chance the price ends below today's, from the forecast ratios (today = 1)."""
    _, mid, hi = lo_mid_hi
    sd = math.log(hi / mid) / z
    return 0.5 * (1 + math.erf(-math.log(mid) / sd / math.sqrt(2)))


def report():
    today = parse_gr(get(GR.format("gold")), get(GR.format("silver")))
    now = datetime.now(IST)
    fx = fetch("INR=X", "5y")
    g, s = (sorted(to_inr(fetch(sym, "5y"), fx).items()) for sym in ("GC=F", "SI=F"))
    got = {}
    for sym, _, _ in FACTORS:
        try:
            got[sym] = fx if sym == "INR=X" else fetch(sym, "5y")
        except Exception:
            pass  # shown as unavailable and left out of the model
    (gc, gt), (sc, st) = (model(x, list(got.values())) for x in (g, s))
    news = headlines()
    nt, up, down = news_tilt([n["title"] for n in news])
    events = upcoming(now.date(), 45)
    risky = [d for d, name in events if name in EVENTS]
    widen = [EVENT_WIDEN if any(d <= now.date() + timedelta(h) for d in risky) else 1 for h in range(1, 8)]
    # ponytail: each rate anchored to GoodReturns today, moved by the futures forecast ratio
    gf, sf = ([tuple(v / x[-1][1] for v in f) for f in forecast([v for _, v in x], tilt=sum(c) + nt, widen=widen)]
              for x, c in ((g, gc), (s, sc)))
    push = dict(zip([*got, "festival", "wedding"], zip(gc, sc)))
    rows = []
    for sym, name, effect in FACTORS:
        v = [x for _, x in sorted(got.get(sym, {}).items())]
        rows.append({"name": name, "value": v[-1] if v else None, "chg5d": (v[-1] / v[-6] - 1) * 100 if v else None, "effect": effect})
    fest, wed = season(now.date())
    rows += [{"name": "Festival in next 14 days", "text": "Yes" if fest else "No", "effect": "up"},
             {"name": "Wedding season", "text": "Yes" if wed else "No", "effect": "up"},
             {"name": "News headlines", "text": f"{up} up, {down} down", "effect": "either way"}]
    for r, key in zip(rows, [f[0] for f in FACTORS] + ["festival", "wedding", "news"]):
        r["push_gold"], r["push_silver"] = (x * 100 for x in ((nt, nt) if key == "news" else push.get(key, (0, 0))))
    sv = today["Silver"]
    # past 30 days, estimated: futures series scaled so its last point equals GoodReturns today
    hist = [{"date": str(d), "24K": today["24K"] * v / g[-1][1]} for d, v in g[-30:]]
    shist = {str(d): sv * v / s[-1][1] for d, v in s[-30:]}
    for h in hist:
        h["Silver"] = shist.get(h["date"])
    return {
        "generated": now.isoformat(timespec="minutes"),
        "futures_date": str(g[-1][0]),
        "today": today,
        "forecast": [dict({k: today[k] * gm for k in PURITY}, date=str(now.date() + timedelta(h)),
                          gold_lo=today["24K"] * gl, gold_hi=today["24K"] * gh,
                          Silver=sv * sm, silver_lo=sv * sl, silver_hi=sv * sh)
                     for h, ((gl, gm, gh), (sl, sm, sh)) in enumerate(zip(gf, sf), 1)],
        "p_lower_day7": {"gold": p_lower(gf[-1]), "silver": p_lower(sf[-1])},
        "history": hist,
        "factors": rows,
        "accuracy": {"gold": gt, "silver": st},
        "events": [{"date": str(d), "name": n} for d, n in events],
        "local_premium": (today["24K"] / 10 / g[-1][1] - 1) * 100,
        "news": news[:8],
    }


_cache = {"t": 0.0, "data": None}


def serve(port, host="127.0.0.1"):
    import http.server, os, time
    page = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path.startswith("/data.json"):
                    # ponytail: 15-min in-memory cache so refreshes don't hammer GoodReturns/Yahoo
                    if time.time() - _cache["t"] > 900 or "fresh" in self.path:
                        _cache.update(t=time.time(), data=json.dumps(report()))
                    body, ctype = _cache["data"].encode(), "application/json"
                else:
                    body, ctype = open(page, "rb").read(), "text/html; charset=utf-8"
                self.send_response(200)
            except Exception as e:
                body, ctype = json.dumps({"error": str(e)}).encode(), "application/json"
                self.send_response(502)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

    print(f"Open http://localhost:{port}" + (" (or this Mac's Wi-Fi IP from your phone)" if host != "127.0.0.1" else ""))
    http.server.ThreadingHTTPServer((host, port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--serve", type=int, nargs="?", const=8000, metavar="PORT", help="run the web page")
    ap.add_argument("--json", metavar="FILE", help="write the report to FILE (for static hosting)")
    ap.add_argument("--lan", action="store_true", help="with --serve: let phones on the same Wi-Fi open it")
    a = ap.parse_args()
    if a.test:
        return test()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report(), f)
        return
    if a.serve:
        return serve(a.serve, "0.0.0.0" if a.lan else "127.0.0.1")

    r = report()
    print(f"Varanasi rates (INR), today from goodreturns.in, futures data to {r['futures_date']}")
    print("Today: " + " | ".join(f"{k} {v:,.0f}" for k, v in r["today"].items()) + "  (gold /10g, silver /kg)\n")
    print(f"{'Date':<12}" + "".join(f"{k+' /10g':>14}" for k in PURITY) + f"{'Silver /kg':>14}{'Silver range':>22}")
    for f in r["forecast"]:
        rng = f"{f['silver_lo']:,.0f}-{f['silver_hi']:,.0f}"
        print(f"{f['date']:<12}" + "".join(f"{f[k]:>14,.0f}" for k in PURITY) + f"{f['Silver']:>14,.0f}{rng:>22}")
    last, pl = r["forecast"][-1], r["p_lower_day7"]
    print(f"\nDay-7 24K 80% range: {last['gold_lo']:,.0f} - {last['gold_hi']:,.0f}. "
          f"Chance lower than today: gold {pl['gold']:.0%}, silver {pl['silver']:.0%}.")
    print("Excludes 3% GST and making charges (same as GoodReturns). Not financial advice.")
    print("\nMarket factors, last 5 trading days:")
    for f in r["factors"]:
        val = f.get("text") or (f"{f['value']:,.2f} ({f['chg5d']:+.2f}%)" if f["value"] is not None else "unavailable")
        print(f"  {f['name']:<26}{val:>20}   day-7 effect: gold {f['push_gold']:+.2f}%, silver {f['push_silver']:+.2f}%")
    for k, t in r["accuracy"].items():
        print(f"Past check, {k}: {t['weeks']} weeks, average miss {t['error']:.2f}% (trend only {t['error_trend_only']:.2f}%, "
              f"no change {t['error_no_change']:.2f}%), direction right {t['direction']:.0%}, inside range {t['in_range']:.0%}")
    print("Coming up: " + (", ".join(f"{e['date']} {e['name']}" for e in r["events"]) or "nothing scheduled"))
    print("\nNews (last 3 days):")
    for n in r["news"]:
        print(f"  {n['date']}  {n['title']}")


def test():
    flat = forecast([100.0, 101, 100, 101, 100] * 7)
    assert all(lo < mid < hi for lo, mid, hi in flat)
    assert flat[6][2] - flat[6][0] > flat[0][2] - flat[0][0]  # band widens
    up = forecast([100 * 1.01 ** i for i in range(40)] + [140.0])
    assert up[6][1] > up[0][1]  # uptrend continues
    assert abs(to_inr({date(2026, 1, 2): OZ}, {date(2026, 1, 1): 90})[date(2026, 1, 2)] - 90) < 1e-9
    gr = parse_gr('id="24K-price">&#x20b9;12,713</span> id="22K-price">&#x20b9;11,655</span>'
                  ' id="18K-price">&#x20b9;9,539</span>', 'id="silver-1kg-price">&#x20b9;1,60,000</span>')
    assert gr == {"24K": 127130, "22K": 116550, "18K": 95390, "Silver": 160000}
    assert abs(p_lower((0.9, 1.0, 1.1)) - 0.5) < 1e-9
    assert p_lower((0.9, 0.98, 1.05)) > 0.5
    assert abs(forecast([100.0, 101] * 20, tilt=0.02)[6][1] / forecast([100.0, 101] * 20)[6][1] - math.exp(0.02)) < 1e-9
    wide, norm = forecast([100.0, 101] * 20, widen=[1.1] * 7)[6], forecast([100.0, 101] * 20)[6]
    assert wide[2] > norm[2] and wide[1] == norm[1]
    M = [[0.0] * 4 for _ in range(4)]
    for i in range(100):
        add_row(M, [i % 7, 1.0], 0.5 * (i % 7))  # y depends on feature 1; feature 2 is constant
    c = contributions(M, [6, 1.0], lam=1e-9)
    assert abs(c[0] - 0.5 * (6 - M[0][1] / 100)) < 1e-6 and c[1] == 0
    # no look-ahead: changing the final price must not alter what the features say
    ds = [date(2026, 1, 1) + timedelta(i) for i in range(20)]
    s1 = {d: 100.0 + i for i, d in enumerate(ds)}
    assert features(ds, [s1])[:19] == features(ds, [{**s1, ds[-1]: 999.0}])[:19]
    assert news_tilt(["War fears rise"])[0] > 0 > news_tilt(["Ceasefire agreed"])[0]
    assert abs(news_tilt(["war"] * 99)[0]) < NEWS_CAP and news_tilt(["Award for forward planning"])[0] == 0
    assert season(date(2027, 5, 1)) == [1, 1] and season(date(2027, 8, 1)) == [0, 0]
    assert upcoming(date(2027, 1, 20), 7) == [(date(2027, 1, 27), "US Fed decision")]
    print("ok")


if __name__ == "__main__":
    main()
