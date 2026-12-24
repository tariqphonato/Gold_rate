"""7-day gold (18K/22K/24K) and silver rate forecast for Varanasi, INR. Stdlib only.

Today's rates are taken from goodreturns.in (Varanasi); the 7-day move comes from
international gold/silver futures x USD/INR.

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


def forecast(prices, days=7, window=30, z=1.28):
    """Drift + volatility of log returns over `window` -> list of (low, mid, high), ~80% band.
    ponytail: random walk with drift; swap for ARIMA/Prophet only if a backtest shows it beats this."""
    p = prices[-(window + 1):]
    rets = [math.log(b / a) for a, b in zip(p, p[1:])]
    mu, sd = statistics.mean(rets) * 0.5, statistics.stdev(rets)  # drift halved: trends fade
    last = prices[-1]
    return [(last * math.exp(mu * h - z * sd * math.sqrt(h)),
             last * math.exp(mu * h),
             last * math.exp(mu * h + z * sd * math.sqrt(h))) for h in range(1, days + 1)]


def factors():
    """Context only. ponytail: 5y backtest showed past-week moves of these predict next-week gold with
    |corr| < 0.07 (they move WITH gold, not ahead of it), so they don't tilt the forecast."""
    out = []
    for sym, name, effect in FACTORS:
        try:
            v = [x for _, x in sorted(fetch(sym, "1mo").items())]
            out.append({"name": name, "value": v[-1], "chg5d": (v[-1] / v[-6] - 1) * 100, "effect": effect})
        except Exception:
            out.append({"name": name, "value": None, "chg5d": None, "effect": effect})
    return out


def headlines(n=8):
    """Recent news that moves gold, for a human to judge. Not scored: keyword sentiment is noise."""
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
    fx = fetch("INR=X")
    g, s = (sorted(to_inr(fetch(sym), fx).items()) for sym in ("GC=F", "SI=F"))
    # ponytail: each rate anchored to GoodReturns today, moved by the futures forecast ratio
    gf = [(lo / g[-1][1], m / g[-1][1], hi / g[-1][1]) for lo, m, hi in forecast([v for _, v in g])]
    sf = [(lo / s[-1][1], m / s[-1][1], hi / s[-1][1]) for lo, m, hi in forecast([v for _, v in s])]
    sv = today["Silver"]
    # past 30 days, estimated: futures series scaled so its last point equals GoodReturns today
    hist = [{"date": str(d), "24K": today["24K"] * v / g[-1][1]} for d, v in g[-30:]]
    shist = {str(d): sv * v / s[-1][1] for d, v in s[-30:]}
    for h in hist:
        h["Silver"] = shist.get(h["date"])
    return {
        "generated": datetime.now().isoformat(timespec="minutes"),
        "futures_date": str(g[-1][0]),
        "today": today,
        "forecast": [dict({k: today[k] * gm for k in PURITY}, date=str(date.today() + timedelta(h)),
                          gold_lo=today["24K"] * gl, gold_hi=today["24K"] * gh,
                          Silver=sv * sm, silver_lo=sv * sl, silver_hi=sv * sh)
                     for h, ((gl, gm, gh), (sl, sm, sh)) in enumerate(zip(gf, sf), 1)],
        "p_lower_day7": {"gold": p_lower(gf[-1]), "silver": p_lower(sf[-1])},
        "history": hist,
        "factors": factors(),
        "news": headlines(),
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
        val = f"{f['value']:>10,.2f}  {f['chg5d']:+6.2f}%" if f["value"] is not None else "  unavailable"
        print(f"  {f['name']:<18}{val}   rise usually pushes gold {f['effect']}")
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
    print("ok")


if __name__ == "__main__":
    main()
