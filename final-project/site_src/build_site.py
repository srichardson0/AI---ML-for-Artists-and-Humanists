"""
How Movies Imagine AI: build the GitHub Pages site.

Reads the project's results and writes docs/index.html and docs/js/data.js.
The page's style (docs/css/style.css) and script (docs/js/main.js) are
written by hand and are not touched here.

Inputs
    data/topic_weights_by_story.csv   saved by topic_model.ipynb
    models/lda_10.model               saved by topic_model.ipynb

Run from anywhere:  python site_src/build_site.py
Needs: pandas, numpy, gensim, scikit-learn
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import LdaModel
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "topic_weights_by_story.csv"
MODEL = ROOT / "models" / "lda_10.model"
OUT = ROOT / "docs"
TEMPLATE = Path(__file__).resolve().parent / "page.tpl.html"
(OUT / "js").mkdir(parents=True, exist_ok=True)

TOP = [f"T{i}" for i in range(10)]
TOPIC_NAMES = [
    "Cyborg Action & Memory", "Heroic Protection & Rebellion", "Tech-Dystopia & Apocalyptic Survival",
    "Planetary Defense & Space Combat", "Youth, School & Artificial Dolls", "AI Creation & Loss of Control",
    "Deep Space Exploration & First Contact", "Clones, Aliens & Rescue Missions", "Human-Machine War & Resistance",
    "Domestic AI & Family Life",
]
import html as _html
TOPIC_HTML = [_html.escape(n) for n in TOPIC_NAMES]   # names as they go into the page's markup
# One flat colour per topic, muted so lilac stays the page's only accent.
# Domestic AI & Family Life, the story this page follows, takes the lilac.
TOPIC_COLORS = ["#2f4b7c", "#a67c2e", "#7a8450", "#2e8075", "#7a5c4f",
                "#c9a227", "#6f93c4", "#4f8a3c", "#9c4a35", "#d7a6e5"]
LIGHT_TOPICS = {5, 9}   # colors light enough to need dark numbers on them

w = pd.read_csv(SRC, low_memory=False)
f = w[(w["media"] == "film") & w["year"].notna()].copy()
f["year"] = f["year"].astype(int)
f["dec"] = f["year"] // 10 * 10
BODY = {"robot", "android", "cyborg", "replicant", "automaton", "mechanical man"}


def form(s):
    s = set(str(s).split(" | ")) if pd.notna(s) else set()
    b, o = bool(s & BODY), bool(s - BODY)
    return "x" if b and o else "b" if b else "s"


f["form"] = f["matched_terms"].apply(form)
n_films = len(f)

# ---------------- piece 1: the words for it (animated by five-year span) ----------------
LABELS = {"digital consciousness": "artificial mind or being"}
f["terms"] = f["matched_terms"].fillna("").str.split(" | ", regex=False)
SPAN = 5  # each frame is one five-year span; spans never overlap (1930-1934, 1935-1939, ... 2020-2024)
frames = []
for start in range(1930, 2025, SPAN):
    end = min(2024, start + SPAN - 1)
    win = f[f["year"].between(start, end)]
    words = []
    if len(win):
        counts = win.explode("terms")
        counts = counts[counts["terms"] != ""].groupby("terms")["movie_id"].nunique() / len(win)
        words = [[LABELS.get(t, t), round(float(v), 3), "b" if t in BODY else "s"] for t, v in counts.sort_values(ascending=False).items()]
    frames.append({"a": start, "b": end, "n": int(len(win)), "w": words})

# static fallback (no script): one row per decade
dec_n = f["dec"].value_counts().sort_index()
dec_share = (f.explode("terms").query("terms != ''").groupby(["dec", "terms"])["movie_id"].nunique()
             .unstack(fill_value=0).div(dec_n, axis=0))
rows = []
for dec in dec_n.index:
    s = dec_share.loc[dec].sort_values(ascending=False)
    s = s[s > 0]
    words = " ".join(
        f'<span class="w{" is-faint" if v < 0.03 else ""}" style="font-size:{0.85 + 4.6 * math.sqrt(v):.2f}em">{LABELS.get(t, t)}</span>'
        for t, v in s.items())
    rows.append(f'<div class="words-row"><p class="label">{dec}s <span class="n">{dec_n[dec]} films</span></p><p class="words">{words}</p></div>')
words_fallback = "\n".join(rows)
ai_word = (f.explode("terms").query("terms in ['AI', 'artificial intelligence']").groupby("dec")["movie_id"].nunique()
           .reindex(dec_n.index, fill_value=0) / dec_n)

# ---------------- piece 2: body or software ----------------
Y0, Y1, COLW, P = 1930, 2024, 12, 6
marks, max_up, max_dn = [], 0, 0
for yr, g in f.sort_values(["year", "title"]).groupby("year"):
    up = g[g["form"] == "b"]
    dn = pd.concat([g[g["form"] == "s"], g[g["form"] == "x"]])
    for side, part in ((-1, up), (1, dn)):
        for k, (idx, r) in enumerate(part.iterrows()):
            col, row = k % 2, k // 2
            if side < 0:
                max_up = max(max_up, row + 1)
            else:
                max_dn = max(max_dn, row + 1)
            marks.append((idx, yr, col, row, side, r["form"]))
GAP = 26
top_h = max_up * P + 6
H2 = top_h + GAP + max_dn * P + 6
mid = top_h + GAP / 2
W2 = (Y1 - Y0 + 1) * COLW + 8
circles = []
for idx, yr, col, row, side, fm in marks:
    cx = 4 + (yr - Y0) * COLW + 3 + col * P
    cy = (top_h - row * P - P / 2) if side < 0 else (top_h + GAP + row * P + P / 2)
    if fm == "b":
        circles.append(f'<circle data-i="{idx}" cx="{cx}" cy="{cy:.1f}" r="2.4" class="m-b"/>')
    elif fm == "s":
        circles.append(f'<circle data-i="{idx}" cx="{cx}" cy="{cy:.1f}" r="2.1" class="m-s"/>')
    else:
        circles.append(f'<g data-i="{idx}"><circle cx="{cx}" cy="{cy:.1f}" r="2.1" class="m-s"/>'
                       f'<circle cx="{cx}" cy="{cy:.1f}" r="0.9" class="m-b"/></g>')
ticks = "".join(
    f'<line x1="{4 + (d - Y0) * COLW}" x2="{4 + (d - Y0) * COLW}" y1="{mid - 4:.1f}" y2="{mid + 4:.1f}" class="tick"/>'
    f'<text x="{4 + (d - Y0) * COLW + 3}" y="{mid + 3:.1f}" class="tick-label">{d}</text>' for d in range(1930, 2030, 10))
svg2 = (f'<svg class="piece-svg" viewBox="0 0 {W2} {H2:.0f}" role="img" aria-label="{n_films:,} films from {Y0} to {Y1}, one mark each. '
        f'Above the line, films whose AI has a body. Below, films whose AI is software or both.">'
        f'<line x1="0" x2="{W2}" y1="{top_h + 3:.1f}" y2="{top_h + 3:.1f}" class="rule"/>{ticks}'
        f'<g class="marks">{"".join(circles)}</g></svg>')
per = f.copy()
per["period"] = np.where(per["year"] < 1970, "before 1970", (per["year"] // 10 * 10).astype(str) + "s")
fs = per.groupby("period")["form"].value_counts(normalize=True).unstack(fill_value=0)

# ---------------- piece 3: the topics, mapped ----------------
lda = LdaModel.load(str(MODEL))
phi = lda.get_topics()                      # topic x word probabilities
vocab = [lda.id2word[i] for i in range(phi.shape[1])]

# documents: every story (films and books) whose largest topic is over 0.35, as in the t-SNE recipe
arr = w[TOP].values
keep = arr.max(axis=1) > 0.35
docs = w[keep].reset_index(drop=True)
emb = TSNE(n_components=2, random_state=0, angle=0.99, init="pca", perplexity=30).fit_transform(arr[keep])
emb = (emb - emb.min(0)) / (emb.max(0) - emb.min(0))
dom = arr[keep].argmax(axis=1)

PERIODS = ["before 1970", "1970s", "1980s", "1990s", "2000s", "2010s", "2020s"]


def period(y):
    if pd.isna(y):
        return ""
    y = int(y)
    return "before 1970" if y < 1970 else f"{y // 10 * 10}s"


S = 600  # square plot units
dots = []
points = []
for k, r in docs.iterrows():
    x, y = 12 + emb[k, 0] * (S - 24), 12 + (1 - emb[k, 1]) * (S - 24)
    p = period(r["year"])
    dots.append(f'<circle data-k="{k}" data-t="{dom[k]}" data-p="{p}" cx="{x:.1f}" cy="{y:.1f}" r="3.1" fill="{TOPIC_COLORS[dom[k]]}"/>')
    points.append({"t": r["title"], "y": None if pd.isna(r["year"]) else int(r["year"]), "m": r["media"], "d": int(dom[k])})
svg_tsne = (f'<svg class="piece-svg tsne" viewBox="0 0 {S} {S}" role="img" aria-label="t-SNE map of {len(docs):,} stories, '
            f'each dot one film or book colored by its largest topic. Stories with similar topic mixes sit close together.">'
            f'<rect x=".5" y=".5" width="{S-1}" height="{S-1}" class="frame"/><g class="dots">{"".join(dots)}</g></svg>')

# intertopic distance map: Jensen-Shannon distance between topics' word lists, flattened with PCoA (as pyLDAvis does)
def jsd(p, q):
    m = (p + q) / 2
    return 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))


D = np.array([[jsd(phi[i], phi[j]) for j in range(10)] for i in range(10)])
J = np.eye(10) - 1 / 10
B = -0.5 * J @ (D ** 2) @ J
vals, vecs = np.linalg.eigh(B)
order2 = vals.argsort()[::-1][:2]
XY = vecs[:, order2] * np.sqrt(vals[order2])
lens = w["n_words"].values[:, None] if "n_words" in w else 1
prev = (arr * lens).sum(axis=0)
prev = prev / prev.sum()                        # share of all words in the corpus, by topic
radii = 18 + 70 * np.sqrt(prev / prev.max())
room = S / 2 - radii.max() - 8          # keep every circle inside the frame
span = np.abs(XY).max()
circ, labels = [], []
for t in range(10):
    cx = S / 2 + XY[t, 0] / span * room
    cy = S / 2 - XY[t, 1] / span * room
    circ.append(f'<g class="topic" data-t="{t}" tabindex="0" role="button" aria-label="{TOPIC_HTML[t]}, {prev[t]*100:.0f}% of words">'
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radii[t]:.1f}" fill="{TOPIC_COLORS[t]}"/></g>')
    labels.append(f'<text x="{cx:.1f}" y="{cy + 5:.1f}" class="tnum{" on-light" if t in LIGHT_TOPICS else ""}" data-t="{t}">{t + 1}</text>')
svg_map = (f'<svg class="piece-svg imap" viewBox="0 0 {S} {S}" role="img" aria-label="Intertopic distance map. '
           f'Each circle is a topic, sized by its share of all words. Topics with similar words sit close together.">'
           f'<rect x=".5" y=".5" width="{S-1}" height="{S-1}" class="frame"/>'
           f'<line x1="{S/2}" x2="{S/2}" y1="0" y2="{S}" class="axis"/><line x1="0" x2="{S}" y1="{S/2}" y2="{S/2}" class="axis"/>'
           f'<text x="{S - 8}" y="{S/2 - 8}" class="axis-label" text-anchor="end">PC1</text>'
           f'<text x="{S/2 + 8}" y="16" class="axis-label">PC2</text><g class="tcircles">{"".join(circ)}</g><g class="tnums">{"".join(labels)}</g></svg>')

# most relevant words per topic (pyLDAvis relevance, lambda = 0.6)
p_w = (prev[:, None] * phi).sum(axis=0)
LAM = 0.6
topics_js = []
for t in range(10):
    rel = LAM * np.log(phi[t]) + (1 - LAM) * np.log(phi[t] / p_w)
    top = np.argsort(rel)[::-1][:12]
    topics_js.append({
        "name": TOPIC_NAMES[t], "color": TOPIC_COLORS[t], "share": round(float(prev[t]), 4),
        "words": [[vocab[i], round(float(phi[t, i] * prev[t]), 6), round(float(p_w[i]), 6)] for i in top],
    })
overall_top = np.argsort(p_w)[::-1][:12]
overall_js = [[vocab[i], round(float(p_w[i]), 6)] for i in overall_top]

# nearest and farthest topics from Domestic AI & Family Life, for the write-up
d9 = D[9].copy()
d9[9] = np.nan
near9 = TOPIC_HTML[int(np.nanargmin(d9))]
far9 = TOPIC_HTML[int(np.nanargmax(d9))]

docs_p = docs.assign(dom=dom, per=docs["year"].apply(period))
dom9 = docs_p[docs_p["per"] != ""].groupby("per")["dom"].apply(lambda s: (s == 9).mean())
home_dom_now = round(100 * dom9["2020s"])
home_dom_lo = round(100 * dom9.drop("2020s").min())
home_dom_hi = round(100 * dom9.drop("2020s").max())

legend = "".join(
    f'<button type="button" class="tkey" data-t="{t}" aria-pressed="false"><i style="background:{TOPIC_COLORS[t]}"></i>'
    f'<span class="tk-n">{t + 1}</span> {TOPIC_HTML[t]}</button>' for t in range(10))
period_btns = '<button type="button" class="pbtn" data-p="" aria-pressed="true">All years</button>' + "".join(
    f'<button type="button" class="pbtn" data-p="{p}" aria-pressed="false">{p}</button>' for p in PERIODS)
overall_rows = "".join(f'<li>{wd}</li>' for wd, v in overall_js)

# ---------------- story types over time (films): small multiples ----------------
SMOOTH = 4            # each point averages films from 4 years before to 4 years after
M0, M1 = 1950, 2024   # before 1950 there are too few films a year to read
mult_rows = []
for yr in range(M0, M1 + 1):
    win = f[f["year"].between(yr - SMOOTH, yr + SMOOTH)]
    mult_rows.append({"y": yr, "n": int(len(win)), "a": max(1930, yr - SMOOTH), "b": min(2024, yr + SMOOTH),
                      "v": [round(float(x), 4) for x in win[TOP].mean().values]})
pm = per.groupby("period")[TOP].mean()
change = pm.loc["2020s"] - pm.loc["1970s"]
mult_order = list(change.sort_values(ascending=False).index)
YMAX = 0.32
PW, PH, PL, PB = 240, 120, 4, 18
px = lambda yr: PL + (yr - M0) / (M1 - M0) * (PW - 2 * PL)
py = lambda v: 6 + (1 - v / YMAX) * (PH - PB - 6)
panels = []
for tcol in mult_order:
    t = int(tcol[1:])
    pts = [(px(r["y"]), py(r["v"][t])) for r in mult_rows]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = line + f" {pts[-1][0]:.1f},{py(0):.1f} {pts[0][0]:.1f},{py(0):.1f}"
    avg = py(pm.loc[["before 1970", "1970s", "1980s", "1990s", "2000s", "2010s"], tcol].mean())
    ticks_m = "".join(f'<text x="{px(d):.1f}" y="{PH - 4}" class="mtick" text-anchor="{"start" if d == M0 else "middle"}">{d}</text>'
                      for d in (1950, 1970, 1990, 2010))
    first, last = round(100 * pm.loc["1970s", tcol]), round(100 * pm.loc["2020s", tcol])
    panels.append(
        f'<figure class="mpanel" data-t="{t}">'
        f'<figcaption><span class="mname">{TOPIC_HTML[t]}</span>'
        f'<span class="mchange">{first}% in the 1970s, <b>{last}%</b> in 2020–2024</span></figcaption>'
        f'<div class="stage mstage"><svg class="piece-svg msvg" viewBox="0 0 {PW} {PH}" role="img" '
        f'aria-label="{TOPIC_HTML[t]}: {first}% of the average film plot in the 1970s, {last}% in 2020 to 2024">'
        f'<line x1="{PL}" x2="{PW - PL}" y1="{py(0):.1f}" y2="{py(0):.1f}" class="rule"/>'
        f'<line x1="{PL}" x2="{PW - PL}" y1="{avg:.1f}" y2="{avg:.1f}" class="mavg"/>'
        f'<polygon points="{area}" fill="{TOPIC_COLORS[t]}" class="marea{" is-lilac" if t == 9 else ""}"/>'
        f'<polyline points="{line}" stroke="{"#151515" if t == 9 else TOPIC_COLORS[t]}" class="mline"/>'
        f'<circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="2.6" fill="{"#151515" if t == 9 else TOPIC_COLORS[t]}"/>'
        f'{ticks_m}</svg><div class="tag" hidden></div></div></figure>')
svg_mult = "\n".join(panels)
def pct(period, t): return round(100 * pm.loc[period, f"T{t}"])
# ---------------- the "now" figure: 1970s against 2020 to 2024 ----------------
def _p(x): return int(round(100 * x))
now_rows = [
    ("Films that call it AI", _p(ai_word.loc[1970]), _p(ai_word.loc[2020]), False),
    ("Films where AI only has a body", _p(fs.loc["1970s", "b"]), _p(fs.loc["2020s", "b"]), False),
    ("Films where AI is software, alone or with a body", _p(fs.loc["1970s", "s"] + fs.loc["1970s", "x"]), _p(fs.loc["2020s", "s"] + fs.loc["2020s", "x"]), False),
    ("Domestic AI & Family Life, share of the average plot", pct("1970s", 9), pct("2020s", 9), True),
]
def now_svg(NW, L, R, RH, fs, cls, names=None):
    def X(v): return L + (R - L) * v / 100
    out = [f'<svg class="now-svg {cls}" viewBox="0 0 {NW} {RH * len(now_rows) + 40}" role="img" '
           f'aria-label="Four measures in 1970s films and in 2020 to 2024 films: ' +
           "; ".join(f"{_html.escape(n)}, {a}% then {b}% now" for n, a, b, _ in now_rows) + '">']
    for i, (name, a, b, lil) in enumerate(now_rows):
        y = fs + 12 + i * RH
        col = "#d7a6e5" if lil else "#ffffff"
        out.append(f'<text x="{L if names is None else 2}" y="{y}" class="now-name" font-size="{fs}">{_html.escape(name if names is None else names[i])}</text>')
        ty = y + fs * 1.5
        out.append(f'<line x1="{L}" x2="{R}" y1="{ty}" y2="{ty}" class="now-track"/>')
        out.append(f'<line x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{ty}" y2="{ty}" stroke="{col}" class="now-link"/>')
        out.append(f'<circle cx="{X(a):.1f}" cy="{ty}" r="{fs * .32:.1f}" class="now-then"/>')
        out.append(f'<circle cx="{X(b):.1f}" cy="{ty}" r="{fs * .41:.1f}" fill="{col}"/>')
        lf = a < b; g = fs * .75
        out.append(f'<text x="{X(a) + (-g if lf else g):.1f}" y="{ty + fs * .3:.1f}" class="now-v now-v-then" font-size="{fs}" text-anchor="{"end" if lf else "start"}">{a}%</text>')
        out.append(f'<text x="{X(b) + (g if lf else -g):.1f}" y="{ty + fs * .32:.1f}" class="now-v" fill="{col}" font-size="{fs}" text-anchor="{"start" if lf else "end"}">{b}%</text>')
    yb = fs + 12 + len(now_rows) * RH - fs * .6
    for v in (0, 50, 100):
        out.append(f'<text x="{X(v):.1f}" y="{yb:.1f}" class="now-axis" font-size="{fs * .6:.1f}" text-anchor="{"start" if v == 0 else "end" if v == 100 else "middle"}">{v}%</text>')
    out.append("</svg>")
    return "".join(out)
# ---------------- limits: films per five-year span, United States first or not ----------------
def limits_svg():
    us = f["country"].fillna("").str.split(",").str[0].str.strip() == "United States"
    W, H, L, B, T = 1000, 300, 54, 36, 34
    spans = [(fr["a"], fr["b"]) for fr in frames]
    counts = [(int((us & f["year"].between(a, b)).sum()), int((~us & f["year"].between(a, b)).sum())) for a, b in spans]
    top = 200
    bw = (W - L - 10) / len(spans)
    y = lambda v: H - B - (H - B - T) * v / top
    out = [f'<svg class="lim-svg" viewBox="0 0 {W} {H}" role="img" aria-label="Films in this set per five-year span, from 1930 to 2024, split into films that list the United States first and films from elsewhere.">']
    for v in (50, 100, 150, 200):
        out.append(f'<line x1="{L}" x2="{W - 10}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="lim-grid"/><text x="{L - 10}" y="{y(v) + 7:.1f}" class="lim-tick" text-anchor="end">{v}</text>')
    early = [u + o for (a, b), (u, o) in zip(spans, counts) if b < 1950]
    out.append(f'<text x="{L + 6}" y="{y(0) - 22:.1f}" class="lim-note">Before 1950: {min(early)} to {max(early)} films per span</text>')
    for i, ((a, b), (u, o)) in enumerate(zip(spans, counts)):
        x = L + i * bw + 3
        last = i == len(spans) - 1
        out.append(f'<rect x="{x:.1f}" y="{y(u):.1f}" width="{bw - 6:.1f}" height="{y(0) - y(u):.1f}" class="lim-us"/>')
        out.append(f'<rect x="{x:.1f}" y="{y(u + o):.1f}" width="{bw - 6:.1f}" height="{y(u) - y(u + o):.1f}" class="lim-other"/>')
        if last:
            out.append(f'<text x="{x + (bw - 6) / 2:.1f}" y="{y(u + o) - 9:.1f}" class="lim-v" text-anchor="middle">{u + o}</text>')
        if a % 20 == 10 or last:
            out.append(f'<text x="{x + (bw - 6) / 2:.1f}" y="{H - B + 26}" class="lim-tick" text-anchor="middle">{a}</text>')
    out.append(f'<line x1="{L}" x2="{W - 10}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="lim-base"/></svg>')
    assert max(u + o for u, o in counts) <= top
    return "".join(out)
svg_limits = limits_svg()

svg_now = now_svg(1000, 40, 960, 92, 22, "now-wide") + now_svg(360, 40, 318, 64, 15, "now-narrow", ["Films that call it AI", "AI only has a body", "AI is software, alone or with a body", "Domestic AI & Family Life, plot share"])

over_time = dict(
    home_lo_p=min(pct(p_, 9) for p_ in ["before 1970", "1970s", "1980s", "1990s", "2000s", "2010s"]),
    home_hi_p=max(pct(p_, 9) for p_ in ["before 1970", "1970s", "1980s", "1990s", "2000s", "2010s"]),
    home_now_p=pct("2020s", 9),
    fant_early=pct("before 1970", 1), fant_2010=pct("2010s", 1), fant_now=pct("2020s", 1),
    space_70=pct("1970s", 6), space_10=pct("2010s", 6),
    mach_70=pct("1970s", 0), mach_10=pct("2010s", 0),
    mon_early=pct("before 1970", 2), mon_now=pct("2020s", 2),
    res_lo=min(pct(p_, 8) for p_ in pm.index), res_hi=max(pct(p_, 8) for p_ in pm.index),
)

# ---------------- page data ----------------
films_js = [{"i": int(i), "t": r["title"], "y": int(r["year"]), "f": r["form"]} for i, r in f.iterrows()]
(OUT / "js" / "data.js").write_text(
    "window.FILMS=" + json.dumps(films_js, ensure_ascii=False, separators=(",", ":")) + ";\n"
    "window.CLOUD=" + json.dumps(frames, ensure_ascii=False, separators=(",", ":")) + ";\n"
    "window.POINTS=" + json.dumps(points, ensure_ascii=False, separators=(",", ":")) + ";\n"
    "window.TOPICS=" + json.dumps(topics_js, ensure_ascii=False, separators=(",", ":")) + ";\n"
    "window.OVERALL=" + json.dumps(overall_js, ensure_ascii=False, separators=(",", ":")) + ";\n"
    "window.MULT=" + json.dumps(mult_rows, separators=(",", ":")) + ";\n",
    encoding="utf-8")

share = dec_share
parts = dict(
    n_films_fmt=f"{n_films:,}", n_books_fmt=f"{int((w['media'] == 'book').sum()):,}",
    n_tsne=f"{len(docs):,}", n_all=f"{len(w):,}",
    cloud_max=len(frames) - 1, early_lo=min(fr["n"] for fr in frames if fr["b"] < 1950), early_hi=max(fr["n"] for fr in frames if fr["b"] < 1950), words_fallback=words_fallback, svg2=svg2, svg_mult=svg_mult, svg_now=svg_now, svg_limits=svg_limits, **over_time, svg_tsne=svg_tsne, svg_map=svg_map,
    topic_legend=legend, period_btns=period_btns, overall_rows=overall_rows,
    robot_50=round(100 * share.loc[1950, "robot"]), robot_now=round(100 * share.loc[2020, "robot"]),
    ai_word_70=round(100 * ai_word.loc[1970]), ai_word_10=round(100 * ai_word.loc[2010]), ai_word_now=round(100 * ai_word.loc[2020]),
    body_early=round(100 * fs.loc["before 1970", "b"]), body_now=round(100 * fs.loc["2020s", "b"]),
    soft_early=round(100 * fs.loc["before 1970", "s"]), soft_now=round(100 * fs.loc["2020s", "s"]),
    both_now=round(100 * fs.loc["2020s", "x"]),
    home_2010=round(100 * per.loc[per["period"] == "2010s", "T9"].mean()),
    home_now=round(100 * per.loc[per["period"] == "2020s", "T9"].mean()),
    n_now=int((per["period"] == "2020s").sum()),
    n_us=int((f["country"].fillna("").str.split(",").str[0].str.strip() == "United States").sum()),
    home_share=round(100 * prev[9]), home_dom_now=home_dom_now, home_dom_lo=home_dom_lo, home_dom_hi=home_dom_hi, near9=near9, far9=far9,
)
page = TEMPLATE.read_text(encoding="utf-8")
for k, v in parts.items():
    page = page.replace("{" + k + "}", str(v))
left = [k for k in parts if "{" + k + "}" in page]
(OUT / "index.html").write_text(page, encoding="utf-8")
(OUT / ".nojekyll").write_text("")
print(json.dumps({k: v for k, v in parts.items() if not isinstance(v, str) or len(v) < 60}, indent=1))
print("Wrote", OUT / "index.html")
