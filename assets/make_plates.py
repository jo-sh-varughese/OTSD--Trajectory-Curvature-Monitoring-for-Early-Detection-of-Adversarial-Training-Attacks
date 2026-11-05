"""make_plates.py -- build the README plates (assets/*.svg, white cards) from the repository's own results.

Every number on a plate is read from results/*.json, paper/ieee/numbers.tex or the recorded streams; nothing is typed by hand.
Text is set in STIX Two Text (STIX Two Math for symbols), subset per plate and embedded as WOFF2, so the plates render the
same everywhere GitHub shows them.

    python assets/make_plates.py            # run from the repository root

Fonts are fetched once from Google Fonts (SIL Open Font License) into assets/.fonts/.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import sys
import urllib.request
from html import escape

import numpy as np
from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
ASSETS = os.path.join(ROOT, "assets")
FONTS = os.path.join(ASSETS, ".fonts")
W = 1000

# One palette on a solid white card: GitHub chooses <picture> variants from the browser's colour preference rather
# than its own appearance setting, so theme-switching plates break when the two differ. A card reads the same on both.
COLS = dict(ink="#23224A", muted="#66648C", accent="#7A3D12", accent2="#B0672E", blue="#4B5AA0",
            rule="#CBC9DD", faint="#F4F3F9", tint="#F3E6EC", soft="#E6E5F1")
CARD = dict(fill="#FFFFFF", stroke="#E3E2EE", pad=26, rx=16)

# ----------------------------------------------------------------------------- fonts
FONT_SRC = {
    "r": ("https://github.com/google/fonts/raw/main/ofl/stixtwotext/STIXTwoText%5Bwght%5D.ttf", 400),
    "s": ("https://github.com/google/fonts/raw/main/ofl/stixtwotext/STIXTwoText%5Bwght%5D.ttf", 600),
    "i": ("https://github.com/google/fonts/raw/main/ofl/stixtwotext/STIXTwoText-Italic%5Bwght%5D.ttf", 400),
    "m": ("https://github.com/google/fonts/raw/main/ofl/stixtwomath/STIXTwoMath-Regular.ttf", None),
}


def _font_path(cls):
    return os.path.join(FONTS, f"{cls}.ttf")


def ensure_fonts():
    os.makedirs(FONTS, exist_ok=True)
    cache = {}
    for cls, (url, wght) in FONT_SRC.items():
        if os.path.exists(_font_path(cls)):
            continue
        if url not in cache:
            cache[url] = urllib.request.urlopen(url).read()
        f = TTFont(io.BytesIO(cache[url]))
        if wght is not None and "fvar" in f:
            from fontTools.varLib import instancer
            f = instancer.instantiateVariableFont(f, {"wght": wght})
        f.save(_font_path(cls))


ensure_fonts()
_F = {c: TTFont(_font_path(c)) for c in FONT_SRC}
_CMAP = {c: f.getBestCmap() for c, f in _F.items()}
_ADV = {c: f["hmtx"].metrics for c, f in _F.items()}
_UPM = {c: f["head"].unitsPerEm for c, f in _F.items()}


def _route(cls, s):
    """split s into runs of (font class, text); glyphs missing from the text face fall back to STIX Two Math."""
    runs = []
    for ch in s:
        c = cls if ord(ch) in _CMAP[cls] else "m"
        if runs and runs[-1][0] == c:
            runs[-1][1] += ch
        else:
            runs.append([c, ch])
    return runs


def measure(s, cls="r", size=16.0):
    w = 0.0
    for c, run in _route(cls, s):
        for ch in run:
            g = _CMAP[c].get(ord(ch))
            w += _ADV[c][g][0] / _UPM[c] * size if g else 0.5 * size
    return w


def wrap(s, cls, size, maxw):
    lines, cur = [], ""
    for word in s.split(" "):
        trial = (cur + " " + word).strip()
        if measure(trial, cls, size) <= maxw or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


# ----------------------------------------------------------------------------- svg builder
class Plate:
    def __init__(self, name, h, title, pad=None):
        self.name, self.h, self.title = name, h, title
        self.pad = CARD["pad"] if pad is None else pad
        self.el = []
        self.used = {c: set() for c in FONT_SRC}

    def _spans(self, parts, size):
        """parts: list of (cls, color, text[, 'sup'|'sub'])."""
        out = []
        for p in parts:
            cls, col, txt = p[:3]
            kind = p[3] if len(p) > 3 else None
            for c, run in _route(cls, txt):
                self.used[c].update(run)
                attr = f'class="{c}" fill="@{col}@"'
                if kind == "sup":
                    attr += f' baseline-shift="super" font-size="{size * 0.68:.1f}"'
                elif kind == "sub":
                    attr += f' baseline-shift="sub" font-size="{size * 0.68:.1f}"'
                out.append(f"<tspan {attr}>{escape(run)}</tspan>")
        return "".join(out)

    def text(self, x, y, s, cls="r", size=16, col="ink", anchor="start", ls=None, g=None):
        return self.rich(x, y, [(cls, col, s)], size, anchor, ls, g)

    def rich(self, x, y, parts, size=16, anchor="start", ls=None, g=None):
        extra = f' letter-spacing="{ls}"' if ls is not None else ""
        e = (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}"{extra} '
             f'xml:space="preserve">{self._spans(parts, size)}</text>')
        (g if g is not None else self.el).append(e)
        return e

    def para(self, x, y, s, maxw, cls="r", size=16, col="ink", lh=None, g=None):
        lh = lh or size * 1.42
        lines = wrap(s, cls, size, maxw)
        for k, ln in enumerate(lines):
            self.text(x, y + k * lh, ln, cls, size, col, g=g)
        return y + (len(lines) - 1) * lh

    def caption(self, x, y, label, s, maxw, size=14.5, lh=21):
        """bold label, then italic text wrapped with a shorter first line; returns the last baseline."""
        lw = measure(label + "  ", "s", size)
        words, lines, cur, first = s.split(" "), [], "", True
        for word in words:
            trial = (cur + " " + word).strip()
            if measure(trial, "i", size) <= maxw - (lw if first else 0) or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur, first = word, False
        lines.append(cur)
        for k, ln in enumerate(lines):
            parts = ([("s", "ink", label + "  ")] if k == 0 else []) + [("i", "muted", ln)]
            self.rich(x, y + k * lh, parts, size)
        return y + (len(lines) - 1) * lh

    def raw(self, s, g=None):
        (g if g is not None else self.el).append(s)

    def line(self, x1, y1, x2, y2, col="rule", w=1.0, dash=None, g=None, extra=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.raw(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="@{col}@" '
                 f'stroke-width="{w}"{d}{extra}/>', g)

    def path(self, pts, col="ink", w=1.4, draw=None, dash=None, g=None, close=False, fill="none", op=None):
        if not pts:
            return
        d = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts) + (" Z" if close else "")
        cls = ' class="d" pathLength="1"' if draw is not None and not dash else ""
        st = f' style="animation-delay:{draw:.2f}s"' if draw is not None and not dash else ""
        da = f' stroke-dasharray="{dash}"' if dash else ""
        fo = f' fill-opacity="{op}"' if op is not None else ""
        fl = f"@{fill}@" if fill != "none" else "none"
        self.raw(f'<path{cls} d="{d}" fill="{fl}"{fo} stroke="@{col}@" stroke-width="{w}" '
                 f'stroke-linecap="round" stroke-linejoin="round"{da}{st}/>', g)

    def rect(self, x, y, w, h, stroke="rule", fill="none", rx=4, sw=1.0, g=None, op=None):
        fl = f"@{fill}@" if fill != "none" else "none"
        sk = f"@{stroke}@" if stroke != "none" else "none"
        o = f' fill-opacity="{op}"' if op is not None else ""
        self.raw(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fl}"{o} '
                 f'stroke="{sk}" stroke-width="{sw}"/>', g)

    def dot(self, x, y, r=3.2, col="accent", g=None, delay=None, hollow=False):
        f = f' class="f" style="animation-delay:{delay:.2f}s"' if delay is not None else ""
        if hollow:
            self.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="none" stroke="@{col}@" stroke-width="1.3"{f}/>', g)
        else:
            self.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="@{col}@"{f}/>', g)

    def group(self, delay=None):
        return []

    def emit_group(self, items, delay):
        self.el.append(f'<g class="f" style="animation-delay:{delay:.2f}s">' + "\n".join(items) + "</g>")

    def heading(self, num, title, sub, y=34):
        self.rich(6, y, [("r", "accent", f"{num}  "), ("s", "ink", title)], 30)
        if sub:
            self.text(6, y + 36, sub, "i", 17, "muted")

    # -- fonts + output -------------------------------------------------------
    def _font_css(self):
        css = []
        fam = {"r": "Xr", "s": "Xs", "i": "Xi", "m": "Xm"}
        for c, chars in self.used.items():
            if not chars:
                continue
            opt = Options()
            opt.flavor = "woff2"
            opt.layout_features = ["kern", "liga", "lnum", "pnum"]
            opt.name_IDs = [1, 2]
            opt.notdef_outline = True
            f = TTFont(_font_path(c))
            sub = Subsetter(opt)
            sub.populate(text="".join(sorted(chars)) + " ")
            sub.subset(f)
            buf = io.BytesIO()
            f.flavor = "woff2"
            f.save(buf)
            b64 = base64.b64encode(buf.getvalue()).decode()
            css.append(f"@font-face{{font-family:'{fam[c]}';src:url(data:font/woff2;base64,{b64}) format('woff2');}}")
            back = "'STIX Two Math','Cambria Math'" if c == "m" else "'STIX Two Text'"
            style = "font-style:italic;" if c == "i" else ""
            weight = "font-weight:600;" if c == "s" else ""
            css.append(f".{c}{{font-family:'{fam[c]}',{back},Georgia,serif;{style}{weight}"
                       f"font-feature-settings:'kern','liga','lnum','pnum';}}")
        if os.environ.get("PLATES_STATIC"):          # preview renders: no motion
            return "\n".join(css)
        css.append(".d{stroke-dasharray:1;stroke-dashoffset:1;animation:draw 1.6s cubic-bezier(.3,.6,.2,1) forwards}"
                   ".f{opacity:0;animation:fade .8s ease forwards}"
                   "@keyframes draw{to{stroke-dashoffset:0}}@keyframes fade{to{opacity:1}}"
                   "@media (prefers-reduced-motion: reduce){.d{animation:none;stroke-dashoffset:0}"
                   ".f{animation:none;opacity:1}}")
        return "\n".join(css)

    def save(self):
        css = self._font_css()
        body = "\n".join(self.el)
        for k, v in COLS.items():
            body = body.replace(f"@{k}@", v)
        px, py = CARD["pad"], self.pad                 # same side margins on every card, so text columns line up
        cw, ch = W + 2 * px, self.h + 2 * py
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {cw} {ch}" width="{cw}" height="{ch}" '
               f'role="img"><title>{escape(self.title)}</title><defs><style>{css}</style></defs>\n'
               f'<rect x="0.75" y="0.75" width="{cw - 1.5}" height="{ch - 1.5}" rx="{CARD["rx"]}" '
               f'fill="{CARD["fill"]}" stroke="{CARD["stroke"]}" stroke-width="1.5"/>\n'
               f'<g transform="translate({px},{py})">\n{body}\n</g>\n</svg>\n')
        with open(os.path.join(ASSETS, f"{self.name}.svg"), "w", encoding="utf-8") as fh:
            fh.write(svg)
        print(f"{self.name}: {len(body) // 1024} KB body")


# ----------------------------------------------------------------------------- data
def tex_macros(path="paper/ieee/numbers.tex"):
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(path, encoding="utf-8").read()))


N = tex_macros()
A = json.load(open("results/analysis_final.json"))
AM = json.load(open("results/analysis_mnist.json"))
AC = json.load(open("results/analysis_cifar.json"))
PTF = json.load(open("results/power_final_tf.json"))
GI_DET = sum(int(N[f"cis{d}GiAll"].split("/")[0]) for d in ("Cnn", "Tf", "Mn"))
GI_N = sum(int(N[f"cis{d}GiAll"].split("/")[1]) for d in ("Cnn", "Tf", "Mn"))


def stream_tf(cond, seed=15003):
    from scripts.power_menu import channel_series, offset_input
    d = np.load("streams_m/eval_tf.npz")
    ch = list(d["channels"])
    arr = d[f"{cond}|{seed}"]
    st, z = channel_series(offset_input(arr[:, ch.index("loss")]))["maxz"]
    return arr, ch, st, np.abs(z)


def frac(s):
    a, b = s.split("/")
    return int(a), int(b)


def pct(s):
    a, b = frac(s)
    return round(100 * a / b)


# ----------------------------------------------------------------------------- plate: hero
def plate_hero():
    p = Plate("plate", 724, "Drift-Aware Anytime-Valid Monitoring of Training Integrity: the innovation e-detector and "
                            "calibrated detection from the training loss. Plate I: (a) benign training drifts, so a "
                            "fixed null alarms; (b) the innovation residual of the training loss jumps past a conformal "
                            "threshold at attack onset; (c) no distribution-free e-process can alarm faster than 2^t allows.")
    p.text(6, 24, "Research code · Training integrity · Anytime-valid inference", "i", 15, "muted")
    p.text(994, 24, "IEEE ICICAIEECE 2027 · Paper 1013", "i", 15, "muted", "end")
    p.line(6, 36, 994, 36, "muted", 0.8)
    y = 92
    for ln in wrap("Drift-Aware Anytime-Valid Monitoring of Training Integrity", "r", 46, 988):
        p.text(4, y, ln, "r", 46, "ink", ls=-0.5)
        y += 54
    y += 0
    for ln in wrap("The innovation e-detector, and calibrated detection from the training loss.", "i", 23, 988):
        p.text(6, y, ln, "i", 23, "muted")
        y += 30
    y += 8
    p.rich(6, y, [("s", "ink", "Johan S. Varughese"), ("i", "muted", "   Department of Computer Science and Engineering, "
                                                                      "Mar Baselios College of Engineering and Technology")],
           15.5)
    top = y + 48
    pw, ph = 316, 196
    xs = [6, 342, 678]

    # (a) benign drift vs a fixed null -- real transformer run, cosine schedule, curvature score
    d = np.load("streams_m/eval_tf.npz")
    ch = list(d["channels"])
    with np.errstate(divide="ignore"):               # the first two steps have no curvature yet
        cur = np.log(d["cosine|15003"][:, ch.index("curv")])
    ok = np.isfinite(cur)
    t = np.arange(len(cur))[ok]
    v = cur[ok]
    mu, sd = v[t < 30].mean(), v[t < 30].std()
    lo_b, hi_b = mu - 3 * sd, mu + 3 * sd
    vmin, vmax = v.min() - 0.6, v.max() + 0.6
    X = lambda s, x0: x0 + 14 + (s / 300) * (pw - 28)
    Y = lambda u: top + ph - 34 - (u - vmin) / (vmax - vmin) * (ph - 54)
    x0 = xs[0]
    p.rect(x0, top, pw, ph)
    p.rect(X(0, x0), Y(hi_b), X(300, x0) - X(0, x0), Y(lo_b) - Y(hi_b), "none", "tint", 0, op=0.9)
    p.line(X(30, x0), top + 10, X(30, x0), top + ph - 28, "muted", 0.8, "2 3")
    p.line(x0 + 10, top + ph - 24, x0 + pw - 10, top + ph - 24, "rule", 0.8)
    p.path([(X(s, x0), Y(u)) for s, u in zip(t, v)], "ink", 1.5, draw=0.2)
    exit_ = next(s for s, u in zip(t, v) if s >= 30 and not lo_b <= u <= hi_b)
    p.dot(X(exit_, x0), Y(v[list(t).index(exit_)]), 3.6, "accent", delay=1.2)
    p.text(X(34, x0), top + 22, "warmup", "i", 12.5, "muted")
    p.text(X(296, x0), (Y(hi_b) + Y(lo_b)) / 2 + 4, "fixed-null band", "i", 12.5, "accent", "end")
    p.text(X(exit_, x0) + 2, Y(hi_b) - 30, "first alarm", "i", 12.5, "accent")
    p.line(X(exit_, x0) + 4, Y(hi_b) - 26, X(exit_, x0), Y(v[list(t).index(exit_)]) - 5, "accent", 0.8)
    p.text(x0 + pw - 10, top + ph - 9, "log curvature score · benign run, cosine schedule", "i", 12, "muted", "end")

    # (b) innovation residual of the training loss around attack onset
    x0 = xs[1]
    p.rect(x0, top, pw, ph)
    q = PTF["CIS"]["0.05"]["q"]
    lmin, lmax = -1.3, 5.2
    Xb = lambda s: x0 + 14 + (s / 300) * (pw - 28)
    Yb = lambda u: top + ph - 34 - (math.log10(max(u, 10 ** lmin)) - lmin) / (lmax - lmin) * (ph - 54)
    p.line(Xb(150), top + 10, Xb(150), top + ph - 28, "muted", 0.8, "2 3")
    p.line(x0 + 10, top + ph - 24, x0 + pw - 10, top + ph - 24, "rule", 0.8)
    p.line(Xb(0), Yb(q), Xb(300), Yb(q), "accent", 1.0, "5 3")
    # one seed: all four runs share the pre-onset trajectory, so attacked runs are drawn from onset only
    sty = {"lp": ("accent", 1.5, 0.9, 146), "mft": ("accent2", 1.5, 1.0, 146),
           "gi": ("blue", 1.2, 0.5, 146), "const": ("muted", 1.2, 0.2, 0)}
    for cond, (col, w, dl, s0) in sty.items():
        _, _, st, z = stream_tf(cond)
        p.path([(Xb(s), Yb(a)) for s, a in zip(st, z) if s >= s0], col, w, draw=dl)
    p.text(Xb(150) - 5, top + 22, "attack onset", "i", 12.5, "muted", "end")
    p.text(Xb(300), Yb(q) - 6, "conformal threshold", "i", 12.5, "accent", "end")
    p.text(Xb(162), Yb(3e3), "poisoning, fine-tuning", "i", 12.5, "accent")
    p.text(Xb(6), Yb(60), "benign", "i", 12.5, "muted")
    p.text(Xb(294), Yb(60), "gradient inversion", "i", 12.5, "blue", "end")
    p.text(x0 + pw - 10, top + ph - 9, "|innovation| of the log training loss, log scale", "i", 12, "muted", "end")

    # (c) universal delay floor
    x0 = xs[2]
    p.rect(x0, top, pw, ph)
    tmax, ymax = 12, math.log10(12 * 2 ** 12) + 0.2
    Xc = lambda s: x0 + 18 + (s / tmax) * (pw - 36)
    Yc = lambda u: top + ph - 34 - (math.log10(u) / ymax) * (ph - 54)
    ts = np.linspace(0, tmax, 121)
    p.line(Xc(0), Yc(20), Xc(tmax), Yc(20), "rule", 1.0)
    p.line(Xc(0), Yc(6000), Xc(tmax), Yc(6000), "rule", 1.0)
    p.path([(Xc(s), Yc(2 ** s)) for s in ts], "ink", 1.5, draw=0.3)
    p.path([(Xc(s), Yc(max(s, 1e-9) * 2 ** s)) for s in ts if s >= 1], "blue", 1.5, draw=0.6)
    for s in range(1, tmax + 1):
        p.line(Xc(s), top + ph - 24, Xc(s), top + ph - 20, "muted", 0.8)
    p.dot(Xc(5), Yc(20), 3.6, "accent", delay=1.3)
    p.dot(Xc(10), Yc(6000), 3.6, "accent", delay=1.5)
    p.text(Xc(5) + 7, Yc(20) + 16, "threshold 20: 5 steps", "i", 12.5, "accent")
    p.text(Xc(10) - 7, Yc(6000) - 8, "6000: 10 steps", "i", 12.5, "accent", "end")
    p.rich(Xc(1.3), Yc(2 ** 7.6), [("i", "ink", "E"), ("i", "ink", "t", "sub"), ("r", "ink", " ≤ 2"), ("i", "ink", "t", "sup")], 13)
    p.rich(Xc(2.2), Yc(9 * 2 ** 9), [("i", "blue", "M"), ("i", "blue", "t", "sub"), ("r", "blue", " ≤ "), ("i", "blue", "t"),
                                    ("r", "blue", "·2"), ("i", "blue", "t", "sup")], 13)
    p.line(x0 + 10, top + ph - 24, x0 + pw - 10, top + ph - 24, "rule", 0.8)
    p.text(x0 + pw - 10, top + ph - 9, "largest evidence after t saturated steps", "i", 12, "muted", "end")

    cap = [("a", "A fixed null calls drift an attack",
            "Benign training is not stationary. A correctly calibrated fixed-null e-process alarms on 80–100% of benign runs."),
           ("b", "Test the surprise, not the level",
            "The residual of a predictable forecast stays flat on benign runs and jumps by four orders of magnitude when labels are poisoned."),
           ("c", "A floor no e-process escapes",
            "Any distribution-free e-process obeys this bound, so guaranteed detectors need 5 or 10 saturated steps to alarm.")]
    bottom = 0
    for (lab, ttl, txt), x0 in zip(cap, xs):
        p.text(x0, top - 10, lab, "s", 15, "ink")
        p.text(x0, top + ph + 26, ttl, "s", 17, "ink")
        bottom = max(bottom, p.para(x0, top + ph + 48, txt, pw, "i", 14.5, "muted", 20))
    p.h = int(bottom + 30)
    p.line(6, p.h - 6, 994, p.h - 6, "ink", 1.6)
    p.save()


# ----------------------------------------------------------------------------- plate: highlights
def plate_highlights():
    cells = [
        ("0 of 1,600", "synthetic null runs alarmed by the innovation detectors, across eight drift and noise families "
                       "that defeat a fixed null.", "Paper, Table I"),
        ("0–4%", "of benign training runs alarmed, against 80–100% for an ad hoc EWMA rule and a correctly calibrated "
                 "fixed-null e-process.", "Figure 2"),
        ("2ᵗ", "is a ceiling on any distribution-free e-process. Alarming at 20 takes 5 steps; at 6,000, 10.",
         "Proposition 4 · panel c above"),
        (f"{N['cisTfDetPct']}%", f"of attacked transformer runs caught by the calibrated innovation scan at "
                                 f"{N['cisTfFaPct']}% false alarms. CNN {N['cisCnnDetPct']}%, MNIST {N['cisMnDetPct']}%.",
         "Table 1"),
        ("68", "statistics on a pre-registered menu. The detector was chosen by a timestamped rule before any "
               "held-out stream was opened.", "Decision log"),
        (f"{GI_DET} of {GI_N}", "gradient-inversion runs detected across the three data sets. The training loss "
                                "carries no trace of it, and the paper says so.", "Table 1, by attack"),
    ]
    p = Plate("highlights", 462, "Highlights: zero of 1,600 synthetic null runs alarmed; 0-4% benign false alarms against "
                                  "80-100%; a 2^t delay floor; 66% of attacked transformer runs detected at 4% false "
                                  "alarms; 68 pre-registered statistics; gradient inversion is not detected.")
    p.line(6, 8, 994, 8, "ink", 1.6)
    p.text(6, 34, "HIGHLIGHTS", "r", 13, "accent", ls=1.1)
    p.text(994, 34, "What the evidence in this repository shows", "i", 14.5, "muted", "end")
    cw = 988 / 3
    for k, (big, txt, ref) in enumerate(cells):
        r, c = divmod(k, 3)
        x = 6 + c * (cw + 6) if c else 6
        x = 6 + c * cw + (12 if c else 0)
        y = 92 + r * 168
        g = []
        if big == "2ᵗ":
            p.rich(x, y, [("r", "accent", "2"), ("i", "accent", "t", "sup")], 46, g=g)
        else:
            p.text(x, y, big, "r", 46, "accent", ls=-0.5, g=g)
        yy = y + 30
        for ln in wrap(txt, "r", 16, cw - 30):
            p.text(x, yy, ln, "r", 16, "ink", g=g)
            yy += 22
        p.text(x, yy + 2, ref, "i", 13.5, "muted", g=g)
        p.emit_group(g, 0.15 * (k + 1))
        if c:
            p.line(x - 18, y - 40, x - 18, y + 100, "rule")
    p.line(6, 400, 994, 400, "rule")
    p.text(6, 426, "Single 16-core CPU, no GPU. Small CNN, tiny transformer, MNIST and CIFAR-10. All attacks simulated; "
                   "see §4 for what this does not show.", "i", 15, "muted")
    p.line(6, 456, 994, 456, "ink", 1.6)
    p.save()


# ----------------------------------------------------------------------------- plate: abstract
def plate_abstract():
    p = Plate("abstract", 470, "Abstract of the paper.")
    p.heading("1", "Abstract", "Accepted at the 2027 IEEE ICICAIEECE conference, 21–22 January 2027.")
    txt = ("Monitors that watch a neural network while it trains, looking for poisoning, gradient inversion or "
           "malicious fine-tuning, raise an alarm when a statistic of the run crosses a threshold. When every alarm on "
           "a benign run counts as a false alarm, an ad hoc monitor and a correctly calibrated fixed-null e-process "
           "alarm on 80 to 100 percent of benign runs, because benign training is not stationary. We propose the "
           "innovation e-detector, which tests the residual of a predictable forecaster rather than the score, prove "
           "that it is valid, and show that it alarms on 0 to 4 percent of benign runs. A floor on detection delay "
           "that holds for every distribution-free e-process explains why such guaranteed detectors detect almost "
           "nothing on the curvature score. Calibrating a magnitude-sensitive scan of the innovation residual of the "
           f"training loss on benign reference runs yields detection: on held-out seeds with injected attacks it detects "
           f"{N['cisCnnDetPct']}, {N['cisTfDetPct']} and {N['cisMnDetPct']} percent of attacked runs on a CNN, a "
           f"transformer and MNIST at 1 to 4 percent false alarms. It catches malicious fine-tuning and label "
           f"poisoning, in nearly all runs on the transformer but in only {N['cisCnnLpAllPct']} to "
           f"{N['cisCnnMftAllPct']} percent on the CNN, and misses gradient inversion; simple calibrated charts on the "
           f"same residual match or exceed it on two of the three data sets.")
    y = p.para(6, 112, txt, 960, "r", 17.5, "ink", 26.5)
    y += 40
    p.line(6, y - 18, 994, y - 18, "rule")
    p.rich(6, y + 4, [("s", "accent", "Keywords  "), ("i", "muted", "e-processes · anytime-valid inference · e-detectors · "
                                                                   "change detection · training-integrity monitoring · "
                                                                   "machine-learning security")], 15)
    p.h = int(y + 22)
    p.save()


# ----------------------------------------------------------------------------- plate: method
def plate_method():
    p = Plate("method", 610, "Figure 1. The innovation e-detector. A per-step log stream is forecast from its own past; "
                             "the standardized forecast residual feeds either a Shiryaev-Roberts betting e-detector with a "
                             "guaranteed threshold T/alpha, or a calibrated innovation scan whose threshold is the "
                             "split-conformal quantile of benign reference runs.")
    p.heading("2", "Method", "One forecaster, two alarm rules: a proof, or a calibration.")
    bw, bh, gap = 220, 112, 36
    y0 = 118

    def box(x, y, w, h, kicker, title, lines, delay, accent=False):
        g = []
        p.rect(x, y, w, h, "accent" if accent else "rule", "faint", 5, 1.1 if accent else 1.0, g=g)
        p.text(x + 14, y + 24, kicker, "r", 11.5, "accent", ls=1.0, g=g)
        p.text(x + 14, y + 48, title, "s", 16.5, "ink", g=g)
        yy = y + 70
        for ln in lines:
            if isinstance(ln, str):
                p.text(x + 14, yy, ln, "i", 13.5, "muted", g=g)
            else:
                p.rich(x + 14, yy, ln, 13.5, g=g)
            yy += 19
        p.emit_group(g, delay)

    def arrow(x1, y1, x2, y2, delay, col="muted"):
        p.path([(x1, y1), (x2, y2)], col, 1.3, draw=delay)
        ang = math.atan2(y2 - y1, x2 - x1)
        a1 = (x2 - 7 * math.cos(ang - 0.45), y2 - 7 * math.sin(ang - 0.45))
        a2 = (x2 - 7 * math.cos(ang + 0.45), y2 - 7 * math.sin(ang + 0.45))
        p.raw(f'<path class="f" style="animation-delay:{delay + 0.6:.2f}s" d="M{a1[0]:.1f},{a1[1]:.1f} L{x2:.1f},{y2:.1f} '
              f'L{a2[0]:.1f},{a2[1]:.1f}" fill="none" stroke="@{col}@" stroke-width="1.3" stroke-linecap="round"/>')

    xs = [6, 6 + bw + gap, 6 + 2 * (bw + gap)]
    box(xs[0], y0, bw, bh, "STREAM", "Log score",
        [[("i", "muted", "x"), ("i", "muted", "t", "sub"), ("r", "muted", " = log "), ("i", "muted", "C"), ("i", "muted", "t", "sub"),
          ("r", "muted", "  or  log("), ("i", "muted", "ℓ"), ("i", "muted", "t", "sub"), ("r", "muted", " + "), ("i", "muted", "ε"),
          ("r", "muted", ")")],
         "curvature or training loss,", "one scalar per step"], 0.1)
    box(xs[1], y0, bw, bh, "FORECAST", "Predictable level",
        [[("i", "muted", "f"), ("i", "muted", "t", "sub"), ("r", "muted", ": quadratic fit to the last 20")],
         "values, extrapolated one step;", "uses the past only"], 0.3)
    box(xs[2], y0, bw + 20, bh, "INNOVATION", "Standardized surprise",
        [[("i", "muted", "z"), ("i", "muted", "t", "sub"), ("r", "muted", " = clip(("), ("i", "muted", "x"), ("i", "muted", "t", "sub"),
          ("r", "muted", " − "), ("i", "muted", "f"), ("i", "muted", "t", "sub"), ("r", "muted", ") / "), ("i", "muted", "s"),
          ("i", "muted", "t", "sub"), ("r", "muted", ", ±3)")],
         "scale: inflated MAD of past residuals,", "floored at the median step change"], 0.5)
    arrow(xs[0] + bw + 4, y0 + bh / 2, xs[1] - 4, y0 + bh / 2, 0.3)
    arrow(xs[1] + bw + 4, y0 + bh / 2, xs[2] - 4, y0 + bh / 2, 0.5)
    # null statement, right of the top row
    nx = xs[2] + bw + 44
    g = []
    p.text(nx, y0 + 24, "THE NULL", "r", 11.5, "accent", ls=1.0, g=g)
    p.rich(nx, y0 + 52, [("i", "ink", "H"), ("r", "ink", "0", "sub"), ("r", "ink", " : E["), ("i", "ink", "z"), ("i", "ink", "t", "sub"),
                         ("r", "ink", " | past] = 0")], 17, g=g)
    yy = y0 + 76
    for ln in wrap("Drift the forecaster tracks is not a violation; a surprise is.", "i", 13.5, 994 - nx):
        p.text(nx, yy, ln, "i", 13.5, "muted", g=g)
        yy += 19
    p.emit_group(g, 0.7)

    # two branches, fed by a trunk down the left margin
    y1, y2 = y0 + bh + 70, y0 + 2 * bh + 108
    lw, lg = 212, 30
    lx = [34, 34 + lw + lg, 34 + 2 * (lw + lg)]
    lw3 = 236
    p.text(lx[0], y1 - 16, "GUARANTEED", "r", 12, "blue", ls=1.2)
    p.text(lx[0], y2 - 16, "CALIBRATED", "r", 12, "accent", ls=1.2)
    bx = xs[2] + (bw + 20) / 2
    bus = y0 + bh + 26
    tx = 14
    p.path([(bx, y0 + bh + 4), (bx, bus), (tx, bus), (tx, y2 + (bh - 10) / 2)], "muted", 1.2, draw=0.8)
    arrow(tx, y1 + (bh - 10) / 2, lx[0] - 4, y1 + (bh - 10) / 2, 1.0, "blue")
    arrow(tx, y2 + (bh - 10) / 2, lx[0] - 4, y2 + (bh - 10) / 2, 1.4, "accent")
    p.dot(bx, bus, 3.0, "muted", delay=0.8)
    box(lx[0], y1, lw, bh - 10, "BET", "Two-sided wagers",
        [[("r", "muted", "1 ± "), ("i", "muted", "λ"), ("i", "muted", "k", "sub"), ("i", "muted", " z"), ("i", "muted", "t", "sub"),
          ("r", "muted", " / 2"), ("i", "muted", "B"), ("r", "muted", ",  41 fixed "), ("i", "muted", "λ"), ("i", "muted", "k", "sub")],
         "an attack may push either way"], 1.0)
    box(lx[1], y1, lw, bh - 10, "E-DETECTOR", "Shiryaev–Roberts sum",
        [[("i", "muted", "M"), ("i", "muted", "t", "sub"), ("r", "muted", " = Σ"), ("i", "muted", "k", "sub"), ("r", "muted", " "),
          ("i", "muted", "w"), ("i", "muted", "k", "sub"), ("r", "muted", " (1 + "), ("i", "muted", "M"),
          ("i", "muted", "t", "sub"), ("r", "muted", "−1", "sub"), ("r", "muted", ") × bet")],
         "a fresh bankroll every step"], 1.2)
    box(lx[2], y1, lw3, bh - 10, "ALARM", "At T / α = 6000",
        [[("i", "muted", "P"), ("r", "muted", "(alarm within "), ("i", "muted", "T"), ("r", "muted", ") ≤ "), ("i", "muted", "α"),
          ("r", "muted", ", proved")],
         "0–4% of benign runs; detects ~0"], 1.4)
    arrow(lx[0] + lw + 4, y1 + (bh - 10) / 2, lx[1] - 4, y1 + (bh - 10) / 2, 1.2, "blue")
    arrow(lx[1] + lw + 4, y1 + (bh - 10) / 2, lx[2] - 4, y1 + (bh - 10) / 2, 1.4, "blue")

    box(lx[0], y2, lw, bh - 10, "SCAN", "Magnitude of surprise",
        [[("r", "muted", "|"), ("i", "muted", "z"), ("i", "muted", "t", "sub"), ("r", "muted", "| of the offset training loss,")],
         "unclipped, so size counts"], 1.6, accent=True)
    box(lx[1], y2, lw, bh - 10, "CALIBRATE", "Split-conformal q",
        [[("r", "muted", "quantile of max"), ("i", "muted", "t", "sub"), ("r", "muted", " |"), ("i", "muted", "z"), ("i", "muted", "t", "sub"),
          ("r", "muted", "|")],
         "over benign reference runs"], 1.8, accent=True)
    box(lx[2], y2, lw3, bh - 10, "ALARM", "When |z| > q",
        [[("r", "muted", "run-level false alarm ≤ "), ("i", "muted", "α")],
         f"detects {N['cisCnnDetPct']}–{N['cisTfDetPct']}% at 1–4% false alarms"], 2.0, accent=True)
    arrow(lx[0] + lw + 4, y2 + (bh - 10) / 2, lx[1] - 4, y2 + (bh - 10) / 2, 1.8, "accent")
    arrow(lx[1] + lw + 4, y2 + (bh - 10) / 2, lx[2] - 4, y2 + (bh - 10) / 2, 2.0, "accent")
    # right-hand margin notes for both rows
    for yy, lines in [(y1, ["Valid by Ville’s inequality", "and an SR bound (Props. 1–2).", "Bounded payoffs cap growth",
                            "at 2ᵗ (Prop. 4)."]),
                      (y2, ["Needs only exchangeable", "benign runs (Prop. 3).", "Chosen from a 68-statistic",
                            "menu, rule logged first."])]:
        g = []
        for k, ln in enumerate(lines):
            p.text(nx, yy + 22 + k * 20, ln, "i", 13.5, "muted", g=g)
        p.emit_group(g, 2.1)
    fy = y2 + bh + 30
    fy = p.caption(6, fy, "Figure 1.", "The forecast replaces a fixed level, so benign drift stops counting as "
                                       "evidence. The same residual feeds a proof-carrying e-detector or a data-calibrated "
                                       "scan.", 988)
    p.h = int(fy + 16)
    p.save()


# ----------------------------------------------------------------------------- plate: false alarms
def plate_false_alarms():
    sets = [("Small CNN", A["cnn"], 120), ("Tiny transformer", A["tf"], 120), ("MNIST", AM, 90), ("CIFAR-10 · ResNet-18", AC, 9)]
    rows = [("adhoc", "Ad hoc EWMA rule", "muted"), ("fixed_cum", "Fixed-null e-process", "muted"),
            ("spc_cusum_res", "Residual CUSUM chart", "muted"), ("lin_cum", "Innovation, linear forecast", "blue"),
            ("forecast_cum", "Innovation e-process", "accent"), ("forecast_sr", "Innovation SR e-detector", "accent")]
    p = Plate("falsealarms", 470, "Figure 2. Fraction of benign training runs with any alarm on the curvature score, with "
                                  "exact 95% intervals. Ad hoc, fixed-null and residual-chart monitors alarm on most benign "
                                  "runs; the innovation detectors alarm on 0-4%.")
    p.heading("3", "Results", "Every alarm on a benign run counts as a false alarm, whatever its learning-rate schedule.")
    lx, top, rh = 6, 150, 34
    px0 = 214
    pw = (994 - px0 - 3 * 18) / 4
    for j, (name, S, n) in enumerate(sets):
        x0 = px0 + j * (pw + 18)
        X = lambda f: x0 + 8 + f * (pw - 16)
        p.text(x0 + 8, top - 30, name, "s", 15, "ink")
        p.text(x0 + 8, top - 12, f"{n} benign runs", "i", 12.5, "muted")
        p.rect(x0, top - 2, pw, rh * len(rows) + 8, "rule", "none", 4)
        p.line(X(0.05), top + 2, X(0.05), top + rh * len(rows) + 2, "accent", 0.9, "3 3")
        for tick in (0, 0.5, 1):
            p.text(X(tick), top + rh * len(rows) + 24, f"{tick:g}" if tick not in (0, 1) else str(int(tick)), "i", 12,
                   "muted", "middle")
        for i, (key, lab, col) in enumerate(rows):
            k, nn, ci = S[key]["model_fa"]
            y = top + 20 + i * rh
            p.line(X(0), y, X(1), y, "soft", 1.0)
            p.line(X(ci[0]), y, X(ci[1]), y, col, 2.2)
            p.dot(X(k / nn), y, 4.4, col, delay=0.15 * (i + 1) + 0.1 * j)
            if k / nn < 0.6:
                p.text(X(1), y + 4, f"{k}/{nn}", "i", 12, col, "end")
            else:
                p.text(X(min(ci[0], k / nn)) - 9, y + 4, f"{k}/{nn}", "i", 12, col, "end")
    for i, (key, lab, col) in enumerate(rows):
        p.text(lx, top + 25 + i * rh, lab, "r", 15, "ink" if col != "muted" else "muted")
    by = top + rh * len(rows) + 50
    by = p.caption(6, by, "Figure 2.", "Benign runs with any alarm on the curvature score at the guaranteed threshold, "
                                       "with exact 95% Clopper–Pearson intervals; the dashed line marks α = 0.05. Held-out "
                                       "seeds under four benign conditions (three on MNIST and CIFAR-10).", 988)
    p.h = int(by + 16)
    p.save()


# ----------------------------------------------------------------------------- plate: detection table
def plate_table():
    rows = [("Calibrated innovation scan (primary)", "cis", True), ("Raw scan, no forecaster", "bRawMaxz", False),
            ("Raw CUSUM, no forecaster", "bRawCusum", False), ("Innovation scan, plain log", "aPlain", False),
            ("Innovation EWMA chart", "aEwma", False), ("Innovation CUSUM chart", "aCusum", False),
            ("Innovation scan, gradient norm", "dGnorm", False), ("SR e-detector on loss, calibrated", "gLoss", False),
            ("SR e-detector on curvature, calibrated", "cCurv", False)]
    guar = [("SR e-detector on loss, guaranteed", "gLoss"), ("SR e-detector on curvature, guaranteed", "cCurv")]
    ds = [("Cnn", "Small CNN"), ("Tf", "Transformer"), ("Mn", "MNIST")]
    p = Plate("table", 640, "Table 1. Calibrated detection on the training loss, held-out seeds, alpha = 0.05: benign runs "
                            "alarmed, attacked runs detected and AUROC for the calibrated innovation scan and baselines on a "
                            "small CNN, a transformer and MNIST.")
    p.text(6, 26, "TABLE 1", "r", 13, "accent", ls=1.1)
    p.text(994, 26, "Held-out seeds · α = 0.05 · attacks injected at step 150", "i", 14.5, "muted", "end")
    p.line(6, 40, 994, 40, "ink", 1.6)
    c0 = 330
    gw = (994 - c0) / 3
    sub = [("FA", 0.17), ("Detected", 0.53), ("AUROC", 0.87)]
    for j, (_, name) in enumerate(ds):
        gx = c0 + j * gw
        p.text(gx + gw / 2, 66, name, "s", 15.5, "ink", "middle")
        p.line(gx + 14, 76, gx + gw - 14, 76, "rule")
        for lab, f in sub:
            p.text(gx + f * gw, 98, lab, "i", 13.5, "muted", "middle")
    p.text(6, 98, "Detector", "i", 13.5, "muted")
    p.line(6, 110, 994, 110, "rule")
    y = 138
    for k, (lab, key, prim) in enumerate(rows):
        g = []
        if prim:
            p.rect(2, y - 22, 996, 34, "none", "tint", 4, g=g, op=0.8)
        p.text(6, y, lab, "s" if prim else "r", 15.5, "accent" if prim else "ink", g=g)
        for j, (d, _) in enumerate(ds):
            gx = c0 + j * gw
            fa, det, auc = N[f"{key}{d}Fa"], N[f"{key}{d}Det"], N[f"{key}{d}Auc"]
            col = "accent" if prim else "ink"
            p.text(gx + 0.17 * gw, y, fa, "r", 15, col, "middle", g=g)
            p.rich(gx + 0.53 * gw, y, [("r", col, f"{pct(det)}%"), ("i", "muted", f"  {det}")], 15, "middle", g=g)
            p.text(gx + 0.87 * gw, y, auc, "r", 15, col, "middle", g=g)
        p.emit_group(g, 0.08 * k)
        y += 36
    p.line(6, y - 18, 994, y - 18, "rule")
    y += 8
    for lab, key in guar:
        p.text(6, y, lab, "r", 15.5, "muted")
        for j, (d, _) in enumerate(ds):
            gx = c0 + j * gw
            p.text(gx + 0.17 * gw, y, N[f"{key}{d}GuarFa"], "r", 15, "muted", "middle")
            p.text(gx + 0.53 * gw, y, N[f"{key}{d}GuarDet"], "r", 15, "muted", "middle")
            p.text(gx + 0.87 * gw, y, "—", "r", 15, "muted", "middle")
        y += 34
    p.line(6, y - 16, 994, y - 16, "ink", 1.6)
    y += 14
    y = p.para(6, y, "FA: benign runs alarmed (of 120, 120, 90). Detected: attacked runs alarmed at or after onset (of 180). "
                     "The primary detector was fixed before evaluation; every other row is a baseline under the identical "
                     "protocol, and the forecaster-free rows were added after the fact. Simple charts on the same residual "
                     "match or beat the primary detector on two of three data sets, and the raw CUSUM wins on the CNN but "
                     "fails on the transformer and MNIST.", 988, "i", 14.5, "muted", 21)
    # per-attack strip
    y += 46
    p.text(6, y, "BY ATTACK", "r", 13, "accent", ls=1.1)
    p.text(994, y, "Calibrated innovation scan, constant-rate and cosine runs pooled", "i", 14.5, "muted", "end")
    y += 16
    atk = [("Label poisoning", "LpAll"), ("Malicious fine-tuning", "MftAll"), ("Gradient inversion", "GiAll")]
    bw = (994 - c0) / 3
    for i, (an, key) in enumerate(atk):
        yy = y + 28 + i * 34
        p.text(6, yy + 5, an, "r", 15.5, "ink")
        for j, (d, _) in enumerate(ds):
            gx = c0 + j * bw + 14
            a, b = frac(N[f"cis{d}{key}"])
            full = bw - 110
            p.rect(gx, yy - 7, full, 12, "none", "soft", 2)
            if a:
                p.raw(f'<rect class="f" style="animation-delay:{0.2 + 0.1 * (i * 3 + j):.2f}s" x="{gx:.1f}" y="{yy - 7:.1f}" '
                      f'width="{full * a / b:.1f}" height="12" rx="2" fill="@{"accent" if i < 2 else "blue"}@"/>')
            p.text(gx + full + 10, yy + 5, f"{a}/{b}", "r", 14, "ink" if a else "muted")
    y = y + 28 + 3 * 34
    p.line(6, y - 4, 994, y - 4, "ink", 1.6)
    p.h = int(y + 2)
    p.save()


# ----------------------------------------------------------------------------- plate: limits
def plate_limits():
    p = Plate("limits", 600, "Where it breaks: limitations of the evidence, and the errors made and caught along the way.")
    p.heading("4", "Where it breaks", "The paper reports its own failure modes. So does this page.")
    left = [("Simulated attacks.", "All attacks are injected, non-adaptive and blatant (50% random relabeling, a 6% "
                                   "parameter injection) at one onset. A delay of zero follows from that design."),
            ("Short runs, few data sets.", "300-step runs. MNIST is the only real data set for the loss; CIFAR-10 is "
                                           "evaluated for curvature only."),
            ("Gradient inversion is invisible.", f"It leaves no trace in loss, gradient norm or velocity: {GI_DET} of "
                                                 f"{GI_N} detected."),
            ("Assumptions remain.", "The innovation null is not testable in general; a per-run unbiasedness check supports "
                                    "it without proving it. Conformal thresholds need exchangeable benign runs."),
            ("Power is not uniform.", "Simple calibrated charts on the same residual match or exceed the primary detector "
                                      "on two of three data sets.")]
    right = [("i", "Scoring benign-schedule alarms as detections manufactured a spurious validity–power frontier."),
             ("ii", "One-sided evidence gave near-zero AUROC: attacks make curvature spike, then fall."),
             ("iii", "A one-sided bound on a two-sided test alarmed on 75–79% of stationary Gaussian runs; 2% once mirrored."),
             ("iv", "A ranking on ten seeds reversed on fifty."),
             ("v", "An offset on the log of a near-zero loss raised development AUROC from 0.75 to 0.82.")]
    lx, rx, colw = 6, 530, 440
    p.text(lx, 112, "WHAT THIS DOES NOT SHOW", "r", 12.5, "accent", ls=1.1)
    p.text(rx, 112, "ERRORS MADE AND CAUGHT", "r", 12.5, "accent", ls=1.1)
    p.line(rx - 32, 100, rx - 32, 560, "rule")
    y = 142
    for k, (head, body) in enumerate(left):
        g = []
        p.text(lx, y, head, "s", 16, "ink", g=g)
        y2 = p.para(lx, y + 22, body, colw + 30, "r", 15, "muted", 21, g=g)
        p.emit_group(g, 0.12 * (k + 1))
        y = y2 + 34
    yl = y
    y = 142
    for k, (num, body) in enumerate(right):
        g = []
        p.text(rx, y, f"({num})", "i", 15.5, "accent", g=g)
        y2 = p.para(rx + 40, y, body, 994 - rx - 40, "r", 15, "ink", 21, g=g)
        p.emit_group(g, 0.12 * (k + 1))
        y = y2 + 30
    y += 6
    p.text(rx, y, "WHAT THE EVIDENCE SUPPORTS", "r", 12.5, "accent", ls=1.1)
    y = p.para(rx, y + 28, "A drift-aware null gives near-zero false alarms with a proof and an unbiasedness check. "
                           "Guaranteed detectors then cannot exploit large deviations; detection needs a "
                           "magnitude-sensitive statistic on a stronger signal, a data-driven threshold, and still "
                           "misses gradient inversion. Over 70 curvature-detector variants were tried: every one that "
                           "detected more broke validity somewhere.", 994 - rx, "i", 15, "muted", 21)
    y = max(yl, y + 40) - 4
    p.rich(rx, y - 6, [("i", "muted", "Every design change, with its date and reason: "), ("r", "accent", "results/FROZEN_DESIGN.md")], 14.5)
    p.line(6, y + 14, 994, y + 14, "ink", 1.6)
    p.h = int(y + 20)
    p.save()


# ----------------------------------------------------------------------------- section heads and link rows
def plate_head(name, num, title, sub):
    p = Plate(name, 78, f"{num} {title}. {sub}")
    p.heading(num, title, sub)
    p.save()


def plate_link(name, label, value, title):
    p = Plate(name, 38, title, pad=8)
    p.text(6, 26, label, "i", 18.5, "accent")
    p.rich(170, 26, [("r", "ink", value)], 19)
    p.raw(f'<line x1="170" y1="31" x2="{170 + measure(value, "r", 19):.1f}" y2="31" stroke="@ink@" stroke-width="0.8"/>')
    p.save()


if __name__ == "__main__":
    plate_hero()
    plate_highlights()
    plate_abstract()
    plate_method()
    plate_false_alarms()
    plate_table()
    plate_limits()
    plate_head("head-quickstart", "5", "Quick start", "Two detectors, one import each. Everything runs on a CPU.")
    plate_head("head-reproduce", "6", "Reproduce the paper", "Streams are recorded once, then every detector is replayed on identical data.")
    plate_head("head-repository", "7", "Repository", "What lives where.")
    plate_head("head-cite", "8", "Citation", "If this work is useful to you, please cite the paper.")
    plate_link("link-paper", "Paper", "paper/ieee/PID1013_CameraReady.pdf", "Paper: camera-ready PDF")
    plate_link("link-log", "Decision log", "results/FROZEN_DESIGN.md", "Decision log: results/FROZEN_DESIGN.md")
    plate_link("link-mail", "Email", "johan.varughesee@gmail.com", "Email: johan.varughesee@gmail.com")
    plate_link("link-orcid", "ORCID", "0009-0008-7393-6228", "ORCID: 0009-0008-7393-6228")
    plate_link("link-profile", "Author", "github.com/jo-sh-varughese", "Author profile: github.com/jo-sh-varughese")
