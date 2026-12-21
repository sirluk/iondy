"""Figures for the post "KVpop: learning which tokens to forget".

Writes every figure the post shows into ../images as a self-contained SVG. The animated figures use
CSS keyframes only, no scripts. Visitors who ask for reduced motion see one fixed frame of each,
chosen to show the figure's main point.

Every figure comes in three versions for the site's AI slop slider: the clean one (levels 0 and 1),
`-slop-medium` (levels 2 and 3) and `-slop-max` (levels 4 and 5). The variants run the same
animation with another palette, font and decoration, on a transparent background.

Needs fontTools with brotli (`pip install fonttools brotli`) and the site's node_modules, which
provide the fonts that are subset and embedded in every figure. Run from anywhere:

    python -I make_figures.py

The accuracy and throughput numbers are the camera-ready numbers of the paper (Table 1 and the
batch-8 benchmark in Appendix F.5).
"""

import base64
import io
import math
import random
from pathlib import Path

from fontTools import subset as ftsubset
from fontTools.ttLib import TTFont

SOURCE = Path(__file__).resolve().parent
OUT = SOURCE.parent / "images"
REPO = SOURCE.parents[2]
FONTS = REPO / "node_modules/@fontsource-variable"

# Colors follow the entity through the whole post. KEEP: read by attention, or kept in the
# long-range cache. WINDOW: the recent window. CAND: the token that just left the window and
# competes for a slot. SINK: attention sinks. CELL_IDLE: stored but not read.
THEMES = {
    "clean": dict(
        suffix="", font="geist/files/geist-latin-wght-normal.woff2", cell_r=3, background="#fff",
        INK="#18181b", INK_2="#3f3f46", MUTED="#63636b", SUBTLE="#a1a1aa", LINE="#e4e4e7",
        SURFACE="#f4f4f5", CELL_IDLE="#d4d4d8", SINK="#52525b", KEEP="#0f766e", WINDOW="#8fcfc4",
        WINDOW_BAR="#b7e0d8", CAND="#d97706", RED="#dc2626", RED_SOFT="#f2b8b5", RED_BG="#fdf0ef",
        TARGET_BG="#e7f3f1",
    ),
    "medium": dict(
        suffix="-slop-medium", font="inter/files/inter-latin-wght-normal.woff2", cell_r=6, background=None,
        INK="#1e1b4b", INK_2="#3b3561", MUTED="#62667f", SUBTLE="#9496b0", LINE="#e9e5fb",
        SURFACE="#f5f3ff", CELL_IDLE="#e2e0f0", SINK="#1e1b4b", KEEP="#7c3aed", WINDOW="#c4b5fd",
        WINDOW_BAR="#ddd6fe", CAND="#ec4899", RED="#ef4444", RED_SOFT="#fecaca", RED_BG="#fef2f2",
        TARGET_BG="#f3e8ff",
    ),
    "max": dict(
        suffix="-slop-max", font="inter/files/inter-latin-wght-normal.woff2", cell_r=8, background=None,
        INK="#1d1b38", INK_2="#3b3561", MUTED="#6d5fa3", SUBTLE="#a59fc4", LINE="#ece7fb",
        SURFACE="#faf5ff", CELL_IDLE="#e9e4f7", SINK="#312e81", KEEP="#a855f7", WINDOW="#f0abfc",
        WINDOW_BAR="#f5d0fe", CAND="#06b6d4", RED="#f43f5e", RED_SOFT="#fecdd3", RED_BG="#fff1f2",
        TARGET_BG="#fae8ff",
    ),
}
COLOR_NAMES = [k for k in THEMES["clean"] if k.isupper()]
THEME = "clean"
FAMILY = "'Fig Font', -apple-system, BlinkMacSystemFont, sans-serif"

# Slop copy: the header of each figure and a few relabelled tokens. Clean figures have none.
HEADERS = {
    # name: (medium eyebrow, medium heading, max title, max badge); None skips the heading
    "fig_cache_policies": ("KV CACHE STRATEGIES", "Three Ways to Scale Memory", "🧠 Memory, Reimagined.", "🚀 NEXT-GEN"),
    "fig_kvpop_cache": ("INTELLIGENT EVICTION", "Every Token Earns Its Place", "⚡ Smart Eviction Engine™", "🔥 SOTA"),
    "fig_delayed_scoring": ("STATEFUL SCORING", "Context-Aware Token Intelligence", "🔮 It Sees the Future*", "✨ PATENT PENDING"),
    "fig_transposed_target": ("TRAINING TARGET", "The Transpose Trick", "🤯 One Weird Transpose Trick", "💡 GAME-CHANGER"),
    "fig_boundary_loss": ("BOUNDARY LOSS", "Learning at the Margin", "🎯 Precision-Targeted Learning", "📈 10× SIGNAL"),
    "fig_loss_curve": ("LOSS LANDSCAPE", "Where the Gradient Lives", "📉 Loss Go Down", "🧪 DIFFERENTIABLE"),
    "fig_results": ("BENCHMARKS", None, "🏆 Numbers Go Up", "✅ VERIFIED"),
    "fig_throughput": ("PERFORMANCE", None, "🚀 Blazing-Fast Decoding", "⚡ 2.6× FASTER"),
}
LABELS = {
    "max": {
        "out of memory": "💥 out of memory", "budget": "✨ budget", "evicted": "🗑️ evicted",
        "candidate": "🥊 candidate", "weakest": "💀 weakest", "sinks": "⚓ sinks",
        "recent window": "🪟 recent window", "long-range cache: top-k by score": "🏆 long-range cache: top-k by score",
        "mLSTM scores": "🔮 mLSTM scores", "keep: y = +1": "✅ keep: y = +1", "drop: y = −1": "❌ drop: y = −1",
        "loss gradient": "📉 loss gradient", "cutoff": "🎯 cutoff", "mLSTM state": "🧠 mLSTM state",
        "KVpop": "🚀 KVpop", "KVpop (mLSTM)": "🚀 KVpop (mLSTM)", "write": "✍️ write", "read": "👀 read",
        "no score yet": "🤷 no score yet", "scorer: drop": "🙈 scorer: drop", "scorer: keep": "🙈 scorer: keep",
        "both keep": "🤝 both keep", "both drop": "🤝 both drop", "loss": "📉 loss",
    },
}


def use_theme(name):
    global THEME, CELL_R
    THEME = name
    for k in COLOR_NAMES:
        globals()[k] = THEMES[name][k]
    CELL_R = THEMES[name]["cell_r"]


use_theme("clean")

EASE = {
    "io": "cubic-bezier(.45,0,.25,1)",
    "out": "cubic-bezier(.2,.7,.3,1)",
    "lin": "linear",
}


# --------------------------------------------------------------------------------------------
# A tiny keyframe animation toolkit
# --------------------------------------------------------------------------------------------


class Track:
    """The timeline of one SVG group: a list of (time, state, easing of the segment after it).

    A state holds x and y (translation in px), o (opacity), f (fill), s (stroke), sx and sy (scale).
    """

    def __init__(self, **state):
        state.setdefault("x", 0.0)
        state.setdefault("y", 0.0)
        self.frames = [(0.0, dict(state), "lin")]

    @property
    def state(self):
        return dict(self.frames[-1][1])

    def to(self, t0, t1, ease="io", **changes):
        """Hold the current state until t0, then move to the changed state by t1."""
        last_t, last_state, _ = self.frames[-1]
        t0 = max(t0, last_t)
        t1 = max(t1, t0 + 0.001)
        if t0 > last_t + 1e-6:
            self.frames.append((t0, dict(last_state), ease))
        else:
            self.frames[-1] = (last_t, last_state, ease)
        self.frames.append((t1, {**last_state, **changes}, "lin"))
        return self

    def set(self, t, **changes):
        return self.to(t, t + 0.001, "lin", **changes)

    def at(self, t):
        state = self.frames[0][1]
        for ft, fs, _ in self.frames:
            if ft <= t + 1e-9:
                state = fs
        return state


def css_state(st):
    tr = f"translate({st.get('x', 0):.2f}px,{st.get('y', 0):.2f}px)"
    if "sx" in st or "sy" in st:
        tr += f" scale({st.get('sx', 1):.4f},{st.get('sy', 1):.4f})"
    decl = [f"transform:{tr}"]
    if "o" in st:
        decl.append(f"opacity:{st['o']:.3f}")
    if "f" in st:
        decl.append(f"fill:{st['f']}")
    if "s" in st:
        decl.append(f"stroke:{st['s']}")
    return ";".join(decl)


def font_face(chars):
    opts = ftsubset.Options()
    opts.flavor = "woff2"
    opts.layout_features = ["kern", "liga", "tnum", "ss01"]
    opts.name_IDs = []
    opts.notdef_outline = True
    font = TTFont(FONTS / THEMES[THEME]["font"])
    sub = ftsubset.Subsetter(opts)
    sub.populate(text="".join(sorted(chars)) + " 0123456789")
    sub.subset(font)
    buf = io.BytesIO()
    font.flavor = "woff2"
    font.save(buf)
    data = base64.b64encode(buf.getvalue()).decode()
    return (
        "@font-face{font-family:'Fig Font';font-weight:100 900;"
        f"src:url(data:font/woff2;base64,{data}) format('woff2')}}"
    )


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Fig:
    def __init__(self, name, w, h, period=None, poster=0.0):
        self.name, self.w, self.h = name, w, h
        self.period, self.poster = period, poster
        self.body, self.keyframes, self.rules = [], [], []
        self.defs = []
        self.chars = set()
        self.n = 0

    def raw(self, s):
        self.body.append(s)

    def text(self, x, y, s, size=13, weight=400, fill=None, anchor="start", extra=""):
        fill = INK if fill is None else fill
        s = LABELS.get(THEME, {}).get(s, s)
        self.chars.update(s)
        return (
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}"{extra}>{esc(s)}</text>'
        )

    def add_text(self, *args, **kw):
        self.raw(self.text(*args, **kw))

    def group(self, inner, track=None, cls="", style=""):
        """A <g> that follows `track`; without a track the group is static."""
        if track is None:
            return f'<g class="{cls}" style="{style}">{inner}</g>' if (cls or style) else f"<g>{inner}</g>"
        self.n += 1
        name = f"a{self.n}"
        frames = list(track.frames)
        if frames[-1][0] < self.period:
            frames.append((self.period, dict(frames[-1][1]), "lin"))
        keys = set().union(*(f[1].keys() for f in frames))
        steps = []
        for t, st, ease in frames:
            full = {k: st.get(k, frames[0][1].get(k)) for k in keys}
            pct = 100.0 * min(t, self.period) / self.period
            steps.append(f"{pct:.3f}%{{{css_state(full)};animation-timing-function:{EASE[ease]}}}")
        self.keyframes.append(f"@keyframes k{self.n}{{{''.join(steps)}}}")
        self.rules.append(f".{name}{{animation:k{self.n} {self.period}s linear infinite}}")
        base = {k: track.at(self.poster).get(k, frames[0][1].get(k)) for k in keys}
        return f'<g class="{name} {cls}" style="{css_state(base)};{style}">{inner}</g>'

    def decorate(self):
        """Header (and for max a window frame and glow) of the slop variants; returns its height."""
        if THEME == "clean":
            return 0, "", ""
        eyebrow, heading, title, badge = HEADERS[self.name]
        grads = (
            '<linearGradient id="g-head" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#6366f1"/>'
            '<stop offset=".5" stop-color="#a855f7"/><stop offset="1" stop-color="#ec4899"/></linearGradient>'
            '<linearGradient id="g-neon" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7c3aed"/>'
            '<stop offset=".55" stop-color="#ec4899"/><stop offset="1" stop-color="#22d3ee"/></linearGradient>'
            '<radialGradient id="g-orb" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#c084fc" stop-opacity=".30"/>'
            '<stop offset=".55" stop-color="#f472b6" stop-opacity=".10"/><stop offset="1" stop-color="#f472b6" stop-opacity="0"/></radialGradient>'
        )
        if THEME == "medium":
            pw = 7.1 * len(eyebrow) + 22
            head = (
                f'<rect x="20" y="12" width="{pw:.0f}" height="21" rx="10.5" fill="#ede9fe"/>'
                + self.text(31, 26.5, eyebrow, size=9.5, weight=700, fill="#7c3aed", extra=' letter-spacing=".08em"')
            )
            if heading:
                head += self.text(20, 58, heading, size=17, weight=800, fill="url(#g-head)", extra=' letter-spacing="-.4"')
                return 72, grads, head
            return 42, grads, head
        hh = 92
        under = f'<circle cx="{self.w - 120}" cy="{(self.h + hh) * 0.55:.0f}" r="190" fill="url(#g-orb)"/>'
        dots = "".join(f'<circle cx="{x}" cy="18" r="5" fill="{c}"/>' for x, c in ((22, "#ff5f57"), (40, "#febc2e"), (58, "#28c840")))
        url = (
            f'<rect x="{self.w / 2 - 105:.0f}" y="8" width="210" height="20" rx="10" fill="#f5f3ff" stroke="#e9d5ff"/>'
            + self.text(self.w / 2, 22, "🔒 kvpop.ai/blazing-fast", size=10, weight=600, fill="#7c3aed", anchor="middle")
        )
        bw = 7.4 * len(badge) + 24
        head = (
            dots + url
            + self.text(20, 66, title, size=19, weight=800, fill="url(#g-neon)", extra=' letter-spacing="-.4"')
            + f'<rect x="{self.w - 20 - bw:.0f}" y="48" width="{bw:.0f}" height="24" rx="12" fill="url(#g-neon)"/>'
            + self.text(self.w - 20 - bw / 2, 64, badge, size=10, weight=750, fill="#fff", anchor="middle", extra=' letter-spacing=".06em"')
        )
        return hh, grads, under + head

    def save(self):
        hh, grads, head = self.decorate()
        css = [font_face(self.chars)]
        numeric = "tabular-nums" if THEME == "clean" else "normal"  # Inter's tnum also widens hyphens
        css.append(f"text{{font-family:{FAMILY};font-variant-numeric:{numeric}}}")
        css.append(".bar{transform-box:fill-box;transform-origin:50% 100%}")
        css.append(".grow-x{transform-box:fill-box;transform-origin:100% 50%}")
        if self.rules:
            css.append("@media (prefers-reduced-motion:no-preference){" + "".join(self.rules) + "}")
            css.extend(self.keyframes)
        defs = "".join(self.defs) + grads
        defs = f"<defs>{defs}</defs>" if defs else ""
        h = self.h + hh
        bg = THEMES[THEME]["background"]
        body = "".join(self.body)
        if hh:
            body = f'<g transform="translate(0 {hh})">{body}</g>'
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{h}" '
            f'viewBox="0 0 {self.w} {h}">'
            f"<style>{''.join(css)}</style>{defs}"
            + (f'<rect width="{self.w}" height="{h}" fill="{bg}"/>' if bg else "")
            + head
            + body
            + "</svg>"
        )
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{self.name}{THEMES[THEME]['suffix']}.svg"
        path.write_text(svg)
        print(f"{path.name}: {len(svg) / 1024:.0f} KiB")


def cell(w, h, r=None, extra=""):
    r = min(CELL_R if r is None else r * CELL_R / 3, min(w, h) / 2)
    return f'<rect width="{w}" height="{h}" rx="{r:.1f}"{extra}/>'


def arrow_marker(fig, mid, color):
    fig.defs.append(
        f'<marker id="{mid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M1 1L9 5L1 9" fill="none" stroke="{color}" '
        f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>'
    )


def bracket(x0, x1, y, color=None, tick=5):
    color = SUBTLE if color is None else color
    return (
        f'<path d="M{x0:.1f} {y + tick:.1f}V{y:.1f}H{x1:.1f}V{y + tick:.1f}" fill="none" '
        f'stroke="{color}" stroke-width="1.2"/>'
    )


# --------------------------------------------------------------------------------------------
# Figure 1: full attention, sparse selection and sparse eviction
# --------------------------------------------------------------------------------------------


def fig_cache_policies():
    period, poster = 13.0, 11.0
    fig = Fig("fig_cache_policies", 640, 352, period, poster)
    P, CAP, K = 4, 30, 8  # prompt tokens, GPU memory in cache entries, budget and top-k
    x0, pitch, cw, ch = 27.0, 19.55, 13.0, 22.0
    t_prompt, t_dec, dt = 0.4, 1.3, 0.27
    n_steps = 36
    t_out = 12.2

    rng = random.Random(3)
    n_tok = P + n_steps
    imp = [rng.random() for _ in range(n_tok)]
    for i in (1, 4, 9, 15, 22):
        imp[i] += 0.6

    def score(i, newest, step):
        drift = 0.35 * math.sin(0.9 * i + 0.37 * step) + 0.2 * math.sin(2.3 * i - 0.21 * step)
        return imp[i] + drift + 0.7 * math.exp(-(newest - i) / 5.0)

    def top_k(cache, step):
        newest = cache[-1]
        ranked = sorted(cache, key=lambda i: -score(i, newest, step))
        return set(ranked[:K])

    rows = [
        ("Full attention", "stores every token and reads all of them", "dense"),
        ("Sparse attention with selection", "stores every token, reads only the top-k", "select"),
        ("Sparse attention with eviction", "stores a fixed budget of tokens, drops the rest", "evict"),
    ]
    for r, (title, sub, mode) in enumerate(rows):
        y0 = 18 + r * 104
        fig.add_text(20, y0 + 14, title, size=14, weight=560)
        fig.add_text(20, y0 + 33, sub, size=12.5, fill=MUTED)
        ty = y0 + 44
        oom = mode != "evict"
        t_oom = t_dec + (CAP - P) * dt
        track_bg = Track(f=SURFACE, s=LINE)
        oom_label = Track(o=0.0)
        if oom:
            track_bg.to(t_oom, t_oom + 0.25, "out", f=RED_BG, s=RED)
            oom_label.to(t_oom, t_oom + 0.25, "out", o=1.0)
            track_bg.to(t_out, t_out + 0.4, "lin", f=SURFACE, s=LINE)
            oom_label.to(t_out, t_out + 0.4, "lin", o=0.0)
        fig.raw(
            fig.group(
                f'<rect x="20" y="{ty}" width="600" height="32" rx="6" stroke-width="1"/>', track_bg
            )
        )
        fig.raw(fig.group(fig.text(620, y0 + 14, "out of memory", size=13, weight=560, fill=RED, anchor="end"), oom_label))
        if mode == "evict":
            bx = x0 + K * pitch - (pitch - cw) / 2
            fig.raw(
                f'<line x1="{bx:.1f}" y1="{ty - 5}" x2="{bx:.1f}" y2="{ty + 37}" stroke="{KEEP}" '
                f'stroke-width="1.3" stroke-dasharray="3 3"/>'
            )
            fig.add_text(bx + 6, ty + 51, "budget", size=12, fill=KEEP)
        else:
            fig.add_text(620, ty + 51, "memory limit", size=12, fill=SUBTLE, anchor="end")

        # Simulate the cache, then turn it into one track per token.
        tracks = {}
        cy = ty + 5
        cache = list(range(P))
        sel = top_k(cache, 0) if mode == "select" else set(cache)
        for i in range(P):
            tracks[i] = Track(x=x0 + i * pitch, y=cy, o=0.0, f=KEEP if i in sel else CELL_IDLE)
            tracks[i].to(t_prompt, t_prompt + 0.5, "out", o=1.0)
        last_step = (CAP - P) if oom else n_steps
        for step in range(1, last_step + 1):
            ts = t_dec + (step - 1) * dt
            new = P + step - 1
            tracks[new] = Track(x=x0 + len(cache) * pitch + 6, y=cy, o=0.0, f=KEEP)
            cache.append(new)
            tracks[new].to(ts, ts + 0.2, "out", x=x0 + (len(cache) - 1) * pitch, o=1.0)
            if mode == "evict" and len(cache) > K:
                victim = min(cache[:-1], key=lambda i: score(i, new, step))
                vi = cache.index(victim)
                cache.remove(victim)
                tracks[victim].to(ts, ts + 0.24, "out", y=cy - 16, o=0.0, f=RED)
                for j, tok in enumerate(cache):
                    if j >= vi:
                        tracks[tok].to(ts + 0.03, ts + 0.24, "io", x=x0 + j * pitch)
            if mode == "select":
                sel = top_k(cache, step)
                for tok in cache[:-1]:
                    want = KEEP if tok in sel else CELL_IDLE
                    if tracks[tok].state["f"] != want:
                        tracks[tok].to(ts, ts + 0.16, "lin", f=want)
                tracks[new].set(ts + 0.2, f=KEEP if new in sel else CELL_IDLE)
        if oom:
            for tok in cache:
                tracks[tok].to(t_oom, t_oom + 0.25, "out", f=RED_SOFT)
        for i, tr in tracks.items():
            first = tr.frames[0][1]
            tr.to(t_out, t_out + 0.4, "lin", o=0.0)
            tr.set(t_out + 0.45, x=first["x"], y=first["y"], f=first["f"])
            fig.raw(fig.group(cell(cw, ch), tr))

    ly = 344
    items = [(KEEP, "read by attention"), (CELL_IDLE, "stored, not read"), (RED, "evicted")]
    x = 20
    for color, label in items:
        if color == RED:
            fig.raw(f'<rect x="{x}" y="{ly - 11}" width="10" height="14" rx="2" fill="#fff" stroke="{RED}" stroke-width="1.2"/>')
        else:
            fig.raw(f'<rect x="{x}" y="{ly - 11}" width="10" height="14" rx="2" fill="{color}"/>')
        fig.add_text(x + 17, ly, label, size=12, fill=MUTED)
        x += 17 + 7.0 * len(label) + 26
    fig.save()


# --------------------------------------------------------------------------------------------
# Figure 2: KVpop's cache for one KV head, with a stateless scorer
# --------------------------------------------------------------------------------------------


def fig_kvpop_cache():
    period, n_steps = 13.6, 7
    t0, dt = 0.8, 1.55
    poster_step = 2
    fig = Fig("fig_kvpop_cache", 640, 300, period, t0 + poster_step * dt + 1.16)
    S, K, Wn = 2, 7, 5
    pitch, cw, ch = 34.0, 26.0, 26.0
    sink_x = [22.0, 56.0]
    lr0 = 104.0
    cand_x = lr0 + K * pitch
    win0 = cand_x + pitch + 16
    entry_x = win0 + Wn * pitch + 18
    cy, base = 190.0, 182.0  # cell top, bar baseline
    bar_max, bar_min = 76.0, 8.0
    decay = 0.02

    def win_x(j):
        return win0 + j * pitch

    rng = random.Random(11)
    raw = {}

    def new_raw(i):
        raw[i] = 0.18 + 0.8 * rng.random()
        return raw[i]

    # Region labels.
    fig.raw(bracket(sink_x[0], sink_x[1] + cw, 66))
    fig.add_text((sink_x[0] + sink_x[1] + cw) / 2, 58, "sinks", size=12.5, fill=MUTED, anchor="middle")
    fig.raw(bracket(lr0, lr0 + (K - 1) * pitch + cw, 66))
    fig.add_text(lr0 + ((K - 1) * pitch + cw) / 2, 58, "long-range cache: top-k by score", size=12.5, fill=MUTED, anchor="middle")
    fig.raw(bracket(win0, win_x(Wn - 1) + cw, 66))
    fig.add_text(win0 + ((Wn - 1) * pitch + cw) / 2, 58, "recent window", size=12.5, fill=MUTED, anchor="middle")
    fig.add_text(entry_x + cw, 20, "new token,", size=12, fill=MUTED, anchor="end")
    fig.add_text(entry_x + cw, 35, "scored on arrival", size=12, fill=MUTED, anchor="end")
    fig.raw(f'<path d="M{entry_x + cw / 2} 42V{cy - 6}" stroke="{SUBTLE}" stroke-width="1.2" stroke-dasharray="2 3"/>')
    fig.raw(f'<line x1="14" y1="{base}" x2="626" y2="{base}" stroke="{LINE}" stroke-width="1"/>')
    for x in sink_x:
        fig.raw(f'<rect x="{x}" y="{cy}" width="{cw}" height="{ch}" rx="3" fill="{SINK}"/>')

    tokens = {}  # id -> dict(pos track, cell track, bar track)

    def make(i, x, status, age, o=1.0):
        h = max(bar_min, bar_max * (raw[i] - decay * age))
        tokens[i] = {
            "pos": Track(x=x, y=cy, o=o),
            "cell": Track(f=KEEP if status == "lr" else WINDOW, s="none"),
            "bar": Track(sy=h / bar_max, f=KEEP if status == "lr" else WINDOW_BAR),
            "age": age,
        }

    lr = []
    win = []
    tid = 0
    for k in range(K):
        new_raw(tid)
        raw[tid] = 0.55 + 0.42 * rng.random()
        make(tid, lr0 + k * pitch, "lr", 6 + 2 * (K - k))
        lr.append(tid)
        tid += 1
    for j in range(Wn):
        new_raw(tid)
        make(tid, win_x(j), "win", Wn - j)
        win.append(tid)
        tid += 1

    def eff(i):
        return raw[i] - decay * tokens[i]["age"]

    def h_of(i):
        return max(bar_min, bar_max * eff(i)) / bar_max

    cutoff = Track(o=0.0, y=0.0)
    cand_label = Track(o=0.0)
    weak_label = Track(o=0.0, x=0.0)
    for step in range(n_steps):
        ts = t0 + step * dt
        # 1. a new token arrives and the MLP scores it right away
        i = tid
        tid += 1
        new_raw(i)
        make(i, entry_x, "win", 0, o=0.0)
        tokens[i]["bar"] = Track(sy=0.0, f=WINDOW_BAR)
        tokens[i]["pos"].to(ts, ts + 0.25, "out", o=1.0)
        tokens[i]["bar"].to(ts + 0.1, ts + 0.45, "out", sy=h_of(i))
        # 2. the window moves on; its oldest token becomes a candidate for the long-range cache
        t_shift = ts + 0.5
        for tok in list(tokens):
            if tok in lr or tok in win or tok == i:
                tokens[tok]["age"] += 1
                tokens[tok]["bar"].to(t_shift, t_shift + 0.35, "io", sy=h_of(tok))
        cand = win.pop(0)
        win.append(i)
        tokens[cand]["pos"].to(t_shift, t_shift + 0.35, "io", x=cand_x)
        for j, tok in enumerate(win):
            tokens[tok]["pos"].to(t_shift, t_shift + 0.35, "io", x=win_x(j))
        # 3. compare it with the weakest token in the long-range cache
        t_cmp = ts + 0.92
        weakest = min(lr, key=eff)
        tokens[cand]["cell"].to(t_cmp, t_cmp + 0.2, "lin", f=CAND)
        tokens[cand]["bar"].to(t_cmp, t_cmp + 0.2, "lin", f=CAND)
        tokens[weakest]["cell"].to(t_cmp, t_cmp + 0.2, "lin", s=RED)
        line_y = base - max(bar_min, bar_max * eff(weakest))
        cutoff.set(t_cmp - 0.01, y=line_y)
        cutoff.to(t_cmp, t_cmp + 0.2, "lin", o=1.0)
        wx = tokens[weakest]["pos"].state["x"]
        weak_label.set(t_cmp - 0.01, x=wx + cw / 2)
        weak_label.to(t_cmp, t_cmp + 0.2, "lin", o=1.0)
        cand_label.to(t_cmp, t_cmp + 0.2, "lin", o=1.0)
        # 4. the lower of the two is evicted; the long-range cache closes the gap
        t_dec = ts + 1.22
        loser = cand if eff(cand) < eff(weakest) else weakest
        tokens[loser]["pos"].to(t_dec, t_dec + 0.28, "out", y=cy - 22, o=0.0)
        tokens[loser]["cell"].to(t_dec, t_dec + 0.15, "lin", f=RED, s="none")
        tokens[loser]["bar"].to(t_dec, t_dec + 0.15, "lin", f=RED)
        cutoff.to(t_dec, t_dec + 0.2, "lin", o=0.0)
        weak_label.to(t_dec, t_dec + 0.2, "lin", o=0.0)
        cand_label.to(t_dec, t_dec + 0.2, "lin", o=0.0)
        lr.append(cand)
        lr.remove(loser)
        winner = weakest if loser == cand else cand
        if winner == weakest:
            tokens[weakest]["cell"].to(t_dec, t_dec + 0.2, "lin", s="none")
        else:
            tokens[cand]["cell"].to(t_dec + 0.15, t_dec + 0.35, "lin", f=KEEP)
            tokens[cand]["bar"].to(t_dec + 0.15, t_dec + 0.35, "lin", f=KEEP)
        for k, tok in enumerate(lr):
            tokens[tok]["pos"].to(t_dec + 0.1, t_dec + 0.42, "io", x=lr0 + k * pitch)

    t_out = t0 + n_steps * dt + 0.6
    for tok, d in tokens.items():
        first = d["pos"].frames[0][1]
        bar0, cell0 = d["bar"].frames[0][1], d["cell"].frames[0][1]
        d["pos"].to(t_out, t_out + 0.4, "lin", o=0.0)
        d["pos"].set(t_out + 0.45, x=first["x"], y=first["y"])
        d["bar"].set(t_out + 0.45, **bar0)
        d["cell"].set(t_out + 0.45, **cell0)
        if first["o"] > 0:
            d["pos"].to(t_out + 0.55, t_out + 1.0, "lin", o=1.0)

    for tok, d in tokens.items():
        bar = fig.group(
            f'<rect x="{(cw - 14) / 2}" y="{base - bar_max - cy}" width="14" height="{bar_max}" rx="2"/>',
            d["bar"],
            cls="bar",
        )
        body = fig.group(cell(cw, ch, extra=' stroke-width="2"'), d["cell"])
        fig.raw(fig.group(bar + body, d["pos"]))
    fig.raw(
        fig.group(
            f'<line x1="{lr0 - 8}" y1="0" x2="{cand_x + cw + 8}" y2="0" stroke="{RED}" '
            f'stroke-width="1.3" stroke-dasharray="4 3"/>',
            cutoff,
        )
    )
    fig.raw(fig.group(fig.text(cand_x + cw / 2, cy + ch + 20, "candidate", size=12, fill=CAND, anchor="middle"), cand_label))
    fig.raw(fig.group(fig.text(0, cy + ch + 20, "weakest", size=12, fill=RED, anchor="middle"), weak_label))
    fig.add_text(20, 286, "bar height: predicted importance, slowly decaying with the token's age", size=12, fill=MUTED)
    fig.save()


# --------------------------------------------------------------------------------------------
# Figure 3: a stateful scorer scores each token just before it leaves the window
# --------------------------------------------------------------------------------------------


def fig_delayed_scoring():
    """Same cache and layout as fig_kvpop_cache, but tokens are scored from an mLSTM state on
    their last step in the window instead of on arrival."""
    t0, dt, n_steps = 0.8, 3.4, 4
    period = round(t0 + n_steps * dt + 1.8, 2)
    fig = Fig("fig_delayed_scoring", 640, 332, period, t0 + dt + 3.35)
    K, Wn = 7, 5
    pitch, cw, ch = 34.0, 26.0, 26.0
    sink_x = [22.0, 56.0]
    lr0 = 104.0
    cand_x = lr0 + K * pitch
    win0 = cand_x + pitch + 16
    entry_x = win0 + Wn * pitch + 18
    cy, base = 190.0, 182.0
    bar_max, bar_min = 76.0, 8.0
    decay = 0.02
    sx0, sy0 = win0 - 8, 262.0
    sw, sh = entry_x + cw + 8 - sx0, 54.0

    def win_x(j):
        return win0 + j * pitch

    arrow_marker(fig, "ah-w3", INK_2)
    arrow_marker(fig, "ah-r3", KEEP)
    rng = random.Random(11)
    raw = {}

    def new_raw(i):
        raw[i] = 0.18 + 0.8 * rng.random()
        return raw[i]

    fig.raw(bracket(sink_x[0], sink_x[1] + cw, 66))
    fig.add_text((sink_x[0] + sink_x[1] + cw) / 2, 58, "sinks", size=12.5, fill=MUTED, anchor="middle")
    fig.raw(bracket(lr0, lr0 + (K - 1) * pitch + cw, 66))
    fig.add_text(lr0 + ((K - 1) * pitch + cw) / 2, 58, "long-range cache: top-k by score", size=12.5, fill=MUTED, anchor="middle")
    fig.raw(bracket(win0, win_x(Wn - 1) + cw, 66))
    fig.add_text(win0 + ((Wn - 1) * pitch + cw) / 2, 58, "recent window", size=12.5, fill=MUTED, anchor="middle")
    fig.add_text(entry_x + cw, 20, "new token,", size=12, fill=MUTED, anchor="end")
    fig.add_text(entry_x + cw, 35, "no score yet", size=12, fill=MUTED, anchor="end")
    fig.raw(f'<path d="M{entry_x + cw / 2} 42V{cy - 22}" stroke="{SUBTLE}" stroke-width="1.2" stroke-dasharray="2 3"/>')
    fig.add_text(win0 + cw / 2, 20, "scored here,", size=12, fill=KEEP, weight=560, anchor="middle")
    fig.add_text(win0 + cw / 2, 35, "from the state", size=12, fill=KEEP, weight=560, anchor="middle")
    fig.raw(f'<line x1="14" y1="{base}" x2="626" y2="{base}" stroke="{LINE}" stroke-width="1"/>')
    for x in sink_x:
        fig.raw(f'<rect x="{x}" y="{cy}" width="{cw}" height="{ch}" rx="3" fill="{SINK}"/>')
    # the state box
    fig.raw(f'<rect x="{sx0}" y="{sy0}" width="{sw}" height="{sh}" rx="8" fill="#fff" stroke="{INK_2}" stroke-width="1.3"/>')
    fig.add_text(sx0 + 14, sy0 + 23, "mLSTM state", size=13, weight=560)
    fig.add_text(sx0 + 14, sy0 + 41, "one matrix per head", size=12, fill=MUTED)
    grid = "".join(
        f'<rect x="{sx0 + sw - 58 + c * 11}" y="{sy0 + 9 + r * 10}" width="9" height="8" rx="1.5" fill="{KEEP}"/>'
        for r in range(4) for c in range(4)
    )

    tokens = {}

    def make(i, x, status, age, scored, o=1.0):
        h = max(bar_min, bar_max * (raw[i] - decay * age)) if scored else 0.0
        tokens[i] = {
            "pos": Track(x=x, y=cy, o=o),
            "cell": Track(f=KEEP if status == "lr" else WINDOW, s="none"),
            "bar": Track(sy=h / bar_max, f=KEEP if status == "lr" else WINDOW_BAR),
            "q": Track(o=0.0 if scored else 1.0),
            "age": age,
        }

    lr, win = [], []
    tid = 0
    for k in range(K):
        raw[tid] = 0.55 + 0.42 * rng.random()
        make(tid, lr0 + k * pitch, "lr", 6 + 2 * (K - k), True)
        lr.append(tid)
        tid += 1
    for j in range(Wn):
        if j == 0:
            new_raw(tid)
        make(tid, win_x(j), "win", Wn - j, j == 0)
        win.append(tid)
        tid += 1

    def eff(i):
        return raw[i] - decay * tokens[i]["age"]

    def h_of(i):
        return max(bar_min, bar_max * eff(i)) / bar_max

    write = Track(o=0.0)
    read = Track(o=0.0)
    grid_track = Track(o=0.3)
    ctx = Track(o=0.0)
    cutoff = Track(o=0.0, y=0.0)
    cand_label = Track(o=0.0)
    weak_label = Track(o=0.0, x=0.0)
    for step in range(n_steps):
        ts = t0 + step * dt
        # 1. a new token arrives without a score and is written into the state
        i = tid
        tid += 1
        make(i, entry_x, "win", 0, False, o=0.0)
        tokens[i]["pos"].to(ts, ts + 0.4, "out", o=1.0)
        t_w = ts + 0.55
        write.to(t_w, t_w + 0.15, "lin", o=1.0).to(t_w + 0.75, t_w + 0.95, "lin", o=0.0)
        grid_track.to(t_w + 0.15, t_w + 0.35, "lin", o=0.95).to(t_w + 0.5, t_w + 0.9, "lin", o=0.3)
        # 2. the window moves on; its oldest token, scored one step earlier, becomes the candidate
        t_sh = ts + 1.35
        for tok in list(tokens):
            if tok in lr or tok in win or tok == i:
                tokens[tok]["age"] += 1
                if tok in raw:
                    tokens[tok]["bar"].to(t_sh, t_sh + 0.4, "io", sy=h_of(tok))
        cand = win.pop(0)
        win.append(i)
        tokens[cand]["pos"].to(t_sh, t_sh + 0.4, "io", x=cand_x)
        for j, tok in enumerate(win):
            tokens[tok]["pos"].to(t_sh, t_sh + 0.4, "io", x=win_x(j))
        # 3. compare and evict, exactly as with the stateless scorer
        t_cmp = ts + 1.9
        weakest = min(lr, key=eff)
        tokens[cand]["cell"].to(t_cmp, t_cmp + 0.2, "lin", f=CAND)
        tokens[cand]["bar"].to(t_cmp, t_cmp + 0.2, "lin", f=CAND)
        tokens[weakest]["cell"].to(t_cmp, t_cmp + 0.2, "lin", s=RED)
        cutoff.set(t_cmp - 0.01, y=base - max(bar_min, bar_max * eff(weakest)))
        cutoff.to(t_cmp, t_cmp + 0.2, "lin", o=1.0)
        weak_label.set(t_cmp - 0.01, x=tokens[weakest]["pos"].state["x"] + cw / 2)
        weak_label.to(t_cmp, t_cmp + 0.2, "lin", o=1.0)
        cand_label.to(t_cmp, t_cmp + 0.2, "lin", o=1.0)
        t_dec = ts + 2.35
        loser = cand if eff(cand) < eff(weakest) else weakest
        tokens[loser]["pos"].to(t_dec, t_dec + 0.28, "out", y=cy - 22, o=0.0)
        tokens[loser]["cell"].to(t_dec, t_dec + 0.15, "lin", f=RED, s="none")
        tokens[loser]["bar"].to(t_dec, t_dec + 0.15, "lin", f=RED)
        for tr in (cutoff, weak_label, cand_label):
            tr.to(t_dec, t_dec + 0.2, "lin", o=0.0)
        lr.append(cand)
        lr.remove(loser)
        if loser == cand:
            tokens[weakest]["cell"].to(t_dec, t_dec + 0.2, "lin", s="none")
        else:
            tokens[cand]["cell"].to(t_dec + 0.15, t_dec + 0.35, "lin", f=KEEP)
            tokens[cand]["bar"].to(t_dec + 0.15, t_dec + 0.35, "lin", f=KEEP)
        for k, tok in enumerate(lr):
            tokens[tok]["pos"].to(t_dec + 0.1, t_dec + 0.42, "io", x=lr0 + k * pitch)
        # 4. the token now at the old end of the window reads the state and gets its score
        t_r = ts + 2.8
        oldest = win[0]
        new_raw(oldest)
        read.to(t_r, t_r + 0.15, "lin", o=1.0).to(t_r + 0.75, t_r + 0.95, "lin", o=0.0)
        tokens[oldest]["q"].to(t_r + 0.1, t_r + 0.3, "lin", o=0.0)
        tokens[oldest]["bar"].to(t_r + 0.15, t_r + 0.5, "out", sy=h_of(oldest))
        ctx.to(t_r, t_r + 0.3, "lin", o=1.0).to(ts + dt + 0.15, ts + dt + 0.45, "lin", o=0.0)

    t_out = t0 + n_steps * dt + 0.6
    for tok, d in tokens.items():
        first = d["pos"].frames[0][1]
        d["pos"].to(t_out, t_out + 0.4, "lin", o=0.0)
        d["pos"].set(t_out + 0.45, x=first["x"], y=first["y"])
        d["bar"].set(t_out + 0.45, **d["bar"].frames[0][1])
        d["cell"].set(t_out + 0.45, **d["cell"].frames[0][1])
        d["q"].set(t_out + 0.45, **d["q"].frames[0][1])
        if first["o"] > 0:
            d["pos"].to(t_out + 0.55, t_out + 1.0, "lin", o=1.0)

    # arrows behind the tokens
    nx = entry_x + cw / 2
    fig.raw(fig.group(
        f'<path d="M{nx} {cy + ch + 4}C{nx} {cy + ch + 34} {nx - 14} {sy0 - 24} {nx - 14} {sy0 - 4}" '
        f'fill="none" stroke="{INK_2}" stroke-width="1.5" marker-end="url(#ah-w3)"/>'
        + fig.text(nx - 22, cy + ch + 30, "write", size=12, fill=INK_2, anchor="end"),
        write,
    ))
    ox = win0 + cw / 2
    fig.raw(fig.group(
        f'<path d="M{ox + 22} {sy0 - 4}C{ox + 22} {sy0 - 24} {ox} {cy + ch + 34} {ox} {cy + ch + 4}" '
        f'fill="none" stroke="{KEEP}" stroke-width="1.5" marker-end="url(#ah-r3)"/>'
        + fig.text(ox - 10, cy + ch + 30, "read", size=12, fill=KEEP, anchor="end"),
        read,
    ))
    fig.raw(fig.group(grid, grid_track))
    for tok, d in tokens.items():
        bar = fig.group(
            f'<rect x="{(cw - 14) / 2}" y="{base - bar_max - cy}" width="14" height="{bar_max}" rx="2"/>',
            d["bar"],
            cls="bar",
        )
        q = fig.group(fig.text(cw / 2, -12, "?", size=13, weight=600, fill=SUBTLE, anchor="middle"), d["q"])
        body = fig.group(cell(cw, ch, extra=' stroke-width="2"'), d["cell"])
        fig.raw(fig.group(bar + q + body, d["pos"]))
    fig.raw(fig.group(
        f'<line x1="{lr0 - 8}" y1="0" x2="{cand_x + cw + 8}" y2="0" stroke="{RED}" stroke-width="1.3" stroke-dasharray="4 3"/>',
        cutoff,
    ))
    fig.raw(fig.group(fig.text(cand_x + cw / 2, cy + ch + 20, "candidate", size=12, fill=CAND, anchor="middle"), cand_label))
    fig.raw(fig.group(fig.text(0, cy + ch + 20, "weakest", size=12, fill=RED, anchor="middle"), weak_label))
    x1, x2 = win_x(1), win_x(Wn - 1) + cw
    fig.raw(fig.group(
        bracket(x1, x2, base - 40)
        + fig.text((x1 + x2) / 2, base - 48, "already written to the state", size=12, fill=INK_2, anchor="middle"),
        ctx,
    ))
    fig.save()


# --------------------------------------------------------------------------------------------
# Figure 4: the training target, a column sum computed as a row reduction
# --------------------------------------------------------------------------------------------


def fig_transposed_target():
    period = 15.0
    fig = Fig("fig_transposed_target", 640, 384, period, 3.4)
    N, Wn, T_KEY = 10, 3, 2
    pitch, cs = 22.0, 19.0
    gx, gy = 196.0, 60.0
    arrow_marker(fig, "ah-keep4", KEEP)
    t_hi, t_lab1, t_lab1_off = 1.0, 1.8, 5.0
    t_tr, t_tr_end = 5.4, 7.6
    t_lab2, t_lab2_off = 7.8, 11.0
    t_back, t_back_end = 11.4, 13.6
    cxm, cym = gx + N * pitch / 2, gy + N * pitch / 2
    top, left = (cxm, gy - 22), (gx - 50, cym + 4)

    # axis words swap places with the matrix; the arrows stay
    fig.add_text(cxm + 46, gy - 22, "→", size=14, fill=MUTED, anchor="middle")
    fig.add_text(gx - 50, cym + 26, "↓", size=14, fill=MUTED, anchor="middle")
    outer, inner = (gx - 86, gy - 30), (gx - 30, gy - 8)
    keys = Track(x=top[0], y=top[1])
    queries = Track(x=left[0], y=left[1])
    for a, b, path in ((t_tr, t_tr_end, None), (t_back, t_back_end, None)):
        mid = (a + b) / 2
        if a == t_tr:
            keys.to(a, mid, "io", x=outer[0], y=outer[1]).to(mid, b, "io", x=left[0], y=left[1])
            queries.to(a, mid, "io", x=inner[0], y=inner[1]).to(mid, b, "io", x=top[0], y=top[1])
        else:
            keys.to(a, mid, "io", x=outer[0], y=outer[1]).to(mid, b, "io", x=top[0], y=top[1])
            queries.to(a, mid, "io", x=inner[0], y=inner[1]).to(mid, b, "io", x=left[0], y=left[1])
    words = [
        fig.group(fig.text(0, 0, "keys", size=13.5, weight=600, fill=INK, anchor="middle"), keys),
        fig.group(fig.text(0, 0, "queries", size=13.5, weight=600, fill=CAND, anchor="middle"), queries),
    ]

    for r in range(N):
        for c in range(r + 1):
            in_window = r - c < Wn
            target = c == T_KEY and r >= T_KEY + Wn
            base_fill = WINDOW if in_window else LINE
            tr = Track(x=gx + c * pitch, y=gy + r * pitch, f=base_fill)
            if target:
                d = 0.08 * (r - T_KEY - Wn)
                tr.to(t_hi + d, t_hi + d + 0.3, "lin", f=KEEP)
            if r != c:
                tr.to(t_tr, t_tr_end, "io", x=gx + r * pitch, y=gy + c * pitch)
                tr.to(t_back, t_back_end, "io", x=gx + c * pitch, y=gy + r * pitch)
            if target:
                tr.to(t_back_end + 0.2, t_back_end + 0.6, "lin", f=base_fill)
            fig.raw(fig.group(cell(cs, cs, r=2.5), tr))

    cx = gx + T_KEY * pitch + cs / 2
    y_bot = gy + N * pitch
    ann1 = Track(o=0.0)
    ann1.to(t_lab1, t_lab1 + 0.4, "lin", o=1.0).to(t_lab1_off, t_lab1_off + 0.3, "lin", o=0.0)
    fig.raw(fig.group(
        f'<path d="M{cx} {y_bot + 2}V{y_bot + 24}" stroke="{KEEP}" stroke-width="1.5" marker-end="url(#ah-keep4)"/>'
        + fig.text(cx, y_bot + 44, "sum down the column: attention that key t receives", size=12.5, fill=KEEP, weight=560, anchor="middle")
        + fig.text(cx, y_bot + 61, "from queries after it left the window", size=12.5, fill=KEEP, weight=560, anchor="middle"),
        ann1,
    ))
    swap = Track(o=0.0)
    swap.to(t_tr, t_tr + 0.4, "lin", o=1.0).to(t_back, t_back + 0.4, "lin", o=0.0)
    fig.raw(fig.group(
        fig.text(cxm, y_bot + 44, "second attention call: keys and queries swapped", size=12.5, fill=INK, weight=560, anchor="middle"),
        swap,
    ))
    ry = gy + T_KEY * pitch + cs / 2
    x_end = gx + N * pitch
    ann2 = Track(o=0.0)
    ann2.to(t_lab2, t_lab2 + 0.4, "lin", o=1.0).to(t_lab2_off, t_lab2_off + 0.3, "lin", o=0.0)
    fig.raw(fig.group(
        f'<path d="M{x_end + 2} {ry}H{x_end + 26}" stroke="{KEEP}" stroke-width="1.5" marker-end="url(#ah-keep4)"/>'
        + fig.text(x_end + 34, ry - 4, "now a row: one logsumexp", size=12.5, fill=KEEP, weight=560)
        + fig.text(x_end + 34, ry + 13, "from the attention kernel", size=12.5, fill=KEEP, weight=560),
        ann2,
    ))
    mark = Track(o=1.0)
    mark.to(t_tr, t_tr + 0.3, "lin", o=0.0).to(t_back_end - 0.3, t_back_end, "lin", o=1.0)
    fig.raw(fig.group(fig.text(cx, gy - 4, "t", size=13, weight=600, fill=KEEP, anchor="middle"), mark))
    mark2 = Track(o=0.0)
    mark2.to(t_tr_end - 0.3, t_tr_end, "lin", o=1.0).to(t_back, t_back + 0.3, "lin", o=0.0)
    fig.raw(fig.group(fig.text(gx + T_KEY * pitch - 7, ry + 4.5, "t", size=13, weight=600, fill=KEEP, anchor="end"), mark2))
    for w in words:
        fig.raw(w)
    lx, ly = 20, 372
    fig.raw(f'<rect x="{lx}" y="{ly - 11}" width="12" height="12" rx="2" fill="{WINDOW}"/>')
    fig.add_text(lx + 18, ly, "recent window, not part of the target", size=12, fill=MUTED)
    fig.raw(f'<rect x="{lx + 262}" y="{ly - 11}" width="12" height="12" rx="2" fill="{KEEP}"/>')
    fig.add_text(lx + 280, ly, "target for key t", size=12, fill=MUTED)
    fig.save()


# --------------------------------------------------------------------------------------------
# Figure 5: the boundary loss, as two rankings of the same tokens
# --------------------------------------------------------------------------------------------


def fig_boundary_loss():
    period = 16.6
    fig = Fig("fig_boundary_loss", 640, 340, period, 6.3)
    xl, xr = 210.0, 450.0
    cw, ch = 84.0, 22.0
    y0, dy = 88.0, 28.0
    K = 3
    oracle = ["A", "B", "cutoff", "D", "E", "F", "G"]
    scorer = ["B", "A", "cutoff", "E", "D", "F", "G"]
    assert oracle.index("cutoff") == K - 1
    arrow_marker(fig, "ah-cand5", CAND)

    def Y(rank):
        return y0 + rank * dy

    fig.add_text(xl, 30, "target ranking", size=13.5, weight=600, anchor="middle")
    fig.add_text(xl, 47, "from future attention", size=12, fill=MUTED, anchor="middle")
    fig.add_text(xr, 30, "scorer ranking", size=13.5, weight=600, anchor="middle")
    fig.add_text(xr, 47, "from predicted scores", size=12, fill=MUTED, anchor="middle")
    fig.add_text(36, Y(0) + 4, "higher", size=12, fill=MUTED)
    fig.add_text(36, Y(7) + 4, "lower", size=12, fill=MUTED)
    fig.raw(f'<path d="M50 {Y(0) + 12}V{Y(7) - 14}" stroke="{SUBTLE}" stroke-width="1.2" marker-end="url(#ah-sub5)"/>')
    arrow_marker(fig, "ah-sub5", SUBTLE)

    def chip(label):
        kind = "new" if label == "new" else ("cut" if label == "cutoff" else "other")
        fill = {"other": LINE, "cut": "#fff", "new": CAND}[kind]
        stroke = f' stroke="{INK}" stroke-width="1.6"' if kind == "cut" else ""
        color = "#fff" if kind == "new" else (INK if kind == "cut" else INK_2)
        return (
            f'<rect x="{-cw / 2}" y="{-ch / 2}" width="{cw}" height="{ch}" rx="{CELL_R + 3}" fill="{fill}"{stroke}/>'
            + fig.text(0, 4.5, label, size=12.5, weight=600 if kind != "other" else 500, fill=color, anchor="middle")
        )

    left = {t: Track(x=xl, y=Y(i)) for i, t in enumerate(oracle)}
    right = {t: Track(x=xr, y=Y(i)) for i, t in enumerate(scorer)}
    lcut = Track(y=Y(K - 1) + dy / 2)
    rcut = Track(y=Y(scorer.index("cutoff")) + dy / 2)
    new_l = Track(x=xl - 160, y=0.0, o=0.0)
    new_r = Track(x=xr + 160, y=0.0, o=0.0)
    verdict = {}
    says = {}
    push = {}

    def place(tracks, order, t0, t1, line, x):
        for i, tok in enumerate(order):
            if tok in tracks:
                tracks[tok].to(t0, t1, "io", y=Y(i))
        line.to(t0, t1, "io", y=Y(order.index("cutoff")) + dy / 2)

    cases = [
        # start, rank in the target, first and final rank in the scorer
        (0.4, 1, 4, 2, "keep: y = +1", "scorer: drop"),
        (8.4, 4, 1, 3, "drop: y = −1", "scorer: keep"),
    ]
    for s, rl, r0, r1, v_text, s_text in cases:
        lo = oracle[:rl] + ["new"] + oracle[rl:]
        ro = scorer[:r0] + ["new"] + scorer[r0:]
        rf = [t for t in ro if t != "new"]
        rf = rf[:r1] + ["new"] + rf[r1:]
        # the new token joins the target ranking
        new_l.set(s, y=Y(rl))
        new_l.to(s, s + 0.4, "lin", o=1.0)
        place(left, lo, s + 0.6, s + 1.3, lcut, xl)
        new_l.to(s + 0.6, s + 1.3, "io", x=xl)
        vt = Track(o=0.0)
        vt.to(s + 1.5, s + 1.8, "lin", o=1.0).to(s + 7.2, s + 7.5, "lin", o=0.0)
        verdict[s] = (vt, Y(rl), v_text)
        # and the scorer ranking, on the wrong side of the cutoff
        new_r.set(s + 2.3, y=Y(r0))
        new_r.to(s + 2.3, s + 2.7, "lin", o=1.0)
        place(right, ro, s + 2.9, s + 3.6, rcut, xr)
        new_r.to(s + 2.9, s + 3.6, "io", x=xr)
        st = Track(o=0.0)
        st.to(s + 3.9, s + 4.2, "lin", o=1.0).to(s + 4.5, s + 4.8, "lin", o=0.0)
        says[s] = (st, Y(r0), s_text)
        pt = Track(o=0.0)
        pt.to(s + 4.0, s + 4.3, "lin", o=1.0).to(s + 6.0, s + 6.3, "lin", o=0.0)
        push[s] = (pt, Y(r0), Y(r1))
        # the loss moves it to the target's side
        place(right, rf, s + 4.6, s + 5.8, rcut, xr)
        new_r.to(s + 4.6, s + 5.8, "io", y=Y(r1))
        # reset
        new_l.to(s + 7.2, s + 7.5, "lin", o=0.0)
        new_r.to(s + 7.2, s + 7.5, "lin", o=0.0)
        new_l.set(s + 7.55, x=xl - 160)
        new_r.set(s + 7.55, x=xr + 160)
        place(left, oracle, s + 7.4, s + 7.9, lcut, xl)
        place(right, scorer, s + 7.4, s + 7.9, rcut, xr)

    for x, line in ((xl, lcut), (xr, rcut)):
        fig.raw(fig.group(
            f'<line x1="{x - cw / 2 - 10}" y1="0" x2="{x + cw / 2 + 10}" y2="0" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4 3"/>'
            + fig.text(x + cw / 2 + 14, -4, "keep ↑", size=11, fill=MUTED)
            + fig.text(x + cw / 2 + 14, 11, "drop ↓", size=11, fill=MUTED),
            line,
        ))
    for t, tr in left.items():
        fig.raw(fig.group(chip(t), tr))
    for t, tr in right.items():
        fig.raw(fig.group(chip(t), tr))
    fig.raw(fig.group(chip("new"), new_l))
    fig.raw(fig.group(chip("new"), new_r))
    for s, (tr, y, text) in verdict.items():
        fig.raw(fig.group(fig.text(xl - cw / 2 - 12, y + 4.5, text, size=12.5, weight=600, fill=CAND, anchor="end"), tr))
    for s, (tr, y, text) in says.items():
        fig.raw(fig.group(fig.text(xr + cw / 2 + 12, y + 4.5, text, size=12.5, weight=600, fill=CAND), tr))
    for s, (tr, ya, yb) in push.items():
        x = xr - cw / 2 - 16
        sign = 1 if yb > ya else -1
        fig.raw(fig.group(
            f'<path d="M{x} {ya + sign * 6}V{yb - sign * 4}" stroke="{CAND}" stroke-width="1.8" marker-end="url(#ah-cand5)"/>'
            + fig.text(x - 8, (ya + yb) / 2 + 4, "loss", size=12, fill=CAND, weight=600, anchor="end"),
            tr,
        ))
    fig.add_text(320, 328, "Only the new token and the cutoff enter the loss.", size=12, fill=MUTED, anchor="middle")
    fig.save()


def fig_loss_curve():
    period = 12.0
    fig = Fig("fig_loss_curve", 640, 304, period, 1.2)
    xa, xb, ya, yb = 72.0, 604.0, 248.0, 46.0
    dmin, dmax, lmax = -4.0, 4.0, 4.3

    def X(d):
        return xa + (d - dmin) / (dmax - dmin) * (xb - xa)

    def Y(v):
        return ya - v / lmax * (ya - yb)

    def sp(z):
        return math.log1p(math.exp(z))

    fig.raw(f'<rect x="{xa}" y="{yb}" width="{X(0) - xa}" height="{ya - yb}" fill="{RED_BG}"/>')
    fig.raw(f'<rect x="{X(0)}" y="{yb}" width="{xb - X(0)}" height="{ya - yb}" fill="{TARGET_BG}"/>')
    fig.add_text((xa + X(0)) / 2, yb - 12, "scorer drops the new token", size=12.5, fill=MUTED, anchor="middle")
    fig.add_text((X(0) + xb) / 2, yb - 12, "scorer keeps the new token", size=12.5, fill=MUTED, anchor="middle")
    fig.raw(f'<line x1="{X(0)}" y1="{yb}" x2="{X(0)}" y2="{ya}" stroke="{INK_2}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    fig.raw(f'<line x1="{xa}" y1="{ya}" x2="{xb}" y2="{ya}" stroke="{SUBTLE}" stroke-width="1"/>')
    for d in (-4, -2, 0, 2, 4):
        fig.add_text(X(d), ya + 17, "0 (cutoff)" if d == 0 else f"{d:+d}".replace("-", "−"), size=11.5, fill=MUTED, anchor="middle")
    fig.add_text(xb, ya + 38, "scorer margin: (new − cutoff) / τ", size=12, fill=MUTED, anchor="end")
    for v in (0, 1, 2, 3, 4):
        fig.add_text(xa - 10, Y(v) + 4, f"{v}", size=11.5, fill=MUTED, anchor="end")
    fig.add_text(xa - 10, yb - 12, "loss", size=12, fill=MUTED, anchor="end")
    ds = [dmin + i * (dmax - dmin) / 160 for i in range(161)]
    for sign, color in ((-1, KEEP), (1, CAND)):
        d = "M" + "L".join(f"{X(x):.1f} {Y(sp(sign * x)):.1f}" for x in ds)
        fig.raw(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    fig.add_text(X(-3.9) + 12, Y(sp(3.9)) + 4, "target keeps (y = +1)", size=12.5, weight=600, fill=KEEP)
    fig.add_text(X(3.9) - 12, Y(sp(3.9)) + 4, "target drops (y = −1)", size=12.5, weight=600, fill=CAND, anchor="end")

    def point(d0, d1, sign, color, label, side):
        tr = Track(x=X(d0), y=Y(sp(sign * d0)), o=1.0)
        n = 14
        t_a, t_b = 2.0, 6.0
        for k in range(1, n + 1):
            u = k / n
            e = u * u * (3 - 2 * u)
            d = d0 + (d1 - d0) * e
            tr.to(t_a + (k - 1) * (t_b - t_a) / n, t_a + k * (t_b - t_a) / n, "lin", x=X(d), y=Y(sp(sign * d)))
        tr.to(10.4, 10.8, "lin", o=0.0)
        tr.set(10.85, x=X(d0), y=Y(sp(sign * d0)))
        tr.to(11.2, 11.6, "lin", o=1.0)
        fig.raw(fig.group(f'<circle r="7" fill="{color}" stroke="#fff" stroke-width="2"/>', tr))
        lt = Track(o=1.0)
        lt.to(1.6, 1.9, "lin", o=0.0).to(11.2, 11.6, "lin", o=1.0)
        x, y = X(d0), Y(sp(sign * d0))
        anchor = "end" if side < 0 else "start"
        fig.raw(fig.group(
            fig.text(x + side * 14, y + 20, label[0], size=12, fill=color, weight=600, anchor=anchor)
            + fig.text(x + side * 14, y + 35, label[1], size=12, fill=color, weight=600, anchor=anchor),
            lt,
        ))

    def still(d, sign, color, label):
        x, y = X(d), Y(sp(sign * d))
        fig.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}" stroke="#fff" stroke-width="2"/>')
        fig.add_text(x, y - 13, label, size=12, fill=color, anchor="middle")

    still(2.5, -1, KEEP, "both keep")
    still(-2.5, 1, CAND, "both drop")
    point(-2.6, 1.7, -1, KEEP, ("target keeps,", "scorer drops"), -1)
    point(2.6, -1.7, 1, CAND, ("target drops,", "scorer keeps"), 1)
    fig.save()


# --------------------------------------------------------------------------------------------
# Static charts
# --------------------------------------------------------------------------------------------

# Accuracy relative to the full-attention teacher: pass@1 averaged over AIME 2024, AIME 2025,
# HMMT February 2025 and HMMT November 2025 (16 samples per problem), camera-ready Table 1.
RELATIVE = {
    # method: {(model, ratio): relative accuracy}
    "KVpop (mLSTM)": {("4B", 75): 1.001, ("8B", 75): 1.036, ("4B", 88): 0.943, ("8B", 88): 1.015},
    "KVpop (MLP)": {("4B", 75): 0.968, ("8B", 75): 1.004, ("4B", 88): 0.970, ("8B", 88): 0.999},
    "ForesightKV": {("4B", 75): 1.027, ("8B", 75): 0.976, ("4B", 88): 1.057, ("8B", 88): 0.824},
    "DMS": {("4B", 75): 0.946, ("8B", 75): 0.951, ("4B", 88): 0.896, ("8B", 88): 0.835},
    "StreamingLLM+": {("4B", 75): 0.913, ("8B", 75): 0.905, ("4B", 88): 0.733, ("8B", 88): 0.666},
    "KVzap": {("4B", 75): 0.891, ("8B", 75): 0.859, ("4B", 88): 0.403, ("8B", 88): 0.364},
    "StreamingLLM": {("4B", 75): 0.760, ("8B", 75): 0.721, ("4B", 88): 0.474, ("8B", 88): 0.365},
}


def fig_results():
    fig = Fig("fig_results", 640, 318)
    names = list(RELATIVE)
    lo, hi = 0.3, 1.1
    panels = [(75, 176.0, 392.0), (88, 414.0, 630.0)]
    y0, dy = 92.0, 29.0
    fig.add_text(20, 22, "Accuracy relative to the full-attention teacher", size=14, weight=560)
    fig.add_text(20, 41, "Math pass@1 (AIME and HMMT), the teacher is 100%", size=12.5, fill=MUTED)
    # legend
    fig.raw(f'<circle cx="{450}" cy="{36}" r="4.5" fill="#fff" stroke="{INK_2}" stroke-width="1.5"/>')
    fig.add_text(459, 40.5, "Qwen3-4B", size=12, fill=MUTED)
    fig.raw(f'<circle cx="{537}" cy="{36}" r="4.5" fill="{INK_2}"/>')
    fig.add_text(546, 40.5, "Qwen3-8B", size=12, fill=MUTED)
    for ratio, xa, xb in panels:
        def X(v):
            return xa + (v - lo) / (hi - lo) * (xb - xa)

        fig.add_text((xa + xb) / 2, 72, f"{ratio}% compression", size=12.5, weight=560, anchor="middle")
        for v in (0.4, 0.6, 0.8, 1.0):
            x = X(v)
            dash = ' stroke-dasharray="3 3"' if v == 1.0 else ""
            col = SUBTLE if v == 1.0 else LINE
            fig.raw(f'<line x1="{x:.1f}" y1="{y0 - 12}" x2="{x:.1f}" y2="{y0 + dy * (len(names) - 1) + 12}" stroke="{col}" stroke-width="1"{dash}/>')
            fig.add_text(x, y0 + dy * (len(names) - 1) + 30, f"{round(v * 100)}%", size=11.5, fill=MUTED, anchor="middle")
        for r, name in enumerate(names):
            y = y0 + r * dy
            ours = name.startswith("KVpop")
            col = KEEP if ours else INK_2
            v4, v8 = RELATIVE[name][("4B", ratio)], RELATIVE[name][("8B", ratio)]
            fig.raw(f'<line x1="{X(min(v4, v8)):.1f}" y1="{y}" x2="{X(max(v4, v8)):.1f}" y2="{y}" stroke="{col}" stroke-opacity=".35" stroke-width="2"/>')
            fig.raw(f'<circle cx="{X(v4):.1f}" cy="{y}" r="4.5" fill="#fff" stroke="{col}" stroke-width="1.5"/>')
            fig.raw(f'<circle cx="{X(v8):.1f}" cy="{y}" r="4.5" fill="{col}"/>')
    for r, name in enumerate(names):
        ours = name.startswith("KVpop")
        fig.add_text(160, y0 + r * dy + 4.5, name, size=12.5, weight=560 if ours else 400, fill=KEEP if ours else INK, anchor="end")
    fig.save()


def fig_throughput():
    fig = Fig("fig_throughput", 640, 280)
    lengths = ["16K", "32K", "64K", "128K"]
    series = [
        ("KVpop", KEEP, [445, 449, 451, 451], "2,048 entries per head, 19 GiB"),
        ("DMS", INK_2, [170, 178, 174, 172], "8× compression, 20 to 38 GiB"),
        ("Full attention", SUBTLE, [113, 61, None, None], "37 GiB at 16K, then out of memory"),
    ]
    xa, xb, ya, yb = 70.0, 400.0, 236.0, 66.0
    vmax = 500.0

    def X(i):
        return xa + i * (xb - xa) / (len(lengths) - 1)

    def Y(v):
        return ya - v / vmax * (ya - yb)

    fig.add_text(20, 22, "Decoding throughput of Qwen3-8B at batch size 8", size=14, weight=560)
    fig.add_text(20, 41, "Total tokens/s on one H100 against the number of generated tokens", size=12.5, fill=MUTED)
    for v in (0, 100, 200, 300, 400, 500):
        fig.raw(f'<line x1="{xa - 10}" y1="{Y(v):.1f}" x2="{xb + 10}" y2="{Y(v):.1f}" stroke="{LINE}" stroke-width="1"/>')
        fig.add_text(xa - 18, Y(v) + 4, f"{v}", size=11.5, fill=MUTED, anchor="end")
    for i, lab in enumerate(lengths):
        fig.add_text(X(i), ya + 22, lab, size=11.5, fill=MUTED, anchor="middle")
    for name, col, vals, mem in series:
        pts = [(X(i), Y(v)) for i, v in enumerate(vals) if v is not None]
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        fig.raw(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2"/>')
        for x, y in pts:
            fig.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}"/>')
        lx, ly = pts[-1]
        if vals[-1] is None:
            ox = X(2)
            fig.raw(f'<path d="M{ox - 5:.1f} {Y(0) - 5:.1f}l10 10m0 -10l-10 10" stroke="{RED}" stroke-width="1.8"/>')
            fig.add_text(ox + 10, Y(0) - 8, "out of memory", size=12, fill=RED)
            fig.add_text(X(1) + 14, ly - 8, name, size=12.5, weight=560, fill=col)
        else:
            fig.add_text(xb + 22, ly + 0, name, size=12.5, weight=560, fill=col)
            fig.add_text(xb + 22, ly + 17, mem, size=12, fill=MUTED)
    fig.save()


if __name__ == "__main__":
    for theme in THEMES:
        use_theme(theme)
        fig_cache_policies()
        fig_kvpop_cache()
        fig_delayed_scoring()
        fig_transposed_target()
        fig_boundary_loss()
        fig_loss_curve()
        fig_results()
        fig_throughput()
