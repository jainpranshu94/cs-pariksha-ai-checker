"""CS Pariksha automated checker: page preparation and red-pen rendering.

    python3 checker.py prepare <answer.pdf> <workdir>
        Renders each page, straightens it, finds the ruled lines and margin, and
        writes view_pN.png (the numbered page the grading model sees) + prep.json.

    python3 checker.py render <workdir> <marks.json> <checked.pdf>
        Draws the examiner-style marks from the grading model's marks record onto
        the original pages and writes the checked PDF.

Everything here is plain code: it costs no model tokens.

Marks record (what the grading model returns), per page:
    ["mark", "1", 3.5, band]       mark at the start of an answer, in the margin
    ["tick", band_from, band_to]   large freehand tick over creditworthy writing
    ["note", band, "text"]         typed one-line comment near that band, in free space
    ["analysis", band, "Analysis: In this case:", ["point", ...]]
                                   a short worked analysis where the student did not apply the law
plus "total", "max" and "remark" for page 1.
"""
import json
import math
import os
import random
import sys

import cairocffi as cairo
import cv2
import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
TYPED = os.path.join(HERE, "Roboto-700.ttf")
RED = (219, 28, 33)
INK = (0.86, 0.11, 0.13)
WORK_W = 1100          # checked pages are drawn at this width, like the portal does
VIEW_W = 800           # width of the numbered view sent to the grading model


# ---------------------------------------------------------------- preparation
def load_pages(pdf_path):
    doc = fitz.open(pdf_path)
    out = []
    for p in doc:
        z = WORK_W / p.rect.width
        pix = p.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
        out.append((cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (p.rect.width, p.rect.height)))
    return out


def ink_mask(bgr):
    """Student's writing (blue or dark pen); ignores pink/red ruled lines."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blue = (hsv[..., 0] > 95) & (hsv[..., 0] < 140) & (hsv[..., 1] > 70) & (hsv[..., 2] > 40)
    dark = hsv[..., 2] < 80
    return blue | dark


def writing_mask(bgr):
    """Student's writing only: ink minus the long printed ruled lines, so that
    comments can sit on a blank ruled line."""
    ink = ink_mask(bgr)
    w = bgr.shape[1]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 6)
    # printed lines are long and thin; short kernels follow a curled page
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.05), 1)))
    lines = cv2.dilate(lines, np.ones((5, 3), np.uint8))
    out = ink & ~(lines > 0)
    # drop specks left over from the lines and from paper texture
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return out > 0


def skew_angle(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = 600 / g.shape[1]
    g = cv2.resize(g, (600, int(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 10)
    c = (g.shape[1] / 2, g.shape[0] / 2)
    scores = {}
    for a in np.arange(-3, 3.01, 0.25):
        M = cv2.getRotationMatrix2D(c, a, 1)
        r = cv2.warpAffine(bw, M, (g.shape[1], g.shape[0]))
        prof = r.sum(1).astype(np.float64)
        scores[float(a)] = float(np.sum(np.diff(prof) ** 2))
    best_a = max(scores, key=scores.get)
    # straighten only when the tilt is clear; curled pages fool a weak signal
    return best_a if scores[best_a] > scores[0.0] * 1.15 else 0.0


def deskew(bgr, angle):
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)), M


def find_rules(bgr):
    """Ruled lines as a regular grid. Pages curl and lines fade, so the spacing is
    measured in three vertical strips across the middle of the page, where lines are
    straight, and the grid is then extended over the whole sheet of paper."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 6)
    prof = np.zeros(h)
    for a, b in ((0.3, 0.45), (0.45, 0.6), (0.6, 0.75)):
        sub = bw[:, int(a * w):int(b * w)]
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (int((b - a) * w * 0.5), 1))
        prof += cv2.morphologyEx(sub, cv2.MORPH_OPEN, k).sum(1) / 255.0 / ((b - a) * w)
    ys = [y for y in range(h) if prof[y] > 0.45]
    peaks = []
    for y in ys:
        if peaks and y - peaks[-1][-1] <= 3:
            peaks[-1].append(y)
        else:
            peaks.append([y])
    peaks = [float(np.mean(p)) for p in peaks]
    paper = g[:, int(0.3 * w):int(0.75 * w)].mean(1) > 140          # rows that are paper
    source = "ruled lines"
    gaps = [d for d in np.diff(peaks) if h / 60 < d < h / 12] if len(peaks) > 3 else []
    if len(gaps) >= 4:
        s0 = float(np.median(gaps))
        P = np.array(peaks)

        def grid(anchor):
            idx = np.round((P - anchor) / s0)
            return idx, np.abs(P - (anchor + idx * s0)) < s0 * 0.25

        def fit(idx, ok):
            if len(set(idx[ok].tolist())) < 2:   # a fit needs lines at two or more grid positions
                return None
            A = np.vstack([np.ones(ok.sum()), idx[ok]]).T
            fa0, fs = np.linalg.lstsq(A, P[ok], rcond=None)[0]
            ok_fit = np.isfinite(fa0) and np.isfinite(fs) and s0 * 0.8 < fs < s0 * 1.25
            return (float(fa0), float(fs)) if ok_fit else None

        res = fit(*grid(P[0]))
        if res is None:                          # first line is a stray one: anchor on the line most others agree with
            best = max(P, key=lambda a: grid(a)[1].sum())
            res = fit(*grid(best)) or (float(best), s0)
        a0, s = res
        k0 = int(np.floor(-a0 / s)) + 1
        rules = [int(a0 + k * s) for k in range(k0, int((h - a0) / s) + 1)]
        top, bot = int(peaks[0]), int(peaks[-1])
        rules = [y for y in rules if 0 < y < h and (top - s * 0.5 <= y <= bot + s * 0.5 or paper[min(y, h - 1)])]
    else:                       # unruled paper: one band per handwriting line
        s = h / 32
        rules = [int(h * 0.06 + i * s) for i in range(int((h * 0.94) / s))]
        source = "even bands"
    # vertical margin line: notebooks print it in red or pink
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] < 12) | (hsv[..., 0] > 155)) & (hsv[..., 1] > 35) & (hsv[..., 2] > 90)).astype(np.uint8) * 255
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(h * 0.15)))
    lo, hi = int(w * 0.04), int(w * 0.45)
    vp = cv2.morphologyEx(red, cv2.MORPH_OPEN, vk).sum(0) / 255.0
    if vp[lo:hi].max() > h * 0.2:
        margin = lo + int(np.argmax(vp[lo:hi]))
    else:
        vp = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk).sum(0) / 255.0
        margin = lo + int(np.argmax(vp[lo:hi])) if vp[lo:hi].max() > h * 0.2 else int(w * 0.12)
    if not (w * 0.07 <= margin <= w * 0.3):       # a binding shadow or page edge, not the margin
        margin = int(w * 0.12)
    ink = ink_mask(bgr)
    cols = np.where(ink[:, margin + 5:].sum(0) > h * 0.004)[0]
    right = int(min(margin + 5 + np.percentile(cols, 98), w * 0.95)) if len(cols) else int(w * 0.9)
    return rules, margin, right, source


def prepare(pdf_path, workdir):
    os.makedirs(workdir, exist_ok=True)
    font = ImageFont.truetype(TYPED, 15)
    meta = {"pages": []}
    for i, (img, size) in enumerate(load_pages(pdf_path), 1):
        ang = skew_angle(img)
        flat, M = deskew(img, ang)
        try:
            rules, margin, right, source = find_rules(flat)
            if len(rules) < 2:
                raise ValueError("no bands found")
        except Exception:               # odd page (photo, landscape, blank): fall back to even bands
            fh, fw = flat.shape[:2]
            rules = [int(fh * 0.06 + i * fh / 32) for i in range(int(fh * 0.94 / (fh / 32)))]
            margin, right, source = int(fw * 0.12), int(fw * 0.9), "even bands (fallback)"
        cv2.imwrite(os.path.join(workdir, f"page_{i}.png"), img)
        s = VIEW_W / flat.shape[1]
        view = Image.fromarray(cv2.cvtColor(cv2.resize(flat, (VIEW_W, int(flat.shape[0] * s)),
                                                       interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(view)
        for b in range(len(rules) - 1):
            yc = (rules[b] + rules[b + 1]) / 2 * s
            d.rectangle([0, yc - 8, 22, yc + 8], fill=(255, 255, 255))
            d.text((2, yc - 8), str(b + 1), fill=(0, 150, 0), font=font)
        view.save(os.path.join(workdir, f"view_{i}.png"))
        tokens = math.ceil(view.width / 28) * math.ceil(view.height / 28)
        meta["pages"].append({"n": i, "size_pt": size, "angle": ang, "M": M.tolist(), "rules": rules,
                              "margin": margin, "right": right, "bands": len(rules) - 1,
                              "band_source": source, "view_tokens": tokens})
    json.dump(meta, open(os.path.join(workdir, "prep.json"), "w"), indent=1)
    return meta


# ---------------------------------------------------------------- rendering
class Pen:
    DIGITS = {
        "0": [[(.35, 0), (.08, .2), (.02, .55), (.15, .9), (.4, 1), (.62, .75), (.66, .35), (.5, .05), (.3, .02)]],
        "1": [[(.12, .22), (.36, 0), (.35, .5), (.36, 1)]],
        "2": [[(.04, .28), (.18, .04), (.42, 0), (.6, .16), (.55, .42), (.28, .72), (.02, .98), (.3, .95), (.68, .97)]],
        "3": [[(.05, .12), (.3, 0), (.55, .08), (.5, .32), (.25, .46)], [(.25, .46), (.55, .55), (.62, .78), (.4, .98), (.08, .9)]],
        "4": [[(.48, 0), (.22, .38), (.0, .66), (.35, .64), (.7, .62)], [(.5, .3), (.48, .65), (.5, 1)]],
        "5": [[(.62, .02), (.2, 0), (.12, .42)], [(.12, .42), (.42, .38), (.64, .6), (.55, .88), (.3, 1), (.05, .9)]],
        "6": [[(.55, .02), (.25, .2), (.06, .58), (.12, .9), (.38, 1), (.6, .82), (.55, .58), (.3, .52), (.1, .66)]],
        "7": [[(.0, .04), (.35, 0), (.68, .02), (.45, .45), (.25, 1)]],
        "8": [[(.55, .12), (.35, 0), (.12, .12), (.2, .36), (.5, .55), (.62, .8), (.38, 1), (.1, .85), (.18, .6), (.48, .38), (.58, .2), (.55, .12)]],
        "9": [[(.6, .2), (.38, .02), (.12, .14), (.12, .38), (.38, .45), (.6, .3), (.62, .2), (.6, .6), (.55, 1)]],
    }

    def __init__(self, w, h, unit, seed, M):
        self.surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        self.cx = cairo.Context(self.surf)
        inv = cv2.invertAffineTransform(np.array(M))
        # draw in straightened-page coordinates onto the original photo
        self.cx.set_matrix(cairo.Matrix(inv[0, 0], inv[1, 0], inv[0, 1], inv[1, 1], inv[0, 2], inv[1, 2]))
        self.cx.set_line_cap(cairo.LINE_CAP_ROUND)
        self.cx.set_line_join(cairo.LINE_JOIN_ROUND)
        self.u, self.r = unit, random.Random(seed)

    def j(self, s=1.0):
        return self.r.gauss(0, 0.05 * self.u * s)

    def stroke(self, pts, width, taper=True):
        n = len(pts)
        for i in range(n - 1):
            t = i / (n - 1)
            p = 0.55 + 0.45 * math.sin(math.pi * min(1, t * 1.15)) if taper else 1
            self.cx.set_source_rgba(*INK, 0.93)
            self.cx.set_line_width(max(0.8, width * p))
            self.cx.move_to(*pts[i])
            self.cx.line_to(*pts[i + 1])
            self.cx.stroke()

    @staticmethod
    def bezier(p0, p1, p2, p3, n=40):
        return [(((1 - t) ** 3) * p0[0] + 3 * ((1 - t) ** 2) * t * p1[0] + 3 * (1 - t) * t * t * p2[0] + t ** 3 * p3[0],
                 ((1 - t) ** 3) * p0[1] + 3 * ((1 - t) ** 2) * t * p1[1] + 3 * (1 - t) * t * t * p2[1] + t ** 3 * p3[1])
                for t in (i / n for i in range(n + 1))]

    @staticmethod
    def spline(pts, n=10):
        if len(pts) < 3:
            return pts
        p = [pts[0]] + pts + [pts[-1]]
        out = []
        for i in range(1, len(p) - 2):
            p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
            for k in range(n):
                t = k / n
                out.append(tuple(0.5 * ((2 * p1[d]) + (-p0[d] + p2[d]) * t + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t * t
                                        + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t ** 3) for d in (0, 1)))
        out.append(pts[-1])
        return out

    def tick(self, vx, vy, ex, ey):
        u = self.u
        vx, vy, ex, ey = vx + self.j(2), vy + self.j(2), ex + self.j(3), ey + self.j(2)
        s0 = (vx - u * self.r.uniform(0.5, 0.9), vy - u * self.r.uniform(0.9, 1.5))
        w = u * self.r.uniform(0.075, 0.1)
        hook = self.bezier(s0, (s0[0] + u * 0.15, s0[1] + u * 0.55), (vx - u * 0.12, vy - u * 0.25), (vx, vy), 14)
        bow = u * self.r.uniform(0.1, 0.45)
        arm = self.bezier((vx, vy), (vx + (ex - vx) * .33, vy + (ey - vy) * .36 + bow),
                          (vx + (ex - vx) * .68, vy + (ey - vy) * .72 + bow * .6), (ex, ey), 50)
        self.stroke(hook + arm[1:], w)
        return hook + arm[1:]

    def digit(self, ch, x, y, height, w):
        slant = self.r.uniform(-0.12, 0.05)
        for path in self.DIGITS[ch]:
            pts = [(x + (px + slant * (1 - py)) * height + self.j(0.5), y + py * height + self.j(0.5)) for px, py in path]
            self.stroke(self.spline(pts), w)

    def mark(self, value, x, y, height):
        """Whole marks as freehand digits; a half written '3', small '1', a stroke, '2'."""
        w = self.u * 0.11
        whole = int(math.floor(value + 1e-9))
        half = abs(value - whole - 0.5) < 1e-6
        cx = x
        if whole or not half:
            for ch in str(whole):
                self.digit(ch, cx, y, height, w)
                cx += height * 0.72
        if half:
            self.digit("1", cx + height * 0.05, y - height * 0.35, height * 0.5, w * 0.9)
            bar = cx + height * 0.42
            self.stroke(self.bezier((bar, y - height * 0.5), (bar + self.j(2), y), (bar + self.j(2), y + height * 0.6),
                                    (bar + self.j(1), y + height * 1.3), 20), w * 0.9)
            self.digit("2", bar + height * 0.12, y + height * 0.05, height * 0.55, w * 0.9)
            cx = bar + height * 0.6
        return cx - x

    def image(self):
        a = np.ndarray((self.surf.get_height(), self.surf.get_width(), 4), np.uint8, self.surf.get_data()).copy()
        a = a[..., [2, 1, 0, 3]].astype(np.float32)
        al = a[..., 3:4]
        rgb = np.where(al > 0, a[..., :3] * 255.0 / np.maximum(al, 1), 0)
        return Image.fromarray(np.concatenate([rgb, al], -1).clip(0, 255).astype(np.uint8), "RGBA")


def typed(text, size):
    f = ImageFont.truetype(TYPED, size)
    l, t, r, b = f.getbbox(text)
    im = Image.new("RGBA", (r - l + 6, b - t + 6), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((3 - l, 3 - t), text, font=f, fill=RED + (255,))
    return im


def typed_block(heading, bullets, size, max_w, lh=None):
    """A short typed analysis: a heading line and wrapped bullet points."""
    f = ImageFont.truetype(TYPED, size)
    indent = int(f.getlength("\u2022 "))
    lines = [(heading, 0)]
    for b in bullets:
        words, cur, first = b.split(), "", True
        for wd in words:
            trial = (cur + " " + wd).strip()
            if f.getlength(trial) + indent > max_w and cur:
                lines.append((("\u2022 " if first else "") + cur, 0 if first else indent))
                cur, first = wd, False
            else:
                cur = trial
        if cur:
            lines.append((("\u2022 " if first else "") + cur, 0 if first else indent))
    lh = int(lh or size * 1.3)
    top = int(max(2, lh - size * 1.25))          # sit each line just above the next ruled line
    width = int(max(f.getlength(t) + x for t, x in lines)) + 8
    im = Image.new("RGBA", (width, lh * len(lines)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, (t, x) in enumerate(lines):
        d.text((3 + x, top + i * lh), t, font=f, fill=RED + (255,))
    return im


def free_lines(occ, w, h, xs, ys, lh, limit=0.02):
    """Like free_spot, but judged one ruled line at a time: every line the box covers
    must be clear of writing. Specks on a curled page don't block it; a word does."""
    H, W = occ.shape
    for y in ys:
        for x in xs:
            x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                continue
            rows = [occ[r:min(r + int(lh), y1), x0:x1].mean() for r in range(y0, y1, max(1, int(lh)))]
            if max(rows) < limit:
                return x0, y0
    return None


def free_spot(occ, w, h, xs, ys, limit=0.003):
    """First (x, y) in the search order whose w*h box is clear of writing and earlier marks."""
    H, W = occ.shape
    for y in ys:
        for x in xs:
            x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                continue
            if occ[y0:y1, x0:x1].mean() < limit:
                return x0, y0
    return None


def render(workdir, marks_path, out_pdf):
    meta = json.load(open(os.path.join(workdir, "prep.json")))
    rec = json.load(open(marks_path))
    by_page = {p["p"]: p["a"] for p in rec["pages"]}
    out = fitz.open()
    log = []
    total_rects = []        # where the AI total sits on page 1 (fractions of the page), for the review tool
    for pm in meta["pages"]:
        n = pm["n"]
        img = cv2.imread(os.path.join(workdir, f"page_{n}.png"))
        h, w = img.shape[:2]
        M = np.array(pm["M"])
        flat, _ = deskew(img, pm["angle"])
        occ = writing_mask(flat).astype(np.float32)
        occ = cv2.dilate(occ, np.ones((5, 5), np.uint8))
        rules, margin, right = pm["rules"], pm["margin"], pm["right"]
        u = float(np.median(np.diff(rules)))
        pen = Pen(w, h, u, seed=n * 7 + 3, M=M)
        stickers = []

        def band_y(b, f=0.5):
            b = max(1, min(int(b), len(rules) - 1))
            return rules[b - 1] + (rules[b] - rules[b - 1]) * f

        def occupy(x, y, bw, bh):
            occ[int(max(0, y)):int(y + bh), int(max(0, x)):int(x + bw)] = 1

        text_l = margin + u * 0.8
        width = max(right - text_l, w * 0.4)

        # 1) page-1 total box and overall remark claim their space first
        if n == 1 and "total" in rec:
            tot = f"{rec['total']:g}"
            box = typed(f"Marks: {tot} / {rec['max']}", int(u * 0.8))
            bw_, bh_ = box.width + int(u * 0.6), box.height + int(u * 0.5)
            spot = free_spot(occ, bw_, bh_, [w - bw_ - u * f for f in (0.6, 2, 4, 7, 10)],
                             [u * 0.4 + i * u * 0.4 for i in range(int(rules[0] / (u * 0.4)) + 6)], 0.01) \
                or (int(w - bw_ - u * 0.6), int(u * 0.4))
            stickers.append(("box", spot, bw_, bh_, box))
            occupy(spot[0], spot[1], bw_, bh_)
            # the overall remark goes above the first answer; if the heading area is
            # full, it goes to the blank foot of page 1, never between paragraphs
            lines = [f"{tot}/{rec['max']}"] + (rec["remark"] if isinstance(rec["remark"], list) else [rec["remark"]])
            ims = [typed(ln, int(u * 0.62)) for ln in lines]
            bw_ = max(i.width for i in ims)
            bh_ = sum(i.height + 4 for i in ims)
            xs = [margin + u * f for f in (0.5, 2, 4, 6, 8)]
            top_limit = rules[min(6, len(rules) - 1)]
            sp = free_spot(occ, bw_, bh_, xs, [u * 0.3 + i * u * 0.25 for i in range(int(max(0, top_limit - bh_) / (u * 0.25)) + 1)])
            if sp is None:
                sp = free_spot(occ, bw_, bh_, xs, [h - bh_ - u * (0.8 + i * 0.5) for i in range(int(h / (u * 0.5)))])
            if sp is None:
                log.append("page 1: no free space for the overall remark")
            else:
                y = sp[1]
                for j, im in enumerate(ims):
                    stickers.append((im, (sp[0], y), "total_line") if j == 0 else (im, (sp[0], y)))
                    y += im.height + 4
                occupy(sp[0] - 4, sp[1] - 2, bw_ + 8, bh_ + 4)

        order = {"tick": 0, "mark": 1, "analysis": 2, "note": 3}
        for a in sorted(by_page.get(n, []), key=lambda a: order.get(a[0], 9)):
            k = a[0]
            if k == "tick":                  # 2) ticks, which later comments steer around
                y_bot = band_y(a[2], 1.0) + u * 0.1
                y_top = max(min(band_y(a[1], 0.0) - u * 0.2, y_bot - u * 3.0), rules[0] + u * 0.3)
                vx = text_l + width * pen.r.uniform(0.25, 0.48)
                reach = max(min(width * pen.r.uniform(0.38, 0.5), (y_bot - y_top) * pen.r.uniform(1.0, 1.4)), width * 0.28)
                pts = pen.tick(vx, y_bot, min(vx + reach, right + u * 0.4), y_top)
                cv2.polylines(occ, [np.int32(pts)], False, 1.0, thickness=max(3, int(u * 0.3)))
            elif k == "mark":                # 3) the mark: margin first, else beside the question label
                dh = u * 2.3
                dw = dh * (1.5 if abs(a[2] % 1 - 0.5) < 1e-6 else 0.75 * len(str(int(a[2]))))
                x0 = max(w * 0.02, min(margin - dw * 0.55, margin * 0.5))
                spot = free_spot(occ, dw, dh * 1.2, [x0], [band_y(a[3], 0.0) - dh * 0.2 + i * u * 0.5 for i in range(6)], 0.01)
                if spot is None:
                    spot = free_spot(occ, dw, dh * 1.2, [text_l + u * f for f in (1.5, 3, 4.5, 6, 8)],
                                     [band_y(a[3], 0.0) - dh * 0.55 + i * u * 0.2 for i in range(6)], 0.03)
                    spot = (spot[0], spot[1] + dh * 0.2) if spot else None
                else:
                    spot = (spot[0], spot[1] + dh * 0.2)
                x, y = spot if spot else (x0, band_y(a[3], 0.2))
                pen.mark(float(a[2]), x, y, dh)
                occupy(x, y - dh * 0.4, dw, dh * 1.6)
            elif k == "analysis":            # 4) a short worked analysis where the student did not apply the law
                max_w = min(right - text_l - u, w * 0.78)
                b0 = int(a[1])
                ys = [rules[b - 1] for b in range(b0, len(rules))] + [rules[b - 1] for b in range(b0 - 1, max(1, b0 - 4), -1)]
                spot = None
                for scale in (0.5, 0.45, 0.4):    # step the type down before giving up
                    im = typed_block(a[2], a[3], int(u * scale), max_w, lh=u)
                    spot = free_lines(occ, im.width, im.height, [text_l + u * f for f in (0.3, 1, 2)], ys, u)
                    if spot:
                        break
                if spot is None:
                    log.append(f"page {n}: no free space for the analysis at band {a[1]}")
                    continue
                stickers.append((im, spot))
                occupy(spot[0] - 4, spot[1], im.width + 8, im.height)
            elif k == "note":                # 5) one-line comments on a blank ruled line near the answer
                im = typed_block(a[2], [], int(u * 0.55), w, lh=u)
                b0 = int(a[1])
                ys = [rules[b - 1] for b in range(b0, len(rules))] + [rules[b - 1] for b in range(b0 - 1, max(1, b0 - 6), -1)]
                xs = [text_l + u * f for f in (0.5, 2, 4, 6)]
                spot = free_lines(occ, im.width, im.height, xs, ys, u)
                if spot is None:
                    log.append(f"page {n}: no free space for note {a[2]!r}")
                    continue
                stickers.append((im, spot))
                occupy(spot[0] - 4, spot[1], im.width + 8, im.height)

        page = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
        page = Image.alpha_composite(page, pen.image())
        inv = cv2.invertAffineTransform(M)
        for s in stickers:
            if s[0] == "box":
                _, (x, y), bw_, bh_, box = s
                frame = Image.new("RGBA", (bw_, bh_), (255, 255, 255, 255))
                ImageDraw.Draw(frame).rectangle([0, 0, bw_ - 1, bh_ - 1], outline=RED + (255,), width=3)
                frame.alpha_composite(box, ((bw_ - box.width) // 2, (bh_ - box.height) // 2))
                im, (x, y), tag = frame, (x, y), "total_box"
            else:
                im, (x, y) = s[0], s[1]
                tag = s[2] if len(s) > 2 else None
            im = im.rotate(-pm["angle"], resample=Image.BICUBIC, expand=True)
            ox = inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]
            oy = inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]
            page.alpha_composite(im, (int(max(0, ox)), int(max(0, oy))))
            if n == 1 and tag:
                W, H = page.size
                x0, y0 = max(0, ox), max(0, oy)
                total_rects.append({"kind": tag, "rect": [round(x0 / W, 4), round(y0 / H, 4),
                                    round(min(W, x0 + im.width) / W, 4), round(min(H, y0 + im.height) / H, 4)]})
        buf = cv2.imencode(".jpg", cv2.cvtColor(np.array(page.convert("RGB")), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        pw, ph = pm["size_pt"]
        pg = out.new_page(width=pw, height=ph)
        pg.insert_image(pg.rect, stream=buf)
        Image.fromarray(np.array(page.convert("RGB"))).save(os.path.join(workdir, f"checked_{n}.jpg"), quality=80)
    if "total" in rec:
        out.set_metadata({"subject": "CS Pariksha AI check", "creator": "cs-pariksha-ai-checker",
                          "keywords": json.dumps({"ai_total": rec["total"], "max": rec.get("max"),
                                                  "rects": total_rects}, separators=(",", ":"))})
    out.save(out_pdf, deflate=True)
    return log


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        m = prepare(sys.argv[2], sys.argv[3])
        for p in m["pages"]:
            print(f"page {p['n']}: angle {p['angle']:+.2f}, {p['bands']} bands ({p['band_source']}), "
                  f"margin {p['margin']}, right {p['right']}, ~{p['view_tokens']} tokens")
        print("total view tokens", sum(p["view_tokens"] for p in m["pages"]))
    elif sys.argv[1] == "render":
        for line in render(sys.argv[2], sys.argv[3], sys.argv[4]):
            print(line)
        print("wrote", sys.argv[4])
