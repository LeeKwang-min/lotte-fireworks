#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""롯데월드타워 새해 불꽃놀이 (터미널용, 종료: q)

uv run fireworks.py              10초 카운트다운 후 바로 시작
uv run fireworks.py --midnight   실제 새해 0시에 맞춰 시작
"""
import argparse
import datetime as dt
import math
import os
import random
import select
import signal
import subprocess
import sys
import termios
import time
import tty

import numpy as np

FPS = 24
HORIZON = 0.80     # 화면 높이 대비 호수가 시작되는 위치
TOP, BASE = 27, 80  # 타워 꼭대기/바닥 y (화면 높이 = 100 단위)
FINALE, END = 42, 56
SPARKS = "***+x"
DOTS = np.array([[1, 8], [2, 16], [4, 32], [64, 128]])  # 점자 한 칸의 점 → 비트

WHITE, GOLD, PINK = (1, .95, .85), (1, .68, .25), (1, .25, .5)
RED, BLUE, CYAN = (1, .15, .15), (.35, .58, 1), (.25, 1, .85)
VIOLET, GREEN = (.7, .3, 1), (.35, 1, .35)
COLORS = [GOLD, PINK, RED, BLUE, CYAN, VIOLET, GREEN]

FONT = {
    "0": "### #.# #.# #.# ###", "1": ".#. ##. .#. .#. ###", "2": "### ..# ### #.. ###",
    "3": "### ..# ### ..# ###", "4": "#.# #.# ### ..# ..#", "5": "### #.. ### ..# ###",
    "6": "### #.. ### #.# ###", "7": "### ..# ..# .#. .#.", "8": "### #.# ### #.# ###",
    "9": "### #.# ### ..# ###", ":": ". # . # .", " ": ".. .. .. .. ..",
    "H": "#.# #.# ### #.# #.#", "A": ".#. #.# ### #.# #.#", "P": "### #.# ### #.. #..",
    "Y": "#.# #.# .#. .#. .#.", "N": "#..# ##.# #.## #..# #..#", "E": "### #.. ##. #.. ###",
    "W": "#...# #...# #.#.# ##.## #...#", "R": "##. #.# ##. #.# #.#",
}


def text_mask(text):
    rows = [".".join(FONT[c].split()[r] for c in text) for r in range(5)]
    return np.array([[c == "#" for c in row] for row in rows])


def tower_half_width(h):
    """h: 바닥 0 → 꼭대기 1. 위로 갈수록 완만하게 좁아진다."""
    return 1.6 + 4.6 * (1 - h ** 1.6)


def blur(a, passes=2):
    for _ in range(passes):
        for axis in (0, 1):
            pad = [(0, 0)] * 3
            pad[axis] = (3, 2)
            c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
            n = c.shape[axis]
            hi = np.take(c, range(5, n), axis=axis)
            lo = np.take(c, range(0, n - 5), axis=axis)
            a = (hi - lo) / 5
    return a


class Show:
    def __init__(self, cols, rows, year):
        self.year = year
        self.t = None
        # 입자: x y vx vy drag gravity age life r g b long glyph delay
        self.p = np.zeros((0, 14), np.float32)
        self.cues = []
        self.resize(cols, rows)

    # ---------- 배경 ----------
    def resize(self, cols, rows):
        self.W, self.H = W, H = cols, rows * 2
        self.u = u = H / 100
        self.hz = hz = int(H * HORIZON)
        self.cx = W / 2
        self.half = W / u / 2  # 화면 가로 절반(단위)
        self.trail = [np.zeros((H * 2, W * 2, 3), np.float32) for _ in range(2)]  # 점자 해상도
        self.smoke = np.zeros((math.ceil(H / 4), math.ceil(W / 4), 3), np.float32)
        rng = np.random.default_rng(2027)

        f = (np.arange(H) / hz).clip(0, 1)[:, None, None] ** 2
        bg = np.array([.012, .016, .05]) * (1 - f) + np.array([.10, .07, .14]) * f
        bg = np.repeat(bg, W, axis=1).astype(np.float32)
        stars = rng.random((H, W)) < .004
        stars[int(hz * .8):] = False
        bg[stars] += rng.random((stars.sum(), 1)) * .45
        self.bld = np.zeros((H, W), bool)

        def building(x0, w, h, tone, lit):
            a, b = max(0, int(x0)), min(W, int(x0 + w))
            top = int(hz - h)
            if b <= a:
                return
            bg[top:hz, a:b] = tone
            self.bld[top:hz, a:b] = True
            win = rng.random((hz - top, b - a)) < lit
            win[::2] = False
            win[:, ::3] = False
            bg[top:hz, a:b][win] = np.array([.62, .47, .25]) * rng.uniform(.4, 1, (win.sum(), 1))

        for lo, hi, tone, lit in ((7, 17, (.04, .04, .075), .25), (3, 10, (.025, .025, .045), .4)):
            x = 0.0
            while x < W:
                w = rng.uniform(4, 9) * u
                near = abs(x + w / 2 - self.cx) < 16 * u
                building(x, w, rng.uniform(lo, hi) * u * (.5 if near else 1), tone, lit)
                x += w + rng.uniform(0, 2) * u
        # 롯데월드몰(오른쪽), 롯데호텔(왼쪽)
        building(self.cx + 11 * u, 21 * u, 7 * u, (.05, .05, .10), .55)
        building(self.cx - 27 * u, 7 * u, 14 * u, (.07, .065, .09), .6)
        # 매직아일랜드 성
        for dx, h in ((-17, 6), (-14.5, 9), (-12, 7), (-9.5, 5)):
            for i in range(int(h * u)):
                s = max(.5, min(1.1, (h * u - i) / (3 * u)) * u)
                a, b = int(self.cx + dx * u - s), int(self.cx + dx * u + s) + 1
                bg[hz - 1 - i, max(0, a):b] = (.16, .11, .17)
        # 석촌호수 산책로 조명
        bg[hz - 1] = np.where(rng.random((W, 1)) < .6, [.75, .5, .18], [.2, .12, .05])
        self.bg = bg

        # 타워
        yy, xx = np.mgrid[0:H, 0:W]
        h = (BASE - (yy + .5) / u) / (BASE - TOP)
        off = np.abs(xx + .5 - self.cx) / u
        inside = (h >= 0) & (h <= 1) & (off < np.maximum(tower_half_width(h.clip(0, 1)), .75 / u))
        inside &= ~((h > .91) & (off < .55))  # 꼭대기의 갈라진 틈
        self.ty, self.tx = np.nonzero(inside)
        self.th = h[inside]
        edge = off[inside] / tower_half_width(self.th)
        self.tshade = 1 - .55 * edge
        self.tbeam = off[inside] < max(.35, .6 / u)
        self.twin = rng.random(len(self.th)) * np.where(self.ty % 2, 1, .55)
        bg[inside] = 0
        self.bld[inside] = False

    # ---------- 불꽃 ----------
    def spawn(self, n, x, y, vx, vy, drag, grav, life, color, long=0, glyph=0, delay=0):
        q = np.empty((n, 14), np.float32)
        for i, v in enumerate((x, y, vx, vy, drag, grav, 0, life)):
            q[:, i] = v
        q[:, 8:11] = color
        q[:, 11], q[:, 12], q[:, 13] = long, glyph, delay
        self.p = np.concatenate([self.p, q])[-7000:]

    def burst(self, x, y, r, color, dense=1.0, kind="peony"):
        # 줄기 사이로 밤하늘이 보이도록 줄기 수를 화면상 둘레에 맞춘다
        n = max(16, int(r * self.u * 2 * dense))
        a = (np.arange(n) + np.random.uniform(-.25, .25, n)) * 2 * np.pi / n
        z = np.random.uniform(-.75, .75, n)  # 가운데를 비워 줄기가 뭉치지 않게
        s = np.sqrt(1 - z * z) if kind != "ring" else np.ones(n)
        s = s * np.random.normal(1, .05, n)
        k, long = 1.9, kind == "willow"
        squash = .4 if kind == "ring" else 1
        # 중심에서는 4줄기 중 1줄기만 보이고, 바깥으로 갈수록 나머지가 나타난다
        start = np.array([.06, .55, .32, .55])[np.arange(n) % 4]
        self.spawn(n, x, y, np.cos(a) * s * r * k, np.sin(a) * s * r * k * squash,
                   k, 7 if long else 4, np.random.uniform(.7, 1, n) * (3.4 if long else 2.1),
                   color, long, np.random.random(n) < .6, -np.log(1 - start) / k)
        if kind == "pistil":
            self.burst(x, y, r * .4, random.choice(COLORS))

    def shell(self, x, y, *args, **kw):
        """호수 뒤에서 쏘아 올려 1.2초 뒤 정점에서 터진다."""
        rise, d = 1.2, BASE - y
        self.spawn(1, x, BASE, 0, -2 * d / rise, 0, 2 * d / rise ** 2, rise, GOLD)
        self.cue(self.t + rise, self.burst, x, y, *args, **kw)

    def side(self, h, color, power=1.0):
        """타워 옆면에서 양쪽으로 쏟아지는 불꽃."""
        n = 3
        w, y = tower_half_width(h), BASE - h * (BASE - TOP)
        for d in (-1, 1):
            reach = np.random.uniform(11, 17, n) * power
            self.spawn(n, self.xc() + d * w, y + np.random.uniform(-.3, .3, n), d * reach * 1.7,
                       np.random.uniform(-14, -11, n), 1.5, 15, np.random.uniform(1.1, 1.6, n),
                       color, 0, np.random.random(n) < .3)

    def crown(self, color, r=21, dense=1.2):
        self.burst(self.xc(), TOP, r, color, dense)
        self.burst(self.xc(), TOP, r * .5, WHITE, .7)

    def xc(self):
        return self.half

    def cue(self, at, fn, *args, **kw):
        self.cues.append((at, fn, args, kw))

    def program(self, t0, opening):
        """t0부터 END초 분량의 연출표를 만든다."""
        rnd, cue = random.uniform, self.cue
        levels = [.12 + .8 * i / 13 for i in range(14)]
        if opening:
            cue(t0, self.crown, WHITE, 16)
        for i, h in enumerate(levels):                       # 바닥→꼭대기 점화
            cue(t0 + .3 + i * .16, self.side, h, WHITE)
        cue(t0 + 2.7, self.crown, PINK, 24, 1.5)
        t = 4.0
        while t < FINALE:                                    # 측면 파도
            c = random.choice([WHITE, GOLD, CYAN, PINK, BLUE])
            order = random.choice([levels, levels[::-1], None])
            for i, h in enumerate(order or levels):
                cue(t0 + t + (i * .09 if order else 0), self.side, h, c)
            t += rnd(2.2, 3.4)
        t = 7.0
        while t < FINALE:                                    # 꼭대기 불꽃
            cue(t0 + t, self.crown, random.choice([PINK, RED, VIOLET, GOLD, BLUE]), rnd(17, 24))
            t += rnd(1.8, 3)
        t = 15.0
        while t < FINALE:                                    # 하늘 불꽃
            self.sky(t0 + t, rnd(9, 17))
            t += rnd(.7, 1.5)
        t = float(FINALE)
        while t < END - 4:                                   # 피날레
            cue(t0 + t, self.side, random.choice(levels), random.choice([WHITE, GOLD]), 1.25)
            if random.random() < .25:
                self.sky(t0 + t, rnd(12, 20))
            t += .1
        for i in range(5):
            cue(t0 + FINALE + i * 1.7, self.crown, random.choice(COLORS), 25, 1.5)
        cue(t0 + FINALE + 8.5, self.burst, self.xc(), TOP - 2, 44, GOLD, 1.4, kind="willow")
        cue(t0 + END, self.program, t0 + END, False)

    def sky(self, at, r):
        spread = max(18, min(self.half - 6, 75))
        x = self.xc() + random.choice([-1, 1]) * random.uniform(16, spread)
        kind = random.choice(["peony", "peony", "pistil", "ring", "willow"])
        color = GOLD if kind == "willow" else random.choice(COLORS)
        self.cue(at, self.shell, x, random.uniform(12, 42), r, color, kind=kind)

    # ---------- 시뮬레이션 ----------
    def step(self, t):
        if self.t is None:
            self.program(max(0, math.floor(t)), True)
        d = min(.1, max(.001, t - (self.t if self.t is not None else t - .04)))
        self.t = t
        due = [c for c in self.cues if c[0] <= t]
        self.cues = [c for c in self.cues if c[0] > t]
        for at, fn, args, kw in due:
            if t - at < 1 or fn == self.program:  # 잠자기 등으로 밀린 불꽃은 버린다
                fn(*args, **kw)

        p, u = self.p, self.u
        x0, y0 = p[:, 0].copy(), p[:, 1].copy()
        p[:, 2:4] *= np.exp(-p[:, 4:5] * d)
        p[:, 3] += p[:, 5] * d
        p[:, 0] += p[:, 2] * d
        p[:, 1] += p[:, 3] * d
        p[:, 6] += d
        age = p[:, 6] / p[:, 7]
        fade = np.clip(2.2 * (1 - age), 0, 1)
        fade *= np.where(age > .55, np.random.uniform(.35, 1.2, len(p)), 1)
        hot = np.clip(1 - age * 3, 0, 1)[:, None] * .6
        col = (p[:, 8:11] * (1 - hot) + hot) * fade[:, None] * 1.5
        for i, tau in enumerate((.3, .8)):
            buf = self.trail[i]
            buf *= math.exp(-d / tau)
            m = (p[:, 11] == i) & (p[:, 6] >= p[:, 13])
            if not m.any():
                continue
            move = max(np.abs(p[m, 0] - x0[m]).max(), np.abs(p[m, 1] - y0[m]).max()) * u * 2
            for s in np.linspace(1, 0, min(16, int(move) + 1), endpoint=False):
                px = ((x0[m] + (p[m, 0] - x0[m]) * s) * u * 2).astype(int)
                py = ((y0[m] + (p[m, 1] - y0[m]) * s) * u * 2).astype(int)
                ok = (px >= 0) & (px < self.W * 2) & (py >= 0) & (py < self.hz // 2 * 4)
                np.maximum.at(buf, (py[ok], px[ok]), col[m][ok])
        g = (p[:, 12] > 0) & (age > .35) & (fade > .3)
        gx, gy = (p[g, 0] * u).astype(int), (p[g, 1] * u).astype(int)
        ok = (gx >= 0) & (gx < self.W) & (gy >= 0) & (gy < self.hz - 2)
        self.glyphs = (gy[ok] // 2, gx[ok], np.clip(col[g][ok] * .7 + .3, 0, 1),
                       (p[g, 7][ok] * 9973).astype(int) % len(SPARKS))
        self.p = p[age < 1]

    # ---------- 그리기 ----------
    def draw_text(self, img, text, cy, max_w, max_h, color):
        m = text_mask(text)
        k = max(1, int(min(max_w / m.shape[1], max_h / 5)))
        m = np.kron(m, np.ones((k, k), bool))
        y, x = int(cy - m.shape[0] / 2), int(self.cx - m.shape[1] / 2)
        if y < 0 or x < 0 or y + m.shape[0] > self.H or x + m.shape[1] > self.W:
            return
        if y >= self.hz:  # 호수 반사광 위에서도 글씨가 읽히게
            img[max(0, y - k):y + m.shape[0] + k, max(0, x - 2 * k):x + m.shape[1] + 2 * k] *= .3
        img[y:y + m.shape[0], x:x + m.shape[1]][m] = color

    def tower(self):
        t, h = self.t, self.th
        win = np.where(self.twin > .8, .5, .1)[:, None] * np.array([1, .8, .5])
        if t < 0:  # 카운트다운: 아래에서부터 빛이 차오른다
            lit = (h < (t + 10) / 10).astype(float) * (t > -10)
            glow = np.array([.25, .45, 1.])
        else:
            lit = .72 + .28 * np.sin(h * 9 - t * 4)
            a = .5 + .5 * math.sin(t * .35)
            glow = np.array([.12, .3, 1.]) * a + np.array([.55, .15, .9]) * (1 - a)
        c = np.array([.05, .06, .12]) + win * .6
        c = c + glow * (lit * (.35 + .65 * self.twin))[:, None] * .8
        c = c * self.tshade[:, None]
        c[self.tbeam] += np.array([.6, .65, .75]) * lit[self.tbeam][:, None]
        return c

    def braille(self, fine):
        """불꽃 줄기를 점자 문자로: (행, 열, 색, 점 비트)"""
        cell = fine.reshape(self.H // 2, 4, self.W, 2, 3).transpose(0, 2, 1, 3, 4)
        lum = cell.max(-1)
        peak = lum.max((2, 3))
        ys, xs = np.nonzero(peak > .1)
        on = lum[ys, xs] > np.maximum(.08, peak[ys, xs] * .4)[:, None, None]
        color = cell[ys, xs].max((1, 2))
        return ys, xs, 255 * (1 - np.exp(-2.4 * color)), (on * DOTS).sum((1, 2))

    def render(self):
        t, H, W, hz = self.t, self.H, self.W, self.hz
        fine = np.maximum(*self.trail)
        sub = fine.reshape(H, 2, W, 2, 3)
        light = sub.mean((1, 3))  # 번짐 계산용
        self.dots = self.braille(fine)
        # 빛 번짐은 1/4 해상도에서 계산한 뒤 부드럽게 확대
        ph, pw = -H % 4, -W % 4
        small = np.pad(light, ((0, ph), (0, pw), (0, 0))).reshape(
            (H + ph) // 4, 4, (W + pw) // 4, 4, 3).mean((1, 3))
        glow = blur(small)
        self.smoke = self.smoke * .965 + glow * .035
        self.smoke = self.smoke * .95 + np.roll(self.smoke, 1, axis=1) * .05
        low = glow * 1.2 + self.smoke * .8
        up = np.repeat(np.repeat(low, 4, 0), 4, 1)
        up = blur(up, 2)[:H, :W]

        img = self.bg.copy()
        ambient = light[:hz].mean((0, 1))
        img[self.bld] += ambient
        img[self.ty, self.tx] = self.tower() + ambient * .8
        img += up
        lit = img + sub.max((1, 3))  # 호수에 비칠 장면
        if t < 0:
            if t >= -10:
                pulse = .45 + .55 * (-t % 1)
                self.draw_text(img, str(math.ceil(-t)), H * .13, W * .5, H * .17,
                               np.array([1.6, 1.3, .8]) * pulse)
            else:
                s = math.ceil(-t)
                self.draw_text(img, f"{s // 3600:02}:{s // 60 % 60:02}:{s % 60:02}",
                               H * .13, W * .5, H * .1, (.75, .7, .6))

        # 호수: 위 장면을 세로로 압축해 뒤집고 물결로 흔든다
        n = H - hz
        k = np.arange(n)
        ratio = hz / n * .95
        src = np.stack([lit[(hz - 1 - k * ratio - j * ratio / 4).astype(int).clip(0)]
                        for j in range(4)]).mean(0)
        wob = np.sin(k * 1.9 + t * 2.6) * (.4 + k * .09)
        xs = (np.arange(W)[None] + np.round(wob)[:, None].astype(int)).clip(0, W - 1)
        src = np.take_along_axis(src, xs[..., None], axis=1)
        ripple = .6 + .4 * np.sin(np.arange(W)[None] * .55 + k[:, None] * 2.3 + t * 1.7)
        img[hz:] = src * (ripple * .75)[..., None] + np.array([.012, .02, .045])
        if 1 < t < 11 or t > FINALE:
            tw = .85 + .15 * math.sin(t * 5)
            self.draw_text(img, f"HAPPY NEW YEAR {self.year}", hz + n / 2, W * .92, n * .75,
                           np.array([2.2, 1.7, .9]) * tw)
        out = (255 * (1 - np.exp(-1.35 * np.maximum(img, 0)))).astype(np.int32)
        ys, xs, c, bits = self.dots  # 배경보다 어두워진 꼬리는 지운다
        keep = c.max(1) > np.maximum(out[ys * 2, xs], out[ys * 2 + 1, xs]).max(1) + 15
        self.dots = ys[keep], xs[keep], c[keep], bits[keep]
        return out


class Encoder:
    """바뀐 칸만 ANSI 문자열로 만든다."""

    def __init__(self):
        self.prev = None

    def frame(self, img, glyphs, dots):
        top, bot = img[0::2].copy(), img[1::2].copy()
        ch = np.full(top.shape[:2], -1)
        dy, dx, dc, bits = dots
        mid = (top[dy, dx] + bot[dy, dx]) // 2
        top[dy, dx], bot[dy, dx], ch[dy, dx] = np.maximum(dc.astype(int), mid), mid, 0x2800 + bits
        gy, gx, gc, gi = glyphs
        mid = (img[gy * 2, gx] + img[gy * 2 + 1, gx]) // 2
        top[gy, gx], bot[gy, gx], ch[gy, gx] = (gc * 255).astype(int), mid, gi
        cur = np.concatenate([top, bot, ch[..., None] * 100], axis=2)
        if self.prev is None or self.prev.shape != cur.shape:
            self.prev = np.full_like(cur, -999)
        changed = (np.abs(cur - self.prev) > 4).any(axis=2)
        self.prev[changed] = cur[changed]
        ys, xs = np.nonzero(changed)
        out, last, fg, bg = ["\x1b[?2026h"], None, None, None
        for y, x, (r, g, b, r2, g2, b2, c) in zip(ys.tolist(), xs.tolist(), cur[changed].tolist()):
            if last != (y, x):
                out.append(f"\x1b[{y + 1};{x + 1}H")
            if fg != (r, g, b):
                fg = (r, g, b)
                out.append(f"\x1b[38;2;{r};{g};{b}m")
            if bg != (r2, g2, b2):
                bg = (r2, g2, b2)
                out.append(f"\x1b[48;2;{r2};{g2};{b2}m")
            out.append("▀" if c < 0 else SPARKS[c // 100] if c < 0x2800 * 100 else chr(c // 100))
            last = (y, x + 1)
        out.append("\x1b[?2026l")
        return "".join(out)


def main():
    ap = argparse.ArgumentParser(description="롯데월드타워 새해 불꽃놀이 (종료: q)")
    ap.add_argument("--midnight", action="store_true", help="실제 새해 0시에 맞춰 시작")
    args = ap.parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.exit("터미널에서 직접 실행해 주세요.")

    now = dt.datetime.now()
    if args.midnight:
        year = now.year + 1
        start = dt.datetime(year, 1, 1).timestamp()
        clock = time.time
        if sys.platform == "darwin":  # 기다리는 동안 화면이 꺼지지 않게
            subprocess.Popen(["caffeinate", "-d", "-w", str(os.getpid())])
    else:
        year = now.year + (now.month >= 7)
        clock = time.monotonic
        start = clock() + 10

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())
    show = size = None
    try:
        tty.setcbreak(fd)
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[?7l")
        while True:
            began = time.monotonic()
            now_size = os.get_terminal_size()
            if now_size != size:
                size = now_size
                sys.stdout.write("\x1b[0m\x1b[2J")
                enc = Encoder()
                small = size.columns < 60 or size.lines < 20
                if small:
                    sys.stdout.write("\x1b[H창을 60x20 이상으로 키워 주세요 (q: 종료)")
                elif show:
                    show.resize(*size)
                else:
                    show = Show(*size, year)
            if not small:
                show.step(clock() - start)
                sys.stdout.write(enc.frame(show.render(), show.glyphs, show.dots))
            sys.stdout.flush()
            wait = max(0, 1 / FPS - (time.monotonic() - began))
            if select.select([fd], [], [], wait)[0] and os.read(fd, 32) in (b"q", b"Q", b"\x1b", b""):
                break
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sys.stdout.write("\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
