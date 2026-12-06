#!/usr/bin/env python3
"""pascal's monitor (the GTX 1660 SUPER's HDMI): a screensaver more than a HUD.

A Pascal's triangle, C(n, k) mod m, drawn as yellow pixels straight onto
/dev/fb0. Every CYCLE seconds a wipe rebuilds it for the next modulus; pulses
run down the rows, faster and more often while the GPUs are working. A quiet
left column names the box, spells out one row of the triangle, and lists the
three GPUs. State is a word plus a shape (dot IDLE, play WORKING, triangle
NO DATA), never colour alone. Yellow, to match Pantheon's rack monitor.

Runs on tty1 from pascal-splash.sh; any key hands off to the real login.

  --png FILE   render one frame to a PNG and exit (preview without the monitor)
  --bench      time the frames and exit
"""
import fcntl
import math
import mmap
import os
import random
import select
import subprocess
import sys
import termios
import threading
import time
import tty
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1920, 1080
FPS = 15
TICK = 2.0            # seconds between data refreshes (GPUs, clock, focus row)
CYCLE = 40.0          # seconds per modulus
MODS = [2, 3, 5, 7, 4, 6, 9]

BG = (7, 5, 0)
Y = (255, 224, 0)     # values
Y2 = (184, 154, 0)    # labels
Y3 = (96, 80, 0)      # frames, rules
Y4 = (38, 31, 0)      # unlit cells
HOT = (255, 250, 210)

FD = "/usr/share/fonts/truetype/"
_fonts = {}


def F(name, size):
    key = (name, size)
    if key not in _fonts:
        path = {
            "title": "ibm-plex/IBMPlexSansCondensed-BoldItalic.ttf",
            "label": "ibm-plex/IBMPlexSansCondensed-MediumItalic.ttf",
            "mono": "jetbrains-mono/JetBrainsMono-Medium.ttf",
            "monob": "jetbrains-mono/JetBrainsMono-Bold.ttf",
            "monoi": "jetbrains-mono/JetBrainsMono-SemiBoldItalic.ttf",
            "clock": "jetbrains-mono/JetBrainsMono-ExtraBoldItalic.ttf",
        }[name]
        _fonts[key] = ImageFont.truetype(FD + path, size)
    return _fonts[key]


def read(path, default=""):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return default


# ------------------------------------------------------------ the triangle --

N = 64                # rows
CWID, RH = 14, 13     # cell pitch: width, row height (px)
GAP = 2
TX, TY = 900, 120     # triangle's top-left on screen
TW, TH = N * CWID, N * RH

# intensity (0..1.6) -> BGRA, through the yellow ramp
_stops = [(0.0, BG), (0.08, Y4), (0.4, Y3), (0.7, Y2), (1.0, Y), (1.6, HOT)]
LUT = np.zeros((256, 4), np.uint8)
for i in range(256):
    x = i / 255 * 1.6
    for (p0, c0), (p1, c1) in zip(_stops, _stops[1:]):
        if p0 <= x <= p1:
            t = (x - p0) / (p1 - p0)
            r, g, b = (round(a + (bb - a) * t) for a, bb in zip(c0, c1))
            LUT[i] = (b, g, r, 0)
            break


def residues(m):
    """C(n, k) mod m for every cell, flat in row order (row n has n+1 cells)."""
    rows, out = [[1]], [1]
    for n in range(1, N):
        prev = rows[-1]
        row = [1] + [(prev[k - 1] + prev[k]) % m for k in range(1, n)] + [1]
        rows.append(row)
        out.extend(v % m for v in row)
    return np.array(out, np.float32)


CELL_ROW = np.array([n for n in range(N) for _ in range(n + 1)], np.float32)
NCELLS = len(CELL_ROW)


def cell_maps():
    """Pixel -> cell id over the triangle box (NCELLS = background)."""
    sharp = np.full((TH, TW), NCELLS, np.int32)
    cid = 0
    for n in range(N):
        y0 = n * RH
        for k in range(n + 1):
            x0 = (N - 1 - n) * CWID // 2 + k * CWID
            sharp[y0:y0 + RH - GAP, x0:x0 + CWID - GAP] = cid
            cid += 1
    return sharp


def level(m):
    """Lit level per cell for modulus m: 0 for zero, brighter for bigger residues."""
    r = residues(m)
    lv = np.where(r > 0, 0.45 + 0.55 * r / max(m - 1, 1), 0.0)
    return lv.astype(np.float32)


class Triangle:
    def __init__(self):
        self.sharp = cell_maps()
        self.levels = {m: level(m) for m in MODS}
        self.pulses = []           # (row position, speed)
        self.focus = 0
        self.load = 0.0            # 0..1, from the P100s
        self.last = time.time()
        self.spawn_acc = 0.0

    def mods_at(self, now):
        i = int(now // CYCLE)
        return MODS[(i - 1) % len(MODS)], MODS[i % len(MODS)], (now % CYCLE)

    def step(self, now):
        dt = min(now - self.last, 0.5)
        self.last = now
        rate = 0.35 + 3.5 * self.load        # pulses per second
        self.spawn_acc += rate * dt
        while self.spawn_acc >= 1:
            self.spawn_acc -= 1
            self.pulses.append([-2.0, 9 + 14 * self.load + random.uniform(-2, 2)])
        for p in self.pulses:
            p[0] += p[1] * dt
        self.pulses = [p for p in self.pulses if p[0] < N + 4]

    def intensity(self, now):
        old, new, into = self.mods_at(now)
        front = into * 18 - 3                     # the wipe sweeps ~18 rows/s
        lv = np.where(CELL_ROW < front, self.levels[new], self.levels[old])
        lit = lv > 0
        breathe = 0.86 + 0.14 * math.sin(now * 0.6)
        val = np.where(lit, lv * breathe, 0.07)
        # wipe front: a bright band where the new modulus is being written
        band = np.exp(-((CELL_ROW - front) / 1.6) ** 2)
        val = val + band * np.where(lit, 0.75, 0.25)
        for pos, _ in self.pulses:
            g = np.exp(-((CELL_ROW - pos) / 1.3) ** 2)
            val = val + g * np.where(lit, 0.5, 0.08)
        val = val + (CELL_ROW == self.focus) * np.where(lit, 0.18, 0.1)
        if self.load > 0.05:
            sparkle = (np.random.random(NCELLS) < 0.012 * self.load) & lit
            val = val + sparkle * 0.6
        return np.clip(val, 0, 1.6), new

    def frame(self, now):
        val, m = self.intensity(now)
        v = np.append(val, 0.0).astype(np.float32)
        img = v[self.sharp]
        # cheap glow: quarter-res box blur, upscaled
        s = img[: TH // 4 * 4, : TW // 4 * 4].reshape(TH // 4, 4, TW // 4, 4).mean((1, 3))
        for _ in range(2):
            p = np.pad(s, 1)
            s = (p[1:-1, 1:-1] + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 5
        glow = np.repeat(np.repeat(s, 4, 0), 4, 1)
        img[: glow.shape[0], : glow.shape[1]] += 0.35 * glow
        idx = np.clip(img * (255 / 1.6), 0, 255).astype(np.uint8)
        return LUT[idx], m


# ------------------------------------------------------------- the GPUs --

def unit_of(pid):
    for line in read(f"/proc/{pid}/cgroup").splitlines():
        part = line.rsplit("/", 1)[-1]
        if part.endswith(".service"):
            return part[: -len(".service")]
    return os.path.basename(read(f"/proc/{pid}/comm").strip() or "?")


def short_name(name):
    for key, short in (("P100", "P100"), ("1660 SUPER", "1660 SUPER"), ("V100", "V100")):
        if key in name:
            return short
    return name.replace("NVIDIA ", "").replace("GeForce ", "")


class GPUs:
    def __init__(self):
        self.rows = None           # None = no data yet; [] = nvidia-smi failed
        self.lock = threading.Lock()

    def poll(self):
        try:
            q = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,uuid,name,temperature.gpu,power.draw,"
                 "utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=8).stdout
            a = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=8).stdout
        except (OSError, subprocess.SubprocessError):
            with self.lock:
                self.rows = []
            return
        apps = {}
        for line in a.strip().splitlines():
            uuid, pid = (x.strip() for x in line.split(","))
            apps.setdefault(uuid, []).append(unit_of(pid))
        rows = []
        for line in q.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) < 8:
                continue

            def num(s):
                try:
                    return float(s)
                except ValueError:
                    return None
            rows.append({
                "index": int(f[0]), "name": short_name(f[2]), "temp": num(f[3]),
                "power": num(f[4]), "util": num(f[5]), "mem": num(f[6]), "memtot": num(f[7]),
                "units": sorted(set(apps.get(f[1], []))),
            })
        with self.lock:
            self.rows = rows

    def run(self):
        while True:
            self.poll()
            time.sleep(TICK)

    def get(self):
        with self.lock:
            return self.rows

    def load(self):
        """Busiest P100's utilisation, 0..1 (what drives the pulses)."""
        rows = self.get() or []
        u = [r["util"] or 0 for r in rows if r["name"] == "P100"]
        return max(u) / 100 if u else 0.0


# ------------------------------------------------------------ the left side --

LW = 860              # left column width


def binoms(n):
    row = [1]
    for k in range(n):
        row.append(row[-1] * (n - k) // (k + 1))
    return row


def fit(draw, text, font, width):
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + " …", font=font) > width:
        text = text[:-1]
    return text.rstrip() + " …"


def title_layer():
    """PASCAL, big and italic with a soft glow; drawn once."""
    img = Image.new("RGB", (LW, 300), BG)
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).text((70, 40), "PASCAL", font=F("title", 210), fill=255)
    glow = mask.filter(ImageFilter.GaussianBlur(18)).point(lambda v: v * 0.55)
    img.paste(Image.new("RGB", img.size, Y3), (0, 0), glow)
    img.paste(Image.new("RGB", img.size, Y), (0, 0), mask)
    return img


def uptime():
    sec = float(read("/proc/uptime", "0").split()[0])
    d, h = int(sec // 86400), int(sec % 86400 // 3600)
    return f"{d}d {h}h" if d else f"{h}h {int(sec % 3600 // 60)}m"


def left_panel(title, gpus, focus, m):
    img = Image.new("RGB", (LW, H), BG)
    img.paste(title, (0, 60))
    d = ImageDraw.Draw(img)
    x = 84

    d.text((x + 8, 340), "P100 x2  ·  GTX 1660 SUPER  ·  i7-5930K", font=F("label", 30), fill=Y2)
    d.line([(x, 398), (LW - 40, 398)], fill=Y3, width=2)

    # one row of the triangle, written out
    d.text((x, 424), f"ROW {focus}", font=F("monob", 30), fill=Y)
    d.text((x + 150, 428), f"C({focus}, k)", font=F("monoi", 26), fill=Y2)
    nums = " ".join(map(str, binoms(focus)))
    d.text((x, 474), fit(d, nums, F("mono", 22), LW - x - 50), font=F("mono", 22), fill=Y2)
    res = " ".join(str(v % m) for v in binoms(focus))
    d.text((x, 510), fit(d, f"mod {m}  →  {res}", F("mono", 22), LW - x - 50),
           font=F("mono", 22), fill=Y)

    # the GPUs
    d.line([(x, 572), (LW - 40, 572)], fill=Y3, width=2)
    y = 596
    rows = gpus.get()
    if not rows:
        word = "▲ NO DATA" if rows == [] else "·  ...."
        d.text((x, y), f"GPUS   {word}", font=F("monob", 26), fill=Y)
    else:
        for r in sorted(rows, key=lambda r: r["index"]):
            util = r["util"] or 0
            working = util >= 20
            d.text((x, y), f"{r['index']}", font=F("monob", 28), fill=Y3)
            d.text((x + 34, y), r["name"], font=F("title", 34), fill=Y)
            state = "▶ WORKING" if working else "● IDLE"
            d.text((x + 260, y + 4), state, font=F("monob", 24), fill=Y if working else Y2)
            facts = []
            if r["temp"] is not None:
                facts.append(f"{r['temp']:.0f}°C")
            if r["power"] is not None:
                facts.append(f"{r['power']:.0f} W")
            facts.append(f"{util:.0f}%")
            d.text((x + 470, y + 6), "   ".join(facts), font=F("mono", 22), fill=Y2)
            # utilisation bar: filled segments plus the number above, so it reads without colour
            segs, sx = 40, x + 34
            lit = round(util / 100 * segs)
            for i in range(segs):
                d.rectangle([sx + i * 17, y + 48, sx + i * 17 + 12, y + 56],
                            fill=Y if i < lit else Y4)
            units = ", ".join(r["units"]) or "nothing loaded"
            d.text((sx, y + 66), fit(d, units, F("monoi", 20), LW - sx - 50),
                   font=F("monoi", 20), fill=Y2)
            y += 120

    # clock
    now = datetime.now()
    d.line([(x, 960), (LW - 40, 960)], fill=Y3, width=2)
    d.text((x, 978), now.strftime("%-I:%M %p"), font=F("clock", 52), fill=Y)
    d.text((x + 300, 990), now.strftime("%a %b %-d").upper(), font=F("label", 30), fill=Y2)
    d.text((x + 520, 994), f"up {uptime()}", font=F("mono", 24), fill=Y3)
    return img


class Panel:
    """Redraws the left column off the animation thread (it takes ~100 ms)."""

    def __init__(self, tri, gpus, title):
        self.tri, self.gpus, self.title = tri, gpus, title
        self.ready = None
        self.lock = threading.Lock()

    def run(self):
        while True:
            now = time.time()
            self.tri.load = self.gpus.load()
            self.tri.focus = int(now // TICK) % N
            img = to_bgra(left_panel(self.title, self.gpus, self.tri.focus, self.tri.mods_at(now)[1]))
            with self.lock:
                self.ready = img
            time.sleep(max(0.1, TICK - (time.time() - now)))

    def take(self):
        with self.lock:
            img, self.ready = self.ready, None
            return img


def to_bgra(img):
    a = np.asarray(img, np.uint8)
    out = np.zeros(a.shape[:2] + (4,), np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = a[..., 2], a[..., 1], a[..., 0]
    return out


# ------------------------------------------------------------ framebuffer --

KDSETMODE, KD_TEXT, KD_GRAPHICS = 0x4B3A, 0, 1


class FB:
    def __init__(self):
        self.fd = os.open("/dev/fb0", os.O_RDWR)
        stride = int(read("/sys/class/graphics/fb0/stride", str(W * 4)))
        self.mm = mmap.mmap(self.fd, stride * H)
        self.px = np.frombuffer(self.mm, np.uint8).reshape(H, stride // 4, 4)

    def blit(self, arr, x, y):
        h, w = arr.shape[:2]
        x1, y1 = min(x + w, W), min(y + h, H)
        if x1 > x and y1 > y:
            self.px[y:y1, x:x1] = arr[:y1 - y, :x1 - x]

    def clear(self):
        self.px[:] = (BG[2], BG[1], BG[0], 0)


def active_vt():
    return read("/sys/class/tty/tty0/active").strip()


# small slow drift so nothing sits on the same pixels for hours
DRIFTS = [(0, 0), (4, 3), (8, 0), (4, 6), (0, 3), (7, 7)]


def main():
    tri = Triangle()
    gpus = GPUs()
    title = title_layer()

    if "--png" in sys.argv or "--bench" in sys.argv:
        gpus.poll()
        tri.load = gpus.load()
        at = float(sys.argv[sys.argv.index("--at") + 1]) if "--at" in sys.argv else time.time()
        tri.last = at - 1.5
        tri.spawn_acc = 3
        tri.step(at)
        tri.focus = int(at // TICK) % N
        t0 = time.time()
        tf, m = tri.frame(at)
        t1 = time.time()
        lp = to_bgra(left_panel(title, gpus, tri.focus, m))
        t2 = time.time()
        if "--bench" in sys.argv:
            n0 = time.time()
            for i in range(30):
                tri.frame(at + i / FPS)
            print(f"triangle frame {1000 * (time.time() - n0) / 30:.1f} ms, "
                  f"left panel {1000 * (t2 - t1):.0f} ms, first triangle {1000 * (t1 - t0):.0f} ms")
            return
        full = np.zeros((H, W, 4), np.uint8)
        full[:] = (BG[2], BG[1], BG[0], 0)
        full[:, :LW] = lp
        full[TY:TY + TH, TX:TX + TW] = tf
        Image.fromarray(full[..., [2, 1, 0]]).save(sys.argv[sys.argv.index("--png") + 1])
        return

    os.nice(10)
    panel = Panel(tri, gpus, title)
    threading.Thread(target=gpus.run, daemon=True).start()
    threading.Thread(target=panel.run, daemon=True).start()
    fb = FB()
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        fcntl.ioctl(fd, KDSETMODE, KD_GRAPHICS)
        shown, drift, last_panel = False, None, None
        while True:
            now = time.time()
            if active_vt() != "tty1":          # someone switched VTs: hands off the fb
                shown = False
                r, _, _ = select.select([fd], [], [], 0.5)
                if r:
                    os.read(fd, 64)
                    break
                continue
            dx, dy = DRIFTS[int(now // 600) % len(DRIFTS)]
            fresh = panel.take()
            if fresh is not None:
                last_panel = fresh
            if not shown or (dx, dy) != drift:
                fb.clear()
                drift, shown, fresh = (dx, dy), True, last_panel
            tri.step(now)
            tf, _ = tri.frame(now)
            fb.blit(tf, TX + dx, TY + dy)
            if fresh is not None:
                fb.blit(fresh, dx, dy)
            spent = time.time() - now
            r, _, _ = select.select([fd], [], [], max(0.0, 1 / FPS - spent))
            if r:
                os.read(fd, 64)
                break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            fcntl.ioctl(fd, KDSETMODE, KD_TEXT)
        except OSError:
            pass
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


if __name__ == "__main__":
    main()
