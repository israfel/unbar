#!/usr/bin/env python3
"""
unbar.py — 去除"隔着栏杆拍摄"留下的散焦暗线 / 暗条。

物理模型
--------
栏杆离镜头很近、严重散焦，不遮挡画面，只按位置衰减进光量（线性光域）：

    I(x, y, t) = A(x, y, t) · S(x, y, t),   log A = V(u) + Σ_i R_i(d_i, x)  ≤ 0

* 竖杆族 V(u)：竖杆在世界里竖直，仰拍/俯拍时在画面里汇聚到同一个竖直灭点。
  u 是"沿竖杆方向投影到参考行上的横坐标"，倾斜量 tilt(u) = a + b·(u/W − ½) 由数据自动搜索。
  左侧远处的竖杆细而密，右侧近处的宽而淡，V(u) 是非参数曲线，不假设形状和间距。
* 横杆 R_i：用户在任意一帧上用黄色大致描出横杆（hint 图），程序在附近自己找暗带的
  精确位置、宽度和深浅，并允许它们沿横杆方向渐变（越近越宽越淡）。
* 晃动：栏杆是一个整体，按时间窗估计它的平移（竖杆：dx 随 x 线性变化，可表示小旋转；
  横杆：dy），校正时增益图随之移动。

稳健估计
--------
* 时间中值得到"背景"，去掉走动的人；
* 只用"垂直于杆方向的 log 梯度"的加权中值：场景边缘的大梯度只在少数行出现被中值压掉，
  栏杆的缓变梯度沿杆方向处处一致；
* 权重 = 1 / 细纹理能量：树叶、瓷砖、文字等细纹理处不可信，平整的墙、路、天空最可信。

用法
----
    python unbar.py input.mp4 --preview                    # 只估计，输出诊断图
    python unbar.py input.mp4 --hints marked.png           # 带横杆标注（黄色）
    python unbar.py input.mp4 --strength 0.9               # 校正强度
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d, grey_closing

GAMMA = 2.2


# ================================================================ IO
def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,bit_rate:format=duration", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    num, den = map(int, s["r_frame_rate"].split("/"))
    br = s.get("bit_rate")
    return dict(w=int(s["width"]), h=int(s["height"]), fps=num / den,
                dur=float(j["format"]["duration"]), bitrate=int(br) if br and br.isdigit() else None)


def read_frames(path, w, h, fps=None, start=None, n=None):
    """生成 (时间戳, float32 RGB[0,1]) 帧。"""
    vf = f"scale={w}:{h}:flags=area,format=rgb48le"
    if fps:
        vf = f"fps={fps}," + vf
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", path, "-vf", vf]
    if n:
        cmd += ["-frames:v", str(n)]
    cmd += ["-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size, i = w * h * 6, 0
    try:
        while True:
            b = p.stdout.read(size)
            if len(b) < size:
                break
            t = (start or 0) + (i + 0.5) / fps if fps else None
            yield t, np.frombuffer(b, np.uint16).reshape(h, w, 3).astype(np.float32) / 65535
            i += 1
    finally:
        p.stdout.close(); p.wait()


def log_lum(f):
    lum = f.mean(2)
    L = np.log(np.clip(lum, 1e-4, 1) ** GAMMA).astype(np.float32)
    valid = (f.max(2) < 0.98) & (lum > 0.03)
    return L, valid


# ================================================================ 统计工具
def weighted_median(G, w, axis):
    """沿 axis 的加权中值；权重全 0 处返回 0。"""
    if axis == 1:
        return weighted_median(G.T, w.T, 0)
    idx = np.argsort(G, axis=0)
    Gs = np.take_along_axis(G, idx, 0)
    cw = np.cumsum(np.take_along_axis(w, idx, 0), 0)
    tot = cw[-1]
    k = np.argmax(cw >= tot[None] / 2, axis=0)
    out = Gs[k, np.arange(G.shape[1])]
    out[tot <= 0] = 0
    return out


def texture_weight(L, valid):
    hp = L - cv2.GaussianBlur(L, (0, 0), 1.5)
    T = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 6))
    return (valid / (T ** 2 + 0.01 ** 2)).astype(np.float32)


def upper_envelope(p, size):
    size = max(int(size) | 1, 3)
    env = grey_closing(p, size=size, mode="nearest")
    env = gaussian_filter1d(env, size / 6, mode="nearest")
    return np.maximum(env, p)


# ================================================================ 竖杆族
class VerticalFamily:
    """x = u + (y − yref)·(a + b·(u/W − ½))"""

    def __init__(self, W, H, a=0.0, b=0.0):
        self.W, self.H, self.a, self.b = W, H, a, b
        self.yref = H / 2

    def sample_maps(self, scale=1.0):
        W, H = int(self.W * scale), int(self.H * scale)
        u = np.arange(W, dtype=np.float32)[None, :] / scale
        y = np.arange(H, dtype=np.float32)[:, None] / scale
        x = u + (y - self.yref) * (self.a + self.b * (u / self.W - 0.5))
        return (x * scale).astype(np.float32), np.broadcast_to(y * scale, (H, W)).astype(np.float32)

    def u_map(self):
        x = np.arange(self.W, dtype=np.float32)[None, :]
        y = np.arange(self.H, dtype=np.float32)[:, None] - self.yref
        return ((x - y * (self.a - self.b / 2)) / (1 + y * self.b / self.W)).astype(np.float32)

    def grad_profile(self, L, w, scale=1.0, robust=True):
        mx, my = self.sample_maps(scale)
        Lr = cv2.remap(L, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        wr = cv2.remap(w, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        G = np.diff(Lr, axis=1)
        ww = np.minimum(wr[:, 1:], wr[:, :-1])
        bad = np.isnan(G); ww[bad] = 0; G[bad] = 0
        if robust:
            return weighted_median(G, ww, 0)
        return (ww * np.clip(G, -0.03, 0.03)).sum(0) / (ww.sum(0) + 1e-9)


def fit_vertical(L, w, log=print):
    H, W = L.shape
    # 半分辨率网格搜索倾斜场：对齐时梯度曲线最"锐利"
    s = 0.5
    Ls = cv2.resize(L, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ws = cv2.resize(w, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    fam = VerticalFamily(W, H)

    def score(a, b):
        fam.a, fam.b = a, b
        g = gaussian_filter1d(fam.grad_profile(Ls, ws, scale=s, robust=False), 1.5)
        return float((g ** 2).sum())

    best = max((score(a, b), a, b) for a in np.arange(-0.10, 0.101, 0.01)
               for b in np.arange(-0.30, 0.301, 0.02))
    _, a0, b0 = best
    best = max((score(a, b), a, b) for a in np.arange(a0 - 0.01, a0 + 0.0101, 0.0025)
               for b in np.arange(b0 - 0.02, b0 + 0.0201, 0.005))
    _, fam.a, fam.b = best
    log(f"  竖杆倾斜：左缘 {fam.a - fam.b / 2:+.3f}，右缘 {fam.a + fam.b / 2:+.3f}（dx/dy）")

    # 竖杆贯穿上下：上半幅、下半幅分别估计，只保留两边同号的部分（取较小幅度）。
    # 楼角、路沿等只出现在半边的静态竖边缘因此被排除。
    rows = np.arange(H)[:, None]
    g_top = fam.grad_profile(L, w * (rows < H / 2), robust=True)
    g_bot = fam.grad_profile(L, w * (rows >= H / 2), robust=True)
    agree = np.sign(g_top) == np.sign(g_bot)
    g = np.where(agree, np.sign(g_top) * np.minimum(np.abs(g_top), np.abs(g_bot)), 0.0)
    p = np.concatenate([[0.0], np.cumsum(g)])
    p -= gaussian_filter1d(p, 0.15 * W, mode="nearest")      # 去掉场景/暗角的大尺度趋势
    p = gaussian_filter1d(p, 1.0)
    env = upper_envelope(p, 0.15 * W)
    V = gaussian_filter1d(np.minimum(p - env, 0), 1.0)
    return fam, V, dict(prof=p, env=env)


# ================================================================ 标注
def _color_mask(img, color):
    b, g, r = [img[:, :, i].astype(int) for i in range(3)]
    if color == "yellow":
        return (r > 180) & (g > 180) & (b < 110)
    return (r > 180) & (g < 110) & (b < 110)          # red


def parse_hints(path, W, H, log=print):
    """读取标注图：红色 = 竖杆，黄色 = 横杆。返回两组笔画（工作分辨率坐标）。
    被另一种颜色截断的同一根线会自动合并。"""
    img = read_hint_image(path)
    if img is None:
        raise SystemExit(f"读不了标注图 {path}")
    sx, sy = W / img.shape[1], H / img.shape[0]
    out = {}
    for color in ("red", "yellow"):
        m = _color_mask(img, color).astype(np.uint8)
        n, lab = cv2.connectedComponents(cv2.dilate(m, np.ones((3, 3), np.uint8)))
        comps = []
        for i in range(1, n):
            ys, xs = np.nonzero((lab == i) & (m > 0))
            if len(xs) < 20:
                continue
            xs = xs * sx; ys = ys * sy
            span = max(xs.max() - xs.min(), ys.max() - ys.min())
            if span < 0.03 * max(W, H):
                continue
            comps.append([xs.astype(np.float32), ys.astype(np.float32)])
        # 合并同一直线上的碎段（例如红线被黄线切断）
        if color == "red":
            def line(c):   # x = x0 + k (y - H/2)
                k, x0 = np.polyfit(c[1] - H / 2, c[0], 1); return x0, k
        else:
            def line(c):   # y = y0 + m (x - W/2)
                m_, y0 = np.polyfit(c[0] - W / 2, c[1], 1); return y0, m_
        merged = True
        while merged and len(comps) > 1:
            merged = False
            for i in range(len(comps)):
                for j in range(i + 1, len(comps)):
                    p0, k0 = line(comps[i]); p1, k1 = line(comps[j])
                    # 两条拟合线在对方范围内的距离
                    if color == "red":
                        ys_ = np.concatenate([comps[i][1], comps[j][1]]) - H / 2
                        dist = np.abs((p0 + k0 * ys_) - (p1 + k1 * ys_)).max()
                    else:
                        xs_ = np.concatenate([comps[i][0], comps[j][0]]) - W / 2
                        dist = np.abs((p0 + k0 * xs_) - (p1 + k1 * xs_)).max()
                    if dist < 0.004 * W:
                        comps[i] = [np.concatenate([comps[i][0], comps[j][0]]),
                                    np.concatenate([comps[i][1], comps[j][1]])]
                        comps.pop(j); merged = True; break
                if merged:
                    break
        out[color] = comps
    log(f"  标注：{len(out['red'])} 根竖杆，{len(out['yellow'])} 根横杆")
    return out["red"], out["yellow"]


# ================================================================ 散焦杆的参数模型
# 透过率 T = Π_k (1 − a_k · s((t − c_k)/w_k))，s 为高斯形凸起。
# 只拟合"垂直于杆方向的 log 梯度"，对场景的大尺度明暗不敏感。
RAIL_CONSTRAIN = True
A_MAX = 0.8     # 单根散焦杆最多挡掉 80% 的光；更深的多半是场景本身


def _bump_logT(t, c, w, a):
    z = (t[None, :] - c[:, None]) / w[:, None]
    return np.log(np.clip(1 - a[:, None] * np.exp(-0.5 * z * z), 1e-3, 1)).sum(0)


def fit_bumps(g, wt, c0, w0, max_shift, w_min, w_max, smooth=2.0, a0=0.3, a_fixed=None):
    """g: 梯度曲线（长度 N，对应 t=0..N 的差分），wt: 每点权重。返回 (c, w, a)。"""
    from scipy.optimize import least_squares
    N = len(g)
    t = np.arange(N + 1, dtype=np.float64)
    K = len(c0)
    c0 = np.asarray(c0, float); w0 = np.clip(np.asarray(w0, float), w_min, w_max)
    sw = np.sqrt(wt)

    def unpack(p):
        dc = max_shift * np.tanh(p[:K])
        w = w_min + (w_max - w_min) / (1 + np.exp(-p[K:2 * K]))
        a = A_MAX / (1 + np.exp(-p[2 * K:])) if a_fixed is None else np.broadcast_to(a_fixed, (K,))
        return c0 + dc, w, a

    def res(p):
        c, w, a = unpack(p)
        model = np.diff(_bump_logT(t, c, w, a))
        r = [sw * (g - model)]
        if K > 1:      # 相邻杆的宽度、深浅平滑变化（远近渐变）
            r.append(smooth * 0.02 * np.diff(np.log(w)))
            if a_fixed is None:
                r.append(smooth * 0.02 * np.diff(np.log(a / (1 - a))))
        r.append(0.002 * p[:K])
        return np.concatenate(r)

    def inv_sig(v, lo, hi):
        q = np.clip((v - lo) / (hi - lo), 1e-3, 1 - 1e-3); return np.log(q / (1 - q))
    p0 = np.concatenate([np.zeros(K), inv_sig(w0, w_min, w_max), np.full(K, np.log(a0 / (A_MAX - a0)))])
    sol = least_squares(res, p0, method="trf", max_nfev=400, x_scale="jac")
    return unpack(sol.x)


def fit_vertical_hinted(L, w, red, log=print):
    """用红色标注：倾斜场直接回归，位置作为先验，数据只拟合每根杆的位置微调/宽度/深浅。"""
    H, W = L.shape
    fam = VerticalFamily(W, H)
    x0s, ks, ns = [], [], []
    for xs, ys in red:
        k, x0 = np.polyfit(ys - fam.yref, xs, 1)
        x0s.append(x0); ks.append(k); ns.append(len(xs))
    x0s, ks = np.array(x0s), np.array(ks)
    # tilt(u) = a + b (u/W − ½)，按笔画像素数加权
    b_, a_ = np.polyfit(x0s / W - 0.5, ks, 1, w=np.sqrt(ns))
    fam.a, fam.b = a_, b_
    log(f"  竖杆倾斜（由标注）：左缘 {a_ - b_ / 2:+.3f}，右缘 {a_ + b_ / 2:+.3f}（dx/dy），"
        f"标注线残差 {np.std(ks - (a_ + b_ * (x0s / W - 0.5))):.4f}")
    rows = np.arange(H)[:, None]
    g_all = fam.grad_profile(L, w, robust=True)
    g_top = fam.grad_profile(L, w * (rows < H / 2), robust=True)
    g_bot = fam.grad_profile(L, w * (rows >= H / 2), robust=True)
    sig = np.median(np.abs(g_top - g_bot)) + 1e-6
    wt = 1 / (1 + ((g_top - g_bot) / (2 * sig)) ** 2)      # 上下不一致的地方降权
    order = np.argsort(x0s)
    c0 = x0s[order]
    gap = np.diff(c0)
    spacing = np.minimum(np.r_[gap[:1], gap], np.r_[gap, gap[-1:]]) if len(c0) > 1 else np.array([W * 0.05])
    c, wd, a = fit_bumps(g_all, wt, c0, 0.35 * spacing, max_shift=np.maximum(0.25 * spacing, 3),
                         w_min=1.5, w_max=0.06 * W)
    V = _bump_logT(np.arange(W, dtype=np.float64), c, wd, a)
    # 密集杆互相重叠会让整片区域整体变暗，但这和场景本身的明暗分不开；
    # 保守起见只去掉"一道道"的起伏（相对上包络），不改大片区域的整体亮度。
    V = np.minimum(V - upper_envelope(V, 0.15 * W), 0).astype(np.float32)
    log(f"  竖杆 {len(c)} 根：深浅 {100 * a.min():.0f}–{100 * a.max():.0f}%，"
        f"宽度 σ {wd.min():.0f}–{wd.max():.0f}px（工作分辨率），位置微调 ≤{np.abs(c - c0).max():.1f}px")
    p = np.concatenate([[0.0], np.cumsum(g_all)])
    p -= gaussian_filter1d(p, 0.15 * W, mode="nearest")
    return fam, V, dict(prof=p, env=np.zeros_like(p), bars=(c, wd, a))


# ================================================================ 横杆
class Rail:
    def __init__(self, xs, ys, W, H):
        self.W, self.H = W, H
        c1 = np.polyfit(xs, ys, 1)
        resid = np.std(ys - np.polyval(c1, xs))
        # 直线标注用直线；明显弯曲的手绘线用二次曲线
        self.coef = c1 if resid < 0.004 * H or xs.max() - xs.min() < 0.3 * W else np.polyfit(xs, ys, 2)
        self.x0, self.x1 = float(xs.min()), float(xs.max())

    def center(self, x):
        return np.polyval(self.coef, x)


def fit_rail(rail, L, w, n_seg=8, half_frac=0.15, log=print):
    """在标注中心线附近，分段拟合横杆的散焦形状（位置微调/宽度/深浅），段间平滑。"""
    W, H = rail.W, rail.H
    D = int(half_frac * H)
    d = np.arange(-D, D + 1, dtype=np.float32)
    xs = np.arange(W, dtype=np.float32)
    cy = rail.center(xs)
    inside = (cy > -D) & (cy < H + D)
    if not inside.any():
        return None
    xa, xb = int(np.argmax(inside)), int(W - np.argmax(inside[::-1]))
    mx = np.broadcast_to(xs[None, xa:xb], (len(d), xb - xa)).astype(np.float32)
    my = (cy[None, xa:xb] + d[:, None]).astype(np.float32)
    Lr = cv2.remap(L, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    wr = cv2.remap(w, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    G = np.diff(Lr, axis=0)
    ww = np.minimum(wr[1:], wr[:-1])
    bad = np.isnan(G); ww[bad] = 0; G[bad] = 0

    n_seg = max(2, min(n_seg, int((xb - xa) / (0.06 * W))))
    edges = np.linspace(0, xb - xa, n_seg + 1).astype(int)
    centers, params, seg_data = [], [], []
    for k in range(n_seg):
        a0_, b0_ = edges[k], edges[k + 1]
        a2, b2 = max(0, a0_ - (b0_ - a0_) // 2), min(xb - xa, b0_ + (b0_ - a0_) // 2)
        cov = (ww[:, a2:b2] > 0).mean(1)
        if cov.mean() < 0.15:
            continue
        g = weighted_median(G[:, a2:b2], ww[:, a2:b2], 1)
        c, wd, a = fit_bumps(g, np.clip(cov, 0, 1), [float(D)], [0.25 * D], max_shift=0.5 * D,
                             w_min=2, w_max=0.6 * D)
        centers.append(xa + (a0_ + b0_) / 2)
        params.append((c[0], wd[0], a[0]))
        seg_data.append((a2, b2, g, np.clip(cov, 0, 1)))
    if not params:
        return None
    P = np.array(params)
    # 物理约束：杆离得越近，投影粗细与散焦同比例变大，挡光比例大致不变 → 深浅取各段中值；
    # 标注是直线 → 中心只允许整体平移（取中值）。然后在约束下只重拟每段宽度。
    if not RAIL_CONSTRAIN:
        seg_data = []
    a_shared = float(np.median(P[:, 2]))
    c_shared = float(np.median(P[:, 0]))
    P2 = []
    for k, (a2, b2, g, cov) in enumerate(seg_data):  # noqa
        c, wd, a = fit_bumps(g, cov, [c_shared], [P[k, 1]], max_shift=1e-6,
                             w_min=2, w_max=0.6 * D, a_fixed=a_shared)
        P2.append((c[0], wd[0], a_shared))
    P = np.array(P2) if P2 else P
    if len(P) >= 3:     # 宽度沿横杆方向平滑（中值去离群 + 高斯）
        from scipy.ndimage import median_filter
        P[:, 1] = gaussian_filter1d(median_filter(P[:, 1], size=3, mode="nearest"), 0.8, mode="nearest")
    t = np.arange(len(d), dtype=np.float64)
    rail.prof = np.array([_bump_logT(t, np.array([c]), np.array([wd]), np.array([a]))
                          for c, wd, a in P], dtype=np.float32)
    rail.d = d
    rail.seg_x = np.array(centers, dtype=np.float32)
    rail.params = np.c_[P[:, 0] - D, P[:, 1], P[:, 2]]      # (中心偏移, σ, 深浅)
    rail.xa, rail.xb = xa, xb
    log(f"  横杆：x {xa}–{xb}，{len(P)} 段，深浅 {100 * P[:, 2].min():.0f}–{100 * P[:, 2].max():.0f}%，"
        f"宽度 σ {P[:, 1].min():.0f}–{P[:, 1].max():.0f}px，偏离标注 ≤{np.abs(P[:, 0] - D).max():.0f}px")
    return rail


def read_hint_image(path):
    """读标注图；HEIC 等 OpenCV 不认的格式先用 sips / ffmpeg 转成 PNG。"""
    img = cv2.imread(path)
    if img is None:
        import tempfile
        tmp = tempfile.mktemp(suffix=".png")
        if subprocess.run(["sips", "-s", "format", "png", path, "--out", tmp],
                          capture_output=True).returncode != 0:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, tmp], check=True)
        img = cv2.imread(tmp); os.remove(tmp)
    if img is None:
        raise SystemExit(f"无法读取标注图 {path}")
    return img


def area_masks(path, W, H, log=print):
    """影子范围标注：红色涂抹=竖杆影子范围，黄色涂抹=横杆影子范围。去掉小块（如衣服的黄色）。"""
    img = cv2.resize(read_hint_image(path), (W, H), interpolation=cv2.INTER_AREA)
    out = []
    for col in ("red", "yellow"):
        m = _color_mask(img, col).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        keep = np.zeros(n, bool)
        keep[1:] = np.maximum(st[1:, 2], st[1:, 3]) > 0.08 * max(W, H) * 0.5
        out.append(keep[lab])
    log(f"  影子范围标注：竖杆区域 {100 * out[0].mean():.0f}% 画面，横杆区域 {100 * out[1].mean():.0f}% 画面")
    return out


def region_shadow(R, w, region, blob=71, sig=6.0, cap=0.5, feather=25, log=print):
    """在涂抹的影子范围内做不限形状的二维暗影估计（用于不规则的斑块）。
    R：参数模型校正后的残差（对数亮度），w：纹理权重（电线、边缘等细节权重≈0）。
    平滑亮度 = 加权高斯平均；无遮挡参照 = 灰度闭运算（填平窄于 blob 的暗斑）再平滑。
    只保留比参照暗的部分，深浅上限 cap，范围边缘羽化。"""
    ww = w / (np.percentile(w[w > 0], 90) + 1e-12)
    ww = np.clip(ww, 0, 1).astype(np.float32)
    num = cv2.GaussianBlur(R * ww, (0, 0), sig); den = cv2.GaussianBlur(ww, (0, 0), sig)
    conf = np.clip(den / 0.2, 0, 1)
    LP = np.where(den > 1e-4, num / np.maximum(den, 1e-6), R).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (blob, blob))
    clear = cv2.morphologyEx(LP, cv2.MORPH_CLOSE, k)
    clear = cv2.GaussianBlur(clear, (0, 0), blob / 4)
    S = np.minimum(LP - clear, 0)
    S = np.maximum(S, np.log(1 - cap))
    S = cv2.GaussianBlur(S, (0, 0), 3)
    reg = cv2.GaussianBlur(region.astype(np.float32), (0, 0), feather)
    S = (S * reg * cv2.GaussianBlur(conf, (0, 0), 8)).astype(np.float32)
    log(f"  影子范围内二维补偿：最深 {100 * (1 - np.exp(S.min())):.0f}%，"
        f"作用面积 {100 * (S < np.log(0.97)).mean():.1f}% 画面")
    return S


def region_shadow_rgb(Crgb, la, w, region, full=True, log=print):
    """分通道版：Crgb (3,h,w) 为半分辨率分通道对数背景，la 为工作分辨率的（无偏色）模型。
    每个通道各自在涂抹范围内估计暗斑，返回 (3,H,W) 的额外对数衰减（工作分辨率）。"""
    H, W = la.shape
    h, w2 = Crgb.shape[1:]
    la2 = cv2.resize(la, (w2, h), interpolation=cv2.INTER_AREA)
    ww2 = cv2.resize(w, (w2, h), interpolation=cv2.INTER_AREA)
    reg2 = cv2.resize(region.astype(np.float32), (w2, h), interpolation=cv2.INTER_AREA) > 0.5
    out = []
    for c, name in enumerate("RGB"):
        S = region_shadow(Crgb[c] - la2, ww2, reg2, blob=37, sig=3.0, feather=12, log=lambda *a: None)
        out.append(cv2.resize(S, (W, H), interpolation=cv2.INTER_LINEAR) if full else S)
    E = np.stack(out).astype(np.float32)
    log(f"  影子范围内分通道补偿：最深 R {100 * (1 - np.exp(E[0].min())):.0f}% / "
        f"G {100 * (1 - np.exp(E[1].min())):.0f}% / B {100 * (1 - np.exp(E[2].min())):.0f}%")
    return E


def region_shadow_dynamic(Cs, ts, la, w, region, win=3.0, step=1.5, log=print):
    """涂抹范围内的暗斑会随时间慢慢变（如挂在横杆上的水滴）：每 step 秒取前后 win/2 秒内
    抽样帧的中值，各自估计分通道暗斑。返回 (时间窗中心, (n,3,h/2,w/2) float16)。"""
    t_lo, t_hi = float(ts.min()), float(ts.max())
    centers = np.arange(t_lo, t_hi + 1e-6, step) if t_hi - t_lo > step else np.array([(t_lo + t_hi) / 2])
    Es, keep = [], []
    for tc in centers:
        sel = np.abs(ts - tc) <= win / 2
        if sel.sum() < 3:
            sel = np.argsort(np.abs(ts - tc))[:3]
        C = np.median(Cs[sel].astype(np.float32), 0)
        Es.append(region_shadow_rgb(C, la, w, region, full=False, log=lambda *a: None).astype(np.float16))
    E = np.stack(Es)
    d = 1 - np.exp(E.astype(np.float32).min())
    log(f"  影子范围内分通道、分时段补偿：{len(centers)} 个时间窗（每 {step:g}s），最深 {100 * d:.0f}%")
    return centers, E


def rail_map(rail, W, H):
    """按拟合参数解析计算横杆衰减（参数沿 x 在各段之间线性插值），不受估计窗口截断。"""
    x = np.arange(W, dtype=np.float32)
    dmap = np.arange(H, dtype=np.float32)[:, None] - rail.center(x)[None, :]
    if hasattr(rail, "params"):
        sx = rail.seg_x
        c, w, a = [np.interp(x, sx, rail.params[:, i]).astype(np.float32) for i in range(3)]
        z = (dmap - c[None]) / w[None]
        return np.log(np.clip(1 - a[None] * np.exp(-0.5 * z * z), 1e-3, 1)).astype(np.float32)
    out = np.zeros((H, W), np.float32)
    sx = rail.seg_x
    pos = np.interp(x, sx, np.arange(len(sx))) if len(sx) > 1 else np.zeros(W)
    for k in range(len(sx)):
        wk = np.clip(1 - np.abs(pos - k), 0, 1)
        if wk.any():
            out += wk[None, :] * np.interp(dmap, rail.d, rail.prof[k], left=0, right=0)
    return out


# ================================================================ 背景 + 晃动跟踪
def gather(path, info, work_w, work_h, fps, keep_rgb=False, log=print):
    """keep_rgb：另存半分辨率的分通道对数亮度（用于偏色暗斑的分通道补偿）。"""
    Ls, Vs, ts, Cs = [], [], [], []
    t0 = time.time()
    for t, f in read_frames(path, work_w, work_h, fps=fps):
        L, v = log_lum(f)
        Ls.append(L.astype(np.float16)); Vs.append(v); ts.append(t)
        if keep_rgb:
            h2 = cv2.resize(f, (work_w // 2, work_h // 2), interpolation=cv2.INTER_AREA)
            Cs.append(np.log(np.clip(h2, 1e-4, 1) ** GAMMA).astype(np.float16).transpose(2, 0, 1))
    log(f"  读取 {len(Ls)} 帧（{time.time() - t0:.0f}s）")
    out = (np.stack(Ls), np.stack(Vs), np.array(ts))
    return out + (np.stack(Cs),) if keep_rgb else out


def temporal_median(Ls, Vs):
    T, H, W = Ls.shape
    B = np.empty((H, W), np.float32)
    frac = Vs.mean(0)
    for r in range(0, H, 128):
        chunk = Ls[:, r:r + 128].astype(np.float32)
        chunk[~Vs[:, r:r + 128]] = np.nan
        with np.errstate(all="ignore"):
            m = np.nanmedian(chunk, axis=0)
        B[r:r + 128] = np.where(np.isnan(m), np.median(Ls[:, r:r + 128].astype(np.float32), 0), m)
    return B, frac > 0.3


def xcorr_shift(a, b, maxs):
    """b 相对 a 的亚像素位移（b(x) ≈ a(x − s)），以及归一化相关系数（置信度）。"""
    a = a - a.mean(); b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0, 0.0
    cs = np.array([np.dot(np.roll(a, s), b) for s in range(-maxs, maxs + 1)]) / (na * nb)
    i = int(np.argmax(cs))
    if 0 < i < len(cs) - 1:
        y0, y1, y2 = cs[i - 1], cs[i], cs[i + 1]
        den = y0 - 2 * y1 + y2
        return i - maxs + (0.5 * (y0 - y2) / den if den != 0 else 0), float(cs[i])
    return float(i - maxs), float(cs[i])


def _gate_and_smooth(vals, conf, min_conf):
    """低置信度的时间窗用相邻可信窗插值，再做中值+高斯平滑。"""
    v = np.array(vals, float); c = np.array(conf, float)
    ok = c >= min_conf
    if ok.sum() == 0:
        return np.zeros_like(v), 0.0
    idx = np.arange(len(v))
    v = np.interp(idx, idx[ok], v[ok])
    v = v - np.median(v)          # 相对于整段的典型位置（模型就是按它拟合的）
    if len(v) >= 3:
        v = np.median(np.stack([np.r_[v[:1], v[:-1]], v, np.r_[v[1:], v[-1:]]]), 0)
    return gaussian_filter1d(v, 1.0), ok.mean()


def track_sway(Ls, Vs, ts, wgt, fam, V, rails, B, valid, win=3, min_conf=0.6, log=print):
    """每 win 帧估计一次：竖杆 dx(x)=p+q·(x/W−½)，每根横杆 dy。返回 (n, 3+len(rails)) 时间序列。
    参考曲线取自整段背景 B 的实测曲线（而非模型），并减去时间中值：只保留相对的来回摆动，
    模型与实测之间的静态拟合误差不会被误当成位移。"""
    W = fam.W
    r = gaussian_filter1d(fam.grad_profile(B, wgt * valid, robust=True), 1.5)
    segs = [(0, W // 3), (W // 3, 2 * W // 3), (2 * W // 3, W - 1)]
    xc = np.array([(a + b) / 2 / W - 0.5 for a, b in segs])
    rail_refs = [rail_profile_now(rail, B[None], valid[None], wgt) for rail in rails]
    T, seg_sh, seg_cf = [], [[] for _ in segs], [[] for _ in segs]
    rail_sh, rail_cf = [[] for _ in rails], [[] for _ in rails]
    for s0 in range(0, len(Ls), win):
        sl = slice(s0, s0 + win)
        T.append(ts[sl].mean())
        gs = [fam.grad_profile(L.astype(np.float32), wgt * v, robust=True) for L, v in zip(Ls[sl], Vs[sl])]
        g = gaussian_filter1d(np.median(gs, 0), 1.5)
        for k, (a, b) in enumerate(segs):
            sh, cf = xcorr_shift(r[a:b], g[a:b], 12)
            seg_sh[k].append(sh); seg_cf[k].append(cf)
        for i, rail in enumerate(rails):
            ref = rail_refs[i]
            sh, cf = xcorr_shift(ref, rail_profile_now(rail, Ls[sl], Vs[sl], wgt), 12)
            rail_sh[i].append(sh); rail_cf[i].append(cf)
    segv = [_gate_and_smooth(seg_sh[k], seg_cf[k], min_conf) for k in range(len(segs))]
    S = np.array([v for v, _ in segv])                         # (3, n)
    q, p = np.polyfit(xc, S, 1)
    cols = [np.array(T), p, q]
    msg = [f"竖杆平移 ≤{np.abs(p).max():.2f}px、旋转项 ≤{np.abs(q).max():.2f}px"
           f"（可信窗 {100 * np.mean([f for _, f in segv]):.0f}%）"]
    for i in range(len(rails)):
        v, frac = _gate_and_smooth(rail_sh[i], rail_cf[i], min_conf)
        cols.append(v)
        msg.append(f"横杆{i + 1} ≤{np.abs(v).max():.2f}px（可信窗 {100 * frac:.0f}%）")
    log("  晃动：" + "，".join(msg) + "（工作分辨率）")
    return np.stack(cols, 1)


def rail_profile_now(rail, Ls, Vs, wgt):
    """当前时间窗里，沿横杆方向的稳健梯度曲线（各帧加权中值再取中值）。"""
    xs = np.arange(rail.xa, rail.xb, dtype=np.float32)
    mx = np.broadcast_to(xs[None], (len(rail.d), len(xs))).astype(np.float32)
    my = (rail.center(xs)[None] + rail.d[:, None]).astype(np.float32)
    acc = []
    for L, v in zip(Ls, Vs):
        Lr = cv2.remap(L.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=np.nan)
        wr = cv2.remap(wgt * v, mx, my, cv2.INTER_LINEAR, borderValue=0)
        G = np.diff(Lr, axis=0); ww = np.minimum(wr[1:], wr[:-1])
        bad = np.isnan(G); ww[bad] = 0; G[bad] = 0
        acc.append(weighted_median(G, ww, 1))
    return gaussian_filter1d(np.median(acc, 0), 1.5)


# ================================================================ 模型
class Model:
    def __init__(self, W, H, fam, V, rails, sway=None, extra=None):
        self.W, self.H, self.fam, self.V, self.rails, self.sway = W, H, fam, V, rails, sway
        self.extra = extra       # 影子范围内的二维补偿（静态）
        U = fam.u_map()
        self.vmap = np.interp(U, np.arange(len(V)), V).astype(np.float32)
        self.rmaps = [rail_map(r, W, H) for r in rails]

    def log_a(self, t=None):
        vm, rms = self.vmap, self.rmaps
        if self.sway is not None and t is not None:
            S = self.sway
            p = np.interp(t, S[:, 0], S[:, 1]); q = np.interp(t, S[:, 0], S[:, 2])
            if abs(p) > 0.1 or abs(q) > 0.1:
                # vm_t(x) = vmap(x − p − q(x/W − ½))；WARP_INVERSE_MAP: M 把输出坐标映射到源坐标
                M = np.float32([[1 - q / self.W, 0, q / 2 - p], [0, 1, 0]])
                vm = cv2.warpAffine(self.vmap, M, (self.W, self.H),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
            new = []
            for i, rm in enumerate(rms):
                dy = np.interp(t, S[:, 0], S[:, 3 + i])
                if abs(dy) > 0.1:
                    M = np.float32([[1, 0, 0], [0, 1, dy]])
                    rm = cv2.warpAffine(rm, M, (self.W, self.H), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                new.append(rm)
            rms = new
        out = vm.copy()
        for rm in rms:
            out += rm
        if getattr(self, "extra", None) is not None:
            out += self.extra
        return out


def mult_from_log_a(la, strength=1.0, max_boost=2.5):
    return np.minimum(np.exp(-la * strength / GAMMA), max_boost).astype(np.float32)


# ================================================================ 视频处理
def process_video(path, out, model, info, strength, encoder="hevc_videotoolbox", bitrate=None,
                  start=0.0, duration=None, track=True, log=print):
    """start/duration：只处理一段（秒）。track=False：忽略晃动，用静态模型。"""
    W, H = info["w"], info["h"]
    cw, ch = W // 2, H // 2
    cut = (["-ss", f"{start:.3f}"] if start else []) + (["-t", f"{duration:.3f}"] if duration else [])
    dec = subprocess.Popen(["ffmpeg", "-v", "error", *cut, "-i", path, "-f", "rawvideo",
                            "-pix_fmt", "yuv420p10le", "-"], stdout=subprocess.PIPE)
    enc_args = ["-c:v", encoder]
    if encoder == "hevc_videotoolbox":
        if not bitrate:
            bitrate = f"{max(60, (info.get('bitrate') or 90e6) / 1e6):.0f}M"
        enc_args += ["-profile:v", "main10", "-tag:v", "hvc1", "-b:v", bitrate]
    else:
        enc_args += ["-preset", "medium", "-crf", "16", "-tag:v", "hvc1"]
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p10le",
         "-s", f"{W}x{H}", "-r", f"{info['fps']:.6f}", "-i", "-",
         *cut, "-i", path, "-map", "0:v", "-map", "1:a?", "-c:a", "copy", "-pix_fmt", "yuv420p10le",
         *enc_args, "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
         "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    ysz, csz = W * H, cw * ch
    fsz = (ysz + 2 * csz) * 2
    total = int(round(min(duration or info["dur"], info["dur"] - start) * info["fps"]))
    cache = {}
    use_sway = track and model.sway is not None
    # 分通道补偿（可随时间变化）：Et = (各时间窗中心, (n,3,h,w))；静态版视为只有一个窗
    Et = getattr(model, "extra_rgb_t", None)
    if Et is None and getattr(model, "extra_rgb", None) is not None:
        Et = (np.array([0.0]), model.extra_rgb[None])
    box = None
    if Et is not None:
        act = np.abs(Et[1]).max((0, 1)) > 0.001
        if act.any():
            ys, xs = np.nonzero(act)
            sx, sy = W / Et[1].shape[-1], H / Et[1].shape[-2]
            x0 = max(0, int(xs.min() * sx) - 8) // 2 * 2; x1 = min(W, int((xs.max() + 1) * sx) + 8) // 2 * 2
            y0 = max(0, int(ys.min() * sy) - 8) // 2 * 2; y1 = min(H, int((ys.max() + 1) * sy) + 8) // 2 * 2
            box = (y0, y1, x0, x1)
            # 作用框在补偿图分辨率下的范围
            wy0, wy1 = int(y0 / sy), int(np.ceil(y1 / sy)); wx0, wx1 = int(x0 / sx), int(np.ceil(x1 / sx))
            Ew = Et[1][:, :, wy0:wy1, wx0:wx1]
            log(f"  分通道补偿作用框：x {x0}–{x1}，y {y0}–{y1}，{len(Et[0])} 个时间窗")

    def gains(t):
        key = None
        if use_sway:
            S = model.sway
            key = tuple(round(float(np.interp(t, S[:, 0], S[:, c])) * 4) for c in range(1, S.shape[1]))
        if key in cache:
            return cache[key]
        la = model.log_a(t if use_sway else None)
        mC = mult_from_log_a(cv2.resize(la, (cw, ch), interpolation=cv2.INTER_LINEAR), strength)
        laF = cv2.resize(la, (W, H), interpolation=cv2.INTER_LINEAR)
        mY = mult_from_log_a(laF, strength)
        lab = laF[box[0]:box[1], box[2]:box[3]].copy() if box is not None else None
        if len(cache) > 6:
            cache.clear()
        cache[key] = (mY, mC, lab)
        return mY, mC, lab

    def rgb_gain(t, lab):
        tw = Et[0]
        if len(tw) == 1:
            e = Ew[0]
        else:
            j = int(np.clip(np.searchsorted(tw, t) - 1, 0, len(tw) - 2))
            f = float(np.clip((t - tw[j]) / (tw[j + 1] - tw[j]), 0, 1))
            e = (1 - f) * Ew[j].astype(np.float32) + f * Ew[j + 1].astype(np.float32)
        hb, wb = lab.shape
        eF = np.stack([cv2.resize(np.asarray(c, np.float32), (wb, hb), interpolation=cv2.INTER_LINEAR) for c in e])
        return mult_from_log_a(lab[None] + eF, strength)

    def work(args):
        i, b = args
        a = np.frombuffer(b, np.uint16)
        t = start + i / info["fps"]
        mY, mC, lab = gains(t)
        mRGB = rgb_gain(t, lab) if box is not None else None
        Y0 = a[:ysz].reshape(H, W).astype(np.float32)
        U0 = a[ysz:ysz + csz].reshape(ch, cw).astype(np.float32)
        V0 = a[ysz + csz:].reshape(ch, cw).astype(np.float32)
        Y = (Y0 - 64) * mY + 64
        U = (U0 - 512) * mC + 512
        Vp = (V0 - 512) * mC + 512
        if mRGB is not None:       # 作用框内改走 R'G'B'，三个通道各自增益（BT.709，10-bit 有限范围）
            y0, y1, x0, x1 = box
            yn = (Y0[y0:y1, x0:x1] - 64) / 876
            pb = np.repeat(np.repeat((U0[y0 // 2:y1 // 2, x0 // 2:x1 // 2] - 512) / 896, 2, 0), 2, 1)
            pr = np.repeat(np.repeat((V0[y0 // 2:y1 // 2, x0 // 2:x1 // 2] - 512) / 896, 2, 0), 2, 1)
            r = (yn + 1.5748 * pr) * mRGB[0]
            g = (yn - 0.1873 * pb - 0.4681 * pr) * mRGB[1]
            b = (yn + 1.8556 * pb) * mRGB[2]
            yo = 0.2126 * r + 0.7152 * g + 0.0722 * b
            pbo = (b - yo) / 1.8556; pro = (r - yo) / 1.5748
            Y[y0:y1, x0:x1] = yo * 876 + 64
            hh, wh = (y1 - y0) // 2, (x1 - x0) // 2
            U[y0 // 2:y1 // 2, x0 // 2:x1 // 2] = pbo.reshape(hh, 2, wh, 2).mean((1, 3)) * 896 + 512
            Vp[y0 // 2:y1 // 2, x0 // 2:x1 // 2] = pro.reshape(hh, 2, wh, 2).mean((1, 3)) * 896 + 512
        return np.concatenate([np.clip(Y, 0, 1023).ravel(), np.clip(U, 0, 1023).ravel(),
                               np.clip(Vp, 0, 1023).ravel()]).astype(np.uint16).tobytes()

    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        pending, i, done = [], 0, 0
        while True:
            b = dec.stdout.read(fsz)
            if len(b) < fsz:
                break
            pending.append(ex.submit(work, (i, b))); i += 1
            if len(pending) >= 8:
                enc.stdin.write(pending.pop(0).result()); done += 1
                if done % 30 == 0:
                    print(f"\r  {done}/{total} 帧  {done / (time.time() - t0):.1f} fps", end="", flush=True)
        for p in pending:
            enc.stdin.write(p.result()); done += 1
    enc.stdin.close(); enc.wait(); dec.wait()
    print(f"\r  {done}/{total} 帧，完成（{time.time() - t0:.0f}s）")


# ================================================================ 诊断
def diagnostics(prefix, info, B, model, Vinfo, path, strength):
    H, W = B.shape
    # 1) 竖杆曲线
    ph = 260
    plot = np.full((ph, 2048, 3), 255, np.uint8)
    xs = np.linspace(0, W - 1, 2048)
    sc = ph / 2 / max(0.05, np.abs(Vinfo["prof"]).max())
    for v, col, th in [(Vinfo["prof"], (170, 170, 170), 1), (Vinfo["env"], (60, 170, 60), 1), (model.V, (0, 0, 220), 2)]:
        y = ph / 2 - np.interp(xs, np.arange(len(v)), v) * sc
        cv2.polylines(plot, [np.stack([np.arange(2048), y], 1).astype(np.int32).reshape(-1, 1, 2)], False, col, th)
    for x in range(0, 2048, 128):
        cv2.putText(plot, str(int(x * info["w"] / 2048)), (x + 2, ph - 6), 0, 0.4, (0, 0, 0), 1)
    cv2.imwrite(prefix + "_vprofile.png", plot)
    # 2) 衰减图
    la = model.log_a()
    vis = np.clip(255 * np.exp(la), 0, 255).astype(np.uint8)
    cv2.imwrite(prefix + "_attenuation.jpg", cv2.resize(vis, (2048, int(2048 * H / W))))
    # 3) 背景（增强对比）前后
    Bc = B - la
    def enh(X):
        hp = X - cv2.GaussianBlur(X, (0, 0), W / 20)
        return np.clip(128 + hp * 120, 0, 255).astype(np.uint8)
    both = np.concatenate([enh(B), np.full((8, W), 0, np.uint8), enh(Bc)], 0)
    cv2.imwrite(prefix + "_bg_compare.jpg", cv2.resize(both, (2048, int(2048 * both.shape[0] / W))),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    # 4) 实际帧前后
    rows = []
    m = mult_from_log_a(la, strength)
    for t in (0.25, 0.6):
        _, f = next(read_frames(path, W, H, start=info["dur"] * t, n=1))
        rows.append(np.concatenate([f, np.clip(f * m[..., None], 0, 1)], 1))
    cmp = (np.concatenate(rows, 0)[:, :, ::-1] * 255).astype(np.uint8)
    cv2.imwrite(prefix + "_compare.jpg", cv2.resize(cmp, (cmp.shape[1] // 2, cmp.shape[0] // 2),
                                                    interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description="去除栏杆造成的散焦暗线/暗条")
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--hints", help="标注图：在任一帧上用红色描竖杆、黄色描横杆")
    ap.add_argument("--areas", help="影子范围标注图：涂抹横杆影子的大致范围（黄色），范围内做不限形状的二维补偿")
    ap.add_argument("--model", help="直接读取之前保存的 _model.pkl（同机位、同光圈对焦时可跳过估计）")
    ap.add_argument("--ss", type=float, default=0.0, help="只处理从这一秒开始")
    ap.add_argument("-t", "--duration", type=float, help="只处理这么多秒")
    ap.add_argument("--preview", action="store_true", help="只估计并输出诊断图")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--fps", type=float, default=3.0, help="估计/跟踪用的抽帧率")
    ap.add_argument("--no-track", action="store_true", help="不跟踪晃动（栏杆完全静止）")
    ap.add_argument("--encoder", default="hevc_videotoolbox", choices=["hevc_videotoolbox", "libx265"])
    ap.add_argument("--bitrate")
    args = ap.parse_args()

    info = probe(args.input)
    print(f"{args.input}: {info['w']}x{info['h']} {info['fps']:.3f}fps {info['dur']:.1f}s")
    work_w = min(4096, info["w"] // 2 * 2 if info["w"] <= 4096 else info["w"] // 2)
    work_h = int(round(info["h"] * work_w / info["w"] / 2)) * 2
    base = os.path.splitext(args.output or args.input)[0]
    prefix = base if args.output else base + "_unbar"

    if args.model:
        import pickle
        with open(args.model, "rb") as fh:
            model = pickle.load(fh)
        print(f"读取模型 {args.model}")
    else:
        print(f"估计（工作分辨率 {work_w}x{work_h}）…")
        fps = min(args.fps, 200 / info["dur"])          # 最多约 200 帧，控制内存
        if args.areas:
            Ls, Vs, ts, Cs = gather(args.input, info, work_w, work_h, fps, keep_rgb=True)
        else:
            Ls, Vs, ts = gather(args.input, info, work_w, work_h, fps)
        B, valid = temporal_median(Ls, Vs)
        wgt = texture_weight(B, valid)
        red, yellow = parse_hints(args.hints, work_w, work_h) if args.hints else ([], [])
        if len(red) >= 2:
            fam, V, Vinfo = fit_vertical_hinted(B, wgt, red)
        else:
            fam, V, Vinfo = fit_vertical(B, wgt)
        rails = []
        if yellow:
            Vmap = np.interp(fam.u_map(), np.arange(len(V)), V).astype(np.float32)
            for xs, ys in yellow:
                r = fit_rail(Rail(xs, ys, work_w, work_h), B - Vmap, wgt)
                if r is not None:
                    rails.append(r)
        sway = None
        if not args.no_track and len(Ls) >= 6:
            sway = track_sway(Ls, Vs, ts, wgt, fam, V, rails, B, valid, win=max(2, int(round(fps))))
        model = Model(work_w, work_h, fam, V, rails, sway)
        if args.areas:
            _, yreg = area_masks(args.areas, work_w, work_h)
            if yreg.any():
                model.extra_rgb_t = region_shadow_dynamic(Cs, ts, model.log_a(), wgt * valid, yreg)
            del Cs
        la = model.log_a()
        print(f"  最暗处衰减 {100 * (1 - np.exp(la.min())):.0f}%（线性光）")
        np.savez(prefix + "_model.npz", logA=la, V=V, a=fam.a, b=fam.b,
                 sway=sway if sway is not None else np.zeros((0, 3)))
        diagnostics(prefix, info, B, model, Vinfo, args.input, args.strength)
        print(f"  诊断图：{prefix}_compare.jpg / _bg_compare.jpg / _attenuation.jpg / _vprofile.png")
        del Ls
        import pickle
        with open(prefix + "_model.pkl", "wb") as fh:
            pickle.dump(model, fh)
        if args.preview:
            return
    out = args.output or base + "_unbar" + os.path.splitext(args.input)[1].lower()
    print(f"处理视频 → {out}")
    process_video(args.input, out, model, info, args.strength, args.encoder, args.bitrate,
                  start=args.ss, duration=args.duration, track=not args.no_track)


if __name__ == "__main__":
    main()
