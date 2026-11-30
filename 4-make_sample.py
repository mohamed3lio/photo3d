#!/usr/bin/env python3
"""بيولّد صور تجريبية لجسم مصنوع بالكود (مكعب + كورة + قاعدة بنسيج عشوائي) من 24 زاوية حوالين الجسم.
للتجربة بس عشان تتأكد إن البرنامج شغال. python make_sample.py sample_images"""
import sys, os, numpy as np, cv2
out = sys.argv[1] if len(sys.argv) > 1 else 'sample_images'
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)
LUT = rng.uniform(0, 1, (4096, 3))
def tex(P):  # نسيج ثلاثي الأبعاد ثابت على الجسم (ضوضاء متعددة المقاييس)
    c = 0
    for sc, w in ((8, .5), (16, .8), (32, 1.0)):
        g = np.floor(P * sc).astype(np.int64)
        h = (g[:, 0] * 73856093 ^ g[:, 1] * 19349663 ^ g[:, 2] * 83492791) % 4096
        c = c + w * LUT[h]
    return np.clip(c / 2.3, 0, 1)
pts = []
N = 450000
u = rng.uniform(-1, 1, (N, 3)); face = rng.integers(0, 3, N); s = rng.choice([-1, 1], N)
u[np.arange(N), face] = s; cube = u * 0.5 + [0.45, 0, 0.5]         # مكعب
v = rng.normal(size=(N, 3)); v = v / np.linalg.norm(v, axis=1)[:, None]; sph = v * 0.4 + [-0.55, 0.1, 0.4]   # كورة
g = rng.uniform(-1.2, 1.2, (N, 3)); g[:, 2] = 0                    # أرضية
P = np.vstack([cube, sph, g])
C = tex(P * 1.0)
W, H, f = 900, 700, 800
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.]])
n = 24
for k in range(n):
    th = 2 * np.pi * k / n; el = np.radians(35)
    cam = 2.4 * np.array([np.cos(th) * np.cos(el), np.sin(th) * np.cos(el), np.sin(el)]) + [0, 0, 0.3]
    z = (np.array([0, 0, 0.35]) - cam); z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z]); Xc = (P - cam) @ R.T
    ok = Xc[:, 2] > 0.1
    p = (Xc[ok] @ K.T); uv = p[:, :2] / p[:, 2:3]; d = Xc[ok, 2]; col = C[ok]
    img = np.zeros((H, W, 3), np.float32); zb = np.full((H, W), 1e9, np.float32)
    order = np.argsort(-d)
    for dx in (0, 1):
        for dy in (0, 1):
            ui = np.round(uv[order, 0]).astype(int) + dx; vi = np.round(uv[order, 1]).astype(int) + dy
            m = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            img[vi[m], ui[m]] = col[order][m]
    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out, f'img_{k:02d}.jpg'), img[:, :, ::-1])
print('تمام:', n, 'صورة في', out)
