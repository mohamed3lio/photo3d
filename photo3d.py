#!/usr/bin/env python3
"""photo3d: بيحول صور لجسم واحد من زوايا مختلفة لموديل ثري دي (فوتوجراميتري).
مفيش أي ذكاء اصطناعي ولا إنترنت وقت التشغيل: OpenCV + NumPy + SciPy + Open3D بس.

المراحل: SIFT -> مطابقة -> SfM تدريجي (مواقع الكاميرات + نقط تراينجل) -> Bundle Adjustment
        -> ستيريو كثيف (SGBM) -> دمج وتنضيف -> Mesh بطريقة Poisson
"""
import argparse, glob, itertools, os, sys, time
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot

EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


# ---------------------------------------------------------------- تحميل الصور
def load_images(folder, max_side):
    files = sorted(f for f in glob.glob(os.path.join(folder, '*')) if f.lower().endswith(EXT))
    if len(files) < 3:
        sys.exit('محتاج 3 صور على الأقل (الأحسن 15 لـ 40) في الفولدر: ' + folder)
    imgs, focal_mm = [], []
    for f in files:
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        if im is None:
            log('تخطيت ملف مش صورة:', f); continue
        h, w = im.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        imgs.append(im)
    h, w = imgs[0].shape[:2]
    # لازم كل الصور بنفس المقاس
    imgs = [cv2.resize(i, (w, h)) if i.shape[:2] != (h, w) else i for i in imgs]
    return files[:len(imgs)], imgs


def exif_f35(path):
    try:
        from PIL import Image
        ex = Image.open(path).getexif()
        v = ex.get_ifd(0x8769).get(41989) or ex.get(41989)
        return float(v) if v else None
    except Exception:
        return None


def guess_K(w, h, f_factor):
    f = f_factor * max(w, h)  # تقدير للبعد البؤري. موبايل عادة 0.8 لـ 1.3 من أكبر ضلع
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.]])


# ---------------------------------------------------------------- مميزات ومطابقة
def extract(imgs, nfeat):
    sift = cv2.SIFT_create(nfeatures=nfeat, contrastThreshold=0.01)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    kps, descs = [], []
    for i, im in enumerate(imgs):
        g = clahe.apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        k, d = sift.detectAndCompute(g, None)
        kps.append(np.float32([p.pt for p in k]).reshape(-1, 2)); descs.append(d)
        log(f'صورة {i+1}/{len(imgs)}: {len(k)} نقطة مميزة')
    return kps, descs


def match_pairs(kps, descs, K, window):
    n = len(kps)
    bf = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))  # FLANN أسرع بكتير من BF
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)] if n <= 20 else \
            [(i, (i + d) % n) for i in range(n) for d in range(1, window + 1)]
    out = {}
    for (i, j) in pairs:
        if i > j: i, j = j, i
        if (i, j) in out or descs[i] is None or descs[j] is None: continue
        m = bf.knnMatch(descs[i], descs[j], k=2)
        good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.8 * b.distance]
        if len(good) < 30: continue
        qi = np.array([g.queryIdx for g in good]); ti = np.array([g.trainIdx for g in good])
        try:
            E, mask = cv2.findEssentialMat(kps[i][qi], kps[j][ti], K, cv2.RANSAC, 0.999, 1.5)
        except cv2.error:
            continue
        if E is None or mask is None or E.shape != (3, 3): continue
        mask = mask.ravel().astype(bool)
        if mask.sum() >= 25:
            out[(i, j)] = (qi[mask], ti[mask])
    log(f'مطابقات ناجحة بين {len(out)} زوج صور من {len(pairs)}')
    return out


# ---------------------------------------------------------------- تقدير البعد البؤري
def estimate_focal(kps, matches, w, h, f0):
    """لو الصور مفيهاش EXIF: بنجرب بعد بؤري مختلف ونختار اللي بيخلي مصفوفة E سليمة (القيمتين المفردتين متساويتين)."""
    best_pairs = sorted(matches.items(), key=lambda kv: -len(kv[1][0]))[:30]
    Fs = []
    for (i, j), (qi, ti) in best_pairs:
        F, m = cv2.findFundamentalMat(kps[i][qi], kps[j][ti], cv2.FM_RANSAC, 1.0, 0.999)
        if F is not None and F.shape == (3, 3): Fs.append(F)
    if len(Fs) < 3: return f0
    grid = np.exp(np.linspace(np.log(0.45 * max(w, h)), np.log(3.0 * max(w, h)), 120))
    costs = []
    for f in grid:
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.]]); c = []
        for F in Fs:
            sv = np.linalg.svd(K.T @ F @ K, compute_uv=False)
            c.append((sv[0] - sv[1]) / (sv[0] + sv[1] + 1e-12))
        costs.append(np.median(c))
    f = float(grid[int(np.argmin(costs))])
    log(f'البعد البؤري المقدّر من الصور: {f:.0f}px (نسبة {f/max(w,h):.2f})')
    return f


# ---------------------------------------------------------------- Tracks
def build_tracks(kps, matches):
    off = np.cumsum([0] + [len(k) for k in kps])
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for (i, j), (qi, ti) in matches.items():
        for a, b in zip(qi, ti):
            ra, rb = find(off[i] + a), find(off[j] + b)
            if ra != rb: parent[ra] = rb
    groups = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    tracks = []
    for nodes in groups.values():
        obs = {}
        ok = True
        for nd in nodes:
            im = int(np.searchsorted(off, nd, side='right') - 1)
            if im in obs: ok = False; break  # تعارض: نقطتين من نفس الصورة
            obs[im] = nd - off[im]
        if ok and len(obs) >= 2:
            tracks.append(obs)
    log(f'عدد الـ tracks: {len(tracks)}')
    return tracks


# ---------------------------------------------------------------- هندسة
def proj_mat(K, R, t):
    return K @ np.hstack([R, t.reshape(3, 1)])


def tri_dlt(Ps, xs):
    A = []
    for P, x in zip(Ps, xs):
        A.append(x[0] * P[2] - P[0]); A.append(x[1] * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.array(A))
    X = vt[-1]
    return X[:3] / X[3] if abs(X[3]) > 1e-12 else None


def reproj_err(K, R, t, X, x):
    p = K @ (R @ X + t)
    if p[2] <= 0: return 1e9
    return float(np.linalg.norm(p[:2] / p[2] - x))


def max_angle(centers, X):
    v = [(c - X) / (np.linalg.norm(c - X) + 1e-12) for c in centers]
    best = 0
    for a, b in itertools.combinations(v, 2):
        best = max(best, np.degrees(np.arccos(np.clip(a @ b, -1, 1))))
    return best


class SfM:
    def __init__(self, kps, tracks, K):
        self.kps, self.tracks, self.K = kps, tracks, K
        self.cams = {}  # img -> (R, t)
        self.pts = {}   # track id -> X
        self.by_img = {}
        for tid, obs in enumerate(tracks):
            for im, k in obs.items():
                self.by_img.setdefault(im, []).append(tid)

    def center(self, im):
        R, t = self.cams[im]; return -R.T @ t

    def triangulate_new(self, max_err=3.0, min_angle=1.5):
        added = 0
        for tid, obs in enumerate(self.tracks):
            if tid in self.pts: continue
            reg = [im for im in obs if im in self.cams]
            if len(reg) < 2: continue
            Ps = [proj_mat(self.K, *self.cams[im]) for im in reg]
            xs = [self.kps[im][obs[im]] for im in reg]
            X = tri_dlt(Ps, xs)
            if X is None or not np.all(np.isfinite(X)): continue
            if any(reproj_err(self.K, *self.cams[im], X, x) > max_err for im, x in zip(reg, xs)): continue
            if max_angle([self.center(im) for im in reg], X) < min_angle: continue
            self.pts[tid] = X; added += 1
        return added

    def init_pair(self, matches):
        K = self.K
        for (i, j), (qi, ti) in sorted(matches.items(), key=lambda kv: -len(kv[1][0])):
            a, b = self.kps[i][qi], self.kps[j][ti]
            try:
                E, m = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
                if E is None or E.shape != (3, 3): continue
                n, R, t, m2 = cv2.recoverPose(E, a, b, K, mask=m.copy())
            except cv2.error:
                continue
            if n < 50: continue
            self.cams = {i: (np.eye(3), np.zeros(3)), j: (R, t.ravel())}
            self.pts = {}
            self.triangulate_new(max_err=2.0, min_angle=2.0)
            if len(self.pts) >= 50:
                log(f'بدأت بزوج الصور ({i},{j}) بـ {len(self.pts)} نقطة ثلاثية الأبعاد')
                return True
        return False

    def register_next(self):
        best, bestn = None, 0
        for im in range(len(self.kps)):
            if im in self.cams: continue
            n = sum(1 for tid in self.by_img.get(im, []) if tid in self.pts)
            if n > bestn: best, bestn = im, n
        if best is None or bestn < 12: return None
        tids = [t for t in self.by_img[best] if t in self.pts]
        X = np.float64([self.pts[t] for t in tids])
        x = np.float64([self.kps[best][self.tracks[t][best]] for t in tids])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, x, self.K, None, iterationsCount=3000,
                                                 reprojectionError=4.0, confidence=0.999,
                                                 flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 15 or len(inl) < 0.4 * len(tids):
            self.by_img[best] = []
            log(f'صورة {best} ما اتسجلتش (PnP فشل)')
            return -1
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(X[inl], x[inl], self.K, None, rvec, tvec)
        self.cams[best] = (cv2.Rodrigues(rvec)[0], tvec.ravel())
        log(f'سجلت صورة {best} ({len(inl)}/{len(tids)} نقطة صح)')
        return best

    # ---- Bundle adjustment
    def bundle(self, max_nfev=25, max_pts=25000):
        cam_ids = sorted(self.cams)
        free = [c for c in cam_ids[1:]] if len(cam_ids) > 1 else []
        ci = {c: k for k, c in enumerate(free)}
        tids = list(self.pts)
        if len(tids) > max_pts:
            rng = np.random.default_rng(0); tids = list(rng.choice(tids, max_pts, replace=False))
        obs = []  # (cam, ptidx, x, y)
        for pi, tid in enumerate(tids):
            for im, k in self.tracks[tid].items():
                if im in self.cams: obs.append((im, pi, *self.kps[im][k]))
        if not obs or not free: return
        cam_idx = np.array([o[0] for o in obs]); pt_idx = np.array([o[1] for o in obs])
        xy = np.array([[o[2], o[3]] for o in obs])
        fixed = {0: self.cams[cam_ids[0]]}
        K = self.K
        p0 = np.hstack([[K[0, 0] / 1000.0]] + [np.hstack([Rot.from_matrix(self.cams[c][0]).as_rotvec(), self.cams[c][1]]) for c in free]
                       + [np.float64([self.pts[t] for t in tids]).ravel()])
        nc = len(free) * 6 + 1  # أول عنصر = البعد البؤري (بنعايره مع الباقي)
        isfree = np.array([c in ci for c in cam_idx])
        cam_row = np.array([ci.get(c, 0) for c in cam_idx])
        R0, t0 = self.cams[cam_ids[0]]

        def fun(p):
            f = p[0] * 1000.0; C = p[1:nc].reshape(-1, 6); P = p[nc:].reshape(-1, 3)
            rv = C[cam_row, :3]; tv = C[cam_row, 3:]
            Rm = Rot.from_rotvec(rv).as_matrix()
            Xc = np.einsum('nij,nj->ni', Rm, P[pt_idx]) + tv
            # الكاميرا الأولى ثابتة
            Xc0 = P[pt_idx] @ R0.T + t0
            Xc = np.where(isfree[:, None], Xc, Xc0)
            z = np.where(np.abs(Xc[:, 2]) < 1e-9, 1e-9, Xc[:, 2])
            u = f * Xc[:, 0] / z + K[0, 2]; v = f * Xc[:, 1] / z + K[1, 2]
            return np.stack([u - xy[:, 0], v - xy[:, 1]], 1).ravel()
        m = len(obs) * 2
        S = lil_matrix((m, len(p0)), dtype=int)
        rows = np.arange(len(obs))
        S[:, 0] = 1
        for k in range(6):
            sel = isfree
            S[2 * rows[sel], 1 + cam_row[sel] * 6 + k] = 1; S[2 * rows[sel] + 1, 1 + cam_row[sel] * 6 + k] = 1
        for k in range(3):
            S[2 * rows, nc + pt_idx * 3 + k] = 1; S[2 * rows + 1, nc + pt_idx * 3 + k] = 1
        r0 = fun(p0)
        res = least_squares(fun, p0, jac_sparsity=S, loss='huber', f_scale=1.5, x_scale=1.0,
                            method='trf', max_nfev=max_nfev)
        C = res.x[1:nc].reshape(-1, 6); P = res.x[nc:].reshape(-1, 3)
        f_new = float(res.x[0]) * 1000.0
        if 0.3 * K[0, 0] < f_new < 4 * K[0, 0]:
            self.K = self.K.copy(); self.K[0, 0] = self.K[1, 1] = f_new
        log(f'البعد البؤري بعد المعايرة: {f_new:.0f}px')
        for c, k in ci.items():
            self.cams[c] = (Rot.from_rotvec(C[k, :3]).as_matrix(), C[k, 3:])
        for pi, tid in enumerate(tids): self.pts[tid] = P[pi]
        log(f'BA: خطأ الإسقاط RMS {np.sqrt(np.mean(r0**2)):.2f} -> {np.sqrt(np.mean(res.fun**2)):.2f} بكسل')

    def prune(self, max_err=2.0):
        drop = []
        for tid, X in self.pts.items():
            errs = [reproj_err(self.K, *self.cams[im], X, self.kps[im][k])
                    for im, k in self.tracks[tid].items() if im in self.cams]
            if len(errs) < 2 or np.median(errs) > max_err or max(errs) > 4 * max_err: drop.append(tid)
        for t in drop: del self.pts[t]
        log(f'شلت {len(drop)} نقطة غلط، فاضل {len(self.pts)}')

    def drop_bad_cameras(self, max_med=1.5):
        """بيشيل الكاميرات اللي اتسجلت غلط (خطأ الإسقاط بتاعها عالي) وبيعيد الحساب."""
        bad = []
        for im in list(self.cams)[1:]:
            e = [reproj_err(self.K, *self.cams[im], self.pts[t], self.kps[im][self.tracks[t][im]])
                 for t in self.by_img.get(im, []) if t in self.pts and im in self.tracks[t]]
            if len(e) < 15 or np.median(e) > max_med: bad.append(im)
        for im in bad: del self.cams[im]
        if bad:
            log('شلت كاميرات اتسجلت غلط:', bad)
            self.pts = {t: X for t, X in self.pts.items() if sum(1 for i in self.tracks[t] if i in self.cams) >= 2}
            self.bundle(30); self.prune(1.5)

    def run(self, matches):
        if not self.init_pair(matches):
            sys.exit('معرفتش أبدأ: الصور مش متشابهة كفاية أو مفيش حركة كاميرا كفاية. صوّر بزوايا أقرب لبعض مع تغطية.')
        self.bundle()
        k = 0
        while True:
            r = self.register_next()
            if r is None: break
            if r == -1: continue
            self.triangulate_new()
            k += 1
            if k % 3 == 0 or len(self.cams) < 8: self.bundle(15)
        self.triangulate_new(); self.bundle(40); self.prune(); self.bundle(20); self.prune(1.5)
        self.drop_bad_cameras()
        log(f'اتسجل {len(self.cams)} من {len(self.kps)} صورة، و {len(self.pts)} نقطة')


# ---------------------------------------------------------------- ستيريو كثيف
class PySfM:
    """SfM من pycolmap بنفس الواجهة اللي باقي الكود بيعتمد عليها."""

    def __init__(self, K, cams, pts):
        self.K = K
        self.cams = cams      # img index -> (R_cw, t_cw) يعني X_cam = R @ X + t
        self.pts = pts        # id -> X

    def center(self, im):
        R, t = self.cams[im]
        return -R.T @ t


def pycolmap_sfm(files, imgs, log=print, max_feat=8192):
    """SfM حقيقي بـ COLMAP (CPU). بيرجع (sfm, P, C) أو None لو pycolmap مش متاح/فشل."""
    try:
        import pycolmap
    except Exception as e:
        log('pycolmap مش متاح:', e)
        return None
    import tempfile, shutil
    work = tempfile.mkdtemp(prefix='p3d_sfm_')
    try:
        imgdir = os.path.join(work, 'images')
        os.makedirs(imgdir, exist_ok=True)
        names = []
        for n, f in enumerate(files):
            ext = os.path.splitext(f)[1].lower() or '.jpg'
            nm = 'im%04d%s' % (n, ext)
            shutil.copy(f, os.path.join(imgdir, nm))
            names.append(nm)
        db = os.path.join(work, 'db.db')
        opts = pycolmap.FeatureExtractionOptions()
        try:
            opts.sift.max_num_features = int(max_feat)
        except Exception:
            pass
        pycolmap.extract_features(db, imgdir, extraction_options=opts)
        pycolmap.match_exhaustive(db)
        recs = pycolmap.incremental_mapping(db, imgdir, os.path.join(work, 'sparse'))
        best = None
        for _, r in recs.items():
            if best is None or r.num_reg_images() > best.num_reg_images():
                best = r
        if best is None or best.num_reg_images() < 3:
            log('COLMAP ما قدرش يسجل الصور (تداخل قليل بين الصور)')
            return None
        ids = list(best.reg_image_ids())
        log('COLMAP: اتسجل %d من %d صورة، %d نقطة' % (len(ids), len(imgs), best.num_points3D()))
        cam0 = best.cameras[best.images[ids[0]].camera_id]
        K = np.array(cam0.calibration_matrix(), np.float64)
        h0, w0 = imgs[0].shape[:2]
        K[0, :] *= w0 / float(cam0.width); K[1, :] *= h0 / float(cam0.height)
        K[2, :] = [0, 0, 1]
        cams, pts, cols = {}, {}, []
        name_to_idx = {nm: i for i, nm in enumerate(names)}
        for im_id in ids:
            im = best.images[im_id]
            cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            R = np.array(cfw.rotation.matrix(), np.float64)
            t = np.array(cfw.translation, np.float64)
            cams[name_to_idx[im.name]] = (R, t)
        for pid, p in best.points3D.items():
            pts[pid] = np.array(p.xyz, np.float64)
            cols.append(np.array(p.color, np.float64) / 255.0)
        if len(pts) < 200:
            log('COLMAP: نقط قليلة جدا')
            return None
        return PySfM(K, cams, pts), np.array(list(pts.values())), np.array(cols)
    except Exception as e:
        log('COLMAP فشل:', e)
        return None
    finally:
        shutil.rmtree(work, ignore_errors=True)


def dense_cloud(sfm, imgs, max_disp, per_img_pairs=2):
    K = sfm.K; h, w = imgs[0].shape[:2]
    ids = sorted(sfm.cams)
    cen = {i: sfm.center(i) for i in ids}
    ptsA = np.float64(list(sfm.pts.values()))
    chosen = set()
    for i in ids:
        R, t = sfm.cams[i]
        cands = []
        for j in ids:
            if j == i: continue
            d = R @ (cen[j] - cen[i])
            dist = np.linalg.norm(cen[j] - cen[i])
            # زاوية بين الكاميرتين من وجهة نظر مركز الجسم
            c0 = ptsA.mean(0)
            a = np.degrees(np.arccos(np.clip(((cen[i] - c0) @ (cen[j] - c0)) /
                           (np.linalg.norm(cen[i] - c0) * np.linalg.norm(cen[j] - c0) + 1e-9), -1, 1)))
            if 3 <= a <= 40 and abs(d[0]) > 1.5 * abs(d[1]) and d[0] > 0:
                cands.append((abs(a - 10), j))
        for _, j in sorted(cands)[:per_img_pairs]:
            chosen.add((i, j))
    log(f'ستيريو كثيف على {len(chosen)} زوج')
    all_pts, all_col, all_tag = [], [], []
    mV, mC, mF = [], [], []
    voff = 0
    mesh_stride = max(1, len(chosen) // 12) if chosen else 1
    pair_k = -1
    sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=max(16, (max_disp // 16) * 16), blockSize=5,
                               P1=8 * 3 * 25, P2=32 * 3 * 25, disp12MaxDiff=1, uniquenessRatio=12,
                               speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_HH)
    for (i, j) in sorted(chosen):
        pair_k += 1
        Ri, ti = sfm.cams[i]; Rj, tj = sfm.cams[j]
        Rr = (Rj @ Ri.T).astype(np.float64); Tr = (tj - Rr @ ti).reshape(3, 1).astype(np.float64)
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K, np.zeros(5), K, np.zeros(5), (w, h), Rr, Tr, flags=0, alpha=0)
        if abs(P2[1, 3]) > abs(P2[0, 3]): continue
        m1 = cv2.initUndistortRectifyMap(K, None, R1, P1, (w, h), cv2.CV_32FC1)
        m2 = cv2.initUndistortRectifyMap(K, None, R2, P2, (w, h), cv2.CV_32FC1)
        a = cv2.remap(imgs[i], *m1, cv2.INTER_LINEAR); b = cv2.remap(imgs[j], *m2, cv2.INTER_LINEAR)
        disp = sg.compute(a, b).astype(np.float32) / 16.0
        valid = disp > 1.0
        # مرحلة تصفية: ندي النقط اللي مش على سطح الصورة (أسود تمامًا بعد الريماب) استبعاد
        valid &= (cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) > 0)
        xyz = cv2.reprojectImageTo3D(disp, Q)
        Xr = xyz[valid]; col = a[valid][:, ::-1] / 255.0
        Xc = Xr @ R1  # = R1^T x
        Xw = (Xc - ti) @ Ri  # = Ri^T (X - t)
        # فلترة العمق حسب سحابة الـ SfM
        lo, hi = np.percentile(np.linalg.norm(ptsA - cen[i], axis=1), [1, 99])
        d = np.linalg.norm(Xw - cen[i], axis=1)
        ok = np.isfinite(d) & (d > 0.5 * lo) & (d < 1.6 * hi)
        # لازم النقطة تكون جوه صندوق سحابة الـ SfM (بعد توسيعه) عشان نمنع الشوائب البعيدة
        lo3, hi3 = np.percentile(ptsA, 3, axis=0), np.percentile(ptsA, 97, axis=0)
        pad = 0.35 * (hi3 - lo3)
        ok &= np.all((Xw > lo3 - pad) & (Xw < hi3 + pad), axis=1)
        all_pts.append(Xw[ok]); all_col.append(col[ok]); all_tag.append(np.full(ok.sum(), len(all_pts)))
        if pair_k % mesh_stride == 0 and ok.sum() > 500:
            Xg = (xyz.reshape(-1, 3) @ R1 - ti) @ Ri
            keep = np.zeros(h * w, bool); keep[valid.ravel()] = ok
            keep = keep.reshape(h, w)
            step = 4
            sub = keep[::step, ::step]
            Vg = Xg.reshape(h, w, 3)[::step, ::step]
            Cg = a[::step, ::step][:, :, ::-1] / 255.0
            hh, ww = sub.shape
            idx = -np.ones((hh, ww), np.int64)
            vs, cs = np.where(sub)
            if len(vs) > 100:
                idx[vs, cs] = np.arange(len(vs))
                a0 = idx[:-1, :-1]; a1 = idx[:-1, 1:]; a2 = idx[1:, :-1]; a3 = idx[1:, 1:]
                g = (a0 >= 0) & (a1 >= 0) & (a2 >= 0) & (a3 >= 0)
                if g.sum() > 100:
                    t1 = np.stack([a0[g], a1[g], a3[g]], 1)
                    t2 = np.stack([a0[g], a3[g], a2[g]], 1)
                    mF.append(np.vstack([t1, t2]) + voff)
                    mV.append(Vg[vs, cs]); mC.append(Cg[vs, cs])
                    voff += len(vs)
        log(f'  زوج ({i},{j}): {ok.sum()} نقطة')
    if not all_pts or sum(len(x) for x in all_pts) < 1000: return None, None, None
    P, C, T = np.vstack(all_pts), np.vstack(all_col), np.concatenate(all_tag)
    if len(P) < 1000: return None, None, None
    # تصويت: النقطة تفضل بس لو اتشافت من زوجين مختلفين على الأقل في نفس المكان
    vox = np.linalg.norm(np.percentile(P, 98, axis=0) - np.percentile(P, 2, axis=0)) / 250
    key = np.floor(P / vox).astype(np.int64)
    kid = (key[:, 0] * 1000003 + key[:, 1]) * 1000003 + key[:, 2]
    u, inv = np.unique(kid, return_inverse=True)
    pairs_seen = np.unique(np.stack([inv, T], 1), axis=0)
    cnt = np.bincount(pairs_seen[:, 0], minlength=len(u))
    keep = cnt[inv] >= 2
    log(f'التصويت بين الأزواج: {keep.sum()} من {len(P)} نقطة اتأكدت')
    mesh_data = None
    if mV and sum(len(x) for x in mF) > 2000:
        mesh_data = (np.vstack(mV), np.vstack(mC), np.vstack(mF).astype(np.int64))
        log(f'سطح من خرائط العمق: {len(mesh_data[0])} رأس، {len(mesh_data[2])} مثلث')
    return P[keep], C[keep], mesh_data


# ---------------------------------------------------------------- Mesh وتصدير
def sparse_colors(sfm, imgs):
    P, C = [], []
    for tid, X in sfm.pts.items():
        cs = [imgs[im][min(imgs[im].shape[0]-1, int(sfm.kps[im][k][1])),
                      min(imgs[im].shape[1]-1, int(sfm.kps[im][k][0]))][::-1]
              for im, k in sfm.tracks[tid].items() if im in sfm.cams]
        P.append(X); C.append(np.mean(cs, 0) / 255.0)
    return np.array(P), np.array(C)


def _diag(P):
    P = np.asarray(P)
    return float(np.linalg.norm(np.percentile(P, 98, axis=0) - np.percentile(P, 2, axis=0)))


def voxel_down(P, C, vox):
    """تخفيف السحابة بشبكة مكعبات (بدون Open3D)."""
    P = np.asarray(P, np.float64); C = np.asarray(C, np.float64)
    if len(P) == 0:
        return P, C
    key = np.floor(P / max(vox, 1e-9)).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = int(inv.max()) + 1
    Pv = np.zeros((n, 3)); Cv = np.zeros((n, 3))
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    np.add.at(Pv, inv, P); np.add.at(Cv, inv, C)
    return Pv / cnt[:, None], Cv / cnt[:, None]


def clean_cloud(P, C):
    """تنضيف السحابة: تخفيف + شيل النقط الشاردة (بدون Open3D)."""
    P = np.asarray(P, np.float64); C = np.asarray(C, np.float64)
    d = _diag(P)
    if d <= 0 or len(P) < 20:
        return P, np.clip(C, 0, 1)
    P, C = voxel_down(P, C, d / 600.0)
    if len(P) > 150000:
        sel = np.random.default_rng(0).choice(len(P), 150000, replace=False)
        P, C = P[sel], C[sel]
    if len(P) >= 100:
        from scipy.spatial import cKDTree
        tree = cKDTree(P)
        dist, _ = tree.query(P, k=min(9, len(P)))
        md = dist[:, 1:].mean(1)
        keep = md < md.mean() + 2.0 * md.std()
        if keep.sum() >= 50:
            P, C = P[keep], C[keep]
    log(f'سحابة بعد التنضيف: {len(P)} نقطة')
    return P, np.clip(C, 0, 1)


def vertex_normals(V, F):
    N = np.zeros_like(V)
    if F is None or len(F) == 0:
        return N
    a = V[F[:, 0]]; b = V[F[:, 1]]; c = V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.maximum(ln, 1e-12)


def write_ply(path, V, C, F=None):
    V = np.asarray(V, np.float32)
    col = np.clip(np.asarray(C, np.float64) * 255, 0, 255).astype(np.uint8)
    n = len(V)
    head = ['ply', 'format binary_little_endian 1.0', f'element vertex {n}',
            'property float x', 'property float y', 'property float z',
            'property uchar red', 'property uchar green', 'property uchar blue']
    if F is not None and len(F):
        head += [f'element face {len(F)}', 'property list uchar int vertex_indices']
    head.append('end_header')
    with open(path, 'wb') as fh:
        fh.write(('\n'.join(head) + '\n').encode())
        rec = np.empty(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
        rec['x'], rec['y'], rec['z'] = V[:, 0], V[:, 1], V[:, 2]
        rec['r'], rec['g'], rec['b'] = col[:, 0], col[:, 1], col[:, 2]
        fh.write(rec.tobytes())
        if F is not None and len(F):
            fr = np.empty(len(F), dtype=[('n', 'u1'), ('i', '<i4', (3,))])
            fr['n'] = 3
            fr['i'] = np.asarray(F, np.int32)
            fh.write(fr.tobytes())


def write_obj(path, V, C, F):
    with open(path, 'w') as fh:
        col = np.clip(np.asarray(C, np.float64), 0, 1)
        for p, c in zip(V, col):
            fh.write('v %.6f %.6f %.6f %.4f %.4f %.4f\n' % (p[0], p[1], p[2], c[0], c[1], c[2]))
        for f in F:
            fh.write('f %d %d %d\n' % (int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1))


def decimate(V, C, F, max_faces=150000):
    if F is None or len(F) <= max_faces:
        return V, C, F
    sel = np.random.default_rng(0).choice(len(F), max_faces, replace=False)
    F = np.asarray(F)[sel]
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return np.asarray(V)[used], np.asarray(C)[used], remap[F]


def filter_faces(V, C, F, k=2.2):
    """بيشيل المثلثات الطويلة والقطع اللي بره الجسم (spikes) قبل العرض."""
    if F is None or len(F) < 10:
        return V, C, F
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64); C = np.asarray(C, np.float64)

    def _edges(faces):
        a, b, c = V[faces[:, 0]], V[faces[:, 1]], V[faces[:, 2]]
        return np.stack([np.linalg.norm(a - b, axis=1), np.linalg.norm(b - c, axis=1),
                         np.linalg.norm(c - a, axis=1)], 1)

    for _ in range(2):
        if len(F) < 200:
            break
        e = _edges(F)
        mx = e.max(1)
        thr = k * float(np.median(mx))
        keep = mx < max(thr, 1e-9)
        # بعد كده: نقط بعيدة عن مركز الجسم نفسه
        cen = V[F].mean(1)
        c0 = np.median(cen, 0)
        d = np.linalg.norm(cen - c0, axis=1)
        dthr = 1.8 * float(np.percentile(d, 90)) + 1e-9
        keep &= d < dthr
        if keep.sum() < 200:
            break
        F = F[keep]

    used = np.unique(F)
    if len(used) < 3:
        return V, C, F
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], C[used], remap[F]


def o3d_mesh(P, C, depth=9, density_q=0.06):
    """سطح مصمت بـ Poisson reconstruction لو open3d متاح. بيرجع None لو مش متاح."""
    try:
        import open3d as o3d
        from scipy.spatial import cKDTree
    except Exception:
        return None
    P = np.asarray(P, np.float64); C = np.clip(np.asarray(C, np.float64), 0, 1)
    if len(P) < 2000:
        return None
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(P)
    pcd.colors = o3d.utility.Vector3dVector(C)
    r = float(np.percentile(np.linalg.norm(P - np.median(P, 0), axis=1), 90)) + 1e-9
    vox = max(r * 0.006, 1e-5)
    pcd = pcd.voxel_down_sample(vox)
    try:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=24, std_ratio=2.0)
    except Exception:
        pass
    if len(pcd.points) < 1500:
        return None
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
    pcd.orient_normals_towards_camera_location(P.mean(0))
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth, scale=1.05, linear_fit=False)
    dens = np.asarray(dens)
    if len(dens):
        mesh.remove_vertices_by_mask(dens < float(np.quantile(dens, density_q)))
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
    if len(F) < 200:
        return None
    tree = cKDTree(np.asarray(pcd.points))
    d, idx = tree.query(V)
    Cc = np.asarray(pcd.colors)[idx]
    # شيل المثلثات اللي ملهاش نقط قريبة (شظايا) والطويلة
    cen = V[F].mean(1)
    dc, _ = tree.query(cen)
    med = float(np.median(dc)) + 1e-9
    keep = dc < 4.0 * med
    if keep.sum() > 200:
        F = F[keep]
        used = np.unique(F)
        remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
        V, Cc, F = V[used], Cc[used], remap[F]
    return V, Cc, F.astype(np.int64)


def keep_main_parts(V, C, F, min_frac=0.08):
    """بيشيل الشظايا المنفصلة: بيسيب المكونات المتصلة الكبيرة بس (8% من أكبر مكون أو أكتر)."""
    V = np.asarray(V, np.float64); C = np.asarray(C, np.float64); F = np.asarray(F, np.int64)
    if F is None or len(F) < 500:
        return V, C, F
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
    except Exception:
        return V, C, F
    n = len(V)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    tl = lab[F[:, 0]]
    counts = np.bincount(tl, minlength=lab.max() + 1)
    keep_lab = counts >= max(min_frac * counts.max(), 300)
    keep = keep_lab[tl]
    if keep.sum() < 500:
        return V, C, F
    F = F[keep]
    used = np.unique(F)
    remap = -np.ones(n, np.int64)
    remap[used] = np.arange(len(used))
    return V[used], C[used], remap[F]


def _cam_setup(az, el, W, H, fov=0.85):
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    cam = d * 3.0
    zc = -cam / np.linalg.norm(cam)
    up = np.array([0.0, 0.0, 1.0])
    if abs(zc @ up) > 0.98:
        up = np.array([0.0, 1.0, 0.0])
    xc = np.cross(up, zc); xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    return cam, np.stack([xc, yc, zc]), 1.0 / np.tan(fov / 2) * min(W, H) * 0.5


def _raster_tris(V, N, C, T, W, H, az, el, fov=0.85):
    """رسم المش كمثلثات مصمتة (z-buffer) - عشان يطلع سطح مش نقط."""
    cam, M, f = _cam_setup(az, el, W, H, fov)
    Xc = (V - cam) @ M.T
    z = Xc[:, 2]
    px = f * Xc[:, 0] / np.where(np.abs(z) < 1e-9, 1e-9, z) + W / 2
    py = H / 2 - f * Xc[:, 1] / np.where(np.abs(z) < 1e-9, 1e-9, z)
    Nc = N @ M.T
    L = np.array([0.35, 0.45, 0.82]); L /= np.linalg.norm(L)
    img = np.zeros((H, W, 3), np.float32)
    zb = np.full((H, W), 1e9, np.float32)
    for k in range(len(T)):
        i0, i1, i2 = int(T[k, 0]), int(T[k, 1]), int(T[k, 2])
        if z[i0] <= 0.2 or z[i1] <= 0.2 or z[i2] <= 0.2:
            continue
        x0, y0, x1, y1, x2, y2 = px[i0], py[i0], px[i1], py[i1], px[i2], py[i2]
        minx = int(max(min(x0, x1, x2), 0)); maxx = int(min(max(x0, x1, x2) + 1, W - 1))
        miny = int(max(min(y0, y1, y2), 0)); maxy = int(min(max(y0, y1, y2) + 1, H - 1))
        if minx > maxx or miny > maxy:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        X, Y = np.meshgrid(np.arange(minx, maxx + 1) + 0.5, np.arange(miny, maxy + 1) + 0.5)
        w0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / den
        w1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / den
        w2 = 1.0 - w0 - w1
        m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not m.any():
            continue
        zz = w0 * z[i0] + w1 * z[i1] + w2 * z[i2]
        sub = zb[miny:maxy + 1, minx:maxx + 1]
        upd = m & (zz < sub)
        if not upd.any():
            continue
        sub[upd] = zz[upd]
        nx = w0 * Nc[i0, 0] + w1 * Nc[i1, 0] + w2 * Nc[i2, 0]
        ny = w0 * Nc[i0, 1] + w1 * Nc[i1, 1] + w2 * Nc[i2, 1]
        nz = w0 * Nc[i0, 2] + w1 * Nc[i1, 2] + w2 * Nc[i2, 2]
        sh = 0.40 + 0.70 * np.abs(nx * L[0] + ny * L[1] + nz * L[2])
        col = (w0[..., None] * C[i0] + w1[..., None] * C[i1] + w2[..., None] * C[i2]) * sh[..., None]
        blk = img[miny:maxy + 1, minx:maxx + 1]
        blk[upd] = np.clip(col[upd], 0, 1)
    return img


def _render_view(V, N, C, W, H, az, el, fov=0.85, splat=2):
    """احتياطي: رسم بالنقط لو مفيش مثلثات."""
    cam, M, f = _cam_setup(az, el, W, H, fov)
    Xc = (V - cam) @ M.T
    z = Xc[:, 2]
    ok = z > 0.2
    if ok.sum() < 10:
        return np.zeros((H, W, 3), np.float32)
    px = f * Xc[:, 0] / np.where(np.abs(z) < 1e-9, 1e-9, z) + W / 2
    py = H / 2 - f * Xc[:, 1] / np.where(np.abs(z) < 1e-9, 1e-9, z)
    Nc = N @ M.T
    L = np.array([0.35, 0.45, 0.82]); L /= np.linalg.norm(L)
    sh = 0.40 + 0.70 * np.abs(Nc @ L)
    img = np.zeros((H, W, 3), np.float32)
    order = np.argsort(-z)
    sel = order[ok[order]]
    xs = np.clip(np.round(px[sel]).astype(int), 0, W - 1)
    ys = np.clip(np.round(py[sel]).astype(int), 0, H - 1)
    c = np.clip(C[sel] * sh[sel][:, None], 0, 1)
    for dx, dy in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
        img[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)] = c
    return img


def render_preview(V, N, C, out, W=420, H=380, T=None):
    """معاينة: تلات زوايا للموديل نفسه (مش نقط مبعترة)."""
    from PIL import Image
    V = np.asarray(V, np.float64); N = np.asarray(N, np.float64); C = np.asarray(C, np.float64)
    if len(V) == 0:
        return
    c0 = np.median(V, 0)
    r = float(np.percentile(np.linalg.norm(V - c0, axis=1), 96)) + 1e-9
    Vn = (V - c0) / r
    views = ((np.radians(30), np.radians(15)), (np.radians(110), np.radians(15)), (np.radians(200), np.radians(20)))
    if T is not None and len(T):
        imgs = [_raster_tris(Vn, N, C, T, W, H, az, el) for az, el in views]
    else:
        imgs = [_render_view(Vn, N, C, W, H, az, el) for az, el in views]
    canvas = np.hstack(imgs)
    Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8)).save(os.path.join(out, 'preview.png'))
    log('معاينة -> preview.png')


def export_viewer(V, C, T, out, max_verts=60000):
    """ملف المعاين: int32 ver=2, nv, nt ثم رؤوس float32، نورمال float32، ألوان uint8، مثلثات int32."""
    V = np.asarray(V, np.float32)
    C = np.asarray(C, np.float32)
    T = np.asarray(T, np.int32) if T is not None else np.zeros((0, 3), np.int32)
    if len(T) and len(V) > max_verts:
        V, C, T = decimate(V, C, T, max_faces=max_verts * 2)
        V = np.asarray(V, np.float32); C = np.asarray(C, np.float32); T = np.asarray(T, np.int32)
    Nn = vertex_normals(V, T).astype(np.float32)
    c = np.median(V, 0)
    r = float(np.percentile(np.linalg.norm(V - c, axis=1), 99)) + 1e-9
    V = ((V - c) / r).astype(np.float32)
    col8 = np.clip(C * 255, 0, 255).astype(np.uint8)
    pad = (-len(col8) * 3) % 4
    with open(os.path.join(out, 'viewer.bin'), 'wb') as fh:
        fh.write(np.array([2, len(V), len(T)], np.int32).tobytes())
        fh.write(V.tobytes()); fh.write(Nn.tobytes()); fh.write(col8.tobytes())
        if pad:
            fh.write(b'\0' * pad)
        if len(T):
            fh.write(T.tobytes())
    log(f'المعاين: {len(V)} رأس، {len(T)} مثلث')


def finalize(P, C, out, depth, do_mesh, sfm=None, imgs=None, mesh_data=None):
    P, C = clean_cloud(P, C)
    write_ply(os.path.join(out, 'cloud.ply'), P, C)
    log(f'سحابة النقط النهائية: {len(P)} نقطة -> cloud.ply')
    V = Cc = F = None
    if do_mesh:
        got = o3d_mesh(P, C)
        if got is not None:
            V, Cc, F = got
            log(f'سطح Poisson: {len(V)} رأس، {len(F)} مثلث')
    if V is None and do_mesh and mesh_data is not None:
        V, Cc, F = mesh_data
        V, Cc, F = filter_faces(np.asarray(V, np.float64), np.asarray(Cc, np.float64), np.asarray(F, np.int64))
        V, Cc, F = keep_main_parts(V, Cc, F)
        V, Cc, F = decimate(V, Cc, F, 150000)
        if len(F) >= 500 and len(V) >= 300:
            write_ply(os.path.join(out, 'mesh.ply'), V, Cc, F)
            write_obj(os.path.join(out, 'mesh.obj'), V, Cc, F)
            log(f'المش: {len(V)} رأس، {len(F)} مثلث -> mesh.ply / mesh.obj')
        else:
            V = None
    if V is not None:
        export_viewer(V, Cc, F, out)
        render_preview(V, vertex_normals(V, F), Cc, out, T=F)
    else:
        log('مفيش سطح، هعرض سحابة النقط')
        export_viewer(P, C, None, out)
        render_preview(P, np.zeros_like(P), C, out)
    return (P, C), (None if V is None else (V, Cc, F))


def video_to_frames(video, folder, n=40):
    """بيطلّع n إطار من الفيديو: بيقسمه لـ n فترة وياخد أوضح إطار (أقل بلور) في كل فترة."""
    os.makedirs(folder, exist_ok=True)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < n: sys.exit('الفيديو قصير أو مش بيتقرا (' + video + ')')
    bounds = np.linspace(0, total, n + 1).astype(int); saved = 0
    for k in range(n):
        best, bs = None, -1
        for idx in np.linspace(bounds[k], bounds[k + 1] - 1, 6).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)); ok, fr = cap.read()
            if not ok: continue
            sc = cv2.Laplacian(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            if sc > bs: best, bs = fr, sc
        if best is not None:
            cv2.imwrite(os.path.join(folder, f'frame_{saved:03d}.jpg'), best, [cv2.IMWRITE_JPEG_QUALITY, 95]); saved += 1
    cap.release(); log(f'طلّعت {saved} إطار من الفيديو -> {folder}')


def preview(pc, cams_c, out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = np.asarray(pc.points); C = np.asarray(pc.colors)
    if len(P) > 60000:
        s = np.random.default_rng(0).choice(len(P), 60000, replace=False); P, C = P[s], C[s]
    fig = plt.figure(figsize=(15, 5))
    c0 = np.median(P, 0)
    for k, (el, az) in enumerate([(20, 30), (20, 120), (80, 0)]):
        ax = fig.add_subplot(1, 3, k + 1, projection='3d')
        ax.scatter(*P.T, c=C, s=0.4); ax.view_init(el, az)
        if len(cams_c): ax.scatter(*np.array(cams_c).T, c='r', s=15)
        ax.set_axis_off()
        r = np.percentile(np.abs(P - c0), 98)
        ax.set_xlim(c0[0] - r, c0[0] + r); ax.set_ylim(c0[1] - r, c0[1] + r); ax.set_zlim(c0[2] - r, c0[2] + r)
    fig.savefig(os.path.join(out, 'preview.png'), dpi=110, bbox_inches='tight'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='صور متعددة -> موديل ثري دي')
    ap.add_argument('images', help='فولدر الصور، أو ملف فيديو (mp4/mov/avi...)')
    ap.add_argument('--frames', type=int, default=40, help='لو الإدخال فيديو: عدد الإطارات اللي تتاخد منه')
    ap.add_argument('-o', '--out', default='output', help='فولدر النتيجة')
    ap.add_argument('--size', type=int, default=1200, help='أكبر ضلع للصورة بالبكسل (الافتراضي 1200)')
    ap.add_argument('--focal', type=float, default=None, help='البعد البؤري كنسبة من أكبر ضلع. لو مش محدد: بيتقرا من EXIF، ولو مفيش بيفترض 0.85 (موبايل عادي)')
    ap.add_argument('--focal-auto', dest='focal_auto', action='store_true', help='تجريبي: تقدير البعد البؤري من الصور (مش دقيق، مش مفعّل افتراضي)')
    ap.add_argument('--features', type=int, default=5000)
    ap.add_argument('--no-dense', action='store_true', help='من غير ستيريو كثيف (أسرع، أقل تفاصيل)')
    ap.add_argument('--no-mesh', action='store_true', help='سحابة نقط بس من غير مش')
    ap.add_argument('--depth', type=int, default=8, help='دقة Poisson (7 تقيل أقل، 9 أدق)')
    ap.add_argument('--reuse', action='store_true', help='استخدم نتيجة SfM المحفوظة من تشغيلة سابقة (لتجربة إعدادات الكثيف/المش بسرعة)')
    ap.add_argument('--max-disp', type=int, default=160)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.isfile(a.images):
        fr = os.path.join(a.out, 'frames'); video_to_frames(a.images, fr, a.frames); a.images = fr
    files, imgs = load_images(a.images, a.size)
    h, w = imgs[0].shape[:2]
    fac = a.focal
    if fac is None:
        f35 = exif_f35(files[0])
        if f35:
            fac = f35 * np.hypot(w, h) / 43.267 / max(w, h); log(f'البعد البؤري من EXIF: ما يعادل {f35:.0f}مم -> نسبة {fac:.2f}')
        else:
            fac = 0.85; log('مفيش EXIF: افترضت بعد بؤري 0.85 (البرنامج بيعدّله تلقائي أثناء الحساب)')
    K = guess_K(w, h, fac)
    log(f'{len(imgs)} صورة، مقاس {w}x{h}، البعد البؤري المفترض {K[0,0]:.0f}px')
    cache = os.path.join(a.out, 'sfm_cache.pkl')
    P = C = None
    sfm = None
    got = pycolmap_sfm(files, imgs, log, max_feat=max(4096, a.features))
    if got is not None:
        sfm, P, C = got
    if sfm is not None:
        kps = tracks = matches = None
    elif a.reuse and os.path.exists(cache):
        kps = tracks = matches = None
    else:
        kps, descs = extract(imgs, a.features)
        matches = match_pairs(kps, descs, K, 8)
        if a.focal_auto:
            f = estimate_focal(kps, matches, w, h, K[0, 0]); K = guess_K(w, h, f / max(w, h))
        tracks = build_tracks(kps, matches)
    if sfm is None:
        if a.reuse and os.path.exists(cache):
            import pickle; sfm = pickle.load(open(cache, 'rb')); log('استخدمت نتيجة SfM المحفوظة')
        else:
            sfm = SfM(kps, tracks, K); sfm.run(matches)
            import pickle; pickle.dump(sfm, open(cache, 'wb'))
        if len(sfm.cams) < 3: sys.exit('اتسجل أقل من 3 صور. صوّر تاني بتداخل أكبر.')
        P, C = sparse_colors(sfm, imgs)
    else:
        log('استخدمت COLMAP للـ SfM')
        if len(sfm.cams) < 6 or len(sfm.pts) < 2000:
            log('⚠️ الصور متداخلة قليلة أو الجسم مش واضح. صوّر تاني: لف حوالين الجسم بخطوات صغيرة، خلفية هادية، وإضاءة ثابتة.')
    Md = None
    if not a.no_dense:
        try:
            Pd, Cd, Md = dense_cloud(sfm, imgs, a.max_disp)
        except Exception as e:
            log('الستيريو الكثيف فشل:', e); Pd = Cd = Md = None
        if Pd is not None and len(Pd) > 2000: P, C = np.vstack([P, Pd]), np.vstack([C, Cd])
        else: log('الستيريو الكثيف ما طلعش نقط كفاية، هكمل بالنقط المتفرقة')
    pc, mesh = finalize(P, C, a.out, a.depth, not a.no_mesh, sfm=sfm, imgs=imgs, mesh_data=Md)
    cams_c = [sfm.center(i) for i in sorted(sfm.cams)]
    np.savetxt(os.path.join(a.out, 'cameras.txt'), np.array(cams_c), header='مراكز الكاميرات x y z')
    log('خلصنا. شوف فولدر', a.out)


if __name__ == '__main__':
    main()
