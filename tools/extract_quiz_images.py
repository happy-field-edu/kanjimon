"""手書きノートの写真 → クイズ画像（256x256 白背景PNG）

使い方:
  pdfimages -j "<PDF>" <作業フォルダ>/p
  python3 tools/extract_quiz_images.py <作業フォルダ> <出力フォルダ> [ページ番号 ...]

マス線は「色」で消す（鉛筆=灰色 / マス線=水色）。
「細長い線を消す」という形での判定は、字の横画・縦画まで削るので使わないこと。
"""
import sys, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

# 各ページの四隅の字のおよその中心（ページの高さを1400としたときのx,y）
# 順に 左上 / 右上 / 左下(4行目) / 右下(4行目)
CORNERS = {
    1: ((95,140), (910,85),  (73,795),  (905,780)),
    2: ((147,132),(868,60),  (105,757), (885,738)),
    3: ((47,68),  (815,78),  (79,765),  (819,787)),
    4: ((72,75),  (878,138), (67,770),  (865,812)),
    5: ((70,78),  (868,152), (115,765), (903,785)),
    6: ((140,152),(915,68),  (135,750), (922,750)),
    7: ((107,172),(837,182), (122,837), (827,838)),
    8: ((150,170),(838,148), (160,762), (822,765)),
    9: ((60,75),  (862,75),  (62,765),  (860,768)),
}
ROWS, COLS = 4, 8
CORE = 0.80      # ページの筆圧に対して、これ以上濃い芯がある塊を字の画とみなす

# 筆圧がとても薄く、消し跡と重なっている画だけ手で位置を指定する
# 字の名前: [(始点x,y, 終点x,y, 太さ), ...]  座標は CORNERS と同じ（高さ1400）
FAINT_STROKES = {
    "q405_4": [(567,767, 550,783, 7), (566,786, 547,803, 7), (569,808, 546,826, 8)],   # 形の「彡」
    "q406_2": [(629,359, 594,396, 4)],                                                 # 考の長い払いの先
}
# 上の線以外を白にする範囲（このx座標より右）
FAINT_ONLY_RIGHT_OF = {"q405_4": 544.5}
# 濃く残った消し跡を白にする範囲 (x0, y0, x1, y1)
ERASE = {"q208_2": (857, 232, 867, 249.5), "q403_3": (348.5, 572, 360, 594)}

# 消し跡が字の線につながっている字。濃い芯のすぐ近くだけを残す（目で見て選んだもの）
SMUDGY = set("""q102_4 q103_3 q105_2 q105_3 q201_1 q203_1 q203_2 q204_3 q206_1 q206_3 q207_3 q207_4
q208_1 q208_2 q303_2 q303_3 q303_4 q406_2 q506_3 q507_2""".split())

def ink_map(rgb):
    """鉛筆の濃さ 0..1。彩度のぶんを差し引くので水色のマス線はほぼ0になる。"""
    a = rgb.astype(np.float32)
    v, mn = a.max(2), a.min(2)
    small = v[::8, ::8]                                   # 紙の明るさ（影のムラ）を推定
    bg = ndi.gaussian_filter(ndi.percentile_filter(small, 80, size=25), 6)
    bg = ndi.zoom(bg, (v.shape[0]/bg.shape[0], v.shape[1]/bg.shape[1]), order=1)
    ink = 1 - v/np.maximum(bg, 1) - 1.0*(v-mn)/np.maximum(bg, 1)
    return np.clip(ndi.gaussian_filter(ink, 0.8), 0, 1)

def drop_strays(m, boxes, area, far):
    """字から離れた小さな点（紙の汚れ）を外す"""
    big = max(area[i] for i in m) if m else 0
    res = []
    for i in m:
        a = boxes[i]
        gap = min([max(max(boxes[o][0].start-a[0].stop, a[0].start-boxes[o][0].stop, 0),
                       max(boxes[o][1].start-a[1].stop, a[1].start-boxes[o][1].stop, 0))
                   for o in m if o != i] or [0])
        if not (area[i] < big*.12 and gap > far):
            res.append(i)
    return res

def add_faint(g, ink, sl, k, ax, ay, bx, by, t):
    """指定した線の帯のなかだけ、その線自身の濃さを基準にして拾う"""
    im = Image.new("L", g.shape[::-1], 0)
    oy, ox = sl[0].start, sl[1].start
    ImageDraw.Draw(im).line([(ax*k-ox, ay*k-oy), (bx*k-ox, by*k-oy)], fill=1, width=int(t*k))
    band = np.asarray(im) > 0
    hi = np.percentile(ink[band], 80)
    return np.where(band, np.clip((ink-hi*.5)/(hi*.4), 0, 1), g)

def process(page, src, out):
    im = Image.open(src).convert("RGB")
    k = im.height/1400
    ink = ink_map(np.asarray(im))
    # 濃い芯をもつ塊だけ採用（うすい黒ずみ・裏うつりは芯がないので落ちる）
    lbl, n = ndi.label(ink > 0.20, structure=np.ones((3, 3)))
    idx = np.arange(1, n+1)
    level = np.median(ink[ink > 0.30])                    # このページの筆圧（薄いページほど小さい）
    core = ndi.sum(ink > min(0.36, level*CORE), lbl, idx)
    area = ndi.sum(np.ones_like(ink), lbl, idx)
    boxes = ndi.find_objects(lbl)
    com = ndi.center_of_mass(np.ones_like(ink), lbl, idx)
    keep = [i for i in range(n) if core[i] >= 6*k and area[i] >= 25*k]

    tl, tr, bl, br = [np.array(c)*k for c in CORNERS[page]]
    cen = np.array([[(tl*(1-c/7)+tr*c/7)*(1-r/3) + (bl*(1-c/7)+br*c/7)*r/3
                     for c in range(COLS)] for r in range(ROWS)]).reshape(-1, 2)
    pitch = np.array([np.linalg.norm(tr-tl)/7, np.linalg.norm(bl-tl)/3/2])
    for _ in range(4):                                    # 字の中心を実際の位置に寄せる
        own = {j: [] for j in range(ROWS*COLS)}
        for i in keep:
            y, x = com[i]
            d = np.abs((np.array([x, y])-cen)/pitch)
            j = int(np.argmin((d**2).sum(1)))
            if d[j][0] < .75 and d[j][1] < .8:
                own[j].append(i)
        for j, m in own.items():
            if m:
                xs = [boxes[i][1].start for i in m]+[boxes[i][1].stop for i in m]
                ys = [boxes[i][0].start for i in m]+[boxes[i][0].stop for i in m]
                cen[j] = ((min(xs)+max(xs))/2, (min(ys)+max(ys))/2)

    report, cover = [], np.zeros(ink.shape, bool)
    for j, m in own.items():
        r, c = divmod(j, COLS)
        name = f"q{page}{c+1:02d}_{r+1}"
        m = own[j] = drop_strays(m, boxes, area, pitch[1]*.22)
        if not m:
            report.append((name, "EMPTY")); continue
        y0 = min(boxes[i][0].start for i in m); y1 = max(boxes[i][0].stop for i in m)
        x0 = min(boxes[i][1].start for i in m); x1 = max(boxes[i][1].stop for i in m)
        if x1-x0 > pitch[0]*1.25 or y1-y0 > pitch[1]*1.35:
            report.append((name, f"BIG {(x1-x0)/pitch[0]:.2f}x{(y1-y0)/pitch[1]:.2f}"))
        p = 4
        sl = (slice(max(0, y0-p), y1+p), slice(max(0, x0-p), x1+p))
        mask = ndi.binary_dilation(np.isin(lbl[sl], [i+1 for i in m]), iterations=2)
        g = np.where(mask, ink[sl], 0)
        hi = np.percentile(g[g > 0.25], 60)               # この字の筆圧
        # 筆圧の半分に届かない所は黒ずみ。線につながっていない淡い塊もここで落ちる
        l2, n2 = ndi.label(g > hi*0.46, structure=np.ones((3, 3)))
        ids = np.arange(1, n2+1)
        ok = ids[(ndi.maximum(g, l2, ids) > hi*0.72) & (ndi.sum(g > 0, l2, ids) > 12*k)]
        g = np.where(ndi.binary_dilation(np.isin(l2, ok), iterations=2), g, 0)
        if name in SMUDGY:
            dark = ndi.binary_opening(g > hi*0.70, iterations=1)
            l3, n3 = ndi.label(dark, structure=np.ones((3, 3)))
            sz = ndi.sum(dark, l3, np.arange(1, n3+1))
            dark = np.isin(l3, np.where(sz > 14*k)[0]+1)
            g = np.where(ndi.binary_dilation(dark, structure=ndi.generate_binary_structure(2, 1),
                                             iterations=max(2, round(1.1*k))), g, 0)
        g = np.clip((g-hi*0.36)/(hi*0.36), 0, 1)
        if name in ERASE:
            ex0, ey0, ex1, ey1 = [int(v*k) for v in ERASE[name]]
            oy, ox = sl[0].start, sl[1].start
            g[max(0, ey0-oy):max(0, ey1-oy), max(0, ex0-ox):max(0, ex1-ox)] = 0
        if name in FAINT_ONLY_RIGHT_OF:
            g[:, max(0, int(FAINT_ONLY_RIGHT_OF[name]*k)-sl[1].start):] = 0
        for (ax, ay, bx, by, t) in FAINT_STROKES.get(name, []):
            g = add_faint(g, ink[sl], sl, k, ax, ay, bx, by, t)
        cover[sl] |= g > 0.3
        g = (255*(1-g)).astype(np.uint8)
        h, w = g.shape; side = int(max(h, w)*1.2)
        cv = np.full((side, side), 255, np.uint8)
        cv[(side-h)//2:(side-h)//2+h, (side-w)//2:(side-w)//2+w] = g
        Image.fromarray(cv).convert("RGB").resize((256, 256), Image.LANCZOS).save(
            os.path.join(out, name+".png"), optimize=True)
    # どの字にも入らなかった塊（＝取りこぼし候補）を報告
    used = {i for m in own.values() for i in m}
    lo, hiy = cen[:, 1].min()-pitch[1]*.7, cen[:, 1].max()+pitch[1]*.7
    left = [(int(com[i][1]/k), int(com[i][0]/k), int(area[i])) for i in keep
            if i not in used and lo < com[i][0] < hiy]
    # 写真にはインクがあるのに画像へ入らなかった所（画の欠け候補。消し跡かどうかは目で見て判断する）
    miss = (ink > level*0.6) & ~ndi.binary_dilation(cover, iterations=round(1.5*k))
    ml, mn = ndi.label(miss, structure=np.ones((3, 3)))
    mc = ndi.center_of_mass(miss, ml, np.arange(1, mn+1)); ma = np.bincount(ml.ravel())[1:]
    missed = [(round(x/k), round(y/k), int(a)) for (y, x), a in zip(mc, ma)
              if a > 5*k*k and lo < y < hiy and np.abs((np.array([x, y])-cen)/pitch).max(1).min() < .5]
    print(f"page{page} 欠け候補:", missed)
    # 捨てた塊のうち、字の画かもしれない大きさ・濃さのもの
    drop = [(round(com[i][1]/k), round(com[i][0]/k), int(area[i]), round(float(ink[boxes[i]].max()), 2))
            for i in range(n) if i not in set(keep) and area[i] > 14*k*k and com[i][0] < hiy and com[i][0] > lo]
    print(f"page{page}: 筆圧{level:.2f} 捨てた塊{drop}\n  ", "要確認" if report else "OK", report, "未割当:", left)

if __name__ == "__main__":
    work, out = sys.argv[1:3]
    pages = [int(a) for a in sys.argv[3:]] or sorted(CORNERS)
    os.makedirs(out, exist_ok=True)
    for p in pages:
        process(p, os.path.join(work, f"p-{p-1:03d}.jpg"), out)
