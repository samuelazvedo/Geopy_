"""
GoldFinder v2 — Análise Aerogeofísica com Padrão de Referência Tapajós
Projeto CPRM 1055 (Tapajós, padrão ouro) × 1091 (Pernambuco-Paraíba, alvo)
"""

import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import sobel, gaussian_filter
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE55   = os.path.join(BASE_DIR, "1055")
BASE91   = os.path.join(BASE_DIR, "1091")
OUT_DIR  = os.path.join(BASE_DIR, "output_serra_branca")
os.makedirs(OUT_DIR, exist_ok=True)

ROI = dict(lon_min=-36.80, lon_max=-36.55, lat_min=-7.55, lat_max=-7.40)
TARGET_LAT, TARGET_LON = -7.48, -36.66
CLASS_MAP = {72:1, 99:2, 109:3, 145:4, 182:5, 218:6, 255:7}
KEYS = ["mag", "kperc", "eth", "eu"]

# ─── helpers ─────────────────────────────────────────────────────────────────
def to_class(arr):
    out = np.full_like(arr, np.nan)
    for raw, cls in CLASS_MAP.items():
        out[arr == raw] = cls
    return out

def load_full(base, fname):
    with rasterio.open(os.path.join(base, fname)) as src:
        d = src.read(1).astype(np.float64)
    d[d == 0] = np.nan
    return to_class(d)

def load_roi91(fname):
    with rasterio.open(os.path.join(BASE91, fname)) as src:
        win = from_bounds(ROI["lon_min"], ROI["lat_min"],
                          ROI["lon_max"], ROI["lat_max"],
                          transform=src.transform)
        d  = src.read(1, window=win).astype(np.float64)
        tf = src.window_transform(win)
    d[d == 0] = np.nan
    return to_class(d), tf

def sobel_grad_n(arr):
    c = np.where(np.isnan(arr), 0, arr)
    s = gaussian_filter(c, sigma=1.5)
    g = np.sqrt(sobel(s, axis=1)**2 + sobel(s, axis=0)**2)
    mn, mx = np.nanmin(g), np.nanmax(g)
    return (g - mn) / (mx - mn + 1e-12)

def pix_coord(r, c, tf):
    return tf.c + c * tf.a, tf.f + r * tf.e

# ─── 1. CARREGAR TAPAJÓS (1055) — padrão de referência ───────────────────────
print("=== FASE 1: Fingerprint Tapajós (Padrão Ouro) ===")
FILES55 = {"mag":"1055_MAG.tif","kperc":"1055_KPERC.tif",
           "eth":"1055_ETH.tif","eu":"1055_EU.tif"}
FILES91 = {"mag":"1091_MAG.tif","kperc":"1091_KPERC.tif",
           "eth":"1091_ETH.tif","eu":"1091_EU.tif"}

arrs55 = {k: load_full(BASE55, f) for k, f in FILES55.items()}

# Alinhar shapes
minH = min(a.shape[0] for a in arrs55.values())
minW = min(a.shape[1] for a in arrs55.values())
for k in arrs55:
    arrs55[k] = arrs55[k][:minH, :minW]

valid55 = np.ones((minH, minW), bool)
for k in KEYS:
    valid55 &= ~np.isnan(arrs55[k])

# Gold signature = alta coincidência MAG+K+Th (critério mais restritivo: cls==7)
gold_mask55 = valid55.copy()
for k in ["mag", "kperc", "eth"]:
    gold_mask55 &= (arrs55[k] == 7)

# Background = tudo fora da gold mask
bg_mask55 = valid55 & ~gold_mask55

n_gold = int(np.sum(gold_mask55))
n_bg   = int(np.sum(bg_mask55))
n_val  = int(np.sum(valid55))

print(f"  Tapajós pixels válidos: {n_val:,}")
print(f"  Pixels gold (cls=7 em MAG+K+Th): {n_gold:,} ({100*n_gold/n_val:.1f}%)")
print(f"  Pixels background:                {n_bg:,} ({100*n_bg/n_val:.1f}%)")

# Médias por canal
REF_GOLD = {k: float(np.nanmean(arrs55[k][gold_mask55])) for k in KEYS}
REF_BG   = {k: float(np.nanmean(arrs55[k][bg_mask55]))   for k in KEYS}
DELTA    = {k: REF_GOLD[k] - REF_BG[k]                   for k in KEYS}

print("\n  Canal       Gold_mean    BG_mean      Delta  (peso TGI)")
for k in KEYS:
    print(f"  {k:8s}  {REF_GOLD[k]:8.3f}   {REF_BG[k]:8.3f}   {DELTA[k]:+7.3f}")

# Pesos do TGI = deltas normalizados (soma=1)
total_delta = sum(max(d, 0) for d in DELTA.values())
W = {k: max(DELTA[k], 0) / total_delta for k in KEYS}
print("\n  Pesos TGI calibrados pelo Tapajós:")
for k in KEYS:
    print(f"  {k:8s}: {W[k]:.4f}  ({100*W[k]:.1f}%)")

# ─── 2. CARREGAR ROI SERRA BRANCA (1091) ──────────────────────────────────────
print("\n=== FASE 2: ROI Serra Branca (1091 CPRM) ===")
roi91, tf = {}, None
for k, f in FILES91.items():
    arr, tf_ = load_roi91(f)
    roi91[k] = arr
    if tf is None:
        tf = tf_

rows, cols = roi91["mag"].shape
valid91 = np.ones((rows, cols), bool)
for k in KEYS:
    valid91 &= ~np.isnan(roi91[k])

print(f"  ROI: {rows}×{cols} px | válidos: {np.sum(valid91):,}")

# ─── 3. TAPAJÓS GOLD INDEX (TGI) ─────────────────────────────────────────────
print("\n=== FASE 3: Cálculo do Tapajós Gold Index ===")

# TGI: média ponderada dos canais pelo delta do Tapajós, normalizada para [0,1]
tgi_map = np.full((rows, cols), np.nan)
for r in range(rows):
    for c in range(cols):
        if not valid91[r, c]:
            continue
        score = sum(W[k] * roi91[k][r, c] for k in KEYS)
        tgi_map[r, c] = score / 7.0   # normalizar: cls_max=7 → TGI max=1.0

tgi_min  = float(np.nanmin(tgi_map))
tgi_max  = float(np.nanmax(tgi_map))
tgi_mean = float(np.nanmean(tgi_map))
tgi_p75  = float(np.nanpercentile(tgi_map, 75))
tgi_p90  = float(np.nanpercentile(tgi_map, 90))
tgi_p95  = float(np.nanpercentile(tgi_map, 95))

print(f"  TGI: min={tgi_min:.4f}  max={tgi_max:.4f}  mean={tgi_mean:.4f}")
print(f"  P75={tgi_p75:.4f}  P90={tgi_p90:.4f}  P95={tgi_p95:.4f}")

# ─── 4. GRADIENTE ESTRUTURAL ──────────────────────────────────────────────────
grad_n = sobel_grad_n(roi91["mag"])

# Mapa de contraste radiométrico: K alto + MAG variável = zona de cisalhamento
# Definir como cls_K - cls_MAG (positivo = enriquecimento K sobre campo magnético)
k_mag_contrast = roi91["kperc"] - roi91["mag"]

# ─── 5. CLASSIFICAÇÃO COMPOSTA ────────────────────────────────────────────────
print("\n=== FASE 4: Classificação dos Alvos ===")

grad_thr  = float(np.nanpercentile(grad_n, 75))
tgi_thr90 = tgi_p90
tgi_thr75 = tgi_p75

# Critérios compostos
c1 = valid91 & (tgi_map >= tgi_thr90) & (grad_n >= grad_thr)   # TGI alto + borda estrutural
c2 = valid91 & (tgi_map >= tgi_thr90) & ~(grad_n >= grad_thr)  # TGI alto + sem borda
c3 = valid91 & (tgi_map >= tgi_thr75) & (grad_n >= grad_thr)   # TGI médio-alto + borda
c4 = valid91 & (roi91["kperc"] == 7) & (roi91["mag"] < 5)      # K máx + MAG baixo (cisalhamento)

print(f"  TGI≥P90 + gradiente (Tipo-A, max prioridade):  {int(np.sum(c1))} px")
print(f"  TGI≥P90 sem borda (Tipo-B):                   {int(np.sum(c2))} px")
print(f"  TGI≥P75 + gradiente (Tipo-C):                 {int(np.sum(c3))} px")
print(f"  K_max + MAG<5 (Tipo-D, cisalhamento):         {int(np.sum(c4))} px")

# ─── 6. EXPORTAR CSV ──────────────────────────────────────────────────────────
records = []
for r in range(rows):
    for c in range(cols):
        if not valid91[r, c]:
            continue
        lon, lat = pix_coord(r, c, tf)
        tipo = []
        if c1[r, c]: tipo.append("TIPO_A")
        if c4[r, c]: tipo.append("CISALHAMENTO")
        if c2[r, c]: tipo.append("TIPO_B")
        if c3[r, c]: tipo.append("TIPO_C")
        if not tipo:
            continue
        pri = ("ALTA"  if "TIPO_A" in tipo or "CISALHAMENTO" in tipo else
               "MEDIA" if "TIPO_B" in tipo else "BAIXA")
        records.append({
            "latitude":   round(lat, 6),
            "longitude":  round(lon, 6),
            "tgi":        round(float(tgi_map[r, c]), 4),
            "cls_mag":    int(roi91["mag"][r, c]),
            "cls_k":      int(roi91["kperc"][r, c]),
            "cls_th":     int(roi91["eth"][r, c]),
            "cls_u":      int(roi91["eu"][r, c]),
            "grad_norm":  round(float(grad_n[r, c]), 4),
            "k_mag_cont": round(float(k_mag_contrast[r, c]), 2),
            "tipo":       " | ".join(tipo),
            "prioridade": pri,
        })

df = pd.DataFrame(records).sort_values(["prioridade","tgi"], ascending=[True,False])
csv_out = os.path.join(OUT_DIR, "anomalias_v2_tgi.csv")
df.to_csv(csv_out, index=False)
print(f"\n  Exportado: {csv_out} ({len(df)} pontos)")

# Salvar arrays para o paper
np.save("/tmp/tgi_map.npy",       tgi_map)
np.save("/tmp/grad_n.npy",        grad_n)
np.save("/tmp/k_mag_cont.npy",    k_mag_contrast)
np.save("/tmp/roi_mag.npy",       roi91["mag"])
np.save("/tmp/roi_k.npy",         roi91["kperc"])
np.save("/tmp/roi_th.npy",        roi91["eth"])
np.save("/tmp/c1.npy",            c1.astype(np.uint8))
np.save("/tmp/c4.npy",            c4.astype(np.uint8))
np.save("/tmp/valid91.npy",       valid91.astype(np.uint8))

# Salvar estatísticas
stats = {
    "n_gold_tapaj": n_gold, "n_bg_tapaj": n_bg, "n_val_tapaj": n_val,
    "ref_gold": REF_GOLD, "ref_bg": REF_BG, "delta": DELTA, "weights": W,
    "tgi_min": tgi_min, "tgi_max": tgi_max, "tgi_mean": tgi_mean,
    "tgi_p75": tgi_p75, "tgi_p90": tgi_p90, "tgi_p95": tgi_p95,
    "grad_thr": grad_thr, "rows": rows, "cols": cols,
    "n_typeA": int(np.sum(c1)), "n_typeB": int(np.sum(c2)),
    "n_typeC": int(np.sum(c3)), "n_typeD": int(np.sum(c4)),
    "n_total_pts": len(df),
    "n_alta": len(df[df["prioridade"]=="ALTA"]),
    "n_media": len(df[df["prioridade"]=="MEDIA"]),
}
import json
with open("/tmp/stats_v2.json","w") as fj:
    json.dump(stats, fj, indent=2)

print("\n  Dados salvos em /tmp/ para o paper v2.")
print("\n=== TOP 5 PONTOS DE ALTA PRIORIDADE ===")
for _, row in df[df["prioridade"]=="ALTA"].head(5).iterrows():
    print(f"  Lat={row['latitude']:+.5f}  Lon={row['longitude']:+.5f} "
          f"| TGI={row['tgi']:.4f}  MAG={row['cls_mag']}  K={row['cls_k']}  "
          f"Th={row['cls_th']}  Grad={row['grad_norm']:.3f} | {row['tipo']}")
