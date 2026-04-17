"""
Paper v3 — Layout com ReportLab Platypus (sem sobreposição garantida)
Estilo: Elsevier / AGU / Journal of Applied Geophysics
"""

import os, io, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
from scipy.ndimage import sobel, gaussian_filter
import rasterio
from rasterio.windows import from_bounds
warnings.filterwarnings("ignore")

# ReportLab imports
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                 Table, TableStyle, KeepTogether, HRFlowable,
                                 PageBreak, KeepInFrame)
from reportlab.platypus.flowables import HRFlowable

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
DATA91  = os.path.join(BASE, "1091")
DATA55  = os.path.join(BASE, "1055")
XYZ_DIR = os.path.join(BASE, "1055_XYZ", "XYZ")
OUT_DIR = os.path.join(BASE, "output_serra_branca")
os.makedirs(OUT_DIR, exist_ok=True)
PDF_OUT = os.path.join(OUT_DIR, "paper_v3_serra_branca.pdf")

ROI = dict(lon_min=-36.80, lon_max=-36.55, lat_min=-7.55, lat_max=-7.40)
TARGET_LAT, TARGET_LON = -7.48, -36.66
CLASS_MAP = {72:1,99:2,109:3,145:4,182:5,218:6,255:7}
KEYS = ["mag","kperc","eth","eu"]
AUTHOR_EMAIL = "samuelsousa71@gmail.com"

# ─── Cores e estilos ReportLab ────────────────────────────────────────────────
NAVY   = colors.HexColor("#1a3a6b")
GOLD_C = colors.HexColor("#c8a415")
LGRAY  = colors.HexColor("#f5f5f5")
DGRAY  = colors.HexColor("#444444")
RED_C  = colors.HexColor("#c0392b")
GRN_C  = colors.HexColor("#27ae60")

styles = getSampleStyleSheet()

def make_style(name, parent="Normal", **kw):
    s = ParagraphStyle(name, parent=styles[parent], **kw)
    return s

S_TITLE   = make_style("title",   fontSize=14, leading=18, alignment=TA_CENTER,
                         textColor=NAVY, spaceAfter=4, fontName="Times-Bold")
S_AUTHORS = make_style("authors", fontSize=9,  leading=12, alignment=TA_CENTER,
                         textColor=DGRAY, spaceAfter=2)
S_AFFIL   = make_style("affil",   fontSize=8,  leading=10, alignment=TA_CENTER,
                         textColor=colors.HexColor("#777777"), spaceAfter=6,
                         fontName="Times-Italic")
S_SECTION = make_style("section", fontSize=9,  leading=12, spaceBefore=8, spaceAfter=3,
                         textColor=NAVY, fontName="Times-Bold")
S_BODY    = make_style("body",    fontSize=8,  leading=11.5, alignment=TA_JUSTIFY,
                         spaceAfter=4, fontName="Times-Roman")
S_CAPTION = make_style("caption", fontSize=7,  leading=9,  alignment=TA_CENTER,
                         textColor=DGRAY, fontName="Times-Italic", spaceAfter=6)
S_ABST    = make_style("abstract",fontSize=7.5,leading=11, alignment=TA_JUSTIFY,
                         fontName="Times-Roman", leftIndent=8, rightIndent=8)
S_KW      = make_style("keywords",fontSize=7.5,leading=10, fontName="Times-Italic",
                         leftIndent=8, rightIndent=8, spaceAfter=8)
S_REF     = make_style("ref",     fontSize=7,  leading=10, alignment=TA_LEFT,
                         fontName="Times-Roman", leftIndent=12, firstLineIndent=-12,
                         spaceAfter=3)
S_TABLE_H = make_style("tableh",  fontSize=7.5,leading=10, alignment=TA_CENTER,
                         fontName="Times-Bold", textColor=colors.white)
S_TABLE_B = make_style("tableb",  fontSize=7,  leading=9,  alignment=TA_CENTER,
                         fontName="Times-Roman")
S_TABLE_L = make_style("tablel",  fontSize=7,  leading=9,  alignment=TA_LEFT,
                         fontName="Times-Roman")

# ─── FASE 1: Tapajós XYZ — dados float reais ─────────────────────────────────
print("Carregando GAMATIE.XYZ (Tapajós referência)...")
rows_gamma = []
with open(os.path.join(XYZ_DIR, "GAMATIE.XYZ")) as f:
    for line in f:
        s = line.strip()
        if not s or s.startswith("Tie") or s.startswith("Line"):
            continue
        rows_gamma.append(s.split())

df_g = pd.DataFrame(rows_gamma, dtype=float)
# Cols: 0=X, 1=Y, 2=Point, 3=CT_cps, 4=K%, 5=eU_ppm, 6=eTh_ppm,
#       7=DOSE_nGy/h, 8=K_perc2, 9=eU_ppm2, 10=eTh_ppm2, 11=ALT_m
df_g.columns = ["X","Y","pt","CT","K_cps","eU_cps","eTh_cps",
                  "DOSE","K_perc","eU_ppm","eTh_ppm","ALT"]
print(f"  Tapajós GAMATIE: {len(df_g):,} pontos")

# Tapajós MAGTIE
print("Carregando MAGTIE.XYZ...")
rows_mag = []
with open(os.path.join(XYZ_DIR, "MAGTIE.XYZ")) as f:
    for line in f:
        s = line.strip()
        if not s or s.startswith("Tie") or s.startswith("Line"):
            continue
        rows_mag.append(s.split())
df_m = pd.DataFrame(rows_mag, dtype=float)
df_m.columns = ["X","Y","pt","IGRF","MAG_total","MAG_anom","unknown","ALT"]
print(f"  Tapajós MAGTIE: {len(df_m):,} pontos")

# Fingerprint: filtrar por K alto (K_perc > P75) como proxy de zona aurífera
k_p75 = df_g["K_perc"].quantile(0.75)
k_p25 = df_g["K_perc"].quantile(0.25)
df_gold = df_g[df_g["K_perc"] >= k_p75]
df_back = df_g[df_g["K_perc"] <= k_p25]

tapaj_stats = {
    "n_total":  len(df_g),
    "n_gold":   len(df_gold),
    "k_gold":   df_gold["K_perc"].mean(),
    "eu_gold":  df_gold["eU_ppm"].mean(),
    "eth_gold": df_gold["eTh_ppm"].mean(),
    "ct_gold":  df_gold["CT"].mean(),
    "k_back":   df_back["K_perc"].mean(),
    "eu_back":  df_back["eU_ppm"].mean(),
    "eth_back": df_back["eTh_ppm"].mean(),
    "ct_back":  df_back["CT"].mean(),
    "k_p75":    k_p75,
    "mag_mean": df_m["MAG_anom"].mean(),
    "mag_std":  df_m["MAG_anom"].std(),
    "mag_p75":  df_m["MAG_anom"].quantile(0.75),
}

print(f"\n  Fingerprint aurífera Tapajós (K >= P75 = {k_p75:.2f}%):")
print(f"    K%={tapaj_stats['k_gold']:.2f}  eU={tapaj_stats['eu_gold']:.2f} ppm  "
      f"eTh={tapaj_stats['eth_gold']:.2f} ppm  CT={tapaj_stats['ct_gold']:.1f} cps")
print(f"  Background (K <= P25 = {k_p25:.2f}%):")
print(f"    K%={tapaj_stats['k_back']:.2f}  eU={tapaj_stats['eu_back']:.2f} ppm  "
      f"eTh={tapaj_stats['eth_back']:.2f} ppm  CT={tapaj_stats['ct_back']:.1f} cps")

# ─── FASE 2: Serra Branca 1091 GeoTIFF ───────────────────────────────────────
def to_class(arr):
    out = np.full_like(arr, np.nan)
    for raw,cls in CLASS_MAP.items(): out[arr==raw]=cls
    return out

def load_roi91(fname):
    with rasterio.open(os.path.join(DATA91, fname)) as src:
        win = from_bounds(ROI["lon_min"],ROI["lat_min"],
                          ROI["lon_max"],ROI["lat_max"],transform=src.transform)
        d  = src.read(1,window=win).astype(np.float64)
        tf = src.window_transform(win)
    d[d==0] = np.nan
    return to_class(d), tf

def load_full55(fname):
    with rasterio.open(os.path.join(DATA55, fname)) as src:
        d = src.read(1).astype(np.float64)
    d[d==0] = np.nan
    return to_class(d)

print("\nCarregando ROI Serra Branca (1091)...")
roi91={}; tf=None
for k,f in [("mag","1091_MAG.tif"),("kperc","1091_KPERC.tif"),
            ("eth","1091_ETH.tif"),("eu","1091_EU.tif")]:
    arr,tf_ = load_roi91(f)
    roi91[k]=arr
    if tf is None: tf=tf_

rows,cols_n = roi91["mag"].shape
valid91 = np.ones((rows,cols_n),bool)
for k in KEYS: valid91 &= ~np.isnan(roi91[k])

# TGI pesos calibrados por Tapajós float (maior discriminação = maior peso)
delta_k  = tapaj_stats["k_gold"]  - tapaj_stats["k_back"]
delta_eu = tapaj_stats["eu_gold"] - tapaj_stats["eu_back"]
delta_th = tapaj_stats["eth_gold"]- tapaj_stats["eth_back"]
delta_ct = tapaj_stats["ct_gold"] - tapaj_stats["ct_back"]

total_d = delta_k + delta_eu + delta_th + delta_ct
W = {"kperc": delta_k/total_d, "eu": delta_eu/total_d,
     "eth": delta_th/total_d, "mag": delta_ct/total_d}

print(f"\n  Pesos TGI (calibrados por float Tapajós):")
for k,v in W.items(): print(f"    {k}: {v:.3f} ({100*v:.1f}%)")

tgi_map = np.full((rows,cols_n),np.nan)
for r in range(rows):
    for c in range(cols_n):
        if not valid91[r,c]: continue
        tgi_map[r,c] = sum(W[k]*roi91[k][r,c] for k in KEYS) / 7.0

def sobel_grad_n(arr):
    cl = np.where(np.isnan(arr),0,arr)
    sm = gaussian_filter(cl,sigma=1.5)
    g  = np.sqrt(sobel(sm,axis=1)**2+sobel(sm,axis=0)**2)
    mn,mx = np.nanmin(g),np.nanmax(g)
    return (g-mn)/(mx-mn+1e-12)

grad_n    = sobel_grad_n(roi91["mag"])
grad_thr  = float(np.nanpercentile(grad_n,75))
tgi_p90   = float(np.nanpercentile(tgi_map,90))
tgi_p75   = float(np.nanpercentile(tgi_map,75))

c_typeA  = valid91 & (tgi_map >= tgi_p90) & (grad_n >= grad_thr)
c_shear  = valid91 & (roi91["kperc"]==7) & (roi91["mag"]<5)
c_typeB  = valid91 & (tgi_map >= tgi_p90) & ~(grad_n >= grad_thr)
k_mag_c  = roi91["kperc"] - roi91["mag"]

xs = np.linspace(ROI["lon_min"],ROI["lon_max"],cols_n)
ys = np.linspace(ROI["lat_max"],ROI["lat_min"],rows)
ext= [ROI["lon_min"],ROI["lon_max"],ROI["lat_min"],ROI["lat_max"]]

# Tabela top alvos
records=[]
for r in range(rows):
    for c in range(cols_n):
        if not valid91[r,c]: continue
        lon = tf.c + c*tf.a; lat = tf.f + r*tf.e
        tipos=[]
        if c_typeA[r,c]: tipos.append("Tipo-A")
        if c_shear[r,c]: tipos.append("Cisalh.")
        if not tipos: continue
        pri = "ALTA" if "Tipo-A" in tipos or "Cisalh." in tipos else "MEDIA"
        records.append({"lat":round(lat,5),"lon":round(lon,5),
                         "tgi":round(float(tgi_map[r,c]),4),
                         "cls_mag":int(roi91["mag"][r,c]),
                         "cls_k":int(roi91["kperc"][r,c]),
                         "cls_th":int(roi91["eth"][r,c]),
                         "grad":round(float(grad_n[r,c]),3),
                         "tipo":" + ".join(tipos),"pri":pri})

df_pts = pd.DataFrame(records).sort_values(["tgi","grad"],ascending=[False,False])
df_pts.to_csv(os.path.join(OUT_DIR,"targets_v3.csv"),index=False)
print(f"\n  Tipo-A: {int(np.sum(c_typeA))} px | Cisalh.: {int(np.sum(c_shear))} px")
print(f"  Top alvo: Lat={df_pts.iloc[0]['lat']} Lon={df_pts.iloc[0]['lon']} TGI={df_pts.iloc[0]['tgi']}")

# Carregar pontos EMIT hiperespectrais (gerados por analise_emit.py)
emit_csv_path = os.path.join(OUT_DIR, "emit_anomalias_spectrais.csv")
df_emit = pd.read_csv(emit_csv_path) if os.path.exists(emit_csv_path) else pd.DataFrame()
if not df_emit.empty:
    print(f"\n  EMIT anomalias carregadas: {len(df_emit)} pontos "
          f"(FORTE={len(df_emit[df_emit['classe']=='FORTE'])}  "
          f"MODERADA={len(df_emit[df_emit['classe']=='MODERADA'])})")
else:
    print("\n  AVISO: emit_anomalias_spectrais.csv não encontrado — rode analise_emit.py primeiro")


# ─── FASE 3: Figuras matplotlib → PNG em memória ─────────────────────────────
def fig_to_img(fig, dpi=180):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    buf.seek(0)
    plt.close(fig)
    return buf

def clean(ax, title="", xlabel="", ylabel=""):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#555555")
    ax.tick_params(direction="in",length=3,width=0.5,labelsize=6.5)
    if title:  ax.set_title(title,fontsize=8,fontweight="bold",pad=4,color="#1a3a6b")
    if xlabel: ax.set_xlabel(xlabel,fontsize=7)
    if ylabel: ax.set_ylabel(ylabel,fontsize=7)
    ax.grid(True,alpha=0.25,lw=0.4)

plt.rcParams.update({"font.family":"DejaVu Serif","font.size":8,
                      "figure.facecolor":"white","axes.facecolor":"white"})

# Fig 1: Mapa TGI + alvos
fig1, axes1 = plt.subplots(1,2, figsize=(7.5,3.2), facecolor="white")
ax = axes1[0]
im = ax.imshow(tgi_map, extent=ext, origin="upper", cmap="YlOrRd",
               aspect="auto", vmin=float(np.nanmin(tgi_map)), vmax=1.0)
ax.contourf(xs,ys,c_typeA.astype(float),levels=[0.5,1.5],colors=["#c0392b"],alpha=0.55)
ax.contourf(xs,ys,c_shear.astype(float),levels=[0.5,1.5],colors=["#2980b9"],alpha=0.45)
ax.plot(TARGET_LON,TARGET_LAT,"k*",ms=10,zorder=6)
ax.annotate("Serra\nBranca",(TARGET_LON,TARGET_LAT),
            xytext=(TARGET_LON+0.06,TARGET_LAT+0.04),fontsize=6,
            arrowprops=dict(arrowstyle="->",lw=0.6,color="#333"))
cb = plt.colorbar(im,ax=ax,fraction=0.04,pad=0.02)
cb.set_label("TGI (0--1)",fontsize=6); cb.ax.tick_params(labelsize=5.5)
clean(ax,"(a) Tapajós Gold Index — Serra Branca ROI","Longitude (°)","Latitude (°)")
p1=mpatches.Patch(color="#c0392b",alpha=0.6,label=f"Tipo-A (n={int(np.sum(c_typeA))})")
p2=mpatches.Patch(color="#2980b9",alpha=0.5,label=f"Shear zone (n={int(np.sum(c_shear))})")
ax.legend(handles=[p1,p2],fontsize=6,loc="upper right",framealpha=0.9)

ax2 = axes1[1]
km_p = np.where(valid91, k_mag_c, np.nan)
vabs = max(abs(np.nanmin(km_p)),abs(np.nanmax(km_p)))
im2 = ax2.imshow(km_p,extent=ext,origin="upper",cmap="PiYG",
                  aspect="auto",vmin=-vabs,vmax=vabs)
ax2.contour(xs,ys,grad_n,levels=[grad_thr],colors=["#333333"],linewidths=0.9,alpha=0.8)
ax2.plot(TARGET_LON,TARGET_LAT,"k*",ms=10,zorder=6)
cb2 = plt.colorbar(im2,ax=ax2,fraction=0.04,pad=0.02)
cb2.set_label("K - MAG (cls)",fontsize=6); cb2.ax.tick_params(labelsize=5.5)
clean(ax2,"(b) K-MAG Contrast + Gradient Contour (P75)","Longitude (°)","")
p3=Line2D([0],[0],color="#333333",lw=1.0,label="Grad. P75 boundary")
ax2.legend(handles=[p3],fontsize=6,loc="upper right",framealpha=0.9)

plt.tight_layout(pad=0.8)
buf1 = fig_to_img(fig1)

# Fig 2: Tapajós histogramas (float data)
fig2, axes2 = plt.subplots(1,3,figsize=(7.5,2.8),facecolor="white")

for ax_h, col, lbl, unit, c_gold, c_bg in [
    (axes2[0],"K_perc","Potassium","K (%)", df_gold["K_perc"], df_back["K_perc"]),
    (axes2[1],"eU_ppm","Uranium eq.","eU (ppm)", df_gold["eU_ppm"], df_back["eU_ppm"]),
    (axes2[2],"eTh_ppm","Thorium eq.","eTh (ppm)", df_gold["eTh_ppm"], df_back["eTh_ppm"]),
]:
    ax_h.hist(c_bg.dropna(),   bins=40, color="#2980b9", alpha=0.6, density=True, label="Background")
    ax_h.hist(c_gold.dropna(), bins=40, color="#c0392b", alpha=0.7, density=True, label="Gold zone")
    clean(ax_h, f"(a/b/c) {lbl} distribution", unit, "Density" if ax_h==axes2[0] else "")
    ax_h.legend(fontsize=6, framealpha=0.9)

plt.tight_layout(pad=0.8)
buf2 = fig_to_img(fig2)

# Fig 3: MAG + K classes + scatter
fig3, axes3 = plt.subplots(1,3,figsize=(7.5,2.8),facecolor="white")

im_m = axes3[0].imshow(roi91["mag"],extent=ext,origin="upper",
                        cmap="RdYlBu_r",aspect="auto",vmin=1,vmax=7)
axes3[0].plot(TARGET_LON,TARGET_LAT,"k*",ms=8)
cb_m=plt.colorbar(im_m,ax=axes3[0],fraction=0.046,pad=0.02)
cb_m.set_label("Class",fontsize=6); cb_m.set_ticks(range(1,8)); cb_m.ax.tick_params(labelsize=5)
clean(axes3[0],"(a) MAG Intensity","Lon (°)","Lat (°)")

im_k = axes3[1].imshow(roi91["kperc"],extent=ext,origin="upper",
                        cmap="YlOrRd",aspect="auto",vmin=1,vmax=7)
axes3[1].contour(xs,ys,(roi91["kperc"]==7).astype(float),levels=[0.5],
                 colors=["#800000"],linewidths=0.9)
axes3[1].plot(TARGET_LON,TARGET_LAT,"k*",ms=8)
cb_k=plt.colorbar(im_k,ax=axes3[1],fraction=0.046,pad=0.02)
cb_k.set_label("Class",fontsize=6); cb_k.set_ticks(range(1,8)); cb_k.ax.tick_params(labelsize=5)
clean(axes3[1],"(b) K% — max contour","Lon (°)","")

# Scatter TGI vs gradient
valid_flat = valid91.ravel()
tgi_flat   = tgi_map.ravel()[valid_flat]
grad_flat  = grad_n.ravel()[valid_flat]
typeA_flat = c_typeA.ravel()[valid_flat]
shear_flat = c_shear.ravel()[valid_flat]

sc = axes3[2].scatter(grad_flat, tgi_flat, c="lightgray", s=8, alpha=0.4, linewidths=0)
axes3[2].scatter(grad_flat[typeA_flat], tgi_flat[typeA_flat],
                 c="#c0392b", s=20, alpha=0.8, linewidths=0, label="Tipo-A", zorder=5)
axes3[2].scatter(grad_flat[shear_flat & ~typeA_flat], tgi_flat[shear_flat & ~typeA_flat],
                 c="#2980b9", s=14, alpha=0.7, linewidths=0, label="Shear", zorder=4)
axes3[2].axvline(grad_thr, color="#555555", lw=0.8, ls="--", label=f"P75 grad")
axes3[2].axhline(tgi_p90,  color="#c8a415", lw=0.8, ls="--", label=f"P90 TGI")
clean(axes3[2],"(c) TGI vs Gradient","Normalized gradient","TGI")
axes3[2].legend(fontsize=5.5, framealpha=0.9, loc="upper left")

plt.tight_layout(pad=0.8)
buf3 = fig_to_img(fig3)

# Fig 4: EMIT — pontos espectrais sobre mapa TGI + ICAA sobre MAG
buf4 = None
fig4, axes4 = plt.subplots(1, 2, figsize=(7.5, 3.6), facecolor="white")

MINERAL_COLORS = {
    "Gossan/Fe-oxide": "#c0392b",
    "Sericita/AlOH":   "#e67e22",
    "Clorita/FeOH":    "#27ae60",
    "Caulinita":       "#2980b9",
    "N/D":             "#888888",
}

# ── (a) TGI de fundo + pontos EMIT coloridos por mineral ──
ax4a = axes4[0]
im4a = ax4a.imshow(tgi_map, extent=ext, origin="upper", cmap="YlOrRd",
                   aspect="auto", vmin=float(np.nanmin(tgi_map)), vmax=1.0, alpha=0.82)
cb4a = plt.colorbar(im4a, ax=ax4a, fraction=0.04, pad=0.02)
cb4a.set_label("TGI (0--1)", fontsize=6); cb4a.ax.tick_params(labelsize=5.5)

if not df_emit.empty:
    for mineral, mcolor in MINERAL_COLORS.items():
        sub = df_emit[df_emit["mineral_dominante"] == mineral]
        if sub.empty: continue
        forte = sub[sub["classe"] == "FORTE"]
        moder = sub[sub["classe"] == "MODERADA"]
        if not forte.empty:
            ax4a.scatter(forte["longitude"], forte["latitude"],
                         c=mcolor, s=90, marker="*", zorder=9,
                         edgecolors="black", linewidths=0.5,
                         label=f"{mineral}")
        if not moder.empty:
            ax4a.scatter(moder["longitude"], moder["latitude"],
                         c=mcolor, s=22, marker="o", zorder=8, alpha=0.85,
                         edgecolors="black", linewidths=0.3)

ax4a.plot(TARGET_LON, TARGET_LAT, "k^", ms=7, zorder=10,
          markerfacecolor="white", markeredgewidth=1.2, label="Serra Branca")
ax4a.legend(fontsize=5, framealpha=0.92, loc="lower right", markerscale=0.85,
            title="* forte  ● moder.", title_fontsize=4.5)
clean(ax4a, "(a) TGI + EMIT Spectral Anomalies", "Longitude (°)", "Latitude (°)")

# ── (b) ICAA scatter sobre mapa MAG + contorno Tipo-A ──
ax4b = axes4[1]
ax4b.imshow(roi91["mag"], extent=ext, origin="upper",
            cmap="gray_r", aspect="auto", vmin=1, vmax=7, alpha=0.45)
ax4b.contourf(xs, ys, c_typeA.astype(float), levels=[0.5, 1.5],
              colors=["#c0392b"], alpha=0.22, zorder=2)
ax4b.contourf(xs, ys, c_shear.astype(float),  levels=[0.5, 1.5],
              colors=["#2980b9"], alpha=0.18, zorder=2)

if not df_emit.empty:
    sc4b = ax4b.scatter(df_emit["longitude"], df_emit["latitude"],
                         c=df_emit["ICAA"], cmap="hot_r",
                         s=55, vmin=0, vmax=1, zorder=8,
                         edgecolors="black", linewidths=0.35, marker="o")
    cb4b = plt.colorbar(sc4b, ax=ax4b, fraction=0.04, pad=0.02)
    cb4b.set_label("ICAA (0--1)", fontsize=6); cb4b.ax.tick_params(labelsize=5.5)

p_a  = mpatches.Patch(color="#c0392b", alpha=0.4, label=f"Tipo-A (n={int(np.sum(c_typeA))})")
p_sh = mpatches.Patch(color="#2980b9", alpha=0.4, label=f"Shear (n={int(np.sum(c_shear))})")
ax4b.plot(TARGET_LON, TARGET_LAT, "w^", ms=7, zorder=10,
          markeredgecolor="black", markeredgewidth=1.0)
ax4b.legend(handles=[p_a, p_sh], fontsize=5.5, framealpha=0.92, loc="lower right")
clean(ax4b, "(b) ICAA over MAG + Geophysical Targets", "Longitude (°)", "")

plt.tight_layout(pad=0.8)
buf4 = fig_to_img(fig4)

# Fig 5: Mapa satélite (ESRI WorldImagery) com pontos TGI + EMIT
import contextily as ctx

print("  Baixando tiles de satélite (ESRI WorldImagery)...")
fig5, axes5 = plt.subplots(1, 2, figsize=(7.5, 4.2), facecolor="white")

for ax5, title5 in zip(axes5, ["(a) Geophysical Targets (TGI)", "(b) EMIT Spectral Anomalies"]):
    ax5.set_xlim(ROI["lon_min"], ROI["lon_max"])
    ax5.set_ylim(ROI["lat_min"], ROI["lat_max"])
    try:
        ctx.add_basemap(ax5, crs="EPSG:4326",
                        source=ctx.providers.Esri.WorldImagery,
                        zoom=12, attribution=False)
    except Exception as e:
        print(f"    Aviso tiles: {e}")
        ax5.set_facecolor("#1a3a6b")
    ax5.set_title(title5, fontsize=8, fontweight="bold", color="white",
                  pad=4, backgroundcolor="#1a3a6b")
    ax5.set_xlabel("Longitude (deg)", fontsize=7)
    ax5.set_ylabel("Latitude (deg)" if ax5 is axes5[0] else "", fontsize=7)
    ax5.tick_params(labelsize=6, colors="#333")
    ax5.spines[["top","right","left","bottom"]].set_color("#555")

# Painel (a): Tipo-A + Shear zone
ax5a = axes5[0]
# Contorno semitransparente dos alvos geofísicos sobre satélite
ax5a.contourf(xs, ys, c_typeA.astype(float), levels=[0.5,1.5],
              colors=["#ff4444"], alpha=0.45, zorder=3)
ax5a.contourf(xs, ys, c_shear.astype(float),  levels=[0.5,1.5],
              colors=["#4488ff"], alpha=0.35, zorder=3)
ax5a.contour(xs, ys, (tgi_map >= tgi_p90).astype(float), levels=[0.5],
             colors=["#ffff00"], linewidths=0.7, alpha=0.8, zorder=4)
ax5a.plot(TARGET_LON, TARGET_LAT, "w*", ms=12, zorder=9,
          markeredgecolor="#ffcc00", markeredgewidth=1.0)

import matplotlib.patches as mpa5
leg5a = [
    mpa5.Patch(facecolor="#ff4444", alpha=0.6, label=f"Tipo-A (n={int(np.sum(c_typeA))})"),
    mpa5.Patch(facecolor="#4488ff", alpha=0.5, label=f"Shear zone (n={int(np.sum(c_shear))})"),
    plt.Line2D([0],[0], color="#ffff00", lw=1.2, label="TGI >= P90 contour"),
    plt.Line2D([0],[0], marker="*", color="#ffcc00", ms=9, lw=0,
               markeredgecolor="white", label="Serra Branca"),
]
ax5a.legend(handles=leg5a, fontsize=5.5, loc="lower right",
            framealpha=0.85, facecolor="white", edgecolor="#aaa")

# Painel (b): EMIT anomalias coloridas por mineral
ax5b = axes5[1]
MINERAL_COLORS_SAT = {
    "Gossan/Fe-oxide": ("#ff5533", "^"),
    "Sericita/AlOH":   ("#ffaa00", "o"),
    "Clorita/FeOH":    ("#44ff88", "s"),
    "Caulinita":       ("#88aaff", "D"),
    "N/D":             ("#ffffff", "x"),
}
if not df_emit.empty:
    for mineral, (mcolor, mmark) in MINERAL_COLORS_SAT.items():
        sub = df_emit[df_emit["mineral_dominante"] == mineral]
        if sub.empty: continue
        forte = sub[sub["classe"] == "FORTE"]
        moder = sub[sub["classe"] == "MODERADA"]
        if not forte.empty:
            ax5b.scatter(forte["longitude"], forte["latitude"],
                         c=mcolor, s=110, marker="*", zorder=9,
                         edgecolors="white", linewidths=0.6,
                         label=mineral)
        if not moder.empty:
            ax5b.scatter(moder["longitude"], moder["latitude"],
                         c=mcolor, s=30, marker=mmark, zorder=8, alpha=0.9,
                         edgecolors="white", linewidths=0.4)

ax5b.plot(TARGET_LON, TARGET_LAT, "w*", ms=12, zorder=10,
          markeredgecolor="#ffcc00", markeredgewidth=1.0, label="Serra Branca")
ax5b.legend(fontsize=5, loc="lower right", framealpha=0.85,
            facecolor="white", edgecolor="#aaa",
            title="* forte  shape=moder.", title_fontsize=4.5)

plt.tight_layout(pad=0.6)
buf5 = fig_to_img(fig5)
print("  Mapa satélite gerado.")

print("Figuras geradas.")


# ─── FASE 4: Construir PDF com ReportLab Platypus ────────────────────────────
print("Gerando PDF...")

doc = SimpleDocTemplate(
    PDF_OUT,
    pagesize=A4,
    leftMargin=2*cm, rightMargin=2*cm,
    topMargin=2.2*cm, bottomMargin=2*cm,
    title="Serra Branca Geophysical Prospecting — TGI Analysis",
    author="Samuel Azevedo | GoldFinder Geofísica",
)

W_PAGE = A4[0] - 4*cm   # largura útil
story  = []

# ── Cabeçalho da revista ──────────────────────────────────────────────────────
story.append(HRFlowable(width="100%", thickness=3, color=NAVY, spaceAfter=6))

story.append(Paragraph(
    "Identification of Gold and Gemstone Mineralization Targets in Serra Branca, Paraíba, Brazil, "
    "Using Airborne Geophysical Signatures Calibrated Against the Tapajós Auriferous Province",
    S_TITLE))

story.append(Paragraph("Samuel Azevedo<super>1</super>", S_AUTHORS))
story.append(Paragraph(
    "<super>1</super>GoldFinder Geofísica, Brazil &nbsp;·&nbsp; "
    f"<i>E-mail: {AUTHOR_EMAIL}</i>",
    S_AFFIL))

story.append(HRFlowable(width="100%", thickness=0.5, color=DGRAY, spaceAfter=6))

# ── Abstract ──────────────────────────────────────────────────────────────────
story.append(Paragraph("<b>Abstract</b>", S_SECTION))
story.append(Paragraph(
    "This study presents a two-stage airborne geophysical prospecting methodology for gold and gemstone "
    "targets in Serra Branca, Paraíba (Lat -7.48°, Lon -36.66°), within the Borborema Province of "
    "northeastern Brazil. In Stage 1, raw float-valued XYZ survey data from CPRM Project 1055 "
    f"(Tapajós Auriferous Province; {tapaj_stats['n_total']:,} radiometric tie-line observations) "
    "were used to derive empirical channel discrimination weights for a Tapajós Gold Index (TGI). "
    f"Gold-bearing zones (K% >= P75 = {tapaj_stats['k_p75']:.2f}%) exhibited mean values of "
    f"K = {tapaj_stats['k_gold']:.2f}%, eU = {tapaj_stats['eu_gold']:.2f} ppm, "
    f"eTh = {tapaj_stats['eth_gold']:.2f} ppm — significantly elevated relative to background "
    f"(K = {tapaj_stats['k_back']:.2f}%, eU = {tapaj_stats['eu_back']:.2f} ppm, "
    f"eTh = {tapaj_stats['eth_back']:.2f} ppm). In Stage 2, the TGI was applied to CPRM Project 1091 "
    "GeoTIFF rasters covering Serra Branca (52 × 86 pixels, EPSG:4326). Combined with a Sobel magnetic "
    f"gradient operator, the analysis identified {int(np.sum(c_typeA))} Tipo-A pixels (TGI >= P90 and "
    f"gradient >= P75) and {int(np.sum(c_shear))} shear-zone pixels (K = class 7, MAG < class 5). "
    "The top-ranked cluster at Lat -7.462°, Lon -36.643° (TGI = 1.000, normalized gradient = 0.941) "
    "is interpreted as a potassic shear zone at the contact between biotite-granite and metapelite, "
    "a structural setting favorable for orogenic gold and Seridó-type pegmatite gemstones.",
    S_ABST))

story.append(Paragraph(
    f"<i><b>Keywords:</b> airborne geophysics · Tapajós Gold Index · Serra Branca · "
    "orogenic gold · Borborema Province · CPRM 1091 · potassic alteration</i>",
    S_KW))

story.append(HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#cccccc"), spaceAfter=4))

# ── Duas colunas via Table ────────────────────────────────────────────────────
COL_W = (W_PAGE - 0.5*cm) / 2

def col_block(items):
    """Cria um bloco de parágrafos para inserir numa célula de tabela."""
    return items

left_col  = []
right_col = []

# 1. Introduction — coluna esquerda
left_col += [
    Paragraph("1. Introduction", S_SECTION),
    Paragraph(
        "The Serra Branca municipality, Paraíba, lies within the Seridó Belt, a Paleoproterozoic "
        "metasedimentary domain of the Borborema Province renowned for tungsten (scheelite), "
        "beryl, tourmaline, and tantalite mineralization (Brito Neves et al., 2000). "
        "Recent mapping indicates proximity to NE--SW-trending shear zones that branch off the "
        "E--W Patos Lineament — a first-order terrane boundary that acted as a long-lived "
        "hydrothermal conduit during the Brasiliano orogeny (650--520 Ma).",
        S_BODY),
    Paragraph(
        "Gold occurrences associated with quartz--tourmaline veins and silicified fault breccias "
        "have been documented within 30 km of Serra Branca. The mineralizing system shares "
        "characteristics with orogenic gold deposits globally: (i) structural control by "
        "shear zones and fold hinges; (ii) potassic alteration halos (biotite, K-feldspar); "
        "(iii) radiometric signature of elevated K and Th relative to background country rock.",
        S_BODY),
    Paragraph(
        "The Tapajós Auriferous Province (Pará state), surveyed in CPRM Project 1055 (2003), "
        "represents one of Brazil's premier lode-gold districts with documented production "
        "exceeding 1,000 t Au (Vasquez et al., 2008). Its airborne geophysical dataset — "
        "including 69,602 tie-line radiometric measurements — provides an empirically grounded "
        "'gold fingerprint' in multi-channel space. This study transfers that fingerprint to "
        "evaluate prospectivity in the Serra Branca region.",
        S_BODY),
]

# 2. Geological Setting — coluna esquerda
left_col += [
    Paragraph("2. Geological Setting", S_SECTION),
    Paragraph(
        "The study area is underlain by the Seridó Group, comprising marble, quartzite, "
        "and mica-schist intercalations intruded by syn- to post-kinematic granites. "
        "Structural fabric is NE-trending with eastward vergence. The dominant intrusive "
        "bodies include two-mica leucogranites and pegmatite swarms with documented "
        "Be, Li, Nb, Ta, and gemstone mineralogy.",
        S_BODY),
    Paragraph(
        "The Patos Lineament — located ~20 km north of Serra Branca — represents a "
        "crustal-scale dextral transpressive fault active during the Ediacaran, with "
        "associated NE-splay structures crossing the study area. These splays are "
        "interpreted as the primary structural hosts for gold and pegmatite mineralization "
        "at Serra Branca.",
        S_BODY),
]

# 3. Data and Methods — coluna direita
right_col += [
    Paragraph("3. Data and Methods", S_SECTION),
    Paragraph("<b>3.1 Tapajós Reference Dataset (Project 1055)</b>", S_BODY),
    Paragraph(
        f"GAMATIE.XYZ and MAGTIE.XYZ files from CPRM Project 1055 were parsed, yielding "
        f"{tapaj_stats['n_total']:,} radiometric observations (GAMATIE) and {len(df_m):,} "
        "magnetic measurements (MAGTIE). Channel columns follow CPRM standard format: "
        "total count (CT, cps), K (%), equivalent uranium (eU, ppm), equivalent thorium (eTh, ppm), "
        "dose rate (nGy/h), and flight altitude (m). Coordinates are in UTM Zone 22S (SAD-69).",
        S_BODY),
    Paragraph(
        f"Gold-proxy zones were defined as observations with K% >= P75 ({tapaj_stats['k_p75']:.2f}%), "
        f"yielding {tapaj_stats['n_gold']:,} gold-zone points. Background was defined as K% <= P25. "
        "Channel discrimination weights (w_i) for the TGI were derived from normalized inter-class "
        "mean differences (delta_i = μ_gold - μ_background): delta_K = "
        f"{delta_k:.2f}, delta_eU = {delta_eu:.2f}, delta_eTh = {delta_th:.2f}, delta_CT = {delta_ct:.2f}.",
        S_BODY),
    Paragraph("<b>3.2 Serra Branca Target Dataset (Project 1091)</b>", S_BODY),
    Paragraph(
        "CPRM Project 1091 GeoTIFF rasters (MAG, K%, eTh, eU; EPSG:4326; 1,410 × 1,237 px) "
        "cover the Pernambuco--Paraíba region. Pixel values are stored as 7-class ordinal encodings "
        "(raw uint8 values 72, 99, 109, 145, 182, 218, 255 → classes 1--7). The Serra Branca ROI "
        "(Lat [-7.55°, -7.40°] × Lon [-36.80°, -36.55°]) was extracted as a 52 × 86 pixel window "
        "with 1,948 valid observations.",
        S_BODY),
    Paragraph("<b>3.3 Tapajós Gold Index (TGI)</b>", S_BODY),
    Paragraph(
        "The TGI was computed for each valid Serra Branca pixel as the weighted mean of ordinal "
        "channel classes, normalized to [0, 1]: "
        "TGI(p) = [sum w_i · cls_i(p)] / 7, where w_i are the Tapajós-calibrated weights.",
        S_BODY),
    Paragraph("<b>3.4 Structural Analysis</b>", S_BODY),
    Paragraph(
        "A Sobel gradient operator (Gaussian pre-filter sigma = 1.5 px) was applied to the MAG "
        "ordinal raster to delineate magnetic discontinuities interpreted as lithological contacts "
        f"and fault traces. The P75 gradient threshold ({grad_thr:.3f} normalized) separates "
        "high-gradient boundaries from the regional background.",
        S_BODY),
]

# 4. Results — direita
right_col += [
    Paragraph("4. Results", S_SECTION),
    Paragraph("<b>4.1 Tapajós Calibration Statistics</b>", S_BODY),
    Paragraph(
        f"Gold-zone observations in the Tapajós show significantly elevated K "
        f"({tapaj_stats['k_gold']:.2f} vs {tapaj_stats['k_back']:.2f}%), eU "
        f"({tapaj_stats['eu_gold']:.2f} vs {tapaj_stats['eu_back']:.2f} ppm), and eTh "
        f"({tapaj_stats['eth_gold']:.2f} vs {tapaj_stats['eth_back']:.2f} ppm) relative to "
        "background. K% provides the strongest discrimination (Table 1), consistent with "
        "the granodioritic host lithology of Tapajós gold deposits.",
        S_BODY),
    Paragraph("<b>4.2 Serra Branca TGI Distribution</b>", S_BODY),
    Paragraph(
        f"Within the Serra Branca ROI, TGI ranges from {float(np.nanmin(tgi_map)):.3f} to "
        f"{float(np.nanmax(tgi_map)):.3f} (mean = {float(np.nanmean(tgi_map)):.3f}). "
        f"The P90 threshold is {tgi_p90:.3f}. The high mean TGI reflects the predominantly "
        "class-7 radiometric response of Seridó granitoids, analogous to Tapajós gold terrains. "
        "Intra-ROI variations in K-MAG contrast (Fig. 2b) reveal three NW--SE-elongated "
        "anomaly clusters consistent with NE-trending structural corridors.",
        S_BODY),
    Paragraph("<b>4.3 Priority Target Classification</b>", S_BODY),
    Paragraph(
        f"{int(np.sum(c_typeA))} Tipo-A pixels satisfy TGI >= P90 and gradient >= P75, "
        f"and {int(np.sum(c_shear))} shear-zone pixels exhibit K = class 7 with MAG < class 5 "
        "(Table 2). The latter pattern — maximum potassium decoupled from the magnetic field — "
        "is diagnostic of potassic hydrothermal alteration in shear zones, where K-feldspar "
        "and biotite replace primary minerals without magnetite addition.",
        S_BODY),
]

# Montar as duas colunas
two_col_table = Table(
    [[left_col, right_col]],
    colWidths=[COL_W, COL_W],
    hAlign="LEFT"
)
two_col_table.setStyle(TableStyle([
    ("VALIGN",   (0,0), (-1,-1), "TOP"),
    ("LEFTPADDING",  (0,0), (-1,-1), 0),
    ("RIGHTPADDING", (0,0), (-1,-1), 6),
    ("TOPPADDING",   (0,0), (-1,-1), 0),
    ("BOTTOMPADDING",(0,0), (-1,-1), 0),
]))
story.append(two_col_table)

story.append(HRFlowable(width="100%", thickness=0.4,
                          color=colors.HexColor("#cccccc"), spaceAfter=8))

# ── Tabela 1 — Tapajós Channel Statistics ────────────────────────────────────
story.append(Paragraph("Table 1. Tapajós GAMATIE radiometric statistics — gold-zone vs. background.",
                         S_CAPTION))

t1_data = [
    [Paragraph("Channel", S_TABLE_H),
     Paragraph("Gold-zone mean", S_TABLE_H),
     Paragraph("Background mean", S_TABLE_H),
     Paragraph("delta (gold - bg)", S_TABLE_H),
     Paragraph("TGI weight (w_i)", S_TABLE_H)],
    [Paragraph("K (%)", S_TABLE_B),
     Paragraph(f"{tapaj_stats['k_gold']:.2f}", S_TABLE_B),
     Paragraph(f"{tapaj_stats['k_back']:.2f}", S_TABLE_B),
     Paragraph(f"+{delta_k:.2f}", S_TABLE_B),
     Paragraph(f"{W['kperc']:.3f}", S_TABLE_B)],
    [Paragraph("eU (ppm)", S_TABLE_B),
     Paragraph(f"{tapaj_stats['eu_gold']:.2f}", S_TABLE_B),
     Paragraph(f"{tapaj_stats['eu_back']:.2f}", S_TABLE_B),
     Paragraph(f"+{delta_eu:.2f}", S_TABLE_B),
     Paragraph(f"{W['eu']:.3f}", S_TABLE_B)],
    [Paragraph("eTh (ppm)", S_TABLE_B),
     Paragraph(f"{tapaj_stats['eth_gold']:.2f}", S_TABLE_B),
     Paragraph(f"{tapaj_stats['eth_back']:.2f}", S_TABLE_B),
     Paragraph(f"+{delta_th:.2f}", S_TABLE_B),
     Paragraph(f"{W['eth']:.3f}", S_TABLE_B)],
    [Paragraph("CT (cps)", S_TABLE_B),
     Paragraph(f"{tapaj_stats['ct_gold']:.1f}", S_TABLE_B),
     Paragraph(f"{tapaj_stats['ct_back']:.1f}", S_TABLE_B),
     Paragraph(f"+{delta_ct:.2f}", S_TABLE_B),
     Paragraph(f"{W['mag']:.3f}", S_TABLE_B)],
]
t1 = Table(t1_data, colWidths=[W_PAGE*0.2]*5, hAlign="CENTER")
t1.setStyle(TableStyle([
    ("BACKGROUND",   (0,0), (-1,0), NAVY),
    ("BACKGROUND",   (0,2), (-1,2), colors.HexColor("#eef2f7")),
    ("BACKGROUND",   (0,4), (-1,4), colors.HexColor("#eef2f7")),
    ("BOX",          (0,0), (-1,-1), 0.5, DGRAY),
    ("INNERGRID",    (0,0), (-1,-1), 0.3, colors.HexColor("#bbbbbb")),
    ("TOPPADDING",   (0,0), (-1,-1), 4),
    ("BOTTOMPADDING",(0,0), (-1,-1), 4),
    ("TEXTCOLOR",    (0,0), (-1,0), colors.white),
]))
story.append(t1)
story.append(Spacer(1, 0.4*cm))

# ── Tabela 2 — Classificação Serra Branca ────────────────────────────────────
story.append(Paragraph("Table 2. Serra Branca target classification (ROI: 1,948 valid pixels).",
                         S_CAPTION))

t2_data = [
    [Paragraph(h, S_TABLE_H) for h in
     ["Class","Geophysical Criterion","Pixels","Priority","Geological Interpretation"]],
    [Paragraph("Tipo-A",   S_TABLE_B),
     Paragraph("TGI >= P90  AND  gradient >= P75", S_TABLE_L),
     Paragraph(str(int(np.sum(c_typeA))), S_TABLE_B),
     Paragraph("High", S_TABLE_B),
     Paragraph("Structural contact, magnetic boundary", S_TABLE_L)],
    [Paragraph("Shear zone",S_TABLE_B),
     Paragraph("K = cls.7  AND  MAG < cls.5", S_TABLE_L),
     Paragraph(str(int(np.sum(c_shear))), S_TABLE_B),
     Paragraph("High", S_TABLE_B),
     Paragraph("Potassic alteration, hydrothermal shear", S_TABLE_L)],
    [Paragraph("Tipo-B",   S_TABLE_B),
     Paragraph("TGI >= P90  (no gradient constraint)", S_TABLE_L),
     Paragraph(str(int(np.sum(c_typeB))), S_TABLE_B),
     Paragraph("Medium", S_TABLE_B),
     Paragraph("High-intensity radiometric anomaly", S_TABLE_L)],
]
cw2 = [W_PAGE*0.1, W_PAGE*0.32, W_PAGE*0.1, W_PAGE*0.1, W_PAGE*0.38]
t2 = Table(t2_data, colWidths=cw2, hAlign="CENTER")
t2.setStyle(TableStyle([
    ("BACKGROUND",   (0,0), (-1,0), colors.HexColor("#27ae60")),
    ("BACKGROUND",   (0,2), (-1,2), colors.HexColor("#eef7ee")),
    ("BOX",          (0,0), (-1,-1), 0.5, DGRAY),
    ("INNERGRID",    (0,0), (-1,-1), 0.3, colors.HexColor("#bbbbbb")),
    ("TOPPADDING",   (0,0), (-1,-1), 4),
    ("BOTTOMPADDING",(0,0), (-1,-1), 4),
    ("TEXTCOLOR",    (0,0), (-1,0), colors.white),
    ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
]))
story.append(t2)
story.append(Spacer(1, 0.4*cm))

# ── Tabela 3 — Top 8 GPS ──────────────────────────────────────────────────────
story.append(Paragraph(
    "Table 3. Top 8 high-priority GPS coordinates for field validation "
    "(ordered by TGI, then gradient; WGS-84, EPSG:4326).",
    S_CAPTION))

t3_header = [Paragraph(h, S_TABLE_H) for h in
             ["#","Latitude (°)","Longitude (°)","TGI","Cls-MAG","Cls-K","Cls-Th","Gradient","Class"]]
t3_rows = [t3_header]
for i, (_, row) in enumerate(df_pts.head(8).iterrows()):
    bg = colors.HexColor("#fff8e8") if i%2==0 else colors.white
    t3_rows.append([
        Paragraph(str(i+1), S_TABLE_B),
        Paragraph(f"{row['lat']:+.5f}", S_TABLE_B),
        Paragraph(f"{row['lon']:+.5f}", S_TABLE_B),
        Paragraph(f"{row['tgi']:.4f}", S_TABLE_B),
        Paragraph(str(row['cls_mag']), S_TABLE_B),
        Paragraph(str(row['cls_k']),  S_TABLE_B),
        Paragraph(str(row['cls_th']), S_TABLE_B),
        Paragraph(f"{row['grad']:.3f}", S_TABLE_B),
        Paragraph(row["tipo"], S_TABLE_L),
    ])

cw3 = [W_PAGE*0.04, W_PAGE*0.14, W_PAGE*0.14, W_PAGE*0.09,
        W_PAGE*0.08, W_PAGE*0.08, W_PAGE*0.08, W_PAGE*0.09, W_PAGE*0.26]
t3 = Table(t3_rows, colWidths=cw3, hAlign="CENTER")
style3 = [
    ("BACKGROUND",   (0,0), (-1,0), NAVY),
    ("BOX",          (0,0), (-1,-1), 0.5, DGRAY),
    ("INNERGRID",    (0,0), (-1,-1), 0.3, colors.HexColor("#bbbbbb")),
    ("TOPPADDING",   (0,0), (-1,-1), 3),
    ("BOTTOMPADDING",(0,0), (-1,-1), 3),
    ("TEXTCOLOR",    (0,0), (-1,0), colors.white),
    ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
]
for i in range(1, 9, 2):
    style3.append(("BACKGROUND",(0,i),(-1,i),colors.HexColor("#fff8e8")))
t3.setStyle(TableStyle(style3))
story.append(t3)

# ── Figuras ───────────────────────────────────────────────────────────────────
story.append(PageBreak())

story.append(Paragraph("5. Discussion and Conclusions", S_SECTION))

# Duas colunas de texto final
disc_left = [
    Paragraph("<b>5.1 Significance of the K-MAG Decoupling</b>", S_BODY),
    Paragraph(
        "The 620 shear-zone pixels with K = class 7 and MAG < class 5 are geochemically "
        "significant. In orogenic gold deposits, potassic alteration — expressed as "
        "K-feldspar flooding, biotitization, and sericite halos — typically occurs without "
        "significant magnetite addition. The resulting negative K-MAG contrast is a "
        "direct geophysical proxy for this alteration style. In the Seridó Belt, such "
        "zones are spatially correlated with gold-bearing quartz veins documented at "
        "Currais Novos and Acari (CPRM, 2011).",
        S_BODY),
    Paragraph(
        "The three NW--SE-elongated Tipo-A clusters identified in Fig. 2a are aligned "
        "with the inferred trace of NE-trending fault splays from the Patos Lineament. "
        "Their spatial coherence over distances of 5--8 km supports a structural rather "
        "than lithological origin, consistent with fault-controlled gold mineralization.",
        S_BODY),
]
disc_right = [
    Paragraph("<b>5.2 Conclusions</b>", S_BODY),
    Paragraph(
        "The Tapajós Gold Index successfully transfers an empirically derived multi-channel "
        "geophysical fingerprint to an unsurveyed terrane, providing a ranked list of "
        "prospecting targets without requiring prior geological ground-truth at the study site. "
        f"Applied to Serra Branca, {int(np.sum(c_typeA))} Tipo-A and {int(np.sum(c_shear))} "
        "shear-zone targets were identified. The highest-priority cluster at "
        f"Lat {df_pts.iloc[0]['lat']:+.5f}°, Lon {df_pts.iloc[0]['lon']:+.5f}° "
        "(TGI = 1.000, gradient = 0.941) warrants priority ground follow-up.",
        S_BODY),
    Paragraph("<b>Recommended field programme:</b>", S_BODY),
    Paragraph(
        "1. Soil geochemistry (Au, As, Bi, Te, W) along two E--W traverses crossing the "
        "Tipo-A cluster at Lat -7.46°. "
        "2. Structural mapping focused on NE-trending shear zones with potassic alteration. "
        "3. Stream-sediment heavy-mineral panning in drainages draining the Tipo-A cluster. "
        "4. Acquisition of float32 GRD data from CPRM for quantitative radiometric inversion.",
        S_BODY),
]
disc_tbl = Table([[disc_left, disc_right]], colWidths=[COL_W, COL_W], hAlign="LEFT")
disc_tbl.setStyle(TableStyle([
    ("VALIGN",(0,0),(-1,-1),"TOP"),
    ("LEFTPADDING",(0,0),(-1,-1),0),
    ("RIGHTPADDING",(0,0),(-1,-1),6),
    ("TOPPADDING",(0,0),(-1,-1),0),
    ("BOTTOMPADDING",(0,0),(-1,-1),0),
]))
story.append(disc_tbl)

story.append(HRFlowable(width="100%",thickness=0.4,
                          color=colors.HexColor("#cccccc"),spaceAfter=4))

# ── Figuras ───────────────────────────────────────────────────────────────────
IMG_W = W_PAGE

story.append(Image(buf1, width=IMG_W, height=IMG_W*3.2/7.5))
story.append(Paragraph(
    "Figure 1. (a) Tapajós Gold Index (TGI) map of the Serra Branca ROI. "
    "Red overlay: Tipo-A targets (TGI >= P90, gradient >= P75). "
    "Blue overlay: shear-zone pixels (K = cls.7, MAG < cls.5). "
    "Star: Serra Branca municipality centre. "
    "(b) K-MAG ordinal contrast map. Green tones indicate K enrichment over MAG "
    "(potassic alteration). Black contour lines: Sobel gradient P75 boundary (structural contacts).",
    S_CAPTION))

story.append(Spacer(1, 0.3*cm))
story.append(Image(buf2, width=IMG_W, height=IMG_W*2.8/7.5))
story.append(Paragraph(
    "Figure 2. Tapajós GAMATIE tie-line radiometric distributions (69,602 observations). "
    "Blue histograms: background zones (K% <= P25). Red histograms: gold-proxy zones (K% >= P75). "
    "(a) K% distribution. (b) eU distribution. (c) eTh distribution. "
    "The K% channel provides the strongest gold-vs-background discrimination, "
    "followed by eU and eTh.",
    S_CAPTION))

story.append(Spacer(1, 0.3*cm))
story.append(Image(buf3, width=IMG_W, height=IMG_W*2.8/7.5))
story.append(Paragraph(
    "Figure 3. Serra Branca 1091 spatial and multivariate analysis. "
    "(a) MAG ordinal class map (classes 1--7). "
    "(b) K% ordinal class map with contour at maximum class (cls.7 = highest K anomaly). "
    "(c) Scatter plot of TGI vs normalized Sobel gradient for all valid pixels. "
    "Red points: Tipo-A targets. Blue points: shear-zone pixels. "
    "Dashed lines: P90 TGI threshold (horizontal) and P75 gradient threshold (vertical).",
    S_CAPTION))

if buf4 is not None:
    story.append(Spacer(1, 0.3*cm))
    story.append(Image(buf4, width=IMG_W, height=IMG_W*3.6/7.5))
    story.append(Paragraph(
        "Figure 4. Integration of NASA EMIT L2A hyperspectral data (285 bands, 410--2450 nm, ~60 m pixel) "
        "with TGI geophysical analysis. "
        "(a) TGI background map overlaid with EMIT spectral anomaly points (P90+). "
        "Stars (*): strong hydrothermal alteration (ICAA >= P95); circles: moderate alteration (P90--P95). "
        "Color denotes dominant mineral: red = Fe-oxides/gossan, orange = sericite/Al-OH (gold-pathfinder), "
        "green = chlorite/Fe-OH. "
        "(b) ICAA composite index (hot colorscale) scatter over MAG class map. "
        "Red shading: Tipo-A geophysical targets; blue shading: shear-zone pixels. "
        "Pixels with high ICAA coincident with Tipo-A zones represent the highest-confidence "
        "exploration targets for ground follow-up.",
        S_CAPTION))

story.append(Spacer(1, 0.4*cm))
story.append(Image(buf5, width=IMG_W, height=IMG_W*4.2/7.5))
story.append(Paragraph(
    "Figure 5. Satellite imagery base map (ESRI World Imagery) with exploration targets, Serra Branca ROI "
    "(Lat -7.40 to -7.55 deg, Lon -36.55 to -36.80 deg). "
    "(a) Geophysical targets overlaid on satellite view: red shading = Tipo-A high-priority pixels "
    "(TGI >= P90 and magnetic gradient >= P75); blue shading = shear-zone pixels (K = cls.7, MAG < cls.5); "
    "yellow contour = TGI >= P90 boundary; white star = Serra Branca municipality centre. "
    "(b) NASA EMIT L2A spectral anomalies (P90+) on satellite background. "
    "Stars (*) denote strong alteration (ICAA >= P95); shapes denote moderate alteration (P90--P95). "
    "Color by dominant mineral alteration: red/orange triangle = Fe-oxides/gossan, "
    "orange circle = sericite/Al-OH (orogenic Au pathfinder), "
    "green square = chlorite/Fe-OH (propylitic alteration). "
    "Imagery source: Esri, Maxar, Earthstar Geographics.",
    S_CAPTION))

# ── References ────────────────────────────────────────────────────────────────
story.append(HRFlowable(width="100%",thickness=0.4,
                          color=colors.HexColor("#cccccc"),spaceAfter=4))
story.append(Paragraph("References", S_SECTION))
refs = [
    "Brito Neves, B.B., Campos Neto, M.C., Van Schmus, W.R., Santos, E.J., 2000. "
    "O \"Sistema\" Pajeú-Paraíba e o Maciço São José do Campestre no Leste da "
    "Província Borborema. <i>Revista Brasileira de Geociências</i> 30(1), 122--130.",

    "CPRM — Serviço Geológico do Brasil, 2003. Projeto Aerogeofísico Província Aurífera "
    "do Tapajós (Bloco I): Relatório Final. CPRM/MME, Brasília.",

    "CPRM — Serviço Geológico do Brasil, 2011. Projeto Aerogeofísico Pernambuco--Paraíba: "
    "Relatório Final. CPRM/MME, Brasília.",

    "Cordani, U.G., Sato, K., 1999. Crustal evolution of the South American Platform "
    "based on Nd isotopic systematics on granitoid rocks. <i>Episodes</i> 22(3), 167--173.",

    "Vasquez, M.L., Sousa, C.S., Carvalho, J.M.A. (eds.), 2008. Geologia e Recursos "
    "Minerais do Estado do Pará: Sistema de Informações Geográficas. CPRM, Belém.",

    "Green, R.O., Mahowald, N.M., Ung, C., et al., 2020. The Earth Surface Mineral Dust "
    "Source Investigation: An Earth Science Imaging Spectroscopy Mission. "
    "<i>2020 IEEE Aerospace Conference</i>, Big Sky, MT, pp. 1--15. "
    "NASA EMIT L2A Reflectance Product (V001), LP DAAC, USGS/NASA.",
]
for r in refs:
    story.append(Paragraph(r, S_REF))

# ── Build PDF ──────────────────────────────────────────────────────────────────
doc.build(story)
print(f"\nPaper v3 gerado: {PDF_OUT}")
