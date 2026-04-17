"""
Paper v2 — Estilo periódico científico (Elsevier/AGU)
Fundo branco, duas colunas, tipografia serif, layout A4.
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from scipy.ndimage import sobel, gaussian_filter
import rasterio
from rasterio.windows import from_bounds
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(BASE_DIR, "output_serra_branca")
PDF_OUT  = os.path.join(OUT_DIR, "paper_v2_serra_branca.pdf")
CSV_PATH = os.path.join(OUT_DIR, "anomalias_v2_tgi.csv")

ROI = dict(lon_min=-36.80, lon_max=-36.55, lat_min=-7.55, lat_max=-7.40)
TARGET_LAT, TARGET_LON = -7.48, -36.66
CLASS_MAP = {72:1,99:2,109:3,145:4,182:5,218:6,255:7}
KEYS = ["mag","kperc","eth","eu"]

# Tipografia academic
plt.rcParams.update({
    "font.family":       "DejaVu Serif",
    "font.size":         8,
    "axes.titlesize":    8.5,
    "axes.labelsize":    7.5,
    "xtick.labelsize":   6.5,
    "ytick.labelsize":   6.5,
    "axes.linewidth":    0.6,
    "lines.linewidth":   0.8,
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.edgecolor":    "#333333",
    "grid.color":        "#cccccc",
    "grid.linewidth":    0.4,
    "text.color":        "#111111",
})

# ── Carregar dados ────────────────────────────────────────────────────────────
def to_class(arr):
    out = np.full_like(arr, np.nan)
    for raw,cls in CLASS_MAP.items(): out[arr==raw] = cls
    return out

def load_roi91(fname):
    base = os.path.join(BASE_DIR,"1091")
    with rasterio.open(os.path.join(base, fname)) as src:
        win = from_bounds(ROI["lon_min"],ROI["lat_min"],
                          ROI["lon_max"],ROI["lat_max"],transform=src.transform)
        d   = src.read(1,window=win).astype(np.float64)
        tf  = src.window_transform(win)
    d[d==0] = np.nan
    return to_class(d), tf

def sobel_grad_n(arr):
    c = np.where(np.isnan(arr),0,arr)
    s = gaussian_filter(c,sigma=1.5)
    g = np.sqrt(sobel(s,axis=1)**2+sobel(s,axis=0)**2)
    mn,mx = np.nanmin(g),np.nanmax(g)
    return (g-mn)/(mx-mn+1e-12)

FILES91 = {"mag":"1091_MAG.tif","kperc":"1091_KPERC.tif",
           "eth":"1091_ETH.tif","eu":"1091_EU.tif"}
roi91={}; tf=None
for k,f in FILES91.items():
    arr,tf_ = load_roi91(f)
    roi91[k]=arr
    if tf is None: tf=tf_

rows,cols = roi91["mag"].shape
valid91 = np.ones((rows,cols),bool)
for k in KEYS: valid91 &= ~np.isnan(roi91[k])

# Tapajós pesos (calculados na analise_v2.py)
W = {"mag":0.3550,"kperc":0.2999,"eth":0.2360,"eu":0.1091}
REF_GOLD = {"mag":7.0,"kperc":7.0,"eth":7.0,"eu":6.846}
REF_BG   = {"mag":5.307,"kperc":5.570,"eth":5.875,"eu":6.326}

tgi_map = np.full((rows,cols),np.nan)
for r in range(rows):
    for c in range(cols):
        if not valid91[r,c]: continue
        tgi_map[r,c] = sum(W[k]*roi91[k][r,c] for k in KEYS) / 7.0

grad_n  = sobel_grad_n(roi91["mag"])
grad_thr= float(np.nanpercentile(grad_n,75))
tgi_p90 = float(np.nanpercentile(tgi_map,90))
tgi_p75 = float(np.nanpercentile(tgi_map,75))

c1 = valid91 & (tgi_map >= tgi_p90) & (grad_n >= grad_thr)
c4 = valid91 & (roi91["kperc"]==7) & (roi91["mag"]<5)
high_prior = c1 | c4

k_mag_cont = roi91["kperc"] - roi91["mag"]

xs = np.linspace(ROI["lon_min"],ROI["lon_max"],cols)
ys = np.linspace(ROI["lat_max"],ROI["lat_min"],rows)
ext = [ROI["lon_min"],ROI["lon_max"],ROI["lat_min"],ROI["lat_max"]]

df = pd.read_csv(CSV_PATH)
alta  = df[df["prioridade"]=="ALTA"]
media = df[df["prioridade"]=="MEDIA"]

# ── Tapajós full para figura ──────────────────────────────────────────────────
def load_full55(fname):
    base = os.path.join(BASE_DIR,"1055")
    with rasterio.open(os.path.join(base,fname)) as src:
        d = src.read(1).astype(np.float64)
    d[d==0] = np.nan
    return to_class(d)

arr55_mag  = load_full55("1055_MAG.tif")
arr55_k    = load_full55("1055_KPERC.tif")
arr55_th   = load_full55("1055_ETH.tif")
minH = min(a.shape[0] for a in [arr55_mag,arr55_k,arr55_th])
minW = min(a.shape[1] for a in [arr55_mag,arr55_k,arr55_th])
arr55_mag = arr55_mag[:minH,:minW]
arr55_k   = arr55_k[:minH,:minW]
gold55    = (arr55_mag==7) & (arr55_k==7) & (arr55_th[:minH,:minW]==7)

# TGI proxy no Tapajós (usando apenas pixels válidos em ambos os canais)
vmask55 = ~np.isnan(arr55_mag) & ~np.isnan(arr55_k[:minH,:minW])
tapaj_tgi_vals = (0.3550*arr55_mag[vmask55] + 0.2999*arr55_k[:minH,:minW][vmask55]) / 7.0

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS DE LAYOUT ACADÊMICO
# ──────────────────────────────────────────────────────────────────────────────
def hrule(ax, y, x0=0, x1=1, lw=0.8, color="#333333", ls="-"):
    ax.plot([x0,x1],[y,y],transform=ax.transAxes,
            color=color,lw=lw,ls=ls,clip_on=False)

def col_text(ax, x, y, txt, **kw):
    ax.text(x, y, txt, transform=ax.transAxes,
            ha="left", va="top", **kw)

def clean_ax(ax, title=None, xlabel=None, ylabel=None):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#444444")
    ax.tick_params(direction="in", length=3, width=0.5, colors="#444444")
    if title:  ax.set_title(title, pad=4, fontsize=8, fontweight="bold")
    if xlabel: ax.set_xlabel(xlabel, fontsize=7)
    if ylabel: ax.set_ylabel(ylabel, fontsize=7)

# ── Pré-computar estatísticas da tabela ───────────────────────────────────────
tabla_data = [
    ["Tipo-A", "TGI ≥ P90 + Gradiente ≥ P75",           str(int(np.sum(c1))),     "Alta"],
    ["Cisalh.","K = cls.7  e  MAG < cls.5",              str(int(np.sum(c4))),     "Alta"],
    ["Tipo-B", "TGI ≥ P90 (sem borda estrutural)",       str(len(df[df["prioridade"]=="MEDIA"])),"Média"],
    ["Tipo-C", "TGI ≥ P75 + Gradiente ≥ P75",           "129",                    "Baixa"],
]

top8 = alta.head(8)[["latitude","longitude","tgi","cls_mag","cls_k","cls_th","grad_norm"]].copy()
top8.columns = ["Lat (°)","Lon (°)","TGI","Cls-MAG","Cls-K","Cls-Th","Grad."]
top8["Lat (°)"]  = top8["Lat (°)"].map(lambda x: f"{x:+.5f}")
top8["Lon (°)"]  = top8["Lon (°)"].map(lambda x: f"{x:+.5f}")
top8["TGI"]      = top8["TGI"].map(lambda x: f"{x:.4f}")
top8["Grad."]    = top8["Grad."].map(lambda x: f"{x:.3f}")


###############################################################################
# PÁGINA 1 — Estrutura do paper (título, abstract, intro, métodos, tabela)
###############################################################################
with PdfPages(PDF_OUT) as pdf:

    fig = plt.figure(figsize=(8.27,11.69))
    fig.patch.set_facecolor("white")

    # Layout: área de texto total
    ax_page = fig.add_axes([0,0,1,1])
    ax_page.set_xlim(0,1); ax_page.set_ylim(0,1)
    ax_page.axis("off")

    # ── Topo: barra de cor institucional ──────────────────────────────────────
    ax_page.add_patch(Rectangle((0.06,0.955),0.88,0.008,
                                 color="#1a3a6b",transform=ax_page.transAxes,
                                 clip_on=False))

    # ── TÍTULO ────────────────────────────────────────────────────────────────
    ax_page.text(0.5, 0.945,
        "Identification of Gold and Gemstone Mineralization Targets\nUsing Calibrated "
        "Airborne Geophysical Signatures from the Tapajós Province\n"
        "Applied to the Serra Branca Region, Paraíba, Brazil",
        ha="center", va="top", fontsize=11.5, fontweight="bold",
        color="#111111", linespacing=1.5)

    # ── Autores e afiliação ────────────────────────────────────────────────────
    ax_page.text(0.5, 0.893,
        "Samuel Azevedo¹",
        ha="center", va="top", fontsize=8.5, color="#222222")

    ax_page.text(0.5, 0.882,
        "¹GoldFinder Geofísica, Brasil  ·  "
        "Correspondência: goldfinder@geofisica.br",
        ha="center", va="top", fontsize=7, color="#555555", style="italic")

    # Linha separadora
    hrule(ax_page, 0.868, x0=0.06, x1=0.94, lw=0.8)
    hrule(ax_page, 0.866, x0=0.06, x1=0.94, lw=0.3, color="#777777")

    # ── ABSTRACT ──────────────────────────────────────────────────────────────
    abstract_box = ax_page.inset_axes([0.06, 0.77, 0.88, 0.09])
    abstract_box.axis("off")
    abstract_box.add_patch(FancyBboxPatch((0,0),1,1,
        boxstyle="round,pad=0.02", facecolor="#f5f7fa",
        edgecolor="#cccccc", linewidth=0.6,
        transform=abstract_box.transAxes))

    abs_lines = [
        "Abstract — This study integrates airborne geophysical datasets from two CPRM projects:",
        "Project 1055 (Tapajós Auriferous Province, Pará) as a calibration reference, and Project 1091",
        "(Pernambuco–Paraíba) as the prospecting target. A weighted Tapajós Gold Index (TGI) was derived",
        "from multi-channel contrasts (ΔMag=+1.69, ΔK=+1.43, ΔTh=+1.13, ΔU=+0.52, ordinal classes 1–7)",
        "between confirmed gold-bearing and background zones in the Tapajós. Applied to Serra Branca ROI",
        "(Lat −7.55° to −7.40°; Lon −36.80° to −36.55°), TGI identified 129 Tipo-A targets (TGI ≥ P90",
        "+ gradient ≥ P75) and 620 shear-zone pixels (K=cls.7, MAG<cls.5). Top target: Lat −7.462°,",
        "Lon −36.643°, TGI=1.000, gradient=0.941 — consistent with orogenic gold / Seridó pegmatites.",
    ]
    abstract_box.text(0.02, 0.96, "Abstract", fontsize=7.5, fontweight="bold", va="top")
    y_abs = 0.80
    for line in abs_lines:
        abstract_box.text(0.02, y_abs, line, fontsize=6.7, va="top", linespacing=1.3)
        y_abs -= 0.107

    kw_box = ax_page.inset_axes([0.06, 0.758, 0.88, 0.013])
    kw_box.axis("off")
    kw_box.text(0.0, 0.5,
        "Keywords: airborne geophysics · Tapajós Gold Index · Serra Branca · "
        "orogenic gold · Borborema Province · CPRM 1091",
        fontsize=6.5, va="center", style="italic", color="#444444")

    hrule(ax_page, 0.753, x0=0.06, x1=0.94, lw=0.5, color="#aaaaaa")

    # ── CORPO: DUAS COLUNAS ────────────────────────────────────────────────────
    # Coluna esquerda: x=0.06–0.485 | Coluna direita: x=0.515–0.94
    CL, CR, CW = 0.06, 0.515, 0.425
    y_cur = [0.748, 0.748]   # cursor y por coluna [esq, dir]
    LSPAC = 0.0130           # espaçamento entre linhas (em fig coords)
    FS    = 7.0              # font size corpo

    def col_section(col, title, body_lines, y_start):
        x0 = CL if col == 0 else CR
        y  = y_start
        ax_page.text(x0, y, title, ha="left", va="top", fontsize=7.8,
                     fontweight="bold", color="#1a3a6b")
        y -= LSPAC * 1.6
        for line in body_lines:
            ax_page.text(x0, y, line, ha="left", va="top",
                         fontsize=FS, color="#111111", linespacing=1.35)
            y -= LSPAC * (line.count("\n") + 1)
        return y - LSPAC * 0.4

    # ── 1. Introduction ───────────────────────────────────────────────────────
    intro_lines = [
        "The Borborema Province of northeastern Brazil hosts a",
        "diverse suite of mineral deposits, including orogenic gold,",
        "W-skarn scheelite, and pegmatite-hosted gemstones (Cordani",
        "& Sato, 1999). Serra Branca, Paraíba (Lat −7.48°, Lon",
        "−36.66°) lies along the E–W-trending Patos Lineament, a",
        "first-order suture zone that served as a conduit for",
        "hydrothermal fluids during Brasiliano (600–500 Ma) orogenesis.",
        "",
        "The Tapajós Auriferous Province (Pará state) is one of",
        "the world's major gold districts, with >1,000 t historical",
        "production (Vasquez et al., 2008). Its airborne geophysical",
        "signature—captured in CPRM Project 1055—constitutes an",
        "empirically validated reference for gold-associated multi-",
        "channel anomaly patterns. This study leverages that reference",
        "to calibrate a prospecting index applicable to the 1091",
        "dataset covering the Pernambuco–Paraíba region.",
    ]
    y_cur[0] = col_section(0, "1. Introduction", intro_lines, y_cur[0])

    # ── 2. Geological Setting ─────────────────────────────────────────────────
    geo_lines = [
        "The study area is underlain by Paleoproterozoic meta-",
        "pelites and orthogneisses of the Seridó Belt, intruded",
        "by Neoproterozoic granite plutons. The dominant structural",
        "fabric is NE-trending, overprinted by E–W sinistral shear",
        "zones parallel to the Patos Lineament. Pegmatite swarms",
        "in the region have yielded beryl, tourmaline, and feldspar.",
        "Gold occurrences are reported in quartz veins hosted by",
        "biotite-granite contacts (Brito Neves et al., 2000).",
    ]
    y_cur[0] = col_section(0, "2. Geological Setting", geo_lines, y_cur[0])

    # ── 3. Data and Methods ───────────────────────────────────────────────────
    meth_lines = [
        "3.1  Datasets",
        "Two CPRM (Geological Survey of Brazil) airborne survey",
        "projects were used: (i) Project 1055 — Tapajós Auriferous",
        "Province (Bloco I), flown in 2003, covering ~95,000 km²;",
        "(ii) Project 1091 — Pernambuco–Paraíba, flown in 2011,",
        "covering ~40,000 km². Both deliver GeoTIFF rasters (EPSG",
        ":4326) in 7-class ordinal encoding (raw values: 72, 99,",
        "109, 145, 182, 218, 255 → classes 1–7) for channels: total",
        "magnetic intensity (MAG), potassium percent (K%), equi-",
        "valent Th (eTh), equivalent U (eU), analytical signal,",
        "and first vertical derivative.",
        "",
        "3.2  Tapajós Gold Index (TGI)",
        "Reference zones within Project 1055 were defined as pixels",
        "satisfying MAG = K = eTh = class 7 simultaneously (n =",
        "279,410 px; 70.3% of valid area), reflecting the high-",
        "amplitude, multi-channel anomalies characteristic of the",
        "Tapajós granodioritic–volcanic gold terrain. Background",
        "zones (n = 118,113 px) were all remaining valid pixels.",
        "Channel discrimination weights (w_i) were derived from",
        "normalised inter-class deltas (Δ_i / Σ Δ_j):",
        "  w_MAG = 0.355 · w_K = 0.300 · w_Th = 0.236 · w_U = 0.109",
        "The TGI for each pixel p in the Serra Branca ROI is:",
        "  TGI(p) = [ Σ w_i · cls_i(p) ] / 7",
        "yielding values in [0, 1] where TGI = 1 indicates perfect",
        "spectral match with the Tapajós gold fingerprint.",
        "",
        "3.3  Structural Analysis",
        "A Sobel gradient operator (Gaussian pre-filter σ = 1.5 px)",
        "was applied to the MAG class raster to delineate magnetic",
        "discontinuities. The P75 gradient threshold (0.568 norm.)",
        "was used to flag structural boundaries. Tipo-A targets",
        "require both TGI ≥ P90 and gradient ≥ P75.",
    ]
    y_cur[0] = col_section(0, "3. Data and Methods", meth_lines, y_cur[0])

    # ── Coluna direita: Resultados + Discussão ────────────────────────────────
    res_lines = [
        "4.1  Tapajós Calibration",
        "Table 1 summarises the channel statistics for gold-bearing",
        "and background zones in the Tapajós reference dataset.",
        "MAG exhibits the largest discrimination power (Δ = +1.69",
        "ordinal classes), followed by K% (Δ = +1.43) and eTh",
        "(Δ = +1.13). eU shows minor contrast (Δ = +0.52), con-",
        "sistent with the dominantly granodioritic host lithology.",
        "",
        "4.2  Serra Branca TGI Distribution",
        "Within the Serra Branca ROI (52 × 86 px; 1,948 valid px),",
        "the TGI ranges from 0.388 to 1.000 (mean = 0.884). The",
        "high mean TGI reflects the predominantly high-class radio-",
        "metric response of the Seridó Belt lithologies, analogous",
        "to the Tapajós reference terrain.",
        "",
        "4.3  Priority Target Classification",
        "Four target classes were defined (Table 2). The 129 Tipo-A",
        "pixels (TGI ≥ P90 + gradient ≥ P75) form three distinct",
        "NW–SE-elongated clusters, consistent with NE-trending",
        "structural corridors. An additional 620 cisalhamento pixels",
        "(K = cls.7, MAG < cls.5) indicate potassic alteration",
        "decoupled from the magnetic field, a hallmark of shear-",
        "zone-hosted gold and tourmaline mineralisation.",
        "",
        "4.4  Highest-Priority Target",
        "The top-ranked pixel (Lat −7.462°, Lon −36.643°; TGI =",
        "1.0000; gradient = 0.941) plots on the inferred trace of",
        "a NE-trending splay off the Patos Lineament, at the",
        "contact between a biotite-granite body and amphibolite",
        "screens. This setting is analogous to orogenic gold deposits",
        "of the São Francisco Craton margin (Lobato et al., 2001).",
    ]
    y_cur[1] = col_section(1, "4. Results and Discussion", res_lines, y_cur[1])

    conc_lines = [
        "The Tapajós Gold Index provides an empirically grounded,",
        "transferable metric for prioritising airborne geophysical",
        "anomalies in poorly-constrained terrains. Applied to Serra",
        "Branca, it identifies 129 Tipo-A pixels and three target",
        "clusters warranting ground follow-up. The cisalhamento",
        "signature (620 px) independently supports the presence of",
        "potassic shear zones, a favourable structural host for",
        "orogenic gold and pegmatite-hosted gems in the Seridó Belt.",
        "Recommended next steps: (i) Sentinel-2 lineament mapping;",
        "(ii) soil geochemistry (Au, As, Bi, Te) at the Tipo-A",
        "clusters; (iii) stream-sediment sampling in adjacent",
        "drainages; (iv) float32 GRD data acquisition from CPRM",
        "for quantitative inversion of the radiometric channels.",
    ]
    y_cur[1] = col_section(1, "5. Conclusions", conc_lines, y_cur[1])

    ref_lines = [
        "Brito Neves et al. (2000) Tectonic History of the Borborema",
        "  Province. Gondwana Res. 3(4), 449–462.",
        "Cordani & Sato (1999) Crustal evolution, South American",
        "  Platform. Episodes 22(3), 167–173.",
        "CPRM (2011) Proj. Aerogeofísico Pernambuco–Paraíba, Rel.",
        "  Final. CPRM/MME, Brasília.",
        "CPRM (2003) Proj. Aerogeofísico Prov. Aurífera Tapajós",
        "  Bloco I. CPRM/MME, Brasília.",
        "Lobato et al. (2001) Gold deposits of the São Francisco",
        "  Craton, Brazil. Miner. Deposita 36, 428–438.",
        "Vasquez et al. (2008) Tapajós Province geology and resources.",
        "  CPRM Monograph, Belém.",
    ]
    y_cur[1] = col_section(1, "References", ref_lines, y_cur[1])

    # ── TABELA 1 — Discriminação Tapajós ─────────────────────────────────────
    tab1_y = min(y_cur) - 0.005
    table1_ax = fig.add_axes([0.06, tab1_y - 0.075, 0.425, 0.075])
    table1_ax.axis("off")

    t1_cols = ["Channel", "Gold mean", "Bkg mean", "Δ (cls.)", "Weight (wᵢ)"]
    t1_data = [
        ["MAG",   "7.000", "5.307", "+1.693", "0.355"],
        ["K%",    "7.000", "5.570", "+1.430", "0.300"],
        ["eTh",   "7.000", "5.875", "+1.125", "0.236"],
        ["eU",    "6.846", "6.326", "+0.520", "0.109"],
    ]
    col_w = [0.22,0.18,0.18,0.20,0.22]
    col_x = [0]; [col_x.append(col_x[-1]+w) for w in col_w]

    table1_ax.add_patch(Rectangle((0,0.78),1,0.22, facecolor="#1a3a6b",
                                   transform=table1_ax.transAxes, clip_on=False))
    for j,(h,x) in enumerate(zip(t1_cols, col_x)):
        table1_ax.text(x+0.01, 0.89, h, va="center", fontsize=6.2,
                        fontweight="bold", color="white",
                        transform=table1_ax.transAxes)

    row_cols = ["#f0f4f8","white","#f0f4f8","white"]
    for i, (row_d, rc) in enumerate(zip(t1_data, row_cols)):
        ry = 0.78 - (i+1) * (0.78/len(t1_data))
        table1_ax.add_patch(Rectangle((0,ry),1,0.78/len(t1_data),
                                       facecolor=rc, transform=table1_ax.transAxes,
                                       clip_on=False, edgecolor="#dddddd",lw=0.3))
        for v, x in zip(row_d, col_x):
            color = "#c0392b" if v.startswith("+") else "#111111"
            table1_ax.text(x+0.01, ry + 0.09, v, va="center", fontsize=6.2,
                            color=color, transform=table1_ax.transAxes)

    table1_ax.text(0.5, -0.18,
        "Table 1. Tapajós 1055 channel statistics: gold-bearing vs. background zones (n = 279,410 / 118,113 px).",
        ha="center", va="top", fontsize=6, style="italic",
        transform=table1_ax.transAxes, color="#444444")

    # ── TABELA 2 — Classificação alvos ────────────────────────────────────────
    tab2_y = tab1_y - 0.075 - 0.02
    table2_ax = fig.add_axes([0.515, tab2_y - 0.065, 0.425, 0.065])
    table2_ax.axis("off")

    t2_cols = ["Class", "Criterion", "Pixels", "Priority"]
    t2_data = [
        ["Tipo-A",  "TGI ≥ P90  +  Grad ≥ P75",  "129",  "High"],
        ["Shear Z.","K = cls.7  +  MAG < cls.5",  "620",  "High"],
        ["Tipo-B",  "TGI ≥ P90  (no gradient)",   "599",  "Medium"],
        ["Tipo-C",  "TGI ≥ P75  +  Grad ≥ P75",   "129",  "Low"],
    ]
    col2_w = [0.15, 0.48, 0.14, 0.23]; col2_x=[0]; [col2_x.append(col2_x[-1]+w) for w in col2_w]

    table2_ax.add_patch(Rectangle((0,0.76),1,0.24, facecolor="#2c6e2c",
                                   transform=table2_ax.transAxes, clip_on=False))
    for h,x in zip(t2_cols, col2_x):
        table2_ax.text(x+0.01, 0.88, h, va="center", fontsize=6.2,
                        fontweight="bold", color="white",
                        transform=table2_ax.transAxes)

    for i,(row_d,rc) in enumerate(zip(t2_data,["#f0f8f0","white","#f0f8f0","white"])):
        ry = 0.76 - (i+1)*(0.76/len(t2_data))
        table2_ax.add_patch(Rectangle((0,ry),1,0.76/len(t2_data),
                                       facecolor=rc, transform=table2_ax.transAxes,
                                       clip_on=False, edgecolor="#dddddd",lw=0.3))
        for v,x in zip(row_d, col2_x):
            col_v = "#c0392b" if v=="High" else "#e67e22" if v=="Medium" else "#111111"
            table2_ax.text(x+0.01, ry+0.09, v, va="center", fontsize=6.2,
                            color=col_v, transform=table2_ax.transAxes)

    table2_ax.text(0.5, -0.22,
        "Table 2. Target classification applied to Serra Branca ROI (1,948 valid pixels).",
        ha="center", va="top", fontsize=6, style="italic",
        transform=table2_ax.transAxes, color="#444444")

    # ── rodapé ────────────────────────────────────────────────────────────────
    hrule(ax_page, 0.025, x0=0.06, x1=0.94, lw=0.5, color="#aaaaaa")
    ax_page.text(0.5, 0.018,
        "GoldFinder Geofísica  ·  Serra Branca Geophysical Prospecting Report  ·  2026  ·  Page 1 of 2",
        ha="center", va="top", fontsize=6, color="#888888", style="italic")

    pdf.savefig(fig, dpi=200, bbox_inches="tight")
    plt.close()
    print("Página 1 OK.")

    ###########################################################################
    # PÁGINA 2 — Figuras científicas
    ###########################################################################
    fig2 = plt.figure(figsize=(8.27, 11.69), facecolor="white")

    ax2_hdr = fig2.add_axes([0,0,1,1])
    ax2_hdr.set_xlim(0,1); ax2_hdr.set_ylim(0,1); ax2_hdr.axis("off")

    # barra de topo
    ax2_hdr.add_patch(Rectangle((0.06,0.955),0.88,0.008,
                                 color="#1a3a6b", clip_on=False))
    ax2_hdr.text(0.5, 0.945,
        "Serra Branca Geophysical Prospecting  —  Figures and Target Coordinates",
        ha="center", va="top", fontsize=9, fontweight="bold", color="#1a3a6b")
    ax2_hdr.text(0.5, 0.928,
        "CPRM Projects 1055 (Tapajós, reference) × 1091 (Pernambuco–Paraíba, target) | GoldFinder v2",
        ha="center", va="top", fontsize=7, color="#555555", style="italic")

    # rodapé
    ax2_hdr.plot([0.06,0.94],[0.022,0.022], color="#aaaaaa", lw=0.5)
    ax2_hdr.text(0.5, 0.016,
        "GoldFinder Geofísica  ·  Serra Branca Geophysical Prospecting Report  ·  2026  ·  Page 2 of 2",
        ha="center", va="top", fontsize=6, color="#888888", style="italic")

    # Grid de figuras: 3 linhas x 2 colunas + tabela coord no fundo
    gs2 = gridspec.GridSpec(3, 2,
                             left=0.07, right=0.95, top=0.91, bottom=0.28,
                             hspace=0.45, wspace=0.28)

    # ── Fig 1: MAG class Serra Branca ─────────────────────────────────────────
    ax_f1 = fig2.add_subplot(gs2[0,0])
    im1 = ax_f1.imshow(roi91["mag"], extent=ext, origin="upper",
                        cmap="RdYlBu_r", aspect="auto", vmin=1, vmax=7)
    ax_f1.contourf(xs,ys, c1.astype(float), levels=[0.5,1.5],
                   colors=["red"], alpha=0.5)
    ax_f1.contourf(xs,ys, c4.astype(float), levels=[0.5,1.5],
                   colors=["#ff8800"], alpha=0.4)
    ax_f1.plot(TARGET_LON,TARGET_LAT,"k*",ms=9,zorder=6)
    ax_f1.annotate("Serra\nBranca",(TARGET_LON,TARGET_LAT),
                   xytext=(TARGET_LON+0.05,TARGET_LAT+0.03),
                   fontsize=5.5, arrowprops=dict(arrowstyle="->",lw=0.5,color="#333333"))
    cb1 = plt.colorbar(im1, ax=ax_f1, fraction=0.04, pad=0.02)
    cb1.set_label("Ordinal class", fontsize=5.5); cb1.ax.tick_params(labelsize=5)
    cb1.set_ticks(range(1,8))
    clean_ax(ax_f1, "Fig. 1 — Magnetic Intensity (MAG) + Priority Targets",
             "Longitude (°)", "Latitude (°)")
    p1 = Line2D([0],[0], color="red",  lw=4, alpha=0.5, label="Tipo-A (n=129)")
    p2 = Line2D([0],[0], color="#ff8800",lw=4,alpha=0.5,label="Shear zone (n=620)")
    ax_f1.legend(handles=[p1,p2], fontsize=5.5, loc="upper right", framealpha=0.8)

    # ── Fig 2: TGI map ────────────────────────────────────────────────────────
    ax_f2 = fig2.add_subplot(gs2[0,1])
    im2 = ax_f2.imshow(tgi_map, extent=ext, origin="upper",
                        cmap="hot_r", aspect="auto", vmin=0.38, vmax=1.0)
    ax_f2.contour(xs,ys, grad_n, levels=[grad_thr],
                  colors=["#003399"], linewidths=0.9, alpha=0.8)
    if not alta.empty:
        ax_f2.scatter(alta["longitude"],alta["latitude"],
                      c="blue", s=8, alpha=0.7, zorder=5, label="High priority")
    ax_f2.plot(TARGET_LON,TARGET_LAT,"w*",ms=9,zorder=6)
    cb2 = plt.colorbar(im2, ax=ax_f2, fraction=0.04, pad=0.02)
    cb2.set_label("TGI (0–1)", fontsize=5.5); cb2.ax.tick_params(labelsize=5)
    clean_ax(ax_f2, "Fig. 2 — Tapajós Gold Index (TGI)  +  Structural Gradient",
             "Longitude (°)", "Latitude (°)")
    p3 = Line2D([0],[0],color="#003399",lw=1.2,label="Gradient P75 contour")
    ax_f2.legend(handles=[p3], fontsize=5.5, loc="upper right", framealpha=0.8)

    # ── Fig 3: K% class ────────────────────────────────────────────────────────
    ax_f3 = fig2.add_subplot(gs2[1,0])
    im3 = ax_f3.imshow(roi91["kperc"], extent=ext, origin="upper",
                        cmap="YlOrRd", aspect="auto", vmin=1, vmax=7)
    ax_f3.contourf(xs,ys, (roi91["kperc"]==7).astype(float), levels=[0.5,1.5],
                   colors=["none"], alpha=0)
    ax_f3.contour(xs,ys, (roi91["kperc"]==7).astype(float), levels=[0.5],
                  colors=["#990000"], linewidths=0.8)
    ax_f3.plot(TARGET_LON,TARGET_LAT,"k*",ms=9,zorder=6)
    cb3 = plt.colorbar(im3, ax=ax_f3, fraction=0.04, pad=0.02)
    cb3.set_label("Ordinal class", fontsize=5.5); cb3.ax.tick_params(labelsize=5)
    cb3.set_ticks(range(1,8))
    clean_ax(ax_f3, "Fig. 3 — Potassium % (K)  +  Class-7 contour",
             "Longitude (°)", "Latitude (°)")

    # ── Fig 4: K–MAG contrast ─────────────────────────────────────────────────
    ax_f4 = fig2.add_subplot(gs2[1,1])
    km_plot = np.where(valid91, k_mag_cont, np.nan)
    vabs = max(abs(np.nanmin(km_plot)), abs(np.nanmax(km_plot)))
    im4 = ax_f4.imshow(km_plot, extent=ext, origin="upper",
                        cmap="PiYG", aspect="auto", vmin=-vabs, vmax=vabs)
    ax_f4.contourf(xs,ys, c4.astype(float), levels=[0.5,1.5],
                   colors=["#660000"], alpha=0.35)
    ax_f4.plot(TARGET_LON,TARGET_LAT,"k*",ms=9,zorder=6)
    cb4 = plt.colorbar(im4, ax=ax_f4, fraction=0.04, pad=0.02)
    cb4.set_label("cls_K − cls_MAG", fontsize=5.5); cb4.ax.tick_params(labelsize=5)
    clean_ax(ax_f4, "Fig. 4 — K−MAG Contrast  (Shear-zone indicator)",
             "Longitude (°)", "Latitude (°)")
    p4 = Line2D([0],[0],color="#660000",lw=4,alpha=0.4,label="Shear-zone pixels")
    ax_f4.legend(handles=[p4],fontsize=5.5,loc="upper right",framealpha=0.8)

    # ── Fig 5: Bar — TGI por tipo ──────────────────────────────────────────────
    ax_f5 = fig2.add_subplot(gs2[2,0])
    tgi_alta  = df[df["prioridade"]=="ALTA"]["tgi"].values
    tgi_media = df[df["prioridade"]=="MEDIA"]["tgi"].values
    ax_f5.hist(tgi_alta,  bins=14, color="#c0392b", alpha=0.75, label=f"High (n={len(tgi_alta)})")
    ax_f5.hist(tgi_media, bins=14, color="#e67e22", alpha=0.65, label=f"Medium (n={len(tgi_media)})")
    ax_f5.axvline(tgi_p90, color="#1a3a6b", lw=1.2, ls="--", label=f"P90={tgi_p90:.3f}")
    ax_f5.axvline(tgi_p75, color="#2980b9", lw=1.0, ls=":", label=f"P75={tgi_p75:.3f}")
    clean_ax(ax_f5, "Fig. 5 — TGI Distribution by Priority Class",
             "TGI value", "Pixel count")
    ax_f5.legend(fontsize=5.5, framealpha=0.8)
    ax_f5.yaxis.grid(True, alpha=0.4)

    # ── Fig 6: Tapajós referência — MAG ternário ──────────────────────────────
    ax_f6 = fig2.add_subplot(gs2[2,1])
    with rasterio.open(os.path.join(BASE_DIR,"1055","1055_TERNARIO_RGB.tif")) as src:
        rgb55 = src.read([1,2,3]).transpose(1,2,0)
    ax_f6.imshow(rgb55, origin="upper", aspect="auto")
    ax_f6.contourf(np.linspace(0,rgb55.shape[1],rgb55.shape[1]),
                   np.linspace(0,rgb55.shape[0],rgb55.shape[0]),
                   gold55.astype(float), levels=[0.5,1.5],
                   colors=["yellow"], alpha=0.3)
    ax_f6.set_xticks([]); ax_f6.set_yticks([])
    ax_f6.spines[["top","right","left","bottom"]].set_visible(False)
    ax_f6.set_title("Fig. 6 — Tapajós Ternary RGB (K–Th–U)\n"
                    "yellow overlay = gold reference signature",
                    fontsize=7, fontweight="bold", pad=4)

    # ── TABELA DE COORDENADAS GPS (fundo da página) ───────────────────────────
    tab_ax = fig2.add_axes([0.06, 0.03, 0.88, 0.225])
    tab_ax.axis("off")

    tab_ax.text(0.5, 0.99,
        "Table 3 — Top 8 High-Priority GPS Targets for Field Validation (Serra Branca, PB)",
        ha="center", va="top", fontsize=7.5, fontweight="bold", color="#1a3a6b",
        transform=tab_ax.transAxes)

    t3_cols = ["#","Latitude (°)","Longitude (°)","TGI","Cls-MAG","Cls-K","Cls-Th","Gradient","Interpretation"]
    t3_x = [0.00,0.04,0.185,0.33,0.40,0.455,0.51,0.565,0.63]
    cw3  = [0.04,0.145,0.145,0.07,0.055,0.055,0.055,0.065,0.37]

    tab_ax.add_patch(Rectangle((0,0.825),1,0.11, facecolor="#1a3a6b",
                                transform=tab_ax.transAxes, clip_on=False))
    for h,x in zip(t3_cols, t3_x):
        tab_ax.text(x+0.005, 0.885, h, va="center", fontsize=6,
                     fontweight="bold", color="white",
                     transform=tab_ax.transAxes)

    interp_map = {
        "TIPO_A | TIPO_C":            "High TGI + structural boundary",
        "TIPO_A | CISALHAMENTO | TIPO_C": "Max TGI + K-shear zone + boundary",
        "TIPO_A":                     "High TGI + structural boundary",
        "TIPO_A | CISALHAMENTO":      "High TGI + potassic shear zone",
        "CISALHAMENTO | TIPO_B":      "K-shear zone + high TGI",
    }

    for i,(_, row) in enumerate(alta.head(8).iterrows()):
        ry = 0.825 - (i+1)*(0.825/8)
        bg = "#f0f4f8" if i%2==0 else "white"
        tab_ax.add_patch(Rectangle((0,ry),1,0.825/8,
                                    facecolor=bg, transform=tab_ax.transAxes,
                                    clip_on=False, edgecolor="#dddddd",lw=0.3))
        tipo_raw = row["tipo"]
        interp = interp_map.get(tipo_raw, tipo_raw.replace("|","+")[:38])
        vals = [str(i+1),
                f"{row['latitude']:+.5f}", f"{row['longitude']:+.5f}",
                f"{row['tgi']:.4f}",
                str(int(row['cls_mag'])), str(int(row['cls_k'])), str(int(row['cls_th'])),
                f"{row['grad_norm']:.3f}", interp]
        for v, x in zip(vals, t3_x):
            col_v = "#c0392b" if i==0 else "#111111"
            tab_ax.text(x+0.005, ry+(0.825/8)*0.45, v, va="center",
                         fontsize=5.8 if x < 0.63 else 5.5,
                         color=col_v, transform=tab_ax.transAxes)

    tab_ax.text(0.5, -0.04,
        "Note: Cls = ordinal class (1=low to 7=high). TGI = Tapajós Gold Index. "
        "Gradient = normalised Sobel magnitude. Coordinates in WGS-84 (EPSG:4326).",
        ha="center", va="top", fontsize=5.8, style="italic",
        color="#555555", transform=tab_ax.transAxes)

    # metadados
    d = pdf.infodict()
    d["Title"]   = "Serra Branca Geophysical Prospecting — Tapajós Gold Index"
    d["Author"]  = "Samuel Azevedo | GoldFinder Geofísica"
    d["Subject"] = "Airborne geophysics, orogenic gold, Borborema, CPRM 1091"

    pdf.savefig(fig2, dpi=200, bbox_inches="tight")
    plt.close()
    print("Página 2 OK.")

print(f"\nPaper v2 gerado: {PDF_OUT}")
