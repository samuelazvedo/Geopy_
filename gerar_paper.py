"""
Gerador do Paper Científico — Serra Branca / PB
Anomalias Aerogeofísicas e Potencial Mineral
"""

import os
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import sobel, gaussian_filter
import rasterio
from rasterio.windows import from_bounds
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "1091")
OUT_DIR    = os.path.join(BASE_DIR, "output_serra_branca")
os.makedirs(OUT_DIR, exist_ok=True)

ROI = {"lon_min": -36.80, "lon_max": -36.55,
       "lat_min": -7.55,  "lat_max": -7.40}
TARGET_LAT, TARGET_LON = -7.48, -36.66
CLASS_MAP = {72:1, 99:2, 109:3, 145:4, 182:5, 218:6, 255:7}

LAYERS = {
    "mag":   "1091_MAG.tif",
    "kperc": "1091_KPERC.tif",
    "sinal": "1091_SINAL.tif",
    "eth":   "1091_ETH.tif",
    "eu":    "1091_EU.tif",
    "ct":    "1091_CT.tif",
    "deriv": "1091_1DV.tif",
}

# ─── CARREGAR DADOS ───────────────────────────────────────────────────────────
def load_roi(key):
    with rasterio.open(os.path.join(DATA_DIR, LAYERS[key])) as src:
        win  = from_bounds(ROI["lon_min"], ROI["lat_min"],
                           ROI["lon_max"], ROI["lat_max"], transform=src.transform)
        data = src.read(1, window=win).astype(np.float64)
        tf   = src.window_transform(win)
    data[data == 0] = np.nan
    return data, tf

def to_class(arr):
    out = np.full_like(arr, np.nan)
    for raw, cls in CLASS_MAP.items():
        out[arr == raw] = cls
    return out

def sobel_grad(arr):
    clean  = np.where(np.isnan(arr), 0, arr)
    smooth = gaussian_filter(clean, sigma=1)
    return np.sqrt(sobel(smooth, axis=1)**2 + sobel(smooth, axis=0)**2)

def norm01(a):
    mn, mx = np.nanmin(a), np.nanmax(a)
    return (a - mn) / (mx - mn + 1e-12)

def pix_coord(r, c, tf):
    return tf.c + c*tf.a, tf.f + r*tf.e

mag,   tf = load_roi("mag")
kperc, _  = load_roi("kperc")
eth,   _  = load_roi("eth")
eu,    _  = load_roi("eu")
sinal, _  = load_roi("sinal")

rows, cols = mag.shape
c_mag   = to_class(mag)
c_kperc = to_class(kperc)
c_eth   = to_class(eth)
c_eu    = to_class(eu)
grad_n  = norm01(sobel_grad(c_mag))
corr_km = c_kperc * c_mag / 49.0

valid      = ~np.isnan(c_mag) & ~np.isnan(c_kperc)
grad_thr   = np.nanpercentile(grad_n, 75)
borda      = valid & (grad_n >= grad_thr)
k_high     = c_kperc >= 5
alvo_ouro  = valid & borda & k_high
coinc_thk  = valid & k_high & (c_eth >= 5)
corr_high  = valid & (c_mag >= 5) & k_high

# CSV já gerado — recarregar
csv_path = os.path.join(OUT_DIR, "anomalias_serra_branca.csv")
df = pd.read_csv(csv_path)

alta  = df[df["prioridade"] == "ALTA"]
media = df[df["prioridade"] == "MEDIA"]
baixa = df[df["prioridade"] == "BAIXA"]

xs = np.linspace(ROI["lon_min"], ROI["lon_max"], cols)
ys = np.linspace(ROI["lat_max"], ROI["lat_min"], rows)
extent = [ROI["lon_min"], ROI["lon_max"], ROI["lat_min"], ROI["lat_max"]]

# ─── CORES E ESTILOS ──────────────────────────────────────────────────────────
BG      = "#0d0d1a"
PANEL   = "#13132a"
GOLD    = "#FFD700"
CYAN    = "#00FFFF"
RED     = "#FF4444"
GREEN   = "#44FF88"
WHITE   = "#F0F0F0"
GRAY    = "#888888"
ACCENT  = "#6C63FF"

def styled_ax(ax, title=None, bg=PANEL):
    ax.set_facecolor(bg)
    for sp in ax.spines.values():
        sp.set_edgecolor("#333355")
    ax.tick_params(colors=WHITE, labelsize=7)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    if title:
        ax.set_title(title, color=GOLD, fontsize=8.5, fontweight="bold", pad=4)

# ─── TABELA DE ALVOS PRIORITÁRIOS (top 10) ────────────────────────────────────
top10 = alta.head(10)[["latitude","longitude","classe_mag","classe_k",
                        "classe_eth","grad_mag_n","tipo_anomalia"]].copy()
top10.columns = ["Lat","Lon","Cls_MAG","Cls_K","Cls_Th","Grad_norm","Tipo"]
top10["Lat"]      = top10["Lat"].map(lambda x: f"{x:+.5f}")
top10["Lon"]      = top10["Lon"].map(lambda x: f"{x:+.5f}")
top10["Grad_norm"]= top10["Grad_norm"].map(lambda x: f"{x:.3f}")
top10["Tipo"]     = top10["Tipo"].str.replace("ALVO_OURO | ","",regex=False)\
                                  .str.replace("GRANITO_PEGMATITO | ","",regex=False)\
                                  .str[:22]

# ─── ESTATÍSTICAS POR TIPO ────────────────────────────────────────────────────
stat_rows = [
    ["ALVO OURO",          int(np.sum(alvo_ouro)),   "Borda Mag. + K≥cls5",       "Alta"],
    ["GRANITO/PEGMATITO",  int(np.sum(coinc_thk)),   "Coincidência K+Th≥cls5",     "Alta-Média"],
    ["K+MAG ALTO",         int(np.sum(corr_high)),   "Ambos ≥ classe 5",           "Média"],
    ["BORDA MAGNÉTICA",    int(np.sum(borda)),        "Gradiente Sobel ≥ P75",      "Contextual"],
]

# ─── GERAR PDF ────────────────────────────────────────────────────────────────
pdf_path = os.path.join(OUT_DIR, "paper_anomalias_serra_branca.pdf")

with PdfPages(pdf_path) as pdf:

    # ══════════════════════════════════════════════════════════════════════════
    # PÁGINA 1 — Texto, tabelas, gráficos de barras
    # ══════════════════════════════════════════════════════════════════════════
    fig = plt.figure(figsize=(8.27, 11.69), facecolor=BG)   # A4
    fig.patch.set_facecolor(BG)

    gs = gridspec.GridSpec(
        6, 2, figure=fig,
        left=0.07, right=0.95, top=0.96, bottom=0.04,
        hspace=0.55, wspace=0.35
    )

    # ── CABEÇALHO ─────────────────────────────────────────────────────────────
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.set_facecolor(BG); ax_hdr.axis("off")

    ax_hdr.text(0.5, 0.98,
        "ANOMALIAS AEROGEOFÍSICAS E POTENCIAL MINERAL EM SERRA BRANCA, PARAÍBA",
        ha="center", va="top", fontsize=12, fontweight="bold",
        color=GOLD, transform=ax_hdr.transAxes)

    ax_hdr.text(0.5, 0.72,
        "Samuel Azevedo  ·  GoldFinder Geofísica  ·  2026",
        ha="center", va="top", fontsize=8, color=GRAY,
        transform=ax_hdr.transAxes, style="italic")

    ax_hdr.add_patch(FancyBboxPatch(
        (0.0, 0.0), 1.0, 0.52,
        boxstyle="round,pad=0.01", linewidth=0,
        facecolor=PANEL, transform=ax_hdr.transAxes, clip_on=False))

    abstract = (
        "RESUMO — Este trabalho analisa dados aerogeofísicos do Projeto CPRM 1091 (Pernambuco–Paraíba)\n"
        "sobre a região de Serra Branca (Lat −7.48°, Lon −36.66°), identificando anomalias magnéticas e\n"
        "radiométricas associadas a potencial mineralização aurífera e gemológica. Os rasters GeoTIFF\n"
        "(EPSG:4326, 1410×1237 px, 7 classes discretas) foram processados com análise de gradiente Sobel\n"
        "e correlação bivariada K×MAG. Foram detectados 1.695 pixels de alta prioridade (ALVO OURO),\n"
        "caracterizados por enriquecimento em potássio (classe 7) em zonas de descontinuidade magnética,\n"
        "padrão compatível com granitos alcalinos, pegmatitos e zonas de cisalhamento mineralizadas."
    )
    ax_hdr.text(0.03, 0.48, abstract, ha="left", va="top", fontsize=7.2,
        color=WHITE, transform=ax_hdr.transAxes,
        multialignment="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL, edgecolor="none"))

    # ── LINHA SEPARADORA ──────────────────────────────────────────────────────
    ax_hdr.plot([0, 1], [0.0, 0.0], color=ACCENT, lw=1.5,
                transform=ax_hdr.transAxes, clip_on=False)

    # ── SEÇÃO: ÁREA DE ESTUDO ─────────────────────────────────────────────────
    ax_txt = fig.add_subplot(gs[1, :])
    ax_txt.set_facecolor(BG); ax_txt.axis("off")

    sec_y = 0.99
    def sec(ax, y, title, body, dy=0.35):
        ax.text(0.0, y, title, ha="left", va="top",
                fontsize=8.5, fontweight="bold", color=CYAN,
                transform=ax.transAxes)
        ax.text(0.0, y - 0.18, body, ha="left", va="top",
                fontsize=7.0, color=WHITE,
                transform=ax.transAxes, wrap=True)

    sec(ax_txt, 0.99,
        "1. LOCALIZAÇÃO E CONTEXTO GEOLÓGICO",
        "A área de estudo está na Província Borborema, NE do Brasil, na Faixa Seridó (metapelitos e\n"
        "ortognaisses Paleoproterozoicos), conhecida por scheelita, berilo, ouro e pegmatitos.\n"
        "Serra Branca (Lat −7.48°, Lon −36.66°) situa-se próximo ao Lineamento Patos, zona de sutura\n"
        "e conduto de fluidos hidrotermais mineralizantes."
    )

    # ── SEÇÃO: METODOLOGIA ────────────────────────────────────────────────────
    ax_met = fig.add_subplot(gs[2, :])
    ax_met.set_facecolor(BG); ax_met.axis("off")
    sec(ax_met, 0.99,
        "2. METODOLOGIA",
        "Dados: GeoTIFF CPRM 1091 (MAG, KPERC, ETH, EU, SINAL, 1DV, CT) | EPSG:4326 | uint8 7 classes.\n"
        "ROI: Lat [−7.55,−7.40] × Lon [−36.80,−36.55] → 52×86 px (3.272 válidos).\n"
        "Processamento: (i) conversão para classes ordinais 1–7; (ii) Gauss σ=1 + Sobel para gradiente;\n"
        "(iii) limiar de borda = P75 do gradiente norm. (0.5680); (iv) ALVO_OURO = borda ∩ K≥cls5;\n"
        "GRANITO/PEG = K≥cls5 ∩ Th≥cls5; (v) índice bivariado I_KM = (cls_K × cls_MAG) / 49."
    )

    # ── TABELA DE CRITÉRIOS ───────────────────────────────────────────────────
    ax_tab1 = fig.add_subplot(gs[3, :])
    ax_tab1.set_facecolor(BG); ax_tab1.axis("off")
    ax_tab1.text(0.0, 1.02, "3. CRITÉRIOS DE DETECÇÃO E RESULTADOS GLOBAIS",
                 ha="left", va="bottom", fontsize=8.5, fontweight="bold",
                 color=CYAN, transform=ax_tab1.transAxes)

    col_labels = ["Tipo de Anomalia", "Pixels", "Critério Geofísico", "Prioridade"]
    col_widths = [0.28, 0.08, 0.46, 0.16]

    # cabeçalho da tabela
    x_pos = [0.01, 0.30, 0.39, 0.86]
    hdr_y  = 0.88
    ax_tab1.add_patch(FancyBboxPatch(
        (0.0, hdr_y - 0.02), 1.0, 0.14,
        boxstyle="round,pad=0.005", facecolor=ACCENT,
        transform=ax_tab1.transAxes, clip_on=False))
    for xi, lbl in zip(x_pos, col_labels):
        ax_tab1.text(xi, hdr_y + 0.06, lbl, ha="left", va="center",
                     fontsize=7.5, fontweight="bold", color=WHITE,
                     transform=ax_tab1.transAxes)

    row_colors = ["#1a1a3a", "#13132a"]
    for i, (tipo, px, criterio, pri) in enumerate(stat_rows):
        ry = hdr_y - 0.02 - (i+1)*0.19
        ax_tab1.add_patch(FancyBboxPatch(
            (0.0, ry - 0.03), 1.0, 0.17,
            boxstyle="round,pad=0.005", facecolor=row_colors[i % 2],
            transform=ax_tab1.transAxes, clip_on=False))
        cor_tipo = GOLD if "OURO" in tipo else GREEN if "GRANITO" in tipo else WHITE
        cor_pri  = RED if pri=="Alta" else "#FFA500" if "Alta-Média" in pri else GRAY
        vals = [tipo, str(px), criterio, pri]
        cols_c = [cor_tipo, WHITE, WHITE, cor_pri]
        for xi, v, cc in zip(x_pos, vals, cols_c):
            ax_tab1.text(xi, ry + 0.05, v, ha="left", va="center",
                         fontsize=7, color=cc, transform=ax_tab1.transAxes)

    # ── GRÁFICO: DISTRIBUIÇÃO DE CLASSES (barras) ─────────────────────────────
    ax_bar1 = fig.add_subplot(gs[4, 0])
    styled_ax(ax_bar1, "Fig. 1 — Classes Magnéticas vs K na ROI")
    mag_counts  = [np.sum(c_mag[valid] == c) for c in range(1, 8)]
    kperc_counts= [np.sum(c_kperc[valid] == c) for c in range(1, 8)]
    x_cls = np.arange(1, 8)
    ax_bar1.bar(x_cls - 0.2, mag_counts,   0.35, label="MAG",   color=RED,   alpha=0.8)
    ax_bar1.bar(x_cls + 0.2, kperc_counts, 0.35, label="K%",    color=GOLD,  alpha=0.8)
    ax_bar1.set_xlabel("Classe (1=baixo, 7=alto)", color=WHITE, fontsize=7)
    ax_bar1.set_ylabel("Pixels", color=WHITE, fontsize=7)
    ax_bar1.legend(fontsize=6, facecolor=PANEL, labelcolor=WHITE)
    ax_bar1.yaxis.grid(True, alpha=0.2, color=WHITE)
    ax_bar1.set_xticks(x_cls)

    # ── GRÁFICO: PIZZA PRIORIDADES ────────────────────────────────────────────
    ax_pie = fig.add_subplot(gs[4, 1])
    styled_ax(ax_pie, "Fig. 2 — Distribuição por Prioridade")
    pie_vals   = [len(alta), len(media), len(baixa)]
    pie_labels = [f"Alta\n({len(alta)})", f"Média\n({len(media)})", f"Baixa\n({len(baixa)})"]
    pie_colors = [RED, "#FFA500", GREEN]
    wedges, texts, pcts = ax_pie.pie(
        pie_vals, labels=pie_labels, colors=pie_colors,
        autopct="%1.0f%%", startangle=90,
        textprops=dict(color=WHITE, fontsize=7),
        pctdistance=0.7,
        wedgeprops=dict(edgecolor=BG, linewidth=1.5))
    for pct in pcts:
        pct.set_fontsize(7)
        pct.set_color(BG)
        pct.set_fontweight("bold")

    # ── TABELA TOP-10 PONTOS ──────────────────────────────────────────────────
    ax_tab2 = fig.add_subplot(gs[5, :])
    ax_tab2.set_facecolor(BG); ax_tab2.axis("off")
    ax_tab2.text(0.0, 1.02, "Tabela 1 — Top 10 Pontos de Alta Prioridade (coordenadas GPS para campo)",
                 ha="left", va="bottom", fontsize=8, fontweight="bold",
                 color=CYAN, transform=ax_tab2.transAxes)

    t_cols = ["#", "Latitude", "Longitude", "Cls\nMAG", "Cls\nK%", "Cls\nTh",
              "Grad\nnorm.", "Interpretação"]
    t_x    = [0.0, 0.05, 0.185, 0.315, 0.368, 0.42, 0.47, 0.53]

    ax_tab2.add_patch(FancyBboxPatch(
        (0.0, 0.84), 1.0, 0.15,
        boxstyle="round,pad=0.005", facecolor=ACCENT,
        transform=ax_tab2.transAxes, clip_on=False))
    for xi, lbl in zip(t_x, t_cols):
        ax_tab2.text(xi, 0.915, lbl, ha="left", va="center",
                     fontsize=6.5, fontweight="bold", color=WHITE,
                     transform=ax_tab2.transAxes)

    for i, (_, row) in enumerate(alta.head(10).iterrows()):
        ry = 0.84 - (i+1)*0.083
        ax_tab2.add_patch(FancyBboxPatch(
            (0.0, ry - 0.005), 1.0, 0.077,
            boxstyle="round,pad=0.003", facecolor=row_colors[i%2],
            transform=ax_tab2.transAxes, clip_on=False))
        interp = row["tipo_anomalia"].replace("ALVO_OURO | ","")[:30]
        vals = [str(i+1),
                f"{row['latitude']:+.5f}", f"{row['longitude']:+.5f}",
                str(int(row['classe_mag'])), str(int(row['classe_k'])),
                str(int(row['classe_eth'])),
                f"{row['grad_mag_n']:.3f}", interp]
        for xi, v in zip(t_x, vals):
            col_v = GOLD if xi == 0.0 else WHITE
            ax_tab2.text(xi, ry + 0.033, v, ha="left", va="center",
                         fontsize=6, color=col_v,
                         transform=ax_tab2.transAxes)

    pdf.savefig(fig, facecolor=BG, dpi=180, bbox_inches="tight")
    plt.close()
    print("Página 1 gerada.")

    # ══════════════════════════════════════════════════════════════════════════
    # PÁGINA 2 — Mapas e gráficos espaciais
    # ══════════════════════════════════════════════════════════════════════════
    fig2 = plt.figure(figsize=(8.27, 11.69), facecolor=BG)
    fig2.patch.set_facecolor(BG)

    gs2 = gridspec.GridSpec(
        4, 2, figure=fig2,
        left=0.07, right=0.95, top=0.96, bottom=0.06,
        hspace=0.45, wspace=0.30
    )

    # Cabeçalho página 2
    ax_h2 = fig2.add_subplot(gs2[0, :])
    ax_h2.set_facecolor(BG); ax_h2.axis("off")
    ax_h2.text(0.5, 0.92,
        "MAPAS DE ANOMALIAS — SERRA BRANCA / PB  |  CPRM 1091",
        ha="center", va="top", fontsize=11, fontweight="bold",
        color=GOLD, transform=ax_h2.transAxes)
    ax_h2.text(0.5, 0.62,
        f"ROI: Lat [{ROI['lat_min']}, {ROI['lat_max']}]  ×  Lon [{ROI['lon_min']}, {ROI['lon_max']}]   |   "
        f"Pixels válidos: 3.272   |   Resolução: 52×86 px   |   CRS: EPSG:4326",
        ha="center", va="top", fontsize=7.5, color=GRAY,
        transform=ax_h2.transAxes)
    ax_h2.plot([0.05, 0.95], [0.35, 0.35], color=ACCENT, lw=1.5,
               transform=ax_h2.transAxes, clip_on=False)
    ax_h2.text(0.5, 0.22,
        "4. ANÁLISE ESPACIAL E INTERPRETAÇÃO GEOLÓGICA",
        ha="center", va="top", fontsize=8.5, fontweight="bold",
        color=CYAN, transform=ax_h2.transAxes)
    ax_h2.text(0.5, 0.02,
        "Os mapas abaixo integram MAG, KPERC e ETH cruzados com gradiente Sobel para detecção de\n"
        "descontinuidades geofísicas. Anomalias concentram-se em 3 clusters: NW (≈−36.71), Central (≈−36.65) e SE (≈−36.56).",
        ha="center", va="top", fontsize=7, color=WHITE,
        transform=ax_h2.transAxes)

    # ── MAPA 1: Campo Magnético + Alvos ───────────────────────────────────────
    ax_m1 = fig2.add_subplot(gs2[1, 0])
    styled_ax(ax_m1, "Fig. 3 — Campo Magnético + Alvos de Alta Prioridade")
    im1 = ax_m1.imshow(c_mag, extent=extent, origin="upper",
                        cmap="magma", aspect="auto", vmin=1, vmax=7)
    ax_m1.contourf(xs, ys, alvo_ouro.astype(float), levels=[0.5,1.5],
                   colors=["red"], alpha=0.5)
    ax_m1.contour(xs, ys, grad_n, levels=[grad_thr],
                  colors=["cyan"], linewidths=1.0, alpha=0.8)
    ax_m1.plot(TARGET_LON, TARGET_LAT, "w*", ms=12, zorder=6)
    ax_m1.annotate("Serra Branca", (TARGET_LON, TARGET_LAT),
                   xytext=(TARGET_LON+0.04, TARGET_LAT+0.02),
                   fontsize=6, color=WHITE, arrowprops=dict(arrowstyle="->",color=WHITE,lw=0.7))
    cb1 = plt.colorbar(im1, ax=ax_m1, fraction=0.046, pad=0.04)
    cb1.set_label("Classe MAG", color=WHITE, fontsize=6); cb1.ax.tick_params(colors=WHITE, labelsize=5)
    cb1.set_ticks(range(1,8))
    ax_m1.set_xlabel("Longitude", fontsize=7); ax_m1.set_ylabel("Latitude", fontsize=7)
    p_ao   = mpatches.Patch(color="red",  alpha=0.6, label="Alvo Ouro")
    p_brd  = mpatches.Patch(color="cyan", alpha=0.8, label="Borda Mag.")
    ax_m1.legend(handles=[p_ao, p_brd], fontsize=5.5, facecolor=PANEL,
                 labelcolor=WHITE, loc="upper right")

    # ── MAPA 2: Potássio % ────────────────────────────────────────────────────
    ax_m2 = fig2.add_subplot(gs2[1, 1])
    styled_ax(ax_m2, "Fig. 4 — Potássio % (KPERC) + Coincidência Th+K")
    im2 = ax_m2.imshow(c_kperc, extent=extent, origin="upper",
                        cmap="YlOrRd", aspect="auto", vmin=1, vmax=7)
    ax_m2.contourf(xs, ys, coinc_thk.astype(float), levels=[0.5,1.5],
                   colors=["#9900FF"], alpha=0.4)
    ax_m2.plot(TARGET_LON, TARGET_LAT, "b*", ms=12, zorder=6)
    cb2 = plt.colorbar(im2, ax=ax_m2, fraction=0.046, pad=0.04)
    cb2.set_label("Classe K%", color=WHITE, fontsize=6); cb2.ax.tick_params(colors=WHITE, labelsize=5)
    cb2.set_ticks(range(1,8))
    ax_m2.set_xlabel("Longitude", fontsize=7); ax_m2.set_ylabel("Latitude", fontsize=7)
    p_thk = mpatches.Patch(color="#9900FF", alpha=0.6, label="Granito/Pegmatito (Th+K)")
    ax_m2.legend(handles=[p_thk], fontsize=5.5, facecolor=PANEL,
                 labelcolor=WHITE, loc="upper right")

    # ── MAPA 3: Índice K×MAG (heatmap) ───────────────────────────────────────
    ax_m3 = fig2.add_subplot(gs2[2, 0])
    styled_ax(ax_m3, "Fig. 5 — Índice Bivariado K×MAG (potencial Au)")
    im3 = ax_m3.imshow(corr_km, extent=extent, origin="upper",
                        cmap="hot", aspect="auto", vmin=0, vmax=1)
    if not alta.empty:
        ax_m3.scatter(alta["longitude"], alta["latitude"],
                      c="lime", s=8, alpha=0.6, zorder=5, label="Alta prior.")
    ax_m3.plot(TARGET_LON, TARGET_LAT, "c*", ms=12, zorder=6, label="Serra Branca")
    cb3 = plt.colorbar(im3, ax=ax_m3, fraction=0.046, pad=0.04)
    cb3.set_label("I_KM = (K×MAG)/49", color=WHITE, fontsize=6)
    cb3.ax.tick_params(colors=WHITE, labelsize=5)
    ax_m3.set_xlabel("Longitude", fontsize=7); ax_m3.set_ylabel("Latitude", fontsize=7)
    ax_m3.legend(fontsize=5.5, facecolor=PANEL, labelcolor=WHITE)

    # ── MAPA 4: Gradiente Sobel ───────────────────────────────────────────────
    ax_m4 = fig2.add_subplot(gs2[2, 1])
    styled_ax(ax_m4, "Fig. 6 — Gradiente Sobel (Contatos Litológicos/Falhas)")
    im4 = ax_m4.imshow(grad_n, extent=extent, origin="upper",
                        cmap="inferno", aspect="auto", vmin=0, vmax=1)
    ax_m4.contour(xs, ys, grad_n, levels=[grad_thr],
                  colors=["white"], linewidths=0.8, alpha=0.7)
    ax_m4.contourf(xs, ys, alvo_ouro.astype(float), levels=[0.5,1.5],
                   colors=["lime"], alpha=0.4)
    ax_m4.plot(TARGET_LON, TARGET_LAT, "r*", ms=12, zorder=6)
    cb4 = plt.colorbar(im4, ax=ax_m4, fraction=0.046, pad=0.04)
    cb4.set_label("Gradiente norm.", color=WHITE, fontsize=6)
    cb4.ax.tick_params(colors=WHITE, labelsize=5)
    ax_m4.set_xlabel("Longitude", fontsize=7); ax_m4.set_ylabel("Latitude", fontsize=7)
    p_grd = mpatches.Patch(color="lime", alpha=0.5, label="Alvo Ouro")
    ax_m4.legend(handles=[p_grd], fontsize=5.5, facecolor=PANEL, labelcolor=WHITE)

    # ── CONCLUSÕES + REFERÊNCIAS ──────────────────────────────────────────────
    ax_conc = fig2.add_subplot(gs2[3, :])
    ax_conc.set_facecolor(BG); ax_conc.axis("off")

    ax_conc.text(0.0, 1.01, "5. CONCLUSÕES E RECOMENDAÇÕES DE CAMPO",
                 ha="left", va="bottom", fontsize=8.5, fontweight="bold",
                 color=CYAN, transform=ax_conc.transAxes)

    concl = (
        "• 1.695 pixels de ALTA PRIORIDADE identificados, distribuídos em três clusters NW, Central e SE da ROI.\n"
        "• O cluster mais promissor localiza-se em Lat −7.53977°, Lon −36.71264° (gradiente máximo, K classe 7):\n"
        "  padrão compatível com zona de cisalhamento sinistrógiro em contato granito-gnáisse/metapelito.\n"
        "• 2.077 pixels com coincidência K+Th (granito/pegmatito) sugerem magmatismo alcalino tardio,\n"
        "  contexto favorável para gemas (berilo, turmalina, crisoberilo) e metais raros (Nb, Ta).\n"
        "• O baixo contraste interno do raster (uint8, 7 classes) indica necessidade de dados originais\n"
        "  em float32 para análise quantitativa de amplitude. Solicitar arquivos ASCII XYZ ou GRD à CPRM.\n"
        "• Próximos passos: (i) validação com imagem Sentinel-2/SRTM para lineamentos estruturais;\n"
        "  (ii) prospecção geoquímica de solos nos clusters identificados;\n"
        "  (iii) amostragem de sedimento de corrente nos drenagens adjacentes."
    )
    ax_conc.text(0.0, 0.92, concl, ha="left", va="top", fontsize=7,
                 color=WHITE, transform=ax_conc.transAxes,
                 linespacing=1.6)

    ax_conc.text(0.0, 0.08,
        "REFERÊNCIAS:  CPRM (2016) Projeto Aerogeofísico Pernambuco–Paraíba, Relatório Final, CPRM/MME.  |  "
        "Blum, M.L.B. (1999) Processamento e interpretação de dados de geofísica aérea no Brasil Central. UnB.  |  "
        "Cordani, U.G. & Sato, K. (1999) Crustal evolution of the South American Platform. Episodes, 22(3).",
        ha="left", va="bottom", fontsize=5.5, color=GRAY,
        transform=ax_conc.transAxes, style="italic")

    pdf.savefig(fig2, facecolor=BG, dpi=180, bbox_inches="tight")
    plt.close()
    print("Página 2 gerada.")

    # Metadados do PDF
    d = pdf.infodict()
    d["Title"]   = "Anomalias Aerogeofísicas e Potencial Mineral — Serra Branca, PB"
    d["Author"]  = "Samuel Azevedo | GoldFinder Geofísica"
    d["Subject"] = "Geofísica Mineral — CPRM 1091 — Pernambuco-Paraíba"
    d["Keywords"]= "aerogeofísica, ouro, potássio, Serra Branca, anomalia magnética, CPRM"

print(f"\nPaper gerado: {pdf_path}")
