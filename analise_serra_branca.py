"""
Análise Aerogeofísica - Serra Branca / PB
Projeto CPRM 1091 - Pernambuco-Paraíba

NOTA TÉCNICA: Os GeoTIFFs CPRM são renders classificados com 7 classes discretas
(valores: 72, 99, 109, 145, 182, 218, 255). A abordagem de Z-Score clássica é
substituída por análise de:
  1. Classe de intensidade (rank 1-7)
  2. Gradiente espacial (bordas de transição = contatos litológicos/falhas)
  3. Correlação K+MAG por classe
  4. Detecção de bordas Sobel (descontinuidades magnéticas)
"""

import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import sobel, gaussian_filter
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIGURAÇÃO ───────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "1091")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_serra_branca")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ROI: Serra Branca - PB (estendida para capturar contexto regional)
ROI = {"lon_min": -36.80, "lon_max": -36.55,
       "lat_min": -7.55,  "lat_max": -7.40}
TARGET_LAT, TARGET_LON = -7.48, -36.66

# Mapeamento de valores brutos para classe 1-7
CLASS_MAP = {72: 1, 99: 2, 109: 3, 145: 4, 182: 5, 218: 6, 255: 7}

LAYERS = {
    "mag":   "1091_MAG.tif",
    "kperc": "1091_KPERC.tif",
    "sinal": "1091_SINAL.tif",
    "deriv": "1091_1DV.tif",
    "eth":   "1091_ETH.tif",
    "eu":    "1091_EU.tif",
    "ct":    "1091_CT.tif",
}


# ─── FUNÇÕES ─────────────────────────────────────────────────────────────────
def load_roi(key: str):
    path = os.path.join(DATA_DIR, LAYERS[key])
    with rasterio.open(path) as src:
        win  = from_bounds(ROI["lon_min"], ROI["lat_min"],
                           ROI["lon_max"], ROI["lat_max"],
                           transform=src.transform)
        data = src.read(1, window=win).astype(np.float64)
        tf   = src.window_transform(win)
    data[data == 0] = np.nan
    return data, tf


def to_class(arr):
    """Converte valores brutos para classes ordinais 1-7."""
    out = np.full_like(arr, np.nan)
    for raw, cls in CLASS_MAP.items():
        out[arr == raw] = cls
    return out


def sobel_gradient(arr):
    """Gradiente Sobel 2D sobre array, ignorando NaN."""
    clean = np.where(np.isnan(arr), 0, arr)
    smooth = gaussian_filter(clean, sigma=1)
    gx = sobel(smooth, axis=1)
    gy = sobel(smooth, axis=0)
    return np.sqrt(gx**2 + gy**2)


def pixel_coords(r, c, tf):
    lon = tf.c + c * tf.a
    lat = tf.f + r * tf.e
    return lon, lat


# ─── 1. CARREGAMENTO ──────────────────────────────────────────────────────────
print("Carregando camadas na ROI de Serra Branca...")
mag,   tf = load_roi("mag")
kperc, _  = load_roi("kperc")
sinal, _  = load_roi("sinal")
deriv, _  = load_roi("deriv")
eth,   _  = load_roi("eth")
eu,    _  = load_roi("eu")
ct,    _  = load_roi("ct")

rows, cols = mag.shape
print(f"  Dimensão ROI: {rows} x {cols} px | Pixels válidos MAG: {np.sum(~np.isnan(mag))}")

# ─── 2. CONVERSÃO PARA CLASSES ───────────────────────────────────────────────
c_mag   = to_class(mag)
c_kperc = to_class(kperc)
c_sinal = to_class(sinal)
c_eth   = to_class(eth)
c_eu    = to_class(eu)

# ─── 3. GRADIENTE MAGNÉTICO (SOBEL) ──────────────────────────────────────────
print("Calculando gradientes Sobel e correlações...")
grad_mag   = sobel_gradient(c_mag)
grad_kperc = sobel_gradient(c_kperc)

# Normalizar gradiente para [0,1]
def norm01(a):
    mn, mx = np.nanmin(a), np.nanmax(a)
    return (a - mn) / (mx - mn + 1e-12)

grad_mag_n   = norm01(grad_mag)
grad_kperc_n = norm01(grad_kperc)

# ─── 4. CRITÉRIOS DE DETECÇÃO ────────────────────────────────────────────────
# Limiar de classe "alto" (classes 6 e 7 = valores 218 e 255)
CLASS_HIGH = 5   # >= classe 5 (182,218,255) é considerado "alto"
CLASS_MAX  = 7   # classe 7 = máximo absoluto

# Threshold de gradiente (borda significativa): percentil 75
grad_thresh = np.nanpercentile(grad_mag, 75)

valid = ~np.isnan(c_mag) & ~np.isnan(c_kperc)

# a) Zona de correlação K+MAG alta
corr_high   = valid & (c_mag >= CLASS_HIGH) & (c_kperc >= CLASS_HIGH)

# b) Borda magnética: gradiente alto (contato litológico/falha)
borda_mag   = valid & (grad_mag >= grad_thresh)

# c) ALVO OURO: borda magnética + K alto (zona de falha com enriquecimento K)
alvo_ouro   = valid & borda_mag & (c_kperc >= CLASS_HIGH)

# d) Coincidência Th+K (indicador de granito/pegmatito enriquecido)
coinc_thk   = valid & (c_kperc >= CLASS_HIGH) & (c_eth >= CLASS_HIGH)

# e) Máximo absoluto em MAG + K não-máximo (gradiente de composição)
grad_compos = valid & (c_mag == CLASS_MAX) & (c_kperc < CLASS_MAX)

print(f"  Corr K+MAG alto  (classes≥{CLASS_HIGH}): {np.sum(corr_high)} px")
print(f"  Borda magnética  (grad≥P75):              {np.sum(borda_mag)} px")
print(f"  ALVO OURO        (borda+K alto):           {np.sum(alvo_ouro)} px")
print(f"  Coincid. Th+K    (granito/pegmatito):      {np.sum(coinc_thk)} px")
print(f"  Gradiente compos (MAG_max, K<max):         {np.sum(grad_compos)} px")

# ─── 5. EXPORTAR CSV ─────────────────────────────────────────────────────────
print("Gerando pontos de interesse...")
records = []
for r in range(rows):
    for c in range(cols):
        if not valid[r, c]:
            continue
        lon, lat = pixel_coords(r, c, tf)
        tipos  = []
        if alvo_ouro[r, c]:  tipos.append("ALVO_OURO")
        if coinc_thk[r, c]:  tipos.append("GRANITO_PEGMATITO")
        if corr_high[r, c]:  tipos.append("K+MAG_ALTO")
        if borda_mag[r, c]:  tipos.append("BORDA_MAGNETICA")
        if grad_compos[r, c]: tipos.append("GRAD_COMPOSICIONAL")
        if not tipos:
            continue

        prioridade = (
            "ALTA"  if "ALVO_OURO" in tipos or
                       ("GRANITO_PEGMATITO" in tipos and "K+MAG_ALTO" in tipos)
            else "MEDIA" if "GRANITO_PEGMATITO" in tipos or
                            ("K+MAG_ALTO" in tipos and "BORDA_MAGNETICA" in tipos)
            else "BAIXA"
        )
        records.append({
            "latitude":    round(lat, 6),
            "longitude":   round(lon, 6),
            "classe_mag":  int(c_mag[r, c]),
            "classe_k":    int(c_kperc[r, c]),
            "classe_eth":  int(c_eth[r, c]) if not np.isnan(c_eth[r, c]) else -1,
            "classe_eu":   int(c_eu[r, c])  if not np.isnan(c_eu[r, c])  else -1,
            "grad_mag":    round(float(grad_mag[r, c]), 4),
            "grad_mag_n":  round(float(grad_mag_n[r, c]), 4),
            "tipo_anomalia": " | ".join(tipos),
            "prioridade":   prioridade,
        })

df = pd.DataFrame(records)
if not df.empty:
    df = df.sort_values(["prioridade", "grad_mag_n"], ascending=[True, False])

csv_path = os.path.join(OUTPUT_DIR, "anomalias_serra_branca.csv")
df.to_csv(csv_path, index=False)
print(f"  Exportado: {csv_path}  ({len(df)} pontos)")

# ─── 6. VISUALIZAÇÕES ────────────────────────────────────────────────────────
extent = [ROI["lon_min"], ROI["lon_max"], ROI["lat_min"], ROI["lat_max"]]
xs = np.linspace(ROI["lon_min"], ROI["lon_max"], cols)
ys = np.linspace(ROI["lat_max"], ROI["lat_min"], rows)

# — 6a. Painel de 6 camadas ——
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Serra Branca - PB | Camadas Geofísicas CPRM 1091\n"
             "Classes 1-7 (72→255 u8, escala linear de campo)",
             fontsize=13, fontweight="bold")

def plot_c(ax, data, title, cmap, label):
    im = ax.imshow(data, extent=extent, origin="upper",
                   cmap=cmap, aspect="auto", vmin=1, vmax=7)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.plot(TARGET_LON, TARGET_LAT, "w*", ms=14, zorder=5, label="Serra Branca")
    ax.legend(fontsize=8, loc="upper right")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(label); cb.set_ticks(range(1, 8))

plot_c(axes[0,0], c_mag,   "Campo Magnético (MAG)",  "magma",   "Classe 1-7")
plot_c(axes[0,1], c_kperc, "Potássio % (KPERC)",     "YlOrRd",  "Classe 1-7")
plot_c(axes[0,2], c_sinal, "Sinal Analítico",         "hot",     "Classe 1-7")
plot_c(axes[1,0], c_eth,   "Tório Eq. (ETH)",         "Purples", "Classe 1-7")
plot_c(axes[1,1], c_eu,    "Urânio Eq. (EU)",         "Blues",   "Classe 1-7")

# Gradiente magnético no último painel
im = axes[1,2].imshow(grad_mag_n, extent=extent, origin="upper",
                       cmap="inferno", aspect="auto")
axes[1,2].set_title("Gradiente Mag. (Sobel norm.)", fontsize=10, fontweight="bold")
axes[1,2].set_xlabel("Longitude"); axes[1,2].set_ylabel("Latitude")
axes[1,2].plot(TARGET_LON, TARGET_LAT, "w*", ms=14, zorder=5)
plt.colorbar(im, ax=axes[1,2], fraction=0.046, pad=0.04, label="Intensidade gradiente")

plt.tight_layout()
p1 = os.path.join(OUTPUT_DIR, "mapa_camadas_geofisicas.png")
plt.savefig(p1, dpi=150, bbox_inches="tight"); plt.close()
print(f"  Salvo: {p1}")

# — 6b. Mapa de anomalias com overlays ——
fig, ax = plt.subplots(figsize=(12, 9))

# Base: campo magnético por classes
im = ax.imshow(c_mag, extent=extent, origin="upper",
               cmap="magma", aspect="auto", vmin=1, vmax=7, alpha=0.8)
cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
cb.set_label("Classe Magnética (1-7)"); cb.set_ticks(range(1, 8))

# Overlay: zonas de correlação K+MAG
ax.contourf(xs, ys, corr_high.astype(float), levels=[0.5, 1.5],
            colors=["#00FF88"], alpha=0.35)

# Overlay: bordas magnéticas (gradiente)
ax.contour(xs, ys, grad_mag_n, levels=[np.nanpercentile(grad_mag_n, 75)],
           colors=["cyan"], linewidths=1.5, alpha=0.8)

# Overlay: alvos OURO
ax.contourf(xs, ys, alvo_ouro.astype(float), levels=[0.5, 1.5],
            colors=["red"], alpha=0.5)

# Overlay: Granito/Pegmatito (Th+K)
ax.contourf(xs, ys, coinc_thk.astype(float), levels=[0.5, 1.5],
            colors=["yellow"], alpha=0.3)

# Pontos por prioridade
if not df.empty:
    for pri, cor, mk, sz in [("ALTA","red","*",120),
                               ("MEDIA","orange","^",60),
                               ("BAIXA","lime","o",25)]:
        sub = df[df["prioridade"] == pri]
        if not sub.empty:
            ax.scatter(sub["longitude"], sub["latitude"],
                       c=cor, s=sz, marker=mk, zorder=6,
                       edgecolors="black", linewidths=0.4,
                       label=f"{pri} ({len(sub)} pts)")

ax.plot(TARGET_LON, TARGET_LAT, "w*", ms=20, zorder=7, label="Serra Branca (alvo)")
ax.axhline(TARGET_LAT, color="white", lw=0.8, ls="--", alpha=0.5)
ax.axvline(TARGET_LON, color="white", lw=0.8, ls="--", alpha=0.5)

p_ao    = mpatches.Patch(color="red",    alpha=0.6, label="ALVO OURO (borda+K alto)")
p_thk   = mpatches.Patch(color="yellow", alpha=0.5, label="Granito/Pegmatito (Th+K)")
p_corr  = mpatches.Patch(color="#00FF88",alpha=0.5, label="Correlação K+MAG alto")
p_bord  = mpatches.Patch(color="cyan",   alpha=0.7, label="Borda magnética (falha)")

handles, labels = ax.get_legend_handles_labels()
ax.legend(handles=handles + [p_ao, p_thk, p_corr, p_bord],
          fontsize=8, loc="upper left",
          facecolor="#1a1a1a", labelcolor="white", framealpha=0.9)

ax.set_title("Serra Branca - PB | Mapa de Anomalias e Alvos Prioritários\n"
             "Projeto 1091 CPRM — Pernambuco-Paraíba",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.grid(True, color="white", alpha=0.12, lw=0.5)

p2 = os.path.join(OUTPUT_DIR, "mapa_anomalias_hotspots.png")
plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close()
print(f"  Salvo: {p2}")

# — 6c. Scatter plot dos pontos por intensidade magnética ——
if not df.empty:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter colorido por classe MAG
    sc1 = axes[0].scatter(df["longitude"], df["latitude"],
                           c=df["classe_mag"], cmap="magma", s=50,
                           alpha=0.8, edgecolors="none", vmin=1, vmax=7)
    plt.colorbar(sc1, ax=axes[0], label="Classe Magnética")
    axes[0].plot(TARGET_LON, TARGET_LAT, "c*", ms=16, zorder=5, label="Serra Branca")
    axes[0].set_title("Anomalias — Classe Magnética", fontsize=11)
    axes[0].set_xlabel("Longitude"); axes[0].set_ylabel("Latitude")
    axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)

    # Scatter colorido por classe K
    sc2 = axes[1].scatter(df["longitude"], df["latitude"],
                           c=df["classe_k"], cmap="YlOrRd", s=50,
                           alpha=0.8, edgecolors="none", vmin=1, vmax=7)
    plt.colorbar(sc2, ax=axes[1], label="Classe Potássio")
    axes[1].plot(TARGET_LON, TARGET_LAT, "b*", ms=16, zorder=5, label="Serra Branca")
    axes[1].set_title("Anomalias — Classe Potássio %", fontsize=11)
    axes[1].set_xlabel("Longitude"); axes[1].set_ylabel("Latitude")
    axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)

    plt.suptitle("Scatter Plot — Pontos de Anomalia Geofísica | Serra Branca-PB",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    p3 = os.path.join(OUTPUT_DIR, "scatter_anomalias.png")
    plt.savefig(p3, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Salvo: {p3}")

# — 6d. Mapa de calor (heatmap) do gradiente magnético ——
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

im1 = axes[0].imshow(grad_mag_n, extent=extent, origin="upper",
                      cmap="inferno", aspect="auto")
plt.colorbar(im1, ax=axes[0], label="Gradiente Normalizado")
axes[0].contourf(xs, ys, alvo_ouro.astype(float), levels=[0.5,1.5],
                 colors=["red"], alpha=0.5)
axes[0].plot(TARGET_LON, TARGET_LAT, "w*", ms=16, zorder=5, label="Serra Branca")
axes[0].set_title("Heatmap — Gradiente Magnético\n(vermelho = ALVO OURO)", fontsize=10)
axes[0].set_xlabel("Longitude"); axes[0].set_ylabel("Latitude")
axes[0].legend(fontsize=8)

# Correlação bivariada K vs MAG por pixel
corr_map = c_kperc * c_mag / 49.0  # normaliza por 7*7=49
im2 = axes[1].imshow(corr_map, extent=extent, origin="upper",
                      cmap="hot", aspect="auto", vmin=0, vmax=1)
plt.colorbar(im2, ax=axes[1], label="Índice K×MAG (0-1)")
axes[1].plot(TARGET_LON, TARGET_LAT, "c*", ms=16, zorder=5, label="Serra Branca")
axes[1].set_title("Índice de Correlação K×MAG\n(alto = potencial Au/Gemas)", fontsize=10)
axes[1].set_xlabel("Longitude"); axes[1].set_ylabel("Latitude")
axes[1].legend(fontsize=8)

plt.suptitle("Serra Branca-PB | Heatmaps de Gradiente e Correlação", fontsize=12)
plt.tight_layout()
p4 = os.path.join(OUTPUT_DIR, "heatmap_gradiente_correlacao.png")
plt.savefig(p4, dpi=150, bbox_inches="tight"); plt.close()
print(f"  Salvo: {p4}")

# ─── 7. RELATÓRIO FINAL ───────────────────────────────────────────────────────
print("\n" + "="*62)
print("RELATÓRIO — SERRA BRANCA / PB | PROJ. 1091 CPRM")
print("="*62)
print(f"ROI: Lat[{ROI['lat_min']},{ROI['lat_max']}] Lon[{ROI['lon_min']},{ROI['lon_max']}]")
print(f"Pixels válidos na ROI: {np.sum(valid)} de {rows*cols} total")
print(f"Limiar de gradiente (P75): {grad_thresh:.4f}")

if df.empty:
    print("\nNenhum ponto de anomalia identificado nos critérios definidos.")
else:
    for pri in ["ALTA", "MEDIA", "BAIXA"]:
        sub = df[df["prioridade"] == pri]
        if sub.empty: continue
        print(f"\n[{pri} PRIORIDADE] — {len(sub)} pontos")
        for _, row in sub.head(5).iterrows():
            print(f"  Lat={row['latitude']:+.5f}  Lon={row['longitude']:+.5f} "
                  f"| Cls_MAG={row['classe_mag']}  Cls_K={row['classe_k']}  "
                  f"Grad={row['grad_mag_n']:.3f} | {row['tipo_anomalia']}")

    alta = df[df["prioridade"] == "ALTA"]
    if not alta.empty:
        best = alta.iloc[0]
        print(f"\n>> PONTO MAIS PROMISSOR PARA CAMPO:")
        print(f"   Coordenadas: {best['latitude']}, {best['longitude']}")
        print(f"   Classe MAG={best['classe_mag']} | Classe K={best['classe_k']} "
              f"| Grad_norm={best['grad_mag_n']:.3f}")
        print(f"   Tipo: {best['tipo_anomalia']}")
        print(f"   >> Sugere: zona de falha/cisalhamento com enriquecimento K")
        print(f"      Potencial para: ouro orogênico, turmalina, berilo")

print(f"\nArquivos em: {OUTPUT_DIR}/")
print("  anomalias_serra_branca.csv        — pontos para GPS/campo")
print("  mapa_camadas_geofisicas.png       — 6 camadas radiométricas")
print("  mapa_anomalias_hotspots.png       — mapa principal com alvos")
print("  scatter_anomalias.png             — dispersão MAG vs K")
print("  heatmap_gradiente_correlacao.png  — gradiente + índice K×MAG")
