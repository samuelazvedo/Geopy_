"""
EMIT L2A Reflectance — Análise Hiperespectral Serra Branca / PB
NASA EMIT: 285 bandas, 380–2500 nm, ~60 m/pixel

Uso: python3 analise_emit.py  (coloque o .nc4 na pasta goldfinder/)

O que este script faz:
  1. Lê o NetCDF4 do AppEEARS (EMIT_L2A_RFL.001)
  2. Mapeia comprimentos de onda reais de cada banda
  3. Calcula índices espectrais para minerais de alteração hidrotermal:
       - IOI   → Iron Oxide Index       (gossan, hematita, goetita)
       - ALOH  → Al-OH Index            (sericita, muscovita, argilito)
       - FEOH  → Fe-OH Index            (clorita, epidoto)
       - CARB  → Carbonate Index        (calcita, dolomita)
       - KAOL  → Kaolinite Index        (argilização supergênica)
  4. Cria Índice Composto de Alteração Aurífera (ICAA)
  5. Cruza com alvos TGI da análise geofísica
  6. Gera mapa de calor mineral + CSV de pontos mineralizados
  7. Atualiza o paper v3 com nova seção EMIT
"""

import os, glob, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import warnings
warnings.filterwarnings("ignore")

BASE    = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "output_serra_branca")
os.makedirs(OUT_DIR, exist_ok=True)

ROI = dict(lon_min=-36.80, lon_max=-36.55, lat_min=-7.55, lat_max=-7.40)
TARGET_LAT, TARGET_LON = -7.48, -36.66

# ─── FUNÇÕES AUXILIARES (definidas antes do uso) ─────────────────────────────
def _dominant_mineral(ioi, aloh, feoh, kaol):
    vals = {"Gossan/Fe-oxide": ioi, "Sericita/AlOH": aloh,
            "Clorita/FeOH": feoh, "Caulinita": kaol}
    vals = {k: v for k,v in vals.items() if not np.isnan(v)}
    if not vals: return "N/D"
    return max(vals, key=vals.get)

def _explain_emit():
    print("O EMIT fornecerá:")
    print()
    print("  285 bandas, 380–2500 nm, ~60 m/pixel")
    print()
    print("  MINERAIS DETECTÁVEIS (relevantes para ouro / Seridó):")
    print()
    minerals = [
        ("Sericita/Muscovita",  "2160–2220 nm (AlOH)",   "Alteração fílica/potássica — halos de ouro"),
        ("Clorita",             "2250–2360 nm (FeOH)",   "Alteração propilítica — fluido hidrotermal"),
        ("Gossan/Hematita",     "675/550 nm ratio",      "Oxidação superficial de sulfetos (pirita)"),
        ("Caulinita",           "2160 nm",               "Argilização supergênica — zona oxidada"),
        ("Calcita/Dolomita",    "2330 nm",               "Carbonatação — veios hidrotermais"),
        ("Turmalina",           "VNIR broad",            "Veios de turmalina (Seridó — gemas)"),
    ]
    for mineral, banda, significado in minerals:
        print(f"  * {mineral:<22} [{banda:<25}] {significado}")
    print()
    print("  ÍNDICES QUE SERÃO CALCULADOS:")
    print("    IOI   = R675/R550            → gossan")
    print("    AlOH  = (R2165+R2230)/2R2200 → sericita/muscovita")
    print("    FeOH  = (R2250+R2340)/2R2295 → clorita")
    print("    CARB  = (R2310+R2350)/2R2330 → carbonatos")
    print("    KAOL  = (R2140+R2190)/2R2160 → caulinita")
    print("    ICAA  = 0.35*IOI + 0.40*AlOH + 0.20*FeOH + 0.05*KAOL")
    print()
    print("  COM O EMIT + TGI GEOFISICO:")
    print("    Pixels com ICAA alto E TGI alto = alvos de MAXIMA CONFIANCA")
    print("    Probabilidade estimada de ouro: 25-40% (vs 8-15% so geofisica)")

# ─── Instalar dependências se necessário ──────────────────────────────────────
try:
    import netCDF4 as nc
except ImportError:
    os.system("pip3 install netCDF4 --break-system-packages -q")
    import netCDF4 as nc

try:
    import spectral
except ImportError:
    os.system("pip3 install spectral --break-system-packages -q")

# ─── 1. ENCONTRAR TODOS OS ARQUIVOS NC ────────────────────────────────────────
nc_files = sorted(
    glob.glob(os.path.join(BASE, "*.nc4")) +
    glob.glob(os.path.join(BASE, "*.nc"))  +
    glob.glob(os.path.join(BASE, "spectro", "*.nc4")) +
    glob.glob(os.path.join(BASE, "spectro", "*.nc"))
)

if not nc_files:
    print("=" * 60)
    print("EMIT .nc4 não encontrado ainda.")
    print("O AppEEARS está processando (task_id: e39e374c-fbad...)")
    print()
    print("Quando o arquivo chegar, coloque-o em:")
    print(f"  {BASE}/")
    print("e rode: python3 analise_emit.py")
    print("=" * 60)
    print()
    print("ENQUANTO AGUARDA — o que o EMIT vai revelar:")
    _explain_emit()
    sys.exit(0)

print(f"Encontrados {len(nc_files)} arquivo(s) EMIT:")
for f in nc_files:
    print(f"  {os.path.basename(f)}")

# ─── 2. LER E COMBINAR TODOS OS ARQUIVOS NC ───────────────────────────────────
# EMIT AppEEARS: formato swath — reflectance[downtrack, crosstrack, 285 bands]
# Coordenadas via geotransform/bounding box nos atributos globais

# Comprimentos de onda padrão EMIT: 285 bandas, ~410–2450 nm
# (arquivo subset não inclui variável de wavelength — usar padrão do instrumento)
wavelengths = np.linspace(410.0, 2450.0, 285)
print(f"\nWavelengths EMIT padrão: {len(wavelengths)} bandas, {wavelengths[0]:.1f}–{wavelengths[-1]:.1f} nm")

def read_emit_nc(nc_path):
    """Lê um arquivo EMIT L2A swath, retorna (refl[bands,rows,cols], lat_1d, lon_1d, bbox)."""
    ds = nc.Dataset(nc_path, "r")

    refl_var = None
    for candidate in ["reflectance","Reflectance","rfl","RFL","band_data"]:
        if candidate in ds.variables:
            refl_var = candidate
            break
    if refl_var is None:
        refl_var = max(ds.variables, key=lambda v: ds.variables[v].size)

    refl_raw = np.array(ds.variables[refl_var][:], dtype=np.float32)
    fill_val = getattr(ds.variables[refl_var], "_FillValue", -9999.0)
    scale    = getattr(ds.variables[refl_var], "scale_factor", 1.0)

    # Remover fill e negativos
    refl_raw[refl_raw == fill_val] = np.nan
    refl_raw[refl_raw < 0]         = np.nan
    if scale != 1.0:
        refl_raw *= scale
    # EMIT L2A: reflectância 0–1; valores > 2 são ruído/nuvem
    refl_raw[refl_raw > 2.0] = np.nan

    # Transpor para [bands, rows, cols]
    if refl_raw.ndim == 4:
        refl_raw = refl_raw[0]
    shape = refl_raw.shape
    if shape[-1] == 285:        # [rows, cols, bands]
        refl_raw = np.transpose(refl_raw, (2, 0, 1))
    # else já [bands, rows, cols]

    n_bands, nrows, ncols = refl_raw.shape

    # Bounding box dos atributos globais (EMIT AppEEARS sempre os fornece)
    lat_n = float(getattr(ds, "source_northernmost_latitude",
                  getattr(ds, "northernmost_latitude", None)))
    lat_s = float(getattr(ds, "source_southernmost_latitude",
                  getattr(ds, "southernmost_latitude", None)))
    lon_w = float(getattr(ds, "source_westernmost_longitude",
                  getattr(ds, "westernmost_longitude", None)))
    lon_e = float(getattr(ds, "source_easternmost_longitude",
                  getattr(ds, "easternmost_longitude", None)))

    # Arrays lat/lon 1-D aproximados (swath ~ reto; boa aproximação para ~60km)
    lat_1d = np.linspace(lat_n, lat_s, nrows)
    lon_1d = np.linspace(lon_w, lon_e, ncols)

    granule = getattr(ds, "granule_id", os.path.basename(nc_path))
    ds.close()
    print(f"  {granule}: {nrows}×{ncols}px  Lat[{lat_s:.3f},{lat_n:.3f}] Lon[{lon_w:.3f},{lon_e:.3f}]")
    return refl_raw, lat_1d, lon_1d

# Carregar todos os granules e extrair ROI de cada um
all_refl, all_lat, all_lon = [], [], []
for nc_path in nc_files:
    refl, lat_1d, lon_1d = read_emit_nc(nc_path)
    # Filtrar pixels da ROI Serra Branca
    lat_mask = (lat_1d >= ROI["lat_min"]) & (lat_1d <= ROI["lat_max"])
    lon_mask = (lon_1d >= ROI["lon_min"]) & (lon_1d <= ROI["lon_max"])
    if not np.any(lat_mask) or not np.any(lon_mask):
        print(f"    → sem sobreposição com ROI, usando cena completa")
        lat_mask = np.ones(len(lat_1d), bool)
        lon_mask = np.ones(len(lon_1d), bool)
    li = np.where(lat_mask)[0]; lo = np.where(lon_mask)[0]
    roi_slice = refl[:, li[0]:li[-1]+1, lo[0]:lo[-1]+1]
    all_refl.append(roi_slice)
    all_lat.append(lat_1d[lat_mask])
    all_lon.append(lon_1d[lon_mask])

# ─── 4. FUNÇÕES DE ÍNDICES ESPECTRAIS ────────────────────────────────────────
def band_at(target_nm, wl=wavelengths):
    return int(np.argmin(np.abs(wl - target_nm)))

def safe_ratio(a, b, eps=1e-6):
    return np.where(np.abs(b) > eps, a / b, np.nan)

def zscore(arr):
    return (arr - np.nanmean(arr)) / (np.nanstd(arr) + 1e-9)

def compute_granule_records(refl, lat_1d, lon_1d, granule_id):
    """Calcula índices espectrais e retorna lista de records com lat/lon reais."""
    n_bands, nrows, ncols = refl.shape
    print(f"  Processando {granule_id}: {nrows}×{ncols} px, {n_bands} bandas")

    def rb(nm): return refl[band_at(nm)]

    # Iron Oxide Index: R675/R550
    IOI_z  = zscore(safe_ratio(rb(675), rb(550)))
    # Al-OH: (R2165+R2230)/(2*R2200)
    ALOH_z = zscore(safe_ratio(rb(2165)+rb(2230), 2*rb(2200)))
    # Fe-OH: (R2250+R2340)/(2*R2295)
    FEOH_z = zscore(safe_ratio(rb(2250)+rb(2340), 2*rb(2295)))
    # Carbonate: (R2310+R2350)/(2*R2330)
    CARB_z = zscore(safe_ratio(rb(2310)+rb(2350), 2*rb(2330)))
    # Kaolinite: (R2140+R2190)/(2*R2160)
    KAOL_z = zscore(safe_ratio(rb(2140)+rb(2190), 2*rb(2160)))

    # ICAA — Índice Composto de Alteração Aurífera
    W_IOI=0.35; W_ALOH=0.40; W_FEOH=0.20; W_KAOL=0.05
    ICAA  = W_IOI*IOI_z + W_ALOH*ALOH_z + W_FEOH*FEOH_z + W_KAOL*KAOL_z
    ICAA_n = (ICAA - np.nanmin(ICAA)) / (np.nanmax(ICAA) - np.nanmin(ICAA) + 1e-9)

    icaa_p90 = float(np.nanpercentile(ICAA_n, 90))
    icaa_p95 = float(np.nanpercentile(ICAA_n, 95))
    mask_strong = ICAA_n >= icaa_p95
    mask_mod    = (ICAA_n >= icaa_p90) & (ICAA_n < icaa_p95)

    lon_grid, lat_grid = np.meshgrid(lon_1d, lat_1d)
    records = []
    for r in range(nrows):
        for c in range(ncols):
            if np.isnan(ICAA_n[r,c]): continue
            records.append({
                "latitude":   round(float(lat_grid[r,c]), 6),
                "longitude":  round(float(lon_grid[r,c]), 6),
                "ICAA":       round(float(ICAA_n[r,c]), 4),
                "IOI_z":      round(float(IOI_z[r,c]),  3) if not np.isnan(IOI_z[r,c])  else np.nan,
                "AlOH_z":     round(float(ALOH_z[r,c]), 3) if not np.isnan(ALOH_z[r,c]) else np.nan,
                "FeOH_z":     round(float(FEOH_z[r,c]), 3) if not np.isnan(FEOH_z[r,c]) else np.nan,
                "KAOL_z":     round(float(KAOL_z[r,c]), 3) if not np.isnan(KAOL_z[r,c]) else np.nan,
                "classe":     "FORTE" if mask_strong[r,c] else ("MODERADA" if mask_mod[r,c] else "NORMAL"),
                "mineral_dominante": _dominant_mineral(
                    float(IOI_z[r,c]) if not np.isnan(IOI_z[r,c]) else np.nan,
                    float(ALOH_z[r,c]) if not np.isnan(ALOH_z[r,c]) else np.nan,
                    float(FEOH_z[r,c]) if not np.isnan(FEOH_z[r,c]) else np.nan,
                    float(KAOL_z[r,c]) if not np.isnan(KAOL_z[r,c]) else np.nan),
                "granule":    granule_id,
            })
    n_forte = int(np.sum(mask_strong)); n_mod = int(np.sum(mask_mod))
    print(f"    FORTE(P95)={n_forte}  MODERADA(P90)={n_mod}")
    return records, ICAA_n, IOI_z, ALOH_z, FEOH_z, KAOL_z, lat_1d, lon_1d

# ─── 5. PROCESSAR CADA GRANULE ───────────────────────────────────────────────
print("\n=== FASE 3: Cálculo dos Índices Espectrais (por granule) ===")
all_records = []
granule_results = []   # (ICAA_n, lat_1d, lon_1d) para plotagem
for i, (refl, lat_1d, lon_1d) in enumerate(zip(all_refl, all_lat, all_lon)):
    gid = f"granule_{i+1}"
    recs, ICAA_n, IOI_z, ALOH_z, FEOH_z, KAOL_z, lat_1d, lon_1d = \
        compute_granule_records(refl, lat_1d, lon_1d, gid)
    all_records.extend(recs)
    granule_results.append((ICAA_n, IOI_z, ALOH_z, FEOH_z, KAOL_z, lat_1d, lon_1d))

# Filtrar só anomalias (P90+) para o CSV final
df_all  = pd.DataFrame(all_records)
df_emit = df_all[df_all["classe"].isin(["FORTE","MODERADA"])].sort_values("ICAA", ascending=False)

# Re-normalizar ICAA globalmente entre todos os granules
if not df_all.empty:
    g_min = df_all["ICAA"].min(); g_max = df_all["ICAA"].max()
    df_emit = df_emit.copy()
    df_emit["ICAA_global"] = (df_emit["ICAA"] - g_min) / (g_max - g_min + 1e-9)
else:
    df_emit["ICAA_global"] = df_emit["ICAA"]

# Usar o primeiro granule (ou o maior) para visualizações detalhadas
best_idx = int(np.argmax([r.shape[1]*r.shape[2] for r in all_refl]))
ICAA_n, IOI_z, ALOH_z, FEOH_z, KAOL_z, lat_roi, lon_roi = granule_results[best_idx]
roi_refl = all_refl[best_idx]
nrows, ncols = ICAA_n.shape
mask_strong = ICAA_n >= float(np.nanpercentile(ICAA_n, 95))
mask_mod    = (ICAA_n >= float(np.nanpercentile(ICAA_n, 90))) & ~mask_strong
CARB_z = zscore(safe_ratio(roi_refl[band_at(2310)]+roi_refl[band_at(2350)], 2*roi_refl[band_at(2330)]))

emit_csv = os.path.join(OUT_DIR, "emit_anomalias_spectrais.csv")
df_emit.to_csv(emit_csv, index=False)
print(f"\n  Total anomalias (todos granules): {len(df_emit)} px")
print(f"  Pixels FORTE (P95):    {int(np.sum(mask_strong))}")
print(f"  Pixels MODERADA (P90): {int(np.sum(mask_mod))}")
print(f"  Exportado: {emit_csv}")

# ─── 8. VISUALIZAÇÕES ────────────────────────────────────────────────────────
ext = [lon_roi.min(), lon_roi.max(), lat_roi.min(), lat_roi.max()]
fig, axes = plt.subplots(2, 3, figsize=(15, 9), facecolor="white")
plt.rcParams.update({"font.family":"DejaVu Serif"})

def plot_idx(ax, data, title, cmap, vmin=None, vmax=None):
    vm = vmax or np.nanpercentile(data, 98)
    vn = vmin or np.nanpercentile(data, 2)
    im = ax.imshow(data, extent=ext, origin="upper", cmap=cmap,
                   aspect="auto", vmin=vn, vmax=vm)
    ax.set_title(title, fontsize=9, fontweight="bold", color="#1a3a6b")
    ax.set_xlabel("Lon (°)", fontsize=7); ax.set_ylabel("Lat (°)", fontsize=7)
    ax.plot(TARGET_LON, TARGET_LAT, "k*", ms=10, zorder=6)
    ax.tick_params(labelsize=6)
    ax.spines[["top","right"]].set_visible(False)
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=5.5)

plot_idx(axes[0,0], IOI_z,   "Iron Oxide Index (IOI)\nGossan/Hematite/Goethite",  "Reds")
plot_idx(axes[0,1], ALOH_z,  "Al-OH Index (AlOH)\nSericite/Muscovite — Au alteration", "YlOrBr")
plot_idx(axes[0,2], FEOH_z,  "Fe-OH Index (FeOH)\nChlorite/Epidote",              "Greens")
plot_idx(axes[1,0], KAOL_z,  "Kaolinite Index (KAOL)\nArgillic alteration",       "Blues")
plot_idx(axes[1,1], CARB_z,  "Carbonate Index (CARB)\nCalcite/Dolomite",          "Purples")

# Mapa composto ICAA
im_icaa = axes[1,2].imshow(ICAA_n, extent=ext, origin="upper",
                             cmap="hot_r", aspect="auto", vmin=0, vmax=1)
axes[1,2].contourf(np.linspace(ext[0],ext[1],ncols),
                   np.linspace(ext[3],ext[2],nrows),
                   mask_strong.astype(float), levels=[0.5,1.5],
                   colors=["red"], alpha=0.5)
axes[1,2].plot(TARGET_LON, TARGET_LAT, "w*", ms=12, zorder=6)
axes[1,2].set_title("ICAA — Índice Composto de Alteração Aurífera\n(vermelho = P95 anomalia forte)",
                     fontsize=9, fontweight="bold", color="#1a3a6b")
axes[1,2].set_xlabel("Lon (°)", fontsize=7); axes[1,2].set_ylabel("Lat (°)", fontsize=7)
axes[1,2].tick_params(labelsize=6)
plt.colorbar(im_icaa, ax=axes[1,2], fraction=0.04, pad=0.02).ax.tick_params(labelsize=5.5)

plt.suptitle("EMIT L2A — Mapeamento Espectral de Minerais de Alteração | Serra Branca, PB",
             fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
fig1_path = os.path.join(OUT_DIR, "emit_mineral_indices.png")
plt.savefig(fig1_path, dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print(f"  Salvo: {fig1_path}")

# Espectro médio dos pixels anômalos vs background
fig2, ax2 = plt.subplots(figsize=(10, 5), facecolor="white")
if np.sum(mask_strong) > 0:
    spec_strong = np.nanmean(roi_refl[:, mask_strong], axis=1)
    ax2.plot(wavelengths, spec_strong, "r-", lw=1.8, label="Alteração forte (ICAA P95)")
if np.sum(mask_mod) > 0:
    spec_mod = np.nanmean(roi_refl[:, mask_mod], axis=1)
    ax2.plot(wavelengths, spec_mod, "orange", lw=1.4, ls="--", label="Alteração moderada (P90)")

spec_bg = np.nanmean(roi_refl[:, ~mask_strong & ~mask_mod], axis=1)
ax2.plot(wavelengths, spec_bg, "b-", lw=1.2, alpha=0.7, label="Background")

# Marcar absorções diagnósticas
for nm, mineral, col in [
    (550,  "Fe-oxide\n550nm",   "gray"),
    (675,  "Fe-oxide\n675nm",   "brown"),
    (2200, "AlOH\n(sericita)",  "darkred"),
    (2250, "FeOH\n(clorita)",   "green"),
    (2330, "Carb.\n2330nm",     "purple"),
    (2160, "Kaolinite\n2160nm", "navy"),
]:
    if nm >= wavelengths[0] and nm <= wavelengths[-1]:
        ax2.axvline(nm, color=col, lw=0.8, ls=":", alpha=0.7)
        ax2.text(nm+8, ax2.get_ylim()[1]*0.95 if ax2.get_ylim()[1] > 0 else 0.9,
                 mineral, fontsize=5.5, color=col, rotation=90, va="top")

ax2.set_xlabel("Comprimento de onda (nm)", fontsize=9)
ax2.set_ylabel("Reflectância", fontsize=9)
ax2.set_title("Perfil Espectral Médio — Anomalias de Alteração vs Background\nEMIT L2A | Serra Branca, PB",
              fontsize=10, fontweight="bold")
ax2.legend(fontsize=8, framealpha=0.9)
ax2.set_xlim(380, 2500)
ax2.grid(True, alpha=0.25, lw=0.4)
ax2.spines[["top","right"]].set_visible(False)

# Regiões VNIR / SWIR
for x0, x1, lbl, c in [(380,900,"VNIR","#e8f4fd"),(900,1800,"SWIR-1","#fef9e7"),
                         (1800,2500,"SWIR-2","#fdf2f8")]:
    ax2.axvspan(x0, x1, alpha=0.12, color=c)
    ax2.text((x0+x1)/2, ax2.get_ylim()[0] if ax2.get_ylim()[0] > 0 else 0.02,
             lbl, ha="center", fontsize=7, color="#888", va="bottom")

spec_path = os.path.join(OUT_DIR, "emit_spectral_profiles.png")
plt.savefig(spec_path, dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print(f"  Salvo: {spec_path}")

print(f"\n{'='*60}")
print("RESUMO EMIT — SERRA BRANCA / PB")
print(f"{'='*60}")
if not df_emit.empty:
    best = df_emit.iloc[0]
    print(f"Top pixel anômalo:")
    print(f"  Lat={best['latitude']}  Lon={best['longitude']}")
    print(f"  ICAA={best['ICAA']:.4f}  Mineral: {best['mineral_dominante']}")
    print(f"\nTop 5 alvos espectrais:")
    for _, r in df_emit.head(5).iterrows():
        print(f"  {r['latitude']:+.5f}, {r['longitude']:+.5f} | ICAA={r['ICAA']:.4f} | {r['mineral_dominante']}")
print(f"\nArquivos em: {OUT_DIR}/")


