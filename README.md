# Geopy

**Geopy** is an open-source geospatial mineral exploration pipeline that identifies and ranks gold prospecting targets by combining airborne geophysical surveys (CPRM) with NASA EMIT hyperspectral satellite data.

Developed for the **Serra Branca region, Paraíba, Brazil** (Borborema Province) — but the methodology is transferable to any region covered by CPRM surveys and NASA EMIT imagery.

---

## Results — Serra Branca, Paraíba

### Geophysical anomaly map + Tipo-A targets

![Anomaly heatmap and Tipo-A targets](assets/mapa_anomalias_hotspots.png)

### Geophysical layer composite (MAG · K% · eU · eTh)

![Geophysical layers](assets/mapa_camadas_geofisicas.png)

### EMIT hyperspectral mineral indices

![EMIT mineral indices](assets/emit_mineral_indices.png)

### EMIT spectral profiles

![EMIT spectral profiles](assets/emit_spectral_profiles.png)

### Gradient × TGI correlation heatmap

![Correlation heatmap](assets/heatmap_gradiente_correlacao.png)

### Anomaly scatter plot

![Anomaly scatter](assets/scatter_anomalias.png)

### Full scientific paper (PDF)

> [Download paper_v3_serra_branca.pdf](assets/paper_v3_serra_branca.pdf)

---

## What it does

1. **Derives a Gold Fingerprint (TGI)** from CPRM Project 1055 (Tapajós Auriferous Province) — one of Brazil's premier lode-gold districts. The Tapajós Gold Index (TGI) is an empirically calibrated multi-channel weight function using K%, eU, eTh, and total-count radiometric channels.

2. **Applies the TGI to a target region** (CPRM Project 1091 / Serra Branca) using GeoTIFF rasters. A Sobel magnetic gradient operator is combined with the TGI to produce ranked anomaly pixels classified as:
   - **Tipo-A** — TGI ≥ P90 *and* magnetic gradient ≥ P75 (highest priority)
   - **Shear-zone** — K = class 7, MAG < class 5 (potassic alteration without magnetite — orogenic gold proxy)

3. **Validates with NASA EMIT hyperspectral data** — calculates mineral alteration indices (IOI, AlOH, FeOH, CARB, KAOL) from 285-band satellite imagery (380–2500 nm) to build a Composite Gold Alteration Index (ICAA).

4. **Generates a scientific PDF report** in Elsevier/AGU journal style using ReportLab, with maps, correlation heatmaps, scatter plots, and a ranked target table.

---

## Key findings

| Metric | Value |
|--------|-------|
| Total targets identified | 749 |
| Tipo-A targets (highest priority) | 247 |
| Shear-zone targets | 620 |
| Top target (TGI) | 1.000 |
| Top target (gradient) | 0.988 |
| Top target location | Lat −7.464°, Lon −36.669° |

See [`example_output.md`](example_output.md) for the full markdown reproduction of the paper results.

---

## Repository structure

```
geopy/
├── analise_serra_branca.py   # Geophysical anomaly detection (CPRM GeoTIFFs)
├── analise_emit.py           # NASA EMIT hyperspectral mineral index calculation
├── paper_v3.py               # ReportLab scientific PDF generator (main script)
├── assets/                   # Output maps, figures, and PDF report
├── example_output.md         # Full markdown reproduction of the v3 paper
└── section-of-paraiba-*.xml  # EMIT AppEEARS metadata
```

**Not included (must be downloaded — see below):**
- `1055/` — CPRM Project 1055 GeoTIFF rasters (Tapajós fingerprint)
- `1055_XYZ/XYZ/` — GAMATIE.XYZ and MAGTIE.XYZ float survey data
- `1091/` — CPRM Project 1091 GeoTIFF rasters (Serra Branca target area)
- `EMIT_L2A_RFL_*.nc` — NASA EMIT Level-2A reflectance NetCDF4 files

---

## How to get the data

### 1. CPRM Airborne Geophysical Data (Brazil)

1. Go to [https://geosgb.sgb.gov.br](https://geosgb.sgb.gov.br)
2. Navigate to **Aerogeofísica** → **Projetos**
3. Search for **Project 1055** (Tapajós, Pará) and **Project 1091** (Seridó / Serra Branca, Paraíba)
4. Download the GeoTIFF raster packages. Required layers per project:

| File | Description |
|------|-------------|
| `*_MAG.tif` | Total-field magnetic anomaly |
| `*_KPERC.tif` | Potassium percentage (K%) |
| `*_ETH.tif` | Equivalent thorium (eTh ppm) |
| `*_EU.tif` | Equivalent uranium (eU ppm) |
| `*_CT.tif` | Total count (cps) |

5. For Project 1055, also download the **XYZ survey data** (`GAMATIE.XYZ` and `MAGTIE.XYZ`)

Place the files in:
```
geopy/
├── 1055/          ← GeoTIFFs for Project 1055
├── 1055_XYZ/XYZ/  ← GAMATIE.XYZ, MAGTIE.XYZ
└── 1091/          ← GeoTIFFs for Project 1091
```

### 2. NASA EMIT Hyperspectral Data

1. Create a free account at [https://appeears.earthdatacloud.nasa.gov](https://appeears.earthdatacloud.nasa.gov)
2. Submit an **Area Sample** request:
   - **Product**: `EMIT_L2A_RFL` (Level-2A Surface Reflectance, Version 001)
   - **Region**: polygon over your target area (Serra Branca: lat −7.40 to −7.55, lon −36.55 to −36.80)
   - **Date range**: clear-sky dates (June–July works well for Paraíba)
3. Download the resulting `.nc` (NetCDF4) files into the project root

> The `section-of-paraiba-request.json` contains the exact AppEEARS request used here — import it directly in the AppEEARS interface.

---

## Installation

```bash
git clone https://github.com/samuelazvedo/Geopy.git
cd Geopy
pip install numpy pandas rasterio scipy matplotlib netCDF4 reportlab
```

> On macOS Apple Silicon, install `rasterio` via conda if pip fails:
> ```bash
> conda install -c conda-forge rasterio
> ```

---

## Running

```bash
# Step 1 — geophysical anomaly detection
python analise_serra_branca.py

# Step 2 — EMIT hyperspectral validation
python analise_emit.py

# Step 3 — generate full scientific PDF report
python paper_v3.py
```

Output is written to `output_serra_branca/`.

---

## Methodology

```
CPRM 1055 XYZ (Tapajós)          CPRM 1091 GeoTIFFs (Serra Branca)
        │                                      │
        ▼                                      ▼
  Gold Fingerprint              ROI crop & pixel classification
  (TGI weights from              (7 intensity classes per layer)
   K%, eU, eTh statistics)               │
        │                                ▼
        └──────────► TGI score per pixel ◄──────────────────────┐
                              │                                  │
                              ▼                           Sobel gradient
                     Tipo-A detection                    (magnetic edges)
                     (TGI ≥ P90 + grad ≥ P75)
                              │
                              ▼
                     NASA EMIT validation
                     (IOI, AlOH, ICAA indices)
                              │
                              ▼
                     Ranked target list (CSV)
                     + Scientific PDF report
```

---

## License

MIT License

---

## Citation

> Azevedo, S. (2025). *Geopy: Airborne Geophysical Gold Prospecting Pipeline for the Borborema Province, Brazil*. GitHub. https://github.com/samuelazvedo/Geopy
