# Geopy

**Geopy** is an open-source geospatial mineral exploration pipeline that identifies and ranks gold prospecting targets by combining airborne geophysical surveys with NASA EMIT hyperspectral satellite data. It was developed to evaluate the Serra Branca region of Paraíba, Brazil (Borborema Province), but the methodology is transferable to any region covered by CPRM surveys and NASA EMIT imagery.

---

## What it does

1. **Derives a Gold Fingerprint (TGI)** from CPRM Project 1055 (Tapajós Auriferous Province) — one of Brazil's premier lode-gold districts. The Tapajós Gold Index (TGI) is an empirically calibrated multi-channel weight function using K%, eU, eTh, and total-count radiometric channels.

2. **Applies the TGI to a target region** (CPRM Project 1091 / Serra Branca) using GeoTIFF rasters. A Sobel magnetic gradient operator is combined with the TGI to produce ranked anomaly pixels classified as:
   - **Tipo-A** — TGI ≥ P90 *and* magnetic gradient ≥ P75 (highest priority)
   - **Shear-zone** — K = class 7, MAG < class 5 (potassic alteration without magnetite — orogenic gold proxy)

3. **Validates with NASA EMIT hyperspectral data** — calculates mineral alteration indices (IOI, AlOH, FeOH, CARB, KAOL) from 285-band satellite imagery (380–2500 nm) to build a Composite Gold Alteration Index (ICAA).

4. **Generates a scientific PDF report** in Elsevier/AGU journal style using ReportLab, with maps, correlation heatmaps, scatter plots, and a ranked target table.

---

## Output

The pipeline generates:
- `targets_v3.csv` — ranked list of exploration targets (lat, lon, TGI, gradient, type, priority)
- `paper_v3_serra_branca.pdf` — full scientific paper with maps and statistical analysis
- Multiple PNG maps (anomaly heatmaps, geophysical layer composites, EMIT spectral profiles)

See [`example_output.md`](example_output.md) for a full markdown reproduction of the v3 paper results.

---

## Repository structure

```
geopy/
├── analise_serra_branca.py        # Geophysical anomaly detection (CPRM GeoTIFFs)
├── analise_emit.py                # NASA EMIT hyperspectral mineral index calculation
├── analise_v2.py                  # Earlier analysis version
├── gerar_paper.py                 # Paper generator (matplotlib-based, v2)
├── paper_v2.py                    # ReportLab paper layout v2
├── paper_v3.py                    # ReportLab paper layout v3 (main script)
├── example_output.md              # Markdown example of the v3 paper output
└── section-of-paraiba-*.xml       # EMIT AppEEARS metadata (included as reference)
```

**Not included (must be downloaded — see below):**
- `1055/` — CPRM Project 1055 GeoTIFF rasters (Tapajós fingerprint)
- `1055_XYZ/XYZ/` — GAMATIE.XYZ and MAGTIE.XYZ float survey data
- `1091/` — CPRM Project 1091 GeoTIFF rasters (Serra Branca target area)
- `EMIT_L2A_RFL_*.nc` — NASA EMIT Level-2A reflectance NetCDF4 files

---

## How to get the data

### 1. CPRM Airborne Geophysical Data (Brazil)

CPRM (Geological Survey of Brazil) provides free access to airborne geophysical surveys via the **GeoSGB** portal.

1. Go to [https://geosgb.sgb.gov.br](https://geosgb.sgb.gov.br)
2. Navigate to **Aerogeofísica** → **Projetos**
3. Search for **Project 1055** (Tapajós, Pará) and **Project 1091** (Seridó / Serra Branca, Paraíba)
4. Download the GeoTIFF raster packages. Required layers per project:

| File pattern | Description |
|---|---|
| `*_MAG.tif` | Total-field magnetic anomaly |
| `*_KPERC.tif` | Potassium percentage (K%) |
| `*_ETH.tif` | Equivalent thorium (eTh ppm) |
| `*_EU.tif` | Equivalent uranium (eU ppm) |
| `*_CT.tif` | Total count (cps) |

5. For Project 1055, also download the **XYZ survey data** (tie-line files `GAMATIE.XYZ` and `MAGTIE.XYZ`)

Place the files in:
```
geopy/
├── 1055/          ← GeoTIFFs for Project 1055
├── 1055_XYZ/XYZ/  ← GAMATIE.XYZ, MAGTIE.XYZ
└── 1091/          ← GeoTIFFs for Project 1091
```

### 2. NASA EMIT Hyperspectral Data

NASA EMIT (Earth Surface Mineral Dust Source Investigation) data is freely available via the **AppEEARS** portal.

1. Create a free account at [https://appeears.earthdatacloud.nasa.gov](https://appeears.earthdatacloud.nasa.gov)
2. Submit an **Area Sample** request:
   - **Product**: `EMIT_L2A_RFL` (Level-2A Surface Reflectance, Version 001)
   - **Region**: polygon over your target area (Serra Branca: lat −7.40 to −7.55, lon −36.55 to −36.80)
   - **Date range**: clear-sky dates (June–July works well for Paraíba)
3. Download the resulting `.nc` (NetCDF4) files and place them in the project root

> The `section-of-paraiba-request.json` file contains the exact AppEEARS request used for Serra Branca — you can import it directly in the AppEEARS interface.

---

## Installation

```bash
git clone https://github.com/samuelazvedo/Geopy.git
cd Geopy
pip install numpy pandas rasterio scipy matplotlib netCDF4 reportlab
```

> **Python 3.9+** recommended. On macOS with Apple Silicon, install `rasterio` via conda if pip fails:
> ```bash
> conda install -c conda-forge rasterio
> ```

---

## Running the pipeline

### Step 1 — Geophysical analysis
```bash
python analise_serra_branca.py
```
Outputs anomaly CSVs and PNG maps to `output_serra_branca/`.

### Step 2 — EMIT hyperspectral analysis
```bash
python analise_emit.py
```
Requires the `.nc` EMIT files in the project root.

### Step 3 — Generate the full scientific paper (PDF)
```bash
python paper_v3.py
```
Requires both CPRM data and the XYZ float data. Produces `output_serra_branca/paper_v3_serra_branca.pdf`.

---

## Methodology overview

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

## Geographic scope

The default configuration targets **Serra Branca, Paraíba, Brazil**:
- ROI: lat −7.40 to −7.55 / lon −36.55 to −36.80
- Geological context: Seridó Belt, Borborema Province
- Known mineralization: scheelite, beryl, tourmaline, pegmatite gemstones, gold in quartz-tourmaline veins

To adapt to a different region, update the `ROI` dictionary in `paper_v3.py` and `analise_serra_branca.py` and download the corresponding CPRM project for your area of interest.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Citation

If you use this pipeline in academic work, please cite:

> Azevedo, S. (2025). *Geopy: Airborne Geophysical Gold Prospecting Pipeline for the Borborema Province, Brazil*. GitHub. https://github.com/samuelazvedo/Geopy
