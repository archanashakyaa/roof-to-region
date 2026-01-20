# 🏠 Roof-to-Region Intelligence

A complete end-to-end deep learning pipeline for **multi-class property feature detection** from aerial imagery (NAIP). Detects buildings, solar panels, and swimming pools in satellite images, then visualizes results on an interactive map.

## 🎯 Features Detected

| Class | Feature | Use Case | Color |
|-------|---------|----------|-------|
| 1 | 🏠 **Building Footprints** | Insurance, Real Estate | Orange |
| 2 | ☀️ **Solar Panels** | Solar Lead Gen | Yellow |
| 3 | 🏊 **Swimming Pools** | Insurance Risk | Blue |

---

## 📁 Project Structure

```
roof_to_region/
│
├── data/
│   ├── naip/                    # Aerial imagery (NAIP GeoTIFFs)
│   │   ├── austin.tif           # Input NAIP image
│   │   ├── austin_mask.tif      # Single-class building mask
│   │   └── austin_multiclass_mask.tif  # Multi-class mask
│   ├── labels/                  # Vector footprints
│   │   ├── texas_buildings.geojson
│   │   └── {city}/              # City-specific labels
│   │       ├── buildings.geojson
│   │       ├── pools.geojson
│   │       └── solar_panels.geojson
│   ├── chips/                   # Single-class training tiles
│   └── chips_multiclass/        # Multi-class training tiles
│
├── etl/                         # Data pipeline scripts
│   ├── rasterize_buildings.py   # Single-class mask
│   ├── rasterize_multiclass.py  # Multi-class mask (buildings, solar, pools)
│   ├── chip_images.py           # Single-class chips
│   └── chip_multiclass.py       # Multi-class chips
│
├── training/                    # Model training
│   ├── dataset.py               # Dataset classes (single & multi-class)
│   ├── train_unet.py            # Single-class training
│   └── train_multiclass.py      # Multi-class training
│
├── inference/                   # Prediction pipeline
│   ├── predict.py               # Single-class inference
│   ├── predict_multiclass.py    # Multi-class inference
│   ├── vectorize.py             # Single-class vectorization
│   └── vectorize_multiclass.py  # Multi-class vectorization
│
├── app/                         # Web application
│   └── app.py                   # Streamlit dashboard (multi-class)
│
├── scripts/                     # Utility scripts
│   ├── download_city_naip.py    # Download NAIP for any US city
│   ├── download_city_buildings.py  # Download buildings from OSM
│   ├── download_pools_osm.py    # Download swimming pools from OSM
│   └── download_solar_osm.py    # Download solar panels from OSM
│
├── notebooks/                   # Colab notebooks
│   ├── finetune_colab.py        # Single-class Colab training
│   └── train_multiclass_colab.py # Multi-class Colab training
│
├── models/                      # Saved model weights
│   ├── unet_buildings.pth       # Single-class model
│   └── unet_multiclass.pth      # Multi-class model
│
├── output/                      # Inference outputs
│   ├── pred_mask.npy            # Single-class prediction
│   ├── pred_multiclass.npy      # Multi-class prediction
│   ├── buildings.geojson        # Building polygons
│   ├── solar_panels.geojson     # Solar panel polygons
│   ├── swimming_pools.geojson   # Pool polygons
│   └── features_multiclass.geojson  # Combined features
│
├── verify_project.py            # Project verification script
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

---

## 🔧 Installation

### Step 1: Create Virtual Environment (Recommended)

```powershell
cd "C:\Users\admin\Desktop\map\New folder\roof_to_region"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies

```powershell
pip install --upgrade pip setuptools wheel
pip install rasterio geopandas shapely pyproj numpy matplotlib
pip install torch torchvision segmentation-models-pytorch albumentations
pip install streamlit folium streamlit-folium
pip install pystac-client planetary-computer requests
pip install awscli
```

Or install all at once:

```powershell
pip install -r requirements.txt
pip install pystac-client planetary-computer requests awscli
```

---

## 📊 Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA ACQUISITION                             │
│  ┌─────────────────┐         ┌─────────────────┐                   │
│  │   NAIP Imagery  │         │ Building Labels │                   │
│  │  (Aerial RGB)   │         │   (GeoJSON)     │                   │
│  └────────┬────────┘         └────────┬────────┘                   │
└───────────┼────────────────────────────┼────────────────────────────┘
            │                            │
            ▼                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                          ETL PIPELINE                               │
│  ┌─────────────────┐         ┌─────────────────┐                   │
│  │  Rasterize      │         │   Chip Images   │                   │
│  │  Buildings      │────────▶│   (512x512)     │                   │
│  └─────────────────┘         └────────┬────────┘                   │
└────────────────────────────────────────┼────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         TRAINING                                    │
│  ┌─────────────────┐         ┌─────────────────┐                   │
│  │  BuildingDataset│────────▶│   U-Net Model   │                   │
│  │  (PyTorch)      │         │  (ResNet34)     │                   │
│  └─────────────────┘         └────────┬────────┘                   │
└────────────────────────────────────────┼────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        INFERENCE                                    │
│  ┌─────────────────┐         ┌─────────────────┐                   │
│  │   Predict Mask  │────────▶│   Vectorize     │                   │
│  │   (Binary)      │         │   (GeoJSON)     │                   │
│  └─────────────────┘         └────────┬────────┘                   │
└────────────────────────────────────────┼────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      VISUALIZATION                                  │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              Streamlit + Folium Map                          │   │
│  │         (Interactive building footprints)                    │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Step-by-Step Execution

### PHASE 1: Data Acquisition

#### Step 1.1 — Download NAIP Aerial Imagery

Downloads a 4096×4096 tile of Austin, TX from Microsoft Planetary Computer (free, no auth required).

```powershell
cd "C:\Users\admin\Desktop\map\New folder\roof_to_region"
python scripts/download_sample_naip.py
```

**Output:** `data/naip/austin.tif` (~57 MB, 4-band RGBNIR)

#### Step 1.2 — Download Building Footprints

Downloads building polygons for Austin area from OpenStreetMap.

```powershell
python scripts/download_buildings.py
```

**Output:** `data/labels/texas_buildings.geojson` (~25 MB, ~61,000 buildings)

---

### PHASE 2: ETL Pipeline

#### Step 2.1 — Rasterize Building Polygons

Converts vector building footprints (GeoJSON) to a raster mask aligned with the NAIP image.

```powershell
python etl/rasterize_buildings.py
```

**What it does:**
1. Reads NAIP image to get dimensions, CRS, and transform
2. Loads building footprints and reprojects to match NAIP CRS
3. Filters buildings that intersect the image bounds
4. Rasterizes polygons to binary mask (0 = background, 1 = building)

**Output:** `data/naip/austin_mask.tif`

#### Step 2.2 — Create Training Chips

Tiles the large image and mask into 512×512 chips for training.

```powershell
python etl/chip_images.py
```

**What it does:**
1. Reads full NAIP image and mask
2. Slides a 512×512 window across the image
3. Skips tiles with no buildings (mask sum = 0)
4. Saves image/mask pairs as `.npy` files

**Output:** `data/chips/images/*.npy` and `data/chips/masks/*.npy` (64 chips)

---

### PHASE 3: Model Training

#### Step 3.1 — Train U-Net Model

Trains a U-Net segmentation model with ResNet34 encoder on the building chips.

```powershell
python -m training.train_unet
```

**What it does:**
1. Loads all image/mask chip pairs
2. Creates PyTorch DataLoader with batch size 4
3. Initializes U-Net with ImageNet pretrained ResNet34 encoder
4. Trains for 10 epochs with Dice Loss + Adam optimizer
5. Saves model weights

**Output:** `models/unet_buildings.pth`

**Training Details:**
- Model: U-Net (segmentation_models_pytorch)
- Encoder: ResNet34 (pretrained on ImageNet)
- Input: 3-channel RGB, 512×512
- Output: 1-channel binary mask
- Loss: Dice Loss
- Optimizer: Adam (lr=1e-4)
- Epochs: 10

---

### PHASE 4: Inference

#### Step 4.1 — Run Prediction on New Imagery

Runs the trained model on a new NAIP image (e.g., Seattle).

```powershell
python inference/predict.py
```

**What it does:**
1. Loads trained U-Net model
2. Reads input NAIP image
3. Normalizes and runs through model
4. Thresholds output at 0.5 to get binary mask

**Output:** `output/pred_mask.npy`

> **Note:** Edit `inference/predict.py` to change `IMAGE_PATH` for different input images.

#### Step 4.2 — Vectorize Predictions

Converts the raster prediction mask back to vector polygons (GeoJSON).

```powershell
python inference/vectorize.py
```

**What it does:**
1. Loads predicted mask and original image transform
2. Converts raster to vector polygons using `rasterio.features.shapes`
3. Creates GeoDataFrame with building geometries
4. Reprojects to EPSG:3857 and calculates area in m²

**Output:** `output/buildings.geojson`

---

### PHASE 5: Visualization

#### Step 5.1 — Launch Streamlit Dashboard

Displays detected buildings on an interactive Folium map.

```powershell
streamlit run app/app.py
```

**What it does:**
1. Loads `output/buildings.geojson`
2. Creates Folium map centered on the prediction area
3. Overlays building polygons with area tooltips
4. Renders in Streamlit web interface

**Access:** Open browser at `http://localhost:8501`

---

## 📋 Quick Reference — All Commands

```powershell
# Navigate to project
cd "C:\Users\admin\Desktop\map\New folder\roof_to_region"

# === DATA ACQUISITION ===
python scripts/download_sample_naip.py      # Download NAIP imagery
python scripts/download_buildings.py        # Download building labels

# === ETL PIPELINE ===
python etl/rasterize_buildings.py           # Create raster mask
python etl/chip_images.py                   # Create training chips

# === TRAINING ===
python -m training.train_unet               # Train U-Net model

# === INFERENCE ===
python inference/predict.py                 # Generate predictions
python inference/vectorize.py               # Convert to GeoJSON

# === VISUALIZATION ===
streamlit run app/app.py                    # Launch web dashboard
```

---

## 🗂️ Data Sources

| Data | Source | Format | Access |
|------|--------|--------|--------|
| NAIP Imagery | [Planetary Computer](https://planetarycomputer.microsoft.com/) | GeoTIFF (COG) | Free, no auth |
| Building Footprints | [OpenStreetMap](https://www.openstreetmap.org/) | GeoJSON | Free, Overpass API |
| Alternative Buildings | [Microsoft US Buildings](https://github.com/microsoft/USBuildingFootprints) | GeoJSON | Free |

---

## 🧠 Model Architecture

```
U-Net with ResNet34 Encoder
├── Encoder (ResNet34, pretrained ImageNet)
│   ├── Conv Block 1: 64 filters
│   ├── Conv Block 2: 64 filters  
│   ├── Conv Block 3: 128 filters
│   ├── Conv Block 4: 256 filters
│   └── Conv Block 5: 512 filters
│
├── Decoder (Transposed Convolutions)
│   ├── Up Block 1: 256 filters + skip connection
│   ├── Up Block 2: 128 filters + skip connection
│   ├── Up Block 3: 64 filters + skip connection
│   └── Up Block 4: 32 filters + skip connection
│
└── Output: 1×512×512 (sigmoid activation)
```

---

## 📈 Expected Results

| Metric | Value |
|--------|-------|
| Training chips | 64 |
| Chip size | 512×512 px |
| Training time | ~5-10 min (CPU) |
| Dice Loss (final) | ~0.2-0.4 |

---

## 🛠️ Troubleshooting

### "No module named 'rasterio'"
```powershell
pip install rasterio
```

### "No module named 'geopandas'"
```powershell
pip install geopandas
```

### "No training chips found"
The NAIP tile and building footprints don't overlap. Re-run:
```powershell
python scripts/download_sample_naip.py
python etl/rasterize_buildings.py
python etl/chip_images.py
```

### "Could not read output/buildings.geojson"
Run inference first:
```powershell
python inference/predict.py
python inference/vectorize.py
```

---

## 📝 License

This project uses publicly available data:
- **NAIP**: Public Domain
- **OpenStreetMap**: ODbL License
- **Microsoft Buildings**: ODbL License

---

## 🙏 Acknowledgments

- [USDA NAIP](https://naip-usdaonline.hub.arcgis.com/) — Aerial imagery
- [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/) — Data hosting
- [segmentation_models_pytorch](https://github.com/qubvel/segmentation_models.pytorch) — U-Net implementation
- [OpenStreetMap](https://www.openstreetmap.org/) — Building footprints
