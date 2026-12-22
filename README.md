# 🌱 SmartFarm

An AI assistant for farmers and households that brings together **classification, regression
and deep learning** in one Streamlit app:

| Module | Question it answers | ML task | Model |
|---|---|---|---|
| 🌾 Crop Advisor | *What should I grow here this season, and how much will it yield?* | Classification + regression | XGBoost on real Indian district crop statistics joined with satellite soil and climate data |
| 🌦️ Weather Forecast | *Will it rain this week? When should I spray or irrigate?* | Time-series regression + classification | Per-location multi-horizon XGBoost trained on 10 years of local weather |
| 🍃 Leaf Doctor | *What disease does my plant have, and how do I treat it?* | Image classification (38 classes) | EfficientNet-B0 transfer learning (PlantVillage) |
| 🍎 Produce Check | *Is this fruit safe to eat?* | Image classification (16 classes) | EfficientNet-B0 transfer learning with a safety-first spoilage threshold |

## Highlights
- **A dataset built from three public sources:** Government of India crop production statistics
  (246k rows, 600+ districts, 1997-2015) joined with ISRIC SoilGrids soil properties and
  NASA POWER climate normals for each district.
- **Honest evaluation:** the crop models are validated with *GroupKFold by district*, so every score
  comes from districts the model has never seen. The weather models are tested on the most recent
  year against persistence and climatology baselines.
- **Works anywhere:** type a village name and soil, climate and the forecast are fetched
  automatically from free APIs, with no API keys needed.
- **Actionable output:** fertiliser advice from Soil Health Card thresholds, disease treatment and
  prevention, and weather-based farm actions.

## Results

### 🌾 Crop Advisor: 644 districts, 79 crops, scored only on districts never seen in training (5-fold GroupKFold)
| Model | Metric | SmartFarm | Baseline |
|---|---|---|---|
| Suitability (XGBoost classifier) | ROC-AUC | **0.982** | 0.937 (national crop popularity per season) |
| | Precision@5: share of the top-5 recommended crops actually grown there | **88.2%** | 72.2% |
| Yield (XGBoost regressor) | Median absolute % error | **18.0%** | 29.3% (crop's median yield) |
| | R² (log yield) | **0.929** | 0.852 |

Sanity check on real places: Ludhiana in Rabi → wheat 97%, mustard 94%; Jaisalmer in Kharif → moth bean,
bajra; Kozhikode → arecanut, black pepper, cashew; Thanjavur in Kharif → rice.

### 🌦️ Weather forecast: example location Nashik, tested on the most recent 365 days
| Horizon | Max-temp MAE (persistence) | Min-temp MAE (persistence) | Rain Brier (climatology) | Rain ROC-AUC |
|---|---|---|---|---|
| Day +1 | **0.79 °C** (0.81) | 0.65 °C (**0.64**) | **0.074** (0.102) | 0.961 |
| Day +3 | **1.28 °C** (1.31) | 1.03 °C (**0.98**) | **0.090** (0.102) | 0.944 |
| Day +7 | **1.50 °C** (1.74) | **1.09 °C** (1.28) | **0.087** (0.102) | 0.935 |

Rain prediction beats climatology at every horizon. Max temperature beats persistence at every horizon,
by 14% at day 7. Min temperature only beats persistence from day 5 on: a model that sees only one
location's history can't know about weather systems moving in, so the app also shows the physics-based
Open-Meteo forecast for comparison.

### 🍃 Leaf Doctor: PlantVillage, 38 classes, EfficientNet-B0, 8 epochs on a GTX 1650
| Split | Accuracy | Macro F1 |
|---|---|---|
| Test (10,709 images, official split) | **99.67%** | **0.996** |

The weakest class is corn grey leaf spot (F1 0.95), which is confused with northern leaf blight, a visually similar disease.
Confusion matrix: `reports/leaf_disease_confusion_matrix.png`.

### 🍎 Produce Check: 8 fruits × fresh/rotten (16 classes), EfficientNet-B0
| Metric (472 test photos) | Value |
|---|---|
| 16-class accuracy | **99.36%** (macro F1 0.994) |
| Fruit-type identification | 100% |
| Fresh vs rotten, verdict at P(rotten) ≥ 0.3 | 99.4%: 2 rotten fruits missed, 1 false alarm |

**Safety-first decision rule:** the verdict uses the *summed* probability of all "rotten" classes, not
the top label, so a confident fruit-type guess can't hide spoilage. Thresholds were picked on the
validation set: ≥ 0.3 → "spoiled", 0.1-0.3 → "probably fresh, inspect closely" (which catches one more
rotten fruit at the cost of a soft warning on ~7% of fresh ones). Caveat: the dataset photographs the same fruits
several times, so near-duplicate images likely make these scores optimistic.

## Run it
```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python -m training.download_soil_maps      # 5 all-India soil maps from ISRIC SoilGrids (~5 MB)
python -m training.build_crop_dataset      # ~30-45 min first time (API politeness limits), cached afterwards
python -m training.train_crop_advisor
python -m training.prepare_images          # extracts and splits the image datasets
python -m training.train_vision --data data/processed/plantvillage --name leaf_disease
python -m training.train_vision --data data/processed/produce --name produce

streamlit run app/main.py
```

## Project structure
```
smartfarm/   core library (geo/soil/climate APIs, crop, weather, vision, disease knowledge base)
training/    dataset building and training scripts
app/         Streamlit UI
models/      trained models
reports/     metrics and plots
```

## Limitations
- Crop statistics end in 2015, and suitability reflects what is *commonly grown* under similar
  conditions, which includes the effect of local irrigation and markets.
- PlantVillage photos were taken in a lab on plain backgrounds, so accuracy on cluttered field
  photos is lower. Strong augmentation partly compensates.
- A photo can detect visible spoilage, but not pesticide residue, chemical ripening or bacteria.

## Data sources
Govt. of India Crop Production Statistics (data.gov.in) · ISRIC SoilGrids · NASA POWER ·
Open-Meteo · PlantVillage (Hughes & Salathé, 2015) · Fresh & Rotten Fruits dataset (Sultana et al., 2022)
