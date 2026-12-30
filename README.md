# Poverty Prediction in Peru: Block-Level Urban Poverty with Machine Learning

This project predicts the **poverty rate (%) of urban city blocks (*manzanas*) in Peru** with machine learning.
It combines 2017 census data, satellite (remote sensing) data and district-level administrative data.

It has two parts:

1. **Classical machine learning at block level**: 9 models compared with nested cross-validation, plus
   ensembles (averages and stacking).
2. **Earth embeddings (MOSAIKS)**: 4,000 satellite-image features per ~1 km cell, joined to each block and
   used in a Ridge regression (block level) and in the CNN (grid level).
3. **Deep learning on satellite imagery**: a convolutional neural network (CNN) that combines Landsat 8
   images with socioeconomic variables and the embeddings to predict poverty on 2 km grids.
4. **Maps** of observed and predicted poverty (`img/maps/`).

### Methods at a glance

| Area | Techniques used |
|---|---|
| Data engineering | Google Earth Engine extraction (Landsat 8, VIIRS, SRTM, WorldClim), spatial joins and grid aggregation with GeoPandas, raster cropping and georeferencing with Rasterio |
| Data cleaning | Outlier detection (IQR, DBSCAN, Local Outlier Factor, Isolation Forest) and imputation (mean, KNN, MissForest) |
| Classical ML | Linear models, decision trees, Random Forest, Gradient Boosting, XGBoost, LightGBM, AdaBoost; nested cross-validation; ensembles and stacking |
| Deep learning | Two-input CNN (image + tabular vector) in TensorFlow/Keras: BatchNorm, SpatialDropout, Gaussian noise, data augmentation (rotations and flips), learning-rate scheduling and early stopping |
| Interpretation | Permutation importance of the Stacking (single variables) and grouped permutation importance (socioeconomic, satellite, embeddings, image) |
| Validation | Train / validation / test splits **by district** to avoid spatial leakage; architecture selected by cross-validation by district, never with the test set |

## Motivation

Peru's national statistics institute (INEI) published the 2018 poverty map disaggregated to the
**block level only for some large urban cities**. Most urban areas of the country have no block-level
poverty estimate at all. Only 73 of the 1,096 districts with urban blocks have it.

This project trains machine learning models on the blocks that do have a poverty rate. It then uses
the best model to **predict the poverty rate of the urban blocks that don't**.

| | Blocks | Districts |
|---|---:|---:|
| Urban blocks with 2018 poverty rate (training + test) | 112,858 | 73 |
| Urban blocks without poverty rate (prediction) | 80,004 | 1,023 |

Only the more urban blocks are kept: besides the urban dummy, blocks need a population at or above the
5th percentile (32 inhabitants). This drops 7,053 blocks (3.5%).

## Predictors

| Group | Level | Variables | Source |
|---|---|---|---|
| **Census 2017** | Block | Population share by age group (15-29, 30-44, 45-64); share with higher education; share without health insurance; share whose native language is not Spanish; employment rate; share of white-collar workers; share of workers by economic sector (extractive, manufacturing & construction, services) | INEI, *Censo de Población y Vivienda 2017* |
| **Remote sensing** | Block | Night-light density (VIIRS DNB monthly, 2017 average); elevation (SRTM 90 m); annual mean temperature (WorldClim bio01) | Google Earth Engine |
| **Location** | Block | Latitude and longitude of the block centroid | Block shapefile 2017 |
| **District poverty** | District | Poverty rate 2013 | INEI |
| **Social program** | District | Dummy = 1 if the district received the *Juntos* conditional cash transfer program | MINEDU school census |
| **Municipal finances** | District | Municipal revenue and spending (infrastructure, health, education, etc.) in millions of soles per 1,000 inhabitants | INEI, RENAMU 2016 |

**Target:** `Pobreza2018`, the poverty rate (%) of the block, from INEI's *Mapa de Pobreza 2018*
(urban disaggregation).

## Pipeline

```
Procesing_data_GoogleEarth.ipynb   ->  night lights, elevation and temperature per block (Google Earth Engine)
Feature_Engineering.ipynb          ->  census shares, merges, outlier detection and imputation -> DataForML.dta
TrainingModel.ipynb                ->  nested CV, model selection, ensembles, test evaluation, predictions

# Deep learning part
ShapefileManzana.ipynb             ->  2 km x 2 km grid over the urban blocks
Landsat_download.ipynb             ->  one satellite image per grid (Google Earth Engine; now set to Sentinel-2 RGB,
                                       the results below use Landsat 8)
CNNModel_earthEmbedding.ipynb      ->  MOSAIKS embeddings merge, Ridge + embeddings (block level),
                                       image preprocessing, CNN + embeddings (2 km grids), group importance
Maps.ipynb                         ->  observed / predicted poverty maps (img/maps)
```

### 1. Feature engineering, outlier detection and imputation

For each block-level variable (census shares and night lights), the notebook tries several
**outlier-detection** methods. It sets the detected outliers to missing:

- **Interquartile range (IQR)**: values outside `[Q1 - 1.5·IQR, Q3 + 1.5·IQR]`.
- **DBSCAN**: density-based clustering; points outside any cluster are outliers.
- **Local Outlier Factor (LOF)**: points with much lower local density than their neighbors.
- **Isolation Forest**: points that are isolated with few random splits.

It fills the resulting missing values with three **imputation** methods:

- **Mean** imputation.
- **KNN imputer** (10 neighbors, on min-max scaled data).
- **MissForest** (iterative imputation with random forests).

This gives 4 × 3 = 12 candidate versions of each variable. The notebook keeps the version whose distribution
is **closest to the original**. It first prefers versions where the Kolmogorov-Smirnov test does not reject
equal distributions, then the smallest change in skewness, then the smallest change in kurtosis.
DBSCAN and LOF run on 10 random blocks of the data in parallel to handle the roughly 200,000 blocks.

### 2. Train-test split by district

The data is split **80% train / 20% test by district (UBIGEO)**, not by block. All blocks of a district
fall in the same set. This reduces the spatial correlation between the two sets, so the test measures how
well the model predicts **new districts**, which is the real use case.

- Train: 89,976 blocks in 58 districts.
- Test: 22,882 blocks in 15 districts. They are never used for training or hyperparameter tuning.

### 3. Model comparison with nested cross-validation

Nine models are compared, each inside a pipeline with median imputation. Linear models also
scale the predictors to [0, 1] (min and max of the training folds).

- **Linear:** Linear Regression, Lasso, Ridge.
- **Tree-based:** Decision Tree, Random Forest, Gradient Boosting (histogram-based), XGBoost, LightGBM, AdaBoost.

**Nested cross-validation** runs on the training set, with folds also built by district:

- **Outer loop (10 folds):** gives 10 out-of-sample R² values per model.
- **Inner loop (3 folds):** `RandomizedSearchCV` (20 combinations) tunes the hyperparameters inside each outer training fold.

The selected base model follows the **one-standard-error rule**. Among the models whose mean R² is within
one standard error of the best model, the one with the lowest R² standard deviation is chosen.

### 4. Ensembles

The best models with different learning biases (Random Forest, XGBoost and Ridge) are combined in three ways:

- **Simple average** of the three predictions.
- **Weighted average**: non-negative weights that sum to 1 and minimize the MSE of the out-of-fold predictions.
- **Stacking**: a linear meta-model with non-negative coefficients, fitted on out-of-fold predictions
  (5 folds by district).

The final model is the one with the highest mean R² in cross-validation on the training set. It is chosen
**without looking at the test set**, and then evaluated on the **full test set**.

## Results

Gradient Boosting and AdaBoost were not re-run after the 5th-percentile population filter: their results come
from the previous run. The other seven models use the filtered data.

### Nested cross-validation: all models (10 outer folds, out-of-sample)

| Model | R² mean | R² std | R² min | R² max | RMSE mean | Within 1-SE of best |
|---|---:|---:|---:|---:|---:|:---:|
| **Random Forest** | **0.590** | 0.087 | 0.432 | 0.710 | 5.62 | ✔ |
| LightGBM | 0.579 | 0.107 | 0.357 | 0.744 | 5.69 | ✔ |
| XGBoost | 0.569 | 0.105 | 0.362 | 0.710 | 5.76 | ✔ |
| Gradient Boosting | 0.535 | 0.106 | 0.336 | 0.683 | 5.99 | |
| AdaBoost | 0.533 | 0.106 | 0.285 | 0.638 | 6.00 | |
| Lasso | 0.526 | 0.111 | 0.385 | 0.757 | 5.98 | |
| Ridge | 0.525 | 0.114 | 0.323 | 0.725 | 5.98 | |
| Decision Tree | 0.487 | 0.126 | 0.256 | 0.691 | 6.25 | |
| Linear Regression | 0.370 | 0.313 | −0.438 | 0.732 | 6.71 | |

**Random Forest** has the highest mean R² and is the selected base model. With predictors scaled to
[0, 1], Lasso and Ridge reach 0.53, close to Gradient Boosting and
AdaBoost; plain Linear Regression stays unstable across districts.

![Nested cross-validation R² by model](img/nested_cv_r2_by_model.png)

*Each point is one outer fold (a set of held-out districts). Red diamond = mean.*

Test-set performance of each base model (final hyperparameters tuned on the full training set):

| Model | CV R² mean | Test R² | Test RMSE | Test MAE |
|---|---:|---:|---:|---:|
| **Random Forest** | 0.590 | **0.567** | 5.94 | 4.56 |
| LightGBM | 0.579 | 0.479 | 6.51 | 4.85 |
| XGBoost | 0.569 | 0.488 | 6.46 | 4.91 |
| Gradient Boosting | 0.535 | 0.437 | 6.77 | 5.03 |
| AdaBoost | 0.533 | 0.482 | 6.50 | 4.94 |
| Lasso | 0.526 | 0.575 | 5.88 | 4.66 |
| Ridge | 0.525 | 0.559 | 5.99 | 4.73 |
| Decision Tree | 0.487 | 0.264 | 7.75 | 5.63 |
| Linear Regression | 0.370 | 0.523 | 6.24 | 4.98 |

![Nested CV R² vs full test set R²](img/nested_cv_vs_test_r2.png)

### Ensembles

10-fold CV on train (same folds as the nested CV) and the full test set, sorted by CV R²:

| Model | Type | CV R² mean | CV R² std | Test R² | Test RMSE | Test MAE |
|---|---|---:|---:|---:|---:|---:|
| **Stacking** | Ensemble | **0.606** | 0.083 | **0.569** | **5.92** | **4.48** |
| Simple average | Ensemble | 0.589 | 0.080 | 0.563 | 5.97 | 4.55 |
| Weighted average | Ensemble | 0.584 | 0.079 | 0.568 | 5.93 | 4.53 |
| Random Forest | Base | 0.575 | 0.080 | 0.567 | 5.94 | 4.56 |
| XGBoost | Base | 0.561 | 0.086 | 0.488 | 6.46 | 4.91 |
| Ridge | Base | 0.537 | 0.096 | 0.559 | 5.99 | 4.73 |

![Base models vs ensembles](img/ensembles_cv_vs_test_r2.png)

*Box = 10 CV folds on train; orange star = R² on the full test set.*

### Final model: Stacking

Stacking is chosen by CV R², without looking at the test set. On the 15 unseen test districts (22,882 blocks)
it reaches **R² = 0.569**, RMSE 5.92 and MAE 4.48 percentage points. The weighted average is almost the same on test (0.568).

```
Poverty = −3.32 + 0.688 · RandomForest + 0.274 · XGBoost + 0.256 · Ridge
```

### Which variables matter? (permutation importance of the Stacking)

Each variable is shuffled on the test set (5 repeats) and the drop in R² of the whole Stacking is measured.

![Top 7 variables of the Stacking](img/stacking_permutation_importance_top7.png)

Higher education (−0.073 R²) and district poverty 2013 (−0.069) matter most, followed by elevation, longitude,
white-collar jobs, health insurance and temperature. The model combines the human capital of the block,
the district context and geography.

## Predictions for blocks without data

Stacking is refitted on all 112,858 labeled blocks with fixed hyperparameters. It then predicts the poverty
rate of the 80,004 urban blocks without data. The output is
`output/ModelNestedCV/Ensembles/predictions_Stacking.csv` with these columns:

| Column | Description |
|---|---|
| `IDMANZANA` | Block identifier |
| `UBIGEO` | District code |
| `Pobreza2018_pred` | Predicted poverty rate (%) |
| `dpredict` | Always 1: the value is a model prediction |

The poverty rate is a percentage, so **predictions below 0 or above 100 are set to missing**.
This affects 5,285 blocks (6.6%). All of them are slightly negative predictions (down to −5), mostly in low-poverty
districts of Lima (71%) and Arequipa (20%).

## Earth embeddings (MOSAIKS)

`CNNModel_earthEmbedding.ipynb` adds **4,000 MOSAIKS earth embeddings** (`X_0` … `X_3999`): features
computed from satellite imagery for 0.01° cells (~1.1 km) over all of Peru. The source file
(`mosaiks_peru_celdas_0.01deg.csv`, 1,090,188 cells, 44 GB) is read in chunks of 20,000 rows. Each chunk is
turned into points (`lon`, `lat`) and joined to the blocks in two ways:

| Spatial join | Rule | Blocks with embeddings |
|---|---|---:|
| Strict | cell center inside the block polygon | 1,336 (0.7%) |
| **Cell (used)** | block centroid inside the 0.01° cell square | **191,857 (99.5%)** |

A block is much smaller than a cell, so the strict join almost never matches. The cell join is used: each
block gets the embedding of the cell that contains it (7,336 distinct cells). The cells and links are cached in
`data/temporal_data/Mosaik/*.parquet`, so the 44 GB file is read only once.

### Ridge with embeddings at block level

A Ridge regression with the same 30 predictors as `TrainingModel.ipynb` **plus the 4,000 embeddings**
(4,030 predictors), same 80/20 split by district (same 15 test districts as the Stacking). The penalty is chosen
by cross-validation (5 folds by district) over a few values (0.1 to 100,000), with predictors scaled to [0, 1].

| Model (block level, same test blocks) | CV R² (mean ± std) | Test R² | Test RMSE |
|---|---:|---:|---:|
| Ridge (30 variables) | 0.520 ± 0.051 | 0.564 | 5.96 |
| Ridge + embeddings | 0.522 ± 0.106 | 0.560 | 5.99 |

The embeddings **do not improve the test R²** at block level: the census already carries the signal, and an
embedding of ~1 km is the same for all the blocks of its cell. They do not make the linear model more stable
across districts either (CV std 0.11 with embeddings, 0.05 without).

![Ridge + embeddings: importance by group of variables](img/ridge_embeddings_group_importance.png)

*Grouped permutation importance on the test set: all the columns of a group are shuffled together.*

## Deep learning: CNN on satellite imagery + embeddings

The second part asks whether **satellite images** add information to the socioeconomic variables. A
two-input CNN looks at a Landsat 8 image of each area and, at the same time, reads a vector of variables.

### Unit of analysis: 2 km grids

Blocks are too small for a 30 m image, so the CNN works on a **2 km × 2 km grid** over the urban areas.
Each block is assigned to the grid that contains its centroid. Variables are **averaged** per grid, except the
earth embeddings, which take the **maximum** over the cells of the grid.

- Grids with the 2018 poverty rate: **942** in 121 districts (train / validation / test).
- Grids without poverty rate: **3,269**, predicted at the end.

### Inputs

| Input | Content | Preprocessing |
|---|---|---|
| **Image** | Landsat 8 C2 L2 surface reflectance, 4 bands (blue, green, red, NIR), cloud-masked median of March–June 2018, 30 m | Centered crop to **67 × 67 pixels** (2.01 km), pixels outside the grid set to 0, each band scaled to [0, 1] with the min/max of train |
| **Vector** (4,032 variables) | 32 socioeconomic variables (census shares, night lights, elevation, temperature, poverty 2013, *Juntos*, centroid, average of neighboring grids within 5 km) + **4,000 earth embeddings (max per grid)** | Clipped to the train range, median imputation, scaling to [0, 1] with the min/max of train |

The 12 municipal-finance variables are excluded: in small districts they take extreme per-capita values.

### Split, architecture and training

- **Split 60 / 20 / 20 by district**: 512 / 182 / 248 grids (72 / 24 / 25 districts).
- **CNN**: Conv 16 → 32 → 64 filters (BatchNorm, MaxPool, SpatialDropout 0.2), GlobalAveragePooling; the
  vector goes through Gaussian noise (0.1) and is concatenated; Dense 16 → Dense 32 (Dropout 0.5, L2 1e-3);
  one linear output. 90 thousand parameters (most of them in the first dense layer, because of the embeddings).
- **Training**: Adam (lr 0.001), MSE, rotations and flips, ReduceLROnPlateau, early stopping (25 epochs).
- **Final prediction = 0.5 × CNN + 0.5 × Ridge** (RidgeCV on the same vector, trained on train only).

### Results (test = 25 unseen districts)

| R² | Train | Validation | Test |
|---|---:|---:|---:|
| **Final (CNN + Ridge)** | 0.695 | 0.573 | **0.481** |
| CNN alone | 0.287 | 0.206 | 0.046 |
| Ridge, grid level (32 variables + embeddings) | 0.850 | 0.689 | 0.633 |
| Ridge, grid level (32 variables, no embeddings) | 0.783 | 0.699 | **0.709** |

With 512 training grids and 4,032 inputs (p ≫ n), **the embeddings overfit at grid level**: the grid Ridge
reaches 0.85 in train but drops from 0.71 to 0.63 in test, and the final model falls from 0.64 (previous
version, without embeddings) to 0.48. The grid-level Ridge is a different model from the block-level Ridge
above (n ≈ 90,000), where the embeddings do no harm.

![Importance by group of variables, CNN + Ridge](img/cnn_group_importance.png)

*The image is shuffled across grids; the other groups are shuffled column-block by column-block.
Shuffling the Landsat image lowers R² by 0.077, but the CNN alone reaches only 0.05 in test: the image does not
improve the prediction.*

![CNN learning curves](img/cnn_learning_curves.png)

![Observed vs predicted poverty on the test set](img/cnn_observed_vs_predicted_test.png)

![Distribution of the errors and R² by number of blocks](img/cnn_test_errors.png)

Outputs in `output/CNN_Landsat_grid2km_embeddings/`: predictions per grid (`.csv` and `.gpkg`, 3,269 grids,
mean 21.6%), metrics and figures.

## Maps

`Maps.ipynb` draws four maps with the same color scale (YlOrRd, 0–45%) and saves them in `img/maps/`:

| File | Content |
|---|---|
| `map1_cnn_prediction_grids.png` | CNN + Ridge predictions for the 3,269 grids without INEI data |
| `map2_observed_blocks.png` | Observed poverty per block (INEI) over the 2017 district boundaries, with a Lima inset |
| `map3_predicted_best_model.png` | Predictions only, winner model: Ridge at 2 km grid level without embeddings |
| `map4_observed_and_predicted.png` | Observed and predicted together over the district boundaries |

**Winner model: Ridge at 2 km grid level without embeddings** (`CNNModel_earthEmbedding.ipynb`, Section XII):
the 32 grid variables, no image, no embeddings. R² 0.783 in train, 0.699 in validation and **0.709 in test**
(25 unseen districts), RMSE 4.50 pp; the Stacking reaches 0.837 in train and 0.569 in test at block level
(different unit). Maps 3 and 4 use its predictions for the 3,269 grids without data
(`output/Ridge2km_winner/predictions_grid2km_ridge.csv`); predictions below 0 are set to 0 (14 grids) and
above 100 to 100 (none).

![Ridge 2 km: observed vs predicted on test](img/ridge2km_observed_vs_predicted_test.png)

![Observed and predicted poverty](img/maps/map4_observed_and_predicted.png)

### Limitations and next steps

- **Reduce the embeddings before using them** with few observations: PCA fitted on train (20–50
  components), or the mean instead of the max per grid.
- **Landsat resolution (30 m) is coarse for cities**: a house is smaller than a pixel.
- **The target varies little within a district**: INEI estimates poverty for groups of blocks.
- **Small test sets** (15 districts for blocks, 25 for grids): read single test numbers with a margin.

## Repository structure

```
├── notebook/
│   ├── Procesing_data_GoogleEarth.ipynb   # Night lights, elevation, temperature per block (GEE)
│   ├── Night_light_quarters_VIRRS.ipynb   # Earlier night-light extraction (grids / districts)
│   ├── Feature_Engineering.ipynb          # Census features, merges, outliers, imputation
│   ├── TrainingModel.ipynb                # Nested CV, ensembles, evaluation, predictions
│   ├── ShapefileManzana.ipynb             # 2 km grid over the urban blocks
│   ├── Landsat_download.ipynb             # Satellite image per grid (GEE)
│   ├── CNNModel_earthEmbedding.ipynb      # Embeddings merge, Ridge + embeddings, CNN + embeddings
│   └── Maps.ipynb                         # Maps of observed and predicted poverty
├── scr/
│   └── utils.py                           # Helper functions (GEE, outliers, imputation, training, ensembles, plots)
├── img/                                   # Figures used in this README; img/maps: the four maps
├── output/ModelNestedCV/                  # Classical ML results: tables, figures, Excel report
├── output/RidgeEmbeddings/                # Ridge + embeddings (block level): metrics, importance, predictions
├── output/CNN_Landsat_grid2km_embeddings/ # CNN results: figures, metrics and predictions per grid
├── Docs/                                  # Presentation (pptx) and technical report (docx)
├── requirements.txt
└── LICENSE
```

## How to reproduce

**1. Environment** (Python 3.13; all package versions are pinned in `requirements.txt`):

```bash
git clone https://github.com/Robertopucp/PovertyPredictionPeru.git
cd PovertyPredictionPeru
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Google Earth Engine** (needed only to download the satellite data). Create a free account at
[earthengine.google.com](https://earthengine.google.com), then authenticate once:

```bash
earthengine authenticate
```

The package is `earthengine-api`. Do **not** install the unrelated PyPI package called `ee`: it fails on
Windows with `No module named '_curses'`.

**3. Data.** The data is **not included** because of its size. Place the INEI files (Census 2017,
*Mapa de Pobreza 2018*, poverty 2013, RENAMU 2016), the MINEDU school census and the 2017 block shapefile
(`MANZANA.shp`) under `data/raw_data/`. The MOSAIKS embeddings (`mosaiks_peru_celdas_0.01deg.csv`, 44 GB) are
downloaded from Redivis (`redivis` package; requires a Redivis account).

**4. Run the notebooks** (from the `notebook/` folder, in this order):

| Step | Notebook | Creates |
|---|---|---|
| 1 | `Procesing_data_GoogleEarth.ipynb` | Night lights, elevation and temperature per block |
| 2 | `Feature_Engineering.ipynb` | `data/temporal_data/DataForML.dta` |
| 3 | `TrainingModel.ipynb` | Classical ML results in `output/ModelNestedCV/` |
| 4 | `ShapefileManzana.ipynb` | 2 km grid: `data/temporal_data/shapefile/DatasetGrids2km.shp` |
| 5 | `Landsat_download.ipynb` | One image per grid in `data/raw_data/` (about 3–4 hours) |
| 6 | `CNNModel_earthEmbedding.ipynb` | Embedding cache, Ridge results in `output/RidgeEmbeddings/`, CNN results in `output/CNN_Landsat_grid2km_embeddings/` |
| 7 | `Maps.ipynb` | Maps in `img/maps/` (needs steps 3 and 6) |

Notes:

- Steps 3 and 6 are independent: the CNN only needs steps 2, 4 and 5. The comparison cell with the Stacking
  in step 6 reads the test predictions written by step 3.
- The first run of step 6 reads the 44 GB embeddings file once (about 30 minutes) and caches the cells used.
- `TrainingModel.ipynb` saves checkpoints after each model and fold, and `Landsat_download.ipynb` skips the
  grids already downloaded. If a run stops, running the notebook again continues where it stopped.
- The CNN runs on CPU (TensorFlow does not use the GPU on native Windows); training takes a few minutes.
  Results can change slightly between runs (about ±0.02 in R²).

## License

Apache License 2.0. See [LICENSE](LICENSE).
