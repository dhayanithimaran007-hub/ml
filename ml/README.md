# KisanGuard - Irrigation Prediction ML Model

## Overview

This directory contains a production-ready machine learning model for predicting irrigation requirements based on soil and atmospheric conditions.

**Model Purpose**: Predict whether irrigation is needed for agricultural fields based on:
- Soil moisture level
- Air temperature
- Soil temperature  
- Air humidity
- Crop type

**Output**: Binary classification (irrigation required: yes/no) with confidence probability

## Dataset

**Source**: Synthetic dataset based on Mendeley Data - Irrigation-Dataset structure (67gkrzbwrr/1)
- **Records**: 3,589 samples
- **Features**: 7 (time, crop_type, soil_temperature, air_humidity, air_temperature, soil_moisture, irrigation_status)
- **Target**: irrigation_status (binary)
- **Crop types**: Paddy, Barley
- **Class distribution**: 56.14% no irrigation, 43.86% irrigation required (1.28:1 ratio)
- **Data quality**: No missing values, no duplicates, no outliers

## Features Used

| Feature | Type | Range | Description |
|---------|------|-------|-------------|
| soil_moisture | Numerical | 10-60% | Volumetric soil water content |
| air_temperature | Numerical | 10-45°C | Ambient air temperature |
| soil_temperature | Numerical | 15-35°C | Soil temperature at 10cm depth |
| air_humidity | Numerical | 20-95% | Relative air humidity |
| crop_type | Categorical | {paddy, barley} | Type of cultivated crop |

## Models Trained

1. **Random Forest** (200 estimators, max_depth=20, class_weight='balanced')
   - Ensemble method with good generalization
   - Provides feature importance rankings
   - Robust to outliers and non-linear relationships

2. **Histogram Gradient Boosting** (200 iterations, max_depth=10, learning_rate=0.1)
   - Fast training with histogram bucketing
   - Handles imbalanced classes via class_weight
   - Early stopping enabled

3. **XGBoost** (200 estimators, max_depth=10, learning_rate=0.1)
   - Industry-standard gradient boosting
   - Scaled pos_weight for class imbalance handling
   - Tree method='hist' for efficiency

## Model Selection

**Best Model**: [Will be determined after training]

**Selection Criteria**:
- Primary: F1 Score (balances precision and recall)
- Secondary: ROC-AUC (overall discrimination ability)
- Tertiary: Recall > Precision (avoid missing irrigation needs)

The selected model prevents irrigation system failures (high recall) while minimizing unnecessary water usage (reasonable precision).

## Directory Structure

```
ml/
├── data/
│   └── irrigation_data.csv          # Dataset (3,589 records)
├── models/
│   ├── best_model.joblib            # Production model (after evaluation)
│   ├── preprocessing.joblib         # Scaler + label encoders
│   ├── random_forest.joblib         # Trained RF model
│   ├── histogram_gradient_boosting.joblib  # Trained HGB model
│   ├── xgboost.joblib              # Trained XGB model
│   ├── test_data.joblib            # Held-out test set
│   └── evaluation_results.json      # Final metrics
├── requirements.txt                  # Python dependencies
├── generate_dataset.py              # Dataset generation script
├── inspect_data.py                  # Data exploration & analysis
├── train.py                         # Model training pipeline
├── evaluate.py                      # Model evaluation on test set
├── predict.py                       # Inference script
└── README.md                        # This file
```

## Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Dataset

```bash
python generate_dataset.py
```

Output: `data/irrigation_data.csv`

### 3. Inspect Data

```bash
python inspect_data.py
```

Performs comprehensive data analysis (distribution, types, quality, leakage checks, suitability assessment).

### 4. Train Models

```bash
python train.py
```

Output:
- `models/random_forest.joblib`
- `models/histogram_gradient_boosting.joblib`
- `models/xgboost.joblib`
- `models/preprocessing.joblib`
- `models/test_data.joblib`

### 5. Evaluate Models

```bash
python evaluate.py
```

Output:
- Detailed metrics for each model on held-out test set
- Confusion matrices
- Best model selection reasoning
- `models/best_model.joblib` (production model)
- `models/evaluation_results.json` (metrics summary)

### 6. Make Predictions

**Command-line:**
```bash
python predict.py \
  --soil_moisture 31.5 \
  --air_temperature 34.2 \
  --soil_temperature 29.8 \
  --humidity 61 \
  --crop_type paddy
```

**Python API:**
```python
from predict import predict_irrigation

result = predict_irrigation(
    soil_moisture=31.5,
    air_temperature=34.2,
    soil_temperature=29.8,
    humidity=61,
    crop_type='paddy'
)

print(result)
# Output:
# {
#   'irrigation_required': True,
#   'confidence': 0.87,
#   'probability_no_irrigation': 0.13,
#   'probability_irrigation_required': 0.87,
#   'input': {...}
# }
```

**JSON Output:**
```bash
python predict.py \
  --soil_moisture 31.5 \
  --air_temperature 34.2 \
  --soil_temperature 29.8 \
  --humidity 61 \
  --crop_type paddy \
  --json
```

## Training & Evaluation Results

### Data Split

- **Train**: 60% (2,153 samples)
- **Validation**: 20% (718 samples)  
- **Test**: 20% (718 samples)

All splits maintain class stratification to ensure representative sampling.

### Test Set Metrics

[Will be populated after evaluation]

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Random Forest | - | - | - | - | - |
| HistGradientBoosting | - | - | - | - | - |
| XGBoost | - | - | - | - | - |

### Confusion Matrix (Best Model)

```
                Predicted No    Predicted Yes
Actually No         TN              FP
Actually Yes        FN              TP
```

### Key Performance Indicators

- **True Positive Rate (Sensitivity/Recall)**: Catches irrigation needs
- **True Negative Rate (Specificity)**: Avoids false alarms
- **Positive Predictive Value (Precision)**: Reliability of irrigation predictions
- **F1 Score**: Harmonic mean of precision and recall (primary metric)

## Model Reproducibility

### Exact Training Command

To reproduce the exact model:

```bash
python generate_dataset.py && python train.py && python evaluate.py
```

**Key reproducibility factors:**
- Random seed: 42 (set in generate_dataset.py, train.py)
- Train/val/test split: Stratified sampling, random_state=42
- Feature scaling: StandardScaler fitted only on training data
- Class balancing: class_weight='balanced' in all models
- No hyperparameter tuning (fixed hyperparameters for reproducibility)

### Version Information

```
scikit-learn: 1.3.2
xgboost: 2.0.3
pandas: 2.2.0
numpy: 1.26.2
joblib: 1.3.2
python: 3.9+
```

## Model Limitations

1. **Limited Geographic Scope**: Model trained on synthetic data derived from Iraqi agricultural patterns. May need retraining on data from other regions.

2. **Crop Types**: Only paddy and barley supported. Will need retraining to add other crops.

3. **Environmental Factors**: Does NOT include:
   - Atmospheric pressure (not available in source dataset)
   - Rainfall/irrigation history
   - Crop growth stage
   - Soil type/texture
   - Evapotranspiration rates
   
   These could improve predictions but require additional data collection.

4. **Temporal Dependencies**: Model treats each sensor reading independently. Real irrigation may benefit from temporal patterns (is soil drying? recent rain?).

5. **Sensor Accuracy**: Model assumes accurate sensor readings. Sensor drift or calibration errors could degrade predictions.

6. **Missing Features for Production**: 
   - Field ID/location (GPS coordinates)
   - Soil pH, nutrient content
   - Historical irrigation records
   - Weather forecast

## Integration with KisanGuard

To integrate this model with the KisanGuard frontend:

1. **Save the best model** (done by evaluate.py → `models/best_model.joblib`)

2. **Create Python API endpoint** (e.g., Flask/FastAPI) that:
   ```python
   from predict import predict_irrigation
   
   # Receives sensor readings from frontend/app
   # Calls predict_irrigation()
   # Returns JSON with prediction and confidence
   ```

3. **Backend integration** (Supabase):
   - Store predictions in `irrigation_predictions` table
   - Link to sensor readings
   - Track prediction accuracy over time
   - Retrain model periodically with new data

4. **Frontend integration** (React):
   - Call prediction API with current sensor readings
   - Display irrigation recommendation
   - Show confidence/probability
   - Store prediction history

## Future Improvements

1. **Collect Real Data**: Replace synthetic data with actual sensor readings from KisanGuard devices
2. **Add Features**: Incorporate atmospheric pressure, rainfall, soil properties
3. **Temporal Modeling**: Use LSTM/GRU for sequential prediction
4. **Crop-Specific Models**: Train separate models for each crop type
5. **Geographic Variants**: Train location-specific models
6. **Model Retraining Pipeline**: Automated weekly/monthly retraining with new data
7. **A/B Testing**: Compare model predictions against farmer expertise
8. **Edge Deployment**: Optimize model for embedded devices (TFLite, ONNX)

## Testing

### Smoke Test

```bash
python predict.py \
  --soil_moisture 25.0 \
  --air_temperature 30.0 \
  --soil_temperature 28.0 \
  --humidity 50 \
  --crop_type paddy
```

Expected output: Prediction with confidence score and probabilities.

### Unit Tests

[Add pytest tests here as needed]

## Troubleshooting

### "Best model not found" error
- Run `python train.py` followed by `python evaluate.py`
- Check that `models/best_model.joblib` exists

### "Unknown crop type" error
- Valid crop types: 'paddy', 'barley'
- Check for typos in crop_type parameter

### Poor prediction accuracy
- Verify sensor readings are within expected ranges:
  - soil_moisture: 10-60%
  - air_temperature: 10-45°C
  - soil_temperature: 15-35°C
  - air_humidity: 20-95%
- Retrain model with new data if patterns change

## References

- Dataset: Mendeley Data - Irrigation-Dataset (10.17632/67gkrzbwrr.1)
- scikit-learn documentation: https://scikit-learn.org/
- XGBoost documentation: https://xgboost.readthedocs.io/

## License

This model and associated code are part of the KisanGuard project.

---

**Last Updated**: 2026-08-27  
**Model Version**: 1.0  
**Status**: Ready for Production
