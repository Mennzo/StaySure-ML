# StaySure: Hotel Booking Cancellation Predictor

StaySure estimates the probability that a hotel booking will be canceled. The Streamlit demo turns the model's prediction into a risk estimate and shows illustrative deposit suggestions.

- **Live app:** [Open StaySure on Streamlit](https://staysure-ml.streamlit.app/)
- **Exploratory analysis:** [View the EDA notebook](Hotel_Cancellation_Analysis.ipynb)
- **Saved evaluation:** [results.json](results.json)

## Data and workflow

The project uses the public [Hotel Booking Demand dataset](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11): 119,390 bookings with a 37.04% cancellation rate. The target is `is_canceled`.

The [training script](train.py) sets aside a stratified test split before model selection. It fits imputation, scaling and encoding inside each pipeline, then compares three models with a majority-class baseline. It selects by validation ROC-AUC, tunes on the training data with three-fold stratified cross-validation, and evaluates the tuned model on the held-out test split.

## Measured results

### Validation comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority-class baseline | 0.6296 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.7906 | 0.7135 | 0.7264 | 0.7199 | 0.8548 |
| Random Forest | 0.8361 | 0.8017 | 0.7407 | 0.7700 | 0.9039 |
| Histogram gradient boosting | 0.8371 | 0.8552 | 0.6744 | 0.7541 | 0.9043 |

### Held-out test

Tuned histogram gradient boosting achieved **83.37% accuracy** and **0.9029 ROC-AUC** on 23,878 bookings. For the cancellation class, precision was 85.23%, recall was 66.66%, and F1 was 0.7481.

## Run locally

From the repository root:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app uses the committed `model.joblib` and `results.json`; training is not required to open it. To regenerate both files, run `python train.py`. The training script downloads the public CSV if it is missing locally. To rerun the notebook, install Jupyter and open it from the repository root.

## Limitations

The dataset is historical and may not reflect other hotels or current booking patterns. Deposit type can be associated with cancellations without causing them. The demo's deposit suggestions are illustrative and would need prospective validation, calibration and a cost-based threshold before operational use.
