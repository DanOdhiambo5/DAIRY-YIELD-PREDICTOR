# Dairy Yield Predictor

A small scikit-learn classification exercise that predicts whether an illustrative cow record is above or below a 15-litre daily-yield target using daily feed quantity and lactation day.

## Features

- Trains a Random Forest classifier.
- Splits the sample records into training and testing sets.
- Uses stratified splitting to preserve the approximate class balance in each set.
- Reports accuracy, precision, recall, F1-score and a confusion matrix.
- Validates feed quantity and lactation-day inputs.
- Predicts a yield category and displays the model probability for sample cows.

## Requirements

- Python 3.9+
- NumPy
- scikit-learn

## Run

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python dairy_farm_yield_predictor.py
```

## Inputs and output

- Input features: feed in kg/day and lactation day.
- Output class: above or below the illustrative 15 L/day target.
- The evaluation section reports classification metrics on records not used to train the model.
- The script then prints predictions for three sample cow records.

## Limitations

The dataset contains only 20 hand-written illustrative rows. The test set therefore contains only five records, so its metrics can change significantly with a different sample and should not be treated as a reliable estimate of real-world performance. The model predicts a category, not an exact milk yield. Its probabilities are not guarantees of accuracy.

This is a learning project, not a validated dairy-production model. Do not use it to make feeding, veterinary or farm-management decisions. A real application would need a much larger, representative dataset with measured milk yields and additional relevant farm and animal features.
