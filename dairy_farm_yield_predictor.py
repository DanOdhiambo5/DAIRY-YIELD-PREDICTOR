import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Illustrative training data: [feed_kg_per_day, lactation_day].
# Label: 1 = above 15 litres/day, 0 = below the target.
X = np.array([
    [6.5, 30], [7.0, 45], [5.5, 20], [7.5, 60], [6.0, 25],
    [8.0, 75], [5.0, 15], [7.2, 50], [6.8, 40], [7.8, 70],
    [5.8, 22], [7.3, 55], [6.2, 28], [8.1, 80], [5.3, 18],
    [7.1, 48], [6.6, 35], [7.6, 65], [5.7, 21], [7.9, 72],
])
y = np.array([1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1])

# Keep a portion of the records unseen during training for a basic evaluation.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


def predict_cow_yield(feed_kg, lactation_day):
    """Return a predicted yield category and its model probability."""
    if feed_kg <= 0:
        raise ValueError("Feed quantity must be greater than 0 kg per day.")
    if lactation_day < 0:
        raise ValueError("Lactation day cannot be negative.")

    features = np.array([[feed_kg, lactation_day]])
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    confidence = float(probabilities[prediction])
    status = "Above 15L target" if prediction == 1 else "Below 15L target"
    return status, round(confidence * 100, 1)


def evaluate_model():
    """Print basic classification metrics using records held out from training."""
    predictions = model.predict(X_test)

    print("MODEL EVALUATION")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Below 15L", "Above 15L"],
            zero_division=0,
        )
    )
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))


if __name__ == "__main__":
    evaluate_model()

    sample_cows = [
        ("Cow 1 (Kamau farm)", 7.2, 50),
        ("Cow 2 (Wanjiku farm)", 5.5, 20),
        ("Cow 3 (Mwangi farm)", 7.8, 70),
    ]

    print("\nDAIRY FARM: ILLUSTRATIVE DAILY YIELD PREDICTIONS\n")
    for name, feed, lactation_day in sample_cows:
        status, probability = predict_cow_yield(feed, lactation_day)
        print(f"{name}")
        print(f"  Feed: {feed} kg/day | Lactation day: {lactation_day}")
        print(f"  Prediction: {status} (model probability: {probability:.1f}%)\n")
