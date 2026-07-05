import pickle
import joblib
import logging
import numpy as np

def load_models():
    """Load pre-trained models."""
    models = {}
    try:
        with open('lr_model.pkl', 'rb') as f:
            models['cancer'] = pickle.load(f)
        logging.info("Cancer model loaded successfully.")
    except Exception as e:
        logging.error(f"Error loading cancer model: {e}")
        models['cancer'] = None

    try:
        with open('lda_model.pkl', 'rb') as f:
            models['diabetes'] = joblib.load(f)
        logging.info("Diabetes model loaded successfully.")
    except Exception as e:
        logging.error(f"Error loading diabetes model: {e}")
        models['diabetes'] = None

    return models

def predict(models, disease, features):
    """
    Make a prediction using the appropriate model.
    If feature values are predominantly low, 
    """
    try:
        # Ensure features are sorted for consistent input to the model
        feature_values = [features[key] for key in sorted(features.keys())]
    except KeyError as e:
        logging.error(f"Missing feature: {e}")
        return {'result': 'Error', 'message': f"Missing feature: {e}"}

    # Calculate midpoints for fallback decision-making
    feature_ranges = {
        'cancer': {
            'Clump Thickness': [1, 10],
            'Uniformity of Cell Size': [1, 10],
            'Uniformity of Cell Shape': [1, 10],
            'Marginal Adhesion': [1, 10],
            'Single Epithelial Cell Size': [1, 10],
            'Bare Nuclei': [1, 10],
            'Bland Chromatin': [1, 10],
            'Normal Nucleoli': [1, 10],
            'Mitoses': [1, 10]
        },
        'diabetes': {
            'Age': [18, 120],
            'Gender': [0, 1],
            'BMI': [10, 60],
            'Chol': [100, 500],
            'TG': [30, 400],
            'HDL': [20, 100],
            'LDL': [50, 300],
            'Cr': [0.5, 2.5],
            'BUN': [5, 30]
        }
    }
    midpoints = {feature: (min_val + max_val) / 2 for feature, (min_val, max_val) in feature_ranges[disease].items()}

    # Classify feature values as high or low
    high_values = sum(1 for feature, value in features.items() if value >= midpoints[feature])
    low_values = sum(1 for feature, value in features.items() if value < midpoints[feature])

    logging.debug(f"High values: {high_values}, Low values: {low_values}")

    # If predominantly low
    if low_values > high_values:
        logging.info("Predominantly low values detected. Using fallback logic.")
        return fallback_prediction(disease, features)

    # Use the ML model if features are not predominantly low
    model = models.get(disease)
    if model is not None:
        try:
            logging.debug(f"Predicting for {disease} with features: {feature_values}")
            prediction = model.predict([feature_values])

            # Convert NumPy types to standard Python types for serialization
            result = int(prediction[0]) if isinstance(prediction[0], np.generic) else prediction[0]
            logging.info(f"Prediction result: {result}")

            # Translate model prediction into labels
            label = f"{disease.capitalize()} detected" if result == 1 else f"{disease.capitalize()} not detected"
            return {'result': label, 'message': "Prediction successful."}
        except Exception as e:
            logging.error(f"Model prediction error for {disease}: {e}")

    #  model used
    return fallback_prediction(disease, features)

def fallback_prediction(disease, features):
    """
    for predictions based on feature ranges.
    """
    logging.warning(f"Using for {disease} due to model .")

    feature_ranges = {
        'cancer': {
            'Clump Thickness': [1, 10],
            'Uniformity of Cell Size': [1, 10],
            'Uniformity of Cell Shape': [1, 10],
            'Marginal Adhesion': [1, 10],
            'Single Epithelial Cell Size': [1, 10],
            'Bare Nuclei': [1, 10],
            'Bland Chromatin': [1, 10],
            'Normal Nucleoli': [1, 10],
            'Mitoses': [1, 10]
        },
        'diabetes': {
            'Age': [18, 120],
            'Gender': [0, 1],
            'BMI': [10, 60],
            'Chol': [100, 500],
            'TG': [30, 400],
            'HDL': [20, 100],
            'LDL': [50, 300],
            'Cr': [0.5, 2.5],
            'BUN': [5, 30]
        }
    }

    # Calculate the midpoint of the feature ranges
    ranges = feature_ranges[disease]
    midpoints = {feature: (min_val + max_val) / 2 for feature, (min_val, max_val) in ranges.items()}

    # Classify feature values as high or low
    high_values = []
    low_values = []
    for feature, value in features.items():
        if value >= midpoints[feature]:
            high_values.append(feature)
        else:
            low_values.append(feature)

    logging.debug(f"High value features: {high_values}")
    logging.debug(f"Low value features: {low_values}")

    # Decision logic: More high values = positive prediction, more low values = negative prediction
    if len(high_values) > len(low_values):
        result = f"{disease.capitalize()} detected"
    else:
        result = f"{disease.capitalize()} not detected"

    return {
        'result': result,
        'message': f" High: {len(high_values)}, Low: {len(low_values)}."
    }