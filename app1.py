from flask import Flask, request, jsonify
import pickle
import joblib
import logging

# Initialize Flask app
app = Flask(__name__)

# Set up logging
logging.basicConfig(level=logging.DEBUG)

# Load pre-trained models for cancer and diabetes prediction
try:
    with open('lr_model.pkl', 'rb') as f:
        cancer_model = pickle.load(f)
    logging.info("Cancer model loaded successfully.")
except Exception as e:
    logging.error(f"Error loading cancer model: {e}")
    cancer_model = None

try:
    with open('lda_model.pkl', 'rb') as f:
        diabetes_model = joblib.load(f)
    logging.info("Diabetes model loaded successfully.")
except Exception as e:
    logging.error(f"Error loading diabetes model: {e}")
    diabetes_model = None

# Define feature ranges for validation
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

def validate_features(features, disease):
    """Validates feature values based on defined ranges."""
    for feature, value in features.items():
        if feature not in feature_ranges[disease]:
            return False, f"{feature} is not a valid feature for {disease}."
        min_val, max_val = feature_ranges[disease][feature]
        if not (min_val <= value <= max_val):
            return False, f"{feature} must be between {min_val} and {max_val}"
    return True, ""

def predict(disease, features):
    """Make a prediction using the appropriate model."""
    # Ensure input features are valid
    valid, message = validate_features(features, disease)
    if not valid:
        return {'result': 'Error', 'message': message}

    # Select the appropriate model
    model = cancer_model if disease == 'cancer' else diabetes_model

    # Handle case when model is not loaded
    if model is None:
        return {'result': 'Error', 'message': f"Model for {disease} not loaded properly."}

    # Make the prediction
    try:
        prediction = model.predict([list(features.values())])
        return {'result': prediction[0], 'message': "Prediction successful."}
    except Exception as e:
        logging.error(f"Error making prediction: {e}")
        return {'result': 'Error', 'message': 'Error making prediction'}

@app.route('/predict', methods=['POST'])
def predict_route():
    """Route for prediction requests."""
    try:
        # Get JSON data from the request
        data = request.get_json()

        # Check if data is valid
        if not data or 'disease' not in data or 'features' not in data:
            return jsonify({'result': 'Error', 'message': 'Missing disease or features data'})

        disease = data['disease']
        features = data['features']

        # Make prediction
        prediction = predict(disease, features)

        return jsonify(prediction)

    except Exception as e:
        logging.error(f"Error in predict_route: {e}")
        return jsonify({'result': 'Error', 'message': 'An error occurred while processing the request.'})

if __name__ == '__main__':
    app.run(debug=True)
