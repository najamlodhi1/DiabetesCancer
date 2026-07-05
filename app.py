from flask import Flask, request, jsonify, send_from_directory
from models import load_models, predict
from validation import validate_features
import logging

# Initialize Flask app
app = Flask(__name__, static_folder='static', static_url_path='')

# Set up logging
logging.basicConfig(level=logging.DEBUG)

# Load models
models = load_models()

@app.route('/')
def home():
    """Serve the chatbot page."""
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/predict', methods=['POST'])
def predict_route():
    """
    Handle prediction requests.
    """
    try:
        data = request.get_json()
        logging.debug(f"Request data received: {data}")

        if not data or 'disease' not in data or 'features' not in data:
            return jsonify({'result': 'Error', 'message': 'Missing disease or features data'})

        disease = data['disease']
        features = data['features']

        # Validate features
        valid, message = validate_features(features, disease)
        if not valid:
            return jsonify({'result': 'Error', 'message': message})

        # Predict using the appropriate model or fallback
        prediction = predict(models, disease, features)
        return jsonify(prediction)

    except Exception as e:
        logging.error(f"Unexpected error in /predict route: {e}")
        return jsonify({'result': 'Error', 'message': 'An error occurred while processing the request.'})

if __name__ == '__main__':
    app.run(debug=True)
