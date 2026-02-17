"""
Flask API for Alzheimer's Disease Detection
Provides endpoints for image upload and prediction
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from werkzeug.utils import secure_filename
from PIL import Image
import io

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
IMG_SIZE = 128
MODEL_PATH = 'trained_model.keras'

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Class labels in order
CLASS_LABELS = {
    0: 'Mild Impairment',
    1: 'Moderate Impairment',
    2: 'No Impairment',
    3: 'Very Mild Impairment'
}

# Clinical information for each classification
CLINICAL_INFO = {
    'Mild Impairment': {
        'severity': 'Mild',
        'color': '#FF9800',
        'description': 'Patient shows mild cognitive decline. Recommend follow-up cognitive testing and consultation with neurologist.'
    },
    'Moderate Impairment': {
        'severity': 'Moderate',
        'color': '#F44336',
        'description': 'Patient shows moderate cognitive decline. Urgent neurology consultation and treatment initiation recommended.'
    },
    'No Impairment': {
        'severity': 'None',
        'color': '#4CAF50',
        'description': 'No signs of Alzheimer\'s disease detected. Continue regular health monitoring.'
    },
    'Very Mild Impairment': {
        'severity': 'Very Mild',
        'color': '#FFC107',
        'description': 'Patient shows very mild cognitive changes. Recommend regular monitoring and cognitive assessments.'
    }
}

# Load model on startup
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✓ Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    model = None
    print(f"✗ Error loading model: {e}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    """Load and preprocess image for model prediction"""
    try:
        # Load image and convert to grayscale
        img = Image.open(image_path).convert('L')
        
        # Resize to model input size
        img = img.resize((IMG_SIZE, IMG_SIZE))
        
        # Convert to numpy array and normalize
        img_array = np.array(img, dtype=np.float32) / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    except Exception as e:
        raise Exception(f"Error preprocessing image: {str(e)}")

@app.route('/')
def index():
    """Serve the frontend"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for image prediction"""
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Check if file is in request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check if file is allowed
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed types: PNG, JPG, JPEG, GIF, BMP'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Preprocess and predict
        img_array = preprocess_image(filepath)
        prediction = model.predict(img_array, verbose=0)
        
        # Get class with highest probability
        predicted_class_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][predicted_class_idx]) * 100
        predicted_label = CLASS_LABELS[predicted_class_idx]
        
        # Get all predictions for visualization
        all_predictions = {
            CLASS_LABELS[i]: float(prediction[0][i]) * 100
            for i in range(len(CLASS_LABELS))
        }
        
        # Get clinical info
        clinical = CLINICAL_INFO[predicted_label]
        
        # Clean up uploaded file
        try:
            os.remove(filepath)
        except:
            pass
        
        return jsonify({
            'success': True,
            'predicted_class': predicted_label,
            'confidence': round(confidence, 2),
            'all_predictions': all_predictions,
            'severity': clinical['severity'],
            'color': clinical['color'],
            'clinical_recommendation': clinical['description']
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
