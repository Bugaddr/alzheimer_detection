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
        
        # Convert to numpy array (keep raw [0-255] values; the model has a built-in Rescaling layer)
        img_array = np.array(img, dtype=np.float32)
        
        # Add channel dimension (grayscale) -> (128, 128, 1)
        img_array = np.expand_dims(img_array, axis=-1)
        
        # Add batch dimension -> (1, 128, 128, 1)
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

# ── Patient-friendly chatbot ────────────────────────────────
# Rule-based system that interprets scan results in simple language

PATIENT_KNOWLEDGE = {
    'No Impairment': {
        'summary': "Great news — your brain scan looks healthy! The AI did not detect any signs of Alzheimer's-related changes.",
        'what_it_means': "This means the patterns in your MRI appear normal. There are no visible indicators of cognitive decline at this time.",
        'next_steps': [
            "Continue your regular health checkups.",
            "Stay physically and mentally active — puzzles, reading, and exercise are great.",
            "Maintain a balanced diet rich in omega-3 fatty acids, fruits, and vegetables.",
            "If you ever notice memory concerns, don't hesitate to talk to your doctor."
        ],
        'lifestyle': [
            "Regular aerobic exercise (30 minutes, 5 days a week)",
            "Social engagement and mentally stimulating activities",
            "Quality sleep (7-8 hours per night)",
            "Stress management through meditation or hobbies"
        ]
    },
    'Very Mild Impairment': {
        'summary': "The scan shows very subtle changes that may suggest the earliest possible signs of cognitive change. Please don't panic — this is very early and manageable.",
        'what_it_means': "Very mild impairment means tiny changes were detected, but they are so small that many people at this stage live completely normal lives. It does NOT mean you have Alzheimer's disease.",
        'next_steps': [
            "Schedule a follow-up visit with your doctor to discuss these results.",
            "A neuropsychological assessment (memory and thinking tests) may be recommended.",
            "Keep a journal of any memory concerns you notice day-to-day.",
            "This is a great time to adopt brain-healthy lifestyle habits."
        ],
        'lifestyle': [
            "Brain exercises: crossword puzzles, learning a new skill or language",
            "Mediterranean-style diet (fish, olive oil, nuts, leafy greens)",
            "Regular physical exercise — even daily walks help",
            "Stay socially connected with friends and family",
            "Limit alcohol consumption and avoid smoking"
        ]
    },
    'Mild Impairment': {
        'summary': "The scan indicates mild cognitive changes. While this needs attention, many people at this stage respond well to early intervention and lifestyle adjustments.",
        'what_it_means': "Mild impairment means the AI detected patterns that suggest some cognitive decline. This is NOT a definitive diagnosis — only a specialist can confirm. Many people with mild changes remain independent for years.",
        'next_steps': [
            "Please see a neurologist or memory specialist as soon as convenient.",
            "They may order additional tests like blood work or a PET scan for a complete picture.",
            "Discuss medication options that may help slow progression.",
            "Consider involving a trusted family member in your care planning.",
            "Ask your doctor about cognitive rehabilitation programs."
        ],
        'lifestyle': [
            "Structured daily routines help with memory and organization",
            "Use calendars, reminders, and note-taking apps",
            "Continue physical exercise — it has proven brain benefits",
            "Ensure proper nutrition and hydration",
            "Join a support group — connecting with others is very helpful"
        ]
    },
    'Moderate Impairment': {
        'summary': "The scan shows moderate changes in brain patterns. It's important to connect with a specialist promptly, but know that support and treatment options are available.",
        'what_it_means': "Moderate impairment means more noticeable changes were detected. A neurologist needs to evaluate you in person — this AI scan is a screening tool, not a final diagnosis. Treatment can help manage symptoms and maintain quality of life.",
        'next_steps': [
            "Please schedule an urgent appointment with a neurologist.",
            "Bring these results and any other medical records to your appointment.",
            "Discuss current treatment options including medications like cholinesterase inhibitors.",
            "Consider setting up a care team — family, doctors, and possibly a social worker.",
            "Look into local Alzheimer's Association chapters for resources and support."
        ],
        'lifestyle': [
            "Create a safe, simplified living environment",
            "Maintain familiar routines as much as possible",
            "Stay active within comfortable limits",
            "Ensure proper nutrition — consider meal planning assistance",
            "Explore music therapy and art therapy — they can bring joy and cognitive stimulation"
        ]
    }
}

FAQ_RESPONSES = {
    'accurate': "This AI model has a test accuracy of about 98.8%, meaning it correctly classifies the vast majority of scans. However, no AI is perfect. These results should always be confirmed by a qualified doctor who can look at the full picture of your health.",
    'accuracy': "This AI model has a test accuracy of about 98.8%, meaning it correctly classifies the vast majority of scans. However, no AI is perfect. These results should always be confirmed by a qualified doctor who can look at the full picture of your health.",
    'alzheimer': "Alzheimer's disease is a progressive brain condition that affects memory, thinking, and behavior. It's the most common cause of dementia. Early detection — like what this tool helps with — is valuable because treatment and lifestyle changes work best when started early.",
    'cure': "Currently there is no cure for Alzheimer's, but there are treatments that can help manage symptoms and slow progression. Research is advancing rapidly, and early detection gives you the best chance to benefit from current and future treatments.",
    'treatment': "Treatment options include medications (like donepezil, rivastigmine, or memantine), cognitive therapy, physical exercise programs, and lifestyle modifications. Your neurologist will create a personalized treatment plan based on your specific situation.",
    'scared': "It's completely normal to feel anxious about these results. Remember: this is a screening tool, not a final diagnosis. Many people with early signs live full, active lives for many years. The most important thing you can do now is follow up with your doctor and take care of your overall health.",
    'worry': "It's completely normal to feel anxious about these results. Remember: this is a screening tool, not a final diagnosis. Many people with early signs live full, active lives for many years. The most important thing you can do now is follow up with your doctor and take care of your overall health.",
    'family': "If Alzheimer's runs in your family, it doesn't guarantee you will develop it. Genetics is only one factor. Lifestyle choices like exercise, diet, sleep, and mental stimulation can significantly impact your brain health regardless of family history.",
    'genetic': "If Alzheimer's runs in your family, it doesn't guarantee you will develop it. Genetics is only one factor. Lifestyle choices like exercise, diet, sleep, and mental stimulation can significantly impact your brain health regardless of family history.",
    'diet': "A Mediterranean-style diet is strongly linked to brain health. Focus on: fish (especially salmon and sardines), olive oil, nuts and seeds, leafy greens, berries, whole grains, and beans. Try to limit processed foods, red meat, and sugar.",
    'exercise': "Regular physical exercise is one of the most powerful things you can do for brain health. Aim for 150 minutes of moderate activity per week — brisk walking, swimming, cycling, or dancing all count! Exercise increases blood flow to the brain and promotes new brain cell connections.",
    'age': "While age is the biggest risk factor for Alzheimer's, it is NOT a normal part of aging. Most people over 65 do not develop Alzheimer's. Staying active, eating well, and keeping your mind engaged are the best ways to protect your brain as you age.",
    'scan': "MRI (Magnetic Resonance Imaging) is a safe, painless procedure that uses magnets and radio waves to create detailed pictures of your brain. It does not use radiation. The scan our AI analyzes looks at brain structure patterns to identify potential signs of cognitive changes.",
    'mri': "MRI (Magnetic Resonance Imaging) is a safe, painless procedure that uses magnets and radio waves to create detailed pictures of your brain. It does not use radiation. The scan our AI analyzes looks at brain structure patterns to identify potential signs of cognitive changes.",
    'confidence': "The confidence percentage shows how certain the AI is about its classification. A higher percentage means the AI's pattern-matching is very strong for that category. Even with high confidence, always verify results with a medical professional.",
    'help': "I can help you understand your scan results. Try asking me:\n• What does my result mean?\n• What should I do next?\n• What lifestyle changes can help?\n• How accurate is this test?\n• What is Alzheimer's disease?\n• Should I be worried?\n• What about diet or exercise?"
}

@app.route('/api/chat', methods=['POST'])
def chat():
    """Patient-friendly chatbot endpoint"""
    data = request.get_json()
    message = (data.get('message', '') or '').strip().lower()
    diagnosis = data.get('diagnosis', '')

    if not message:
        return jsonify({'reply': "Please type a question and I'll do my best to help you understand your results."})

    info = PATIENT_KNOWLEDGE.get(diagnosis, PATIENT_KNOWLEDGE['No Impairment'])

    # Check for FAQ keywords first
    for keyword, response in FAQ_RESPONSES.items():
        if keyword in message:
            return jsonify({'reply': response})

    # Intent matching
    if any(w in message for w in ['mean', 'result', 'diagnosis', 'report', 'interpret', 'explain', 'understand']):
        reply = f"{info['summary']}\n\n**What this means:** {info['what_it_means']}"
    elif any(w in message for w in ['next', 'step', 'do now', 'what should', 'recommend', 'advice', 'action']):
        steps = '\n'.join(f'• {s}' for s in info['next_steps'])
        reply = f"Here's what I'd recommend as next steps:\n\n{steps}"
    elif any(w in message for w in ['lifestyle', 'habit', 'prevent', 'protect', 'brain health', 'healthy']):
        tips = '\n'.join(f'• {t}' for t in info['lifestyle'])
        reply = f"Here are lifestyle tips that support brain health:\n\n{tips}"
    elif any(w in message for w in ['summary', 'overview', 'quick', 'brief', 'tldr']):
        reply = info['summary']
    elif any(w in message for w in ['hello', 'hi', 'hey', 'greet']):
        reply = "Hello! 👋 I'm here to help you understand your MRI scan results in simple terms. Feel free to ask me anything about your results, next steps, or brain health tips."
    elif any(w in message for w in ['thank', 'thanks', 'bye', 'goodbye']):
        reply = "You're welcome! Remember, these results are a starting point — please discuss them with your doctor for personalized guidance. Take care of yourself! 💙"
    else:
        reply = f"I'm not sure I understood that question. Here's a summary of your result:\n\n{info['summary']}\n\nYou can ask me about:\n• What your result means\n• Recommended next steps\n• Lifestyle tips for brain health\n• How accurate this test is\n• What Alzheimer's disease is"

    return jsonify({'reply': reply})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=9000)
