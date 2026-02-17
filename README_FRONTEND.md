# Alzheimer's Detection System - Frontend Guide

## Overview
This frontend provides a user-friendly interface for doctors and medical professionals to upload MRI brain scans and receive AI-assisted diagnostic support using the trained CNN model.

## Features
- **Easy Image Upload**: Drag-and-drop or click-to-browse interface
- **Real-time Analysis**: Fast predictions (~10ms per image)
- **Clinical Results**: Clear presentation of diagnosis with confidence scores
- **Detailed Breakdown**: Shows probabilities for all classification levels
- **Professional Design**: Medical-grade UI with clinical color coding
- **Responsive Design**: Works on desktop and tablet devices
- **Data Privacy**: Images are processed locally and not stored

## Installation

### Prerequisites
- Python 3.8+
- The trained model file (`trained_model.keras`) in the project root
- MRI dataset folder structure (for training/testing)

### Setup Steps

1. **Install Dependencies**
   ```bash
   pip install -r requirements-frontend.txt
   ```

2. **Ensure Model Exists**
   Make sure you have trained the model:
   ```bash
   python train.py
   ```
   This creates `trained_model.keras`

3. **Run the Server**
   ```bash
   python app.py
   ```
   The server will start at `http://localhost:5000`

4. **Access the Frontend**
   Open your browser and navigate to: `http://localhost:5000`

## File Structure
```
alzheimer-detection/
├── app.py                          # Flask backend server
├── templates/
│   └── index.html                  # Frontend HTML
├── static/
│   ├── style.css                   # Styling
│   └── script.js                   # Client-side logic
├── trained_model.keras             # Trained CNN model
├── requirements-frontend.txt        # Python dependencies
└── uploads/                        # Temporary upload folder (auto-created)
```

## Usage

### For Doctors/Medical Professionals

1. **Upload MRI Scan**
   - Click on the upload area or drag and drop an MRI image
   - Supported formats: PNG, JPG, JPEG, GIF, BMP (max 16MB)

2. **Analyze Image**
   - Click the "Analyze Image" button
   - Wait for the model to process (usually <1 second)

3. **Review Results**
   - **Diagnosis Result**: Primary classification (color-coded)
   - **Confidence Score**: How confident the model is in this prediction
   - **Clinical Recommendation**: Suggested next steps
   - **Confidence Breakdown**: Shows probabilities for all classes

4. **Classification Scale**
   - 🟢 **No Impairment**: No signs of Alzheimer's
   - 🟡 **Very Mild Impairment**: Minimal cognitive changes
   - 🟠 **Mild Impairment**: Noticeable cognitive decline
   - 🔴 **Moderate Impairment**: Significant cognitive decline

## Important Notes

### Clinical Use
- ⚠️ **This is NOT a diagnostic tool** - it's a clinical decision support tool
- All results must be reviewed and validated by qualified healthcare professionals
- Use results in conjunction with other clinical assessments, patient history, and examination
- Do not rely solely on this tool for diagnosis

### Technical Details
- **Model Accuracy**: 99.2% validation accuracy
- **Input Size**: 128x128 pixels, grayscale
- **Processing Time**: ~10ms per image
- **Architecture**: 3-layer CNN with dropout and dense layers

### Data Privacy & Security
- All uploaded images are processed locally on the server
- Images are NOT permanently stored
- Uploaded files are deleted immediately after analysis
- No data is sent to external servers
- Ensure HIPAA compliance when using in clinical settings

## API Endpoints

### GET `/`
Returns the frontend HTML page

### GET `/api/health`
Health check endpoint
```json
{
  "status": "ok",
  "model_loaded": true
}
```

### POST `/api/predict`
Analyzes an uploaded MRI image
- **Request**: MultiPart form data with `file` field
- **Response**:
```json
{
  "success": true,
  "predicted_class": "No Impairment",
  "confidence": 98.5,
  "severity": "None",
  "color": "#4CAF50",
  "clinical_recommendation": "No signs of Alzheimer's disease detected...",
  "all_predictions": {
    "Mild Impairment": 0.5,
    "Moderate Impairment": 0.2,
    "No Impairment": 98.5,
    "Very Mild Impairment": 0.8
  }
}
```

## Troubleshooting

### Model Not Loading
- Ensure `trained_model.keras` exists in the project root
- Run `python train.py` to train the model
- Check Python environment has TensorFlow installed

### Port Already in Use
- Change the port in `app.py` (last line):
  ```python
  app.run(debug=True, host='0.0.0.0', port=5001)
  ```

### Image Upload Fails
- Check file format and size (max 16MB)
- Try a different image format
- Ensure image is a valid MRI scan

### CORS Errors
- Flask-CORS is already configured in `app.py`
- If issues persist, check browser console for specific errors

## Security Considerations

1. **Input Validation**
   - File type checking (images only)
   - File size limits (16MB max)
   - Filename sanitization

2. **Production Deployment**
   - Use a production WSGI server (Gunicorn, uWSGI)
   - Enable HTTPS
   - Implement user authentication
   - Add rate limiting
   - Store patient data securely
   - Maintain audit logs

3. **Example Production Setup**
   ```bash
   pip install gunicorn
   gunicorn -w 4 -b 0.0.0.0:5000 app:app
   ```

## Performance Optimization

- Model is loaded once at server startup
- Images are preprocessed efficiently
- Predictions run without verbose output (faster)
- Temporary files are cleaned up immediately

## Future Enhancements

- User authentication and role-based access
- Patient record integration
- Multi-image batch processing
- Statistical analysis dashboard
- Export reports in PDF format
- Integration with DICOM image viewers
- Model version management
- Feedback mechanism for continuous improvement

## License
See LICENSE file in the project root

## Support
For issues or questions, please refer to the main project README.md
