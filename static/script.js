// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const clearBtn = document.getElementById('clearBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const spinner = document.getElementById('spinner');
const resultContainer = document.getElementById('resultContainer');
const emptyState = document.getElementById('emptyState');
const errorMessage = document.getElementById('errorMessage');
const errorText = document.getElementById('errorText');

let selectedFile = null;

// Upload Area Click Event
uploadArea.addEventListener('click', () => fileInput.click());

// File Input Change Event
fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        selectFile(file);
    }
});

// Drag and Drop Events
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    
    const file = e.dataTransfer.files[0];
    if (file && isValidFileType(file)) {
        selectFile(file);
    } else {
        showError('Invalid file type. Please upload an image file.');
    }
});

// File Selection Handler
function selectFile(file) {
    if (!isValidFileType(file)) {
        showError('Invalid file type. Allowed types: PNG, JPG, JPEG, GIF, BMP');
        return;
    }
    
    if (file.size > 16 * 1024 * 1024) {
        showError('File size exceeds 16MB limit.');
        return;
    }
    
    selectedFile = file;
    fileName.textContent = file.name;
    fileInfo.style.display = 'flex';
    analyzeBtn.disabled = false;
    uploadArea.style.display = 'none';
}

// Clear Selection
clearBtn.addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = '';
    fileInfo.style.display = 'none';
    analyzeBtn.disabled = true;
    uploadArea.style.display = 'block';
    resultContainer.style.display = 'none';
    emptyState.style.display = 'block';
});

// Analyze Button Click
analyzeBtn.addEventListener('click', () => {
    if (!selectedFile) {
        showError('Please select a file first.');
        return;
    }
    
    analyzeImage();
});

// Analyze Image
async function analyzeImage() {
    analyzeBtn.disabled = true;
    spinner.style.display = 'inline-block';
    
    const formData = new FormData();
    formData.append('file', selectedFile);
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || 'Prediction failed');
        }
        
        const result = await response.json();
        
        if (result.success) {
            displayResults(result);
        } else {
            throw new Error(result.error || 'Prediction failed');
        }
        
    } catch (error) {
        showError('Error: ' + error.message);
    } finally {
        analyzeBtn.disabled = false;
        spinner.style.display = 'none';
    }
}

// Display Results
function displayResults(result) {
    // Hide empty state and show results
    emptyState.style.display = 'none';
    resultContainer.style.display = 'block';
    
    // Get result box
    const resultBox = document.getElementById('resultBox');
    const resultStatus = document.getElementById('resultStatus');
    const resultValue = document.getElementById('resultValue');
    const confidenceBadge = document.getElementById('confidenceBadge');
    const clinicalRec = document.getElementById('clinicalRec');
    const confidenceChart = document.getElementById('confidenceChart');
    
    // Update result status with color
    resultStatus.textContent = result.severity;
    resultStatus.style.background = result.color;
    resultStatus.style.color = 'white';
    
    // Update result border color
    resultBox.style.borderLeftColor = result.color;
    
    // Update main result
    resultValue.textContent = result.predicted_class;
    resultValue.style.color = result.color;
    
    // Update confidence badge
    confidenceBadge.textContent = `Confidence: ${result.confidence}%`;
    confidenceBadge.style.background = result.color;
    
    // Update clinical recommendation
    clinicalRec.textContent = result.clinical_recommendation;
    
    // Build confidence chart
    confidenceChart.innerHTML = '';
    
    Object.entries(result.all_predictions).forEach(([label, percentage]) => {
        const item = document.createElement('div');
        item.className = 'confidence-item';
        
        const labelDiv = document.createElement('div');
        labelDiv.className = 'confidence-label';
        labelDiv.textContent = label;
        
        const barDiv = document.createElement('div');
        barDiv.className = 'confidence-bar';
        
        const fillDiv = document.createElement('div');
        fillDiv.className = 'confidence-fill';
        fillDiv.style.width = percentage + '%';
        fillDiv.textContent = percentage.toFixed(1) + '%';
        
        barDiv.appendChild(fillDiv);
        
        const percentageDiv = document.createElement('div');
        percentageDiv.className = 'confidence-percentage';
        percentageDiv.textContent = percentage.toFixed(1) + '%';
        
        item.appendChild(labelDiv);
        item.appendChild(barDiv);
        item.appendChild(percentageDiv);
        
        confidenceChart.appendChild(item);
    });
    
    // Scroll to results
    resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Utility Functions
function isValidFileType(file) {
    const allowedTypes = ['image/png', 'image/jpeg', 'image/gif', 'image/bmp', 'image/webp'];
    return allowedTypes.includes(file.type) || /\.(png|jpg|jpeg|gif|bmp|webp)$/i.test(file.name);
}

function showError(message) {
    errorText.textContent = message;
    errorMessage.style.display = 'flex';
    
    setTimeout(() => {
        errorMessage.style.display = 'none';
    }, 5000);
}

function closeError() {
    errorMessage.style.display = 'none';
}

// Check API health on load
async function checkHealth() {
    try {
        const response = await fetch('/api/health');
        if (!response.ok) {
            showError('API connection failed. Model may not be loaded.');
        }
    } catch (error) {
        showError('Cannot connect to API server. Please ensure the server is running.');
    }
}

// Initialize
window.addEventListener('load', checkHealth);
