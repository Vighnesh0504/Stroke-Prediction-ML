from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# Global variables for preprocessor and model
preprocessor = None
model = None

def load_model_and_preprocessor():
    """Load the separately saved preprocessor and model"""
    global preprocessor, model
    
    try:
        # Load preprocessor (ColumnTransformer with OneHot + MinMax)
        preprocessor = joblib.load('D:\campsx_ML\Stroke\preprocess.pkl')
        print("Preprocessor loaded successfully!")
        print(f"Preprocessor type: {type(preprocessor).__name__}")
        
        # Load model (RandomForest)
        model = joblib.load('D:\campsx_ML\Stroke\model.pkl')
        print("Model loaded successfully!")
        print(f"Model type: {type(model).__name__}")
        
        return True
        
    except FileNotFoundError as e:
        print(f"File not found: {e}")
        print("Make sure both 'preprocessor.pkl' and 'model.pkl' exist in the same directory")
        return False
    except Exception as e:
        print(f"Error loading files: {e}")
        return False

def prepare_input_data(form_data):
    """Prepare input data for the preprocessor"""
    try:
        # Create DataFrame with exact column names from your training data
        # These should match your original X_train columns
        data = {
            'gender': form_data['gender'],
            'age': float(form_data['age']),
            'hypertension': int(form_data['hypertension']),
            'heart_disease': int(form_data['heart_disease']),
            'ever_married': form_data['ever_married'],
            'work_type': form_data['work_type'],
            'Residence_type': form_data['Residence_type'],
            'avg_glucose_level': float(form_data['avg_glucose_level']),
            'bmi': float(form_data['bmi']),
            'smoking_status': form_data['smoking_status']
        }
        
        # Create DataFrame
        df = pd.DataFrame([data])
        
        return df
        
    except Exception as e:
        raise Exception(f"Error preparing input data: {e}")

def make_prediction(input_data):
    """Make prediction using preprocessor and model"""
    try:
        # Step 1: Apply preprocessing (OneHot +MinMax scaling)
        processed_data = preprocessor.transform(input_data)
        
        # Step 2: Make prediction with the model
        prediction = model.predict(processed_data)[0]
        
        # Step 3: Get confidence score if available
        confidence = 0.85  # Default confidence
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(processed_data)[0]
            confidence = max(probabilities)
        
        return int(prediction), float(confidence)
        
    except Exception as e:
        raise Exception(f"Error making prediction: {e}")

@app.route('/')
def home():
    """Render the home page with the form"""
    return render_template_string("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Stroke Risk Predictor</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
            overflow: hidden;
            backdrop-filter: blur(10px);
        }

        .header {
            background: linear-gradient(135deg, #fe4f4f 0%, #00f2fe 100%);
            color: white;
            padding: 40px;
            text-align: center;
            position: relative;
        }

        .header::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: url('data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="20" cy="20" r="2" fill="rgba(255,255,255,0.1)"/><circle cx="80" cy="80" r="3" fill="rgba(255,255,255,0.1)"/><circle cx="40" cy="70" r="1" fill="rgba(255,255,255,0.1)"/><circle cx="90" cy="10" r="2" fill="rgba(255,255,255,0.1)"/><circle cx="10" cy="90" r="1" fill="rgba(255,255,255,0.1)"/></svg>');
            animation: float 20s ease-in-out infinite;
        }

        @keyframes float {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-10px); }
        }

        .header h1 {
            font-size: 3em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
            position: relative;
            z-index: 1;
        }

        .header p {
            font-size: 1.2em;
            opacity: 0.9;
            position: relative;
            z-index: 1;
        }

        .form-container {
            padding: 50px;
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 40px;
            align-items: start;
        }

        .form-section {
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }

        .form-section:hover {
            transform: translateY(-5px);
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.15);
        }

        .form-group {
            margin-bottom: 25px;
        }

        .form-group label {
            display: block;
            margin-bottom: 8px;
            font-weight: 600;
            color: #333;
            font-size: 1.1em;
        }

        .form-group input,
        .form-group select {
            width: 100%;
            padding: 15px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 16px;
            transition: all 0.3s ease;
            background: #f8f9fa;
        }

        .form-group input:focus,
        .form-group select:focus {
            outline: none;
            border-color: #4facfe;
            background: white;
            box-shadow: 0 0 0 3px rgba(79, 172, 254, 0.1);
            transform: translateY(-2px);
        }

        .radio-group {
            display: flex;
            gap: 20px;
            margin-top: 10px;
        }

        .radio-option {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 10px 15px;
            border: 2px solid #e0e0e0;
            border-radius: 25px;
            cursor: pointer;
            transition: all 0.3s ease;
            background: #f8f9fa;
        }

        .radio-option:hover {
            border-color: #4facfe;
            background: rgba(79, 172, 254, 0.1);
        }

        .radio-option input[type="radio"] {
            width: auto;
            margin: 0;
        }

        .radio-option input[type="radio"]:checked + label {
            color: #4facfe;
            font-weight: 600;
        }

        .radio-option:has(input:checked) {
            border-color: #4facfe;
            background: rgba(79, 172, 254, 0.1);
        }

        .predict-btn {
            background: linear-gradient(135deg, #ff6b6b, #ee5a24);
            color: white;
            padding: 18px 40px;
            border: none;
            border-radius: 50px;
            font-size: 1.3em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 10px 30px rgba(255, 107, 107, 0.3);
            text-transform: uppercase;
            letter-spacing: 1px;
            grid-column: 1 / -1;
            justify-self: center;
            margin-top: 30px;
            min-width: 200px;
        }

        .predict-btn:hover {
            transform: translateY(-3px);
            box-shadow: 0 15px 40px rgba(255, 107, 107, 0.4);
            background: linear-gradient(135deg, #ee5a24, #ff6b6b);
        }

        .predict-btn:active {
            transform: translateY(-1px);
        }

        .result-section {
            padding: 30px;
            text-align: center;
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            margin: 20px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
            display: none;
        }

        .result-section.show {
            display: block;
            animation: slideIn 0.5s ease-out;
        }

        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(30px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .result-text {
            font-size: 1.5em;
            font-weight: 600;
            margin-bottom: 10px;
        }

        .high-risk {
            color: #e74c3c;
        }

        .low-risk {
            color: #27ae60;
        }

        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }

        .loading.show {
            display: block;
        }

        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #4facfe;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        @media (max-width: 768px) {
            .form-container {
                grid-template-columns: 1fr;
                gap: 20px;
                padding: 30px 20px;
            }

            .header h1 {
                font-size: 2em;
            }

            .radio-group {
                flex-direction: column;
                gap: 10px;
            }
        }

        .health-icon {
            width: 60px;
            height: 60px;
            margin: 0 auto 20px;
            display: block;
            opacity: 0.8;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <svg class="health-icon" viewBox="0 0 24 24" fill="white">
                <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
            </svg>
            <h1>Stroke Risk Predictor</h1>
            <p>AI-powered health assessment for stroke risk prediction</p>
        </div>

        <form id="predictionForm" method="POST" action="/predict">
            <div class="form-container">
                <div class="form-section">
                    <h3 style="margin-bottom: 25px; color: #333; font-size: 1.4em;">Personal Information</h3>
                    
                    <div class="form-group">
                        <label for="gender">Gender</label>
                        <select id="gender" name="gender" required>
                            <option value="">Select Gender</option>
                            <option value="Male">Male</option>
                            <option value="Female">Female</option>
                            <option value="Other">Other</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="age">Age (years)</label>
                        <input type="number" id="age" name="age" min="1" max="120" required placeholder="Enter your age">
                    </div>

                    <div class="form-group">
                        <label for="ever_married">Ever Married?</label>
                        <div class="radio-group">
                            <div class="radio-option">
                                <input type="radio" id="married_yes" name="ever_married" value="Yes" required>
                                <label for="married_yes">Yes</label>
                            </div>
                            <div class="radio-option">
                                <input type="radio" id="married_no" name="ever_married" value="No" required>
                                <label for="married_no">No</label>
                            </div>
                        </div>
                    </div>

                    <div class="form-group">
                        <label for="work_type">Work Type</label>
                        <select id="work_type" name="work_type" required>
                            <option value="">Select Work Type</option>
                            <option value="Private">Private</option>
                            <option value="Self-employed">Self-employed</option>
                            <option value="Govt_job">Government Job</option>
                            <option value="children">Children</option>
                            <option value="Never_worked">Never Worked</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="Residence_type">Residence Type</label>
                        <div class="radio-group">
                            <div class="radio-option">
                                <input type="radio" id="urban" name="Residence_type" value="Urban" required>
                                <label for="urban">Urban</label>
                            </div>
                            <div class="radio-option">
                                <input type="radio" id="rural" name="Residence_type" value="Rural" required>
                                <label for="rural">Rural</label>
                            </div>
                        </div>
                    </div>
                </div>

                <div class="form-section">
                    <h3 style="margin-bottom: 25px; color: #333; font-size: 1.4em;">Health Information</h3>
                    
                    <div class="form-group">
                        <label for="hypertension">Hypertension</label>
                        <div class="radio-group">
                            <div class="radio-option">
                                <input type="radio" id="hyper_yes" name="hypertension" value="1" required>
                                <label for="hyper_yes">Yes</label>
                            </div>
                            <div class="radio-option">
                                <input type="radio" id="hyper_no" name="hypertension" value="0" required>
                                <label for="hyper_no">No</label>
                            </div>
                        </div>
                    </div>

                    <div class="form-group">
                        <label for="heart_disease">Heart Disease</label>
                        <div class="radio-group">
                            <div class="radio-option">
                                <input type="radio" id="heart_yes" name="heart_disease" value="1" required>
                                <label for="heart_yes">Yes</label>
                            </div>
                            <div class="radio-option">
                                <input type="radio" id="heart_no" name="heart_disease" value="0" required>
                                <label for="heart_no">No</label>
                            </div>
                        </div>
                    </div>

                    <div class="form-group">
                        <label for="avg_glucose_level">Average Glucose Level (mg/dL)</label>
                        <input type="number" id="avg_glucose_level" name="avg_glucose_level" step="0.01" min="0" required placeholder="e.g., 95.5">
                    </div>

                    <div class="form-group">
                        <label for="bmi">BMI (Body Mass Index)</label>
                        <input type="number" id="bmi" name="bmi" step="0.1" min="0" required placeholder="e.g., 22.5">
                    </div>

                    <div class="form-group">
                        <label for="smoking_status">Smoking Status</label>
                        <select id="smoking_status" name="smoking_status" required>
                            <option value="">Select Smoking Status</option>
                            <option value="never smoked">Never Smoked</option>
                            <option value="formerly smoked">Formerly Smoked</option>
                            <option value="smokes">Currently Smokes</option>
                            <option value="Unknown">Unknown</option>
                        </select>
                    </div>
                </div>

                <button type="submit" class="predict-btn">Predict Stroke Risk</button>
            </div>
        </form>

        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Analyzing your health data...</p>
        </div>

        <div class="result-section" id="result">
            <div id="resultContent"></div>
        </div>
    </div>

    <script>
        document.getElementById('predictionForm').addEventListener('submit', function(e) {
            e.preventDefault();
            
            // Show loading
            document.getElementById('loading').classList.add('show');
            document.getElementById('result').classList.remove('show');
            
            // Get form data
            const formData = new FormData(this);
            
            // Send prediction request
            fetch('/predict', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                // Hide loading
                document.getElementById('loading').classList.remove('show');
                
                // Show result
                const resultDiv = document.getElementById('result');
                const resultContent = document.getElementById('resultContent');
                
                if (data.error) {
                    resultContent.innerHTML = `
                        <div class="result-text" style="color: #e74c3c;">
                            Error: ${data.error}
                        </div>
                    `;
                } else {
                    const riskClass = data.prediction === 1 ? 'high-risk' : 'low-risk';
                    const riskText = data.prediction === 1 ? 'High Risk' : 'Low Risk';
                    const confidence = (data.confidence * 100).toFixed(1);
                    
                    resultContent.innerHTML = `
                        <svg width="80" height="80" viewBox="0 0 24 24" fill="${data.prediction === 1 ? '#e74c3c' : '#27ae60'}" style="margin-bottom: 20px;">
                            <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
                        </svg>
                        <div class="result-text ${riskClass}">
                            Stroke Risk: ${riskText}
                        </div>
                        <p style="font-size: 1.1em; margin-top: 10px;">
                            Confidence: ${confidence}%
                        </p>
                        <p style="margin-top: 20px; color: #666; font-style: italic;">
                            ${data.prediction === 1 ? 
                                'Please consult with a healthcare professional for proper evaluation and guidance.' : 
                                'Maintain a healthy lifestyle and regular check-ups with your healthcare provider.'
                            }
                        </p>
                    `;
                }
                
                resultDiv.classList.add('show');
            })
            .catch(error => {
                // Hide loading
                document.getElementById('loading').classList.remove('show');
                
                // Show error
                const resultDiv = document.getElementById('result');
                const resultContent = document.getElementById('resultContent');
                resultContent.innerHTML = `
                    <div class="result-text" style="color: #e74c3c;">
                        An error occurred while processing your request.
                    </div>
                `;
                resultDiv.classList.add('show');
            });
        });
    </script>
</body>
</html>
""")

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        if preprocessor is None or model is None:
            return jsonify({'error': 'Preprocessor or Model not loaded. Please check server configuration.'})
        
        # Get form data
        form_data = {
            'gender': request.form.get('gender'),
            'age': request.form.get('age'),
            'hypertension': request.form.get('hypertension'),
            'heart_disease': request.form.get('heart_disease'),
            'ever_married': request.form.get('ever_married'),
            'work_type': request.form.get('work_type'),
            'Residence_type': request.form.get('Residence_type'),
            'avg_glucose_level': request.form.get('avg_glucose_level'),
            'bmi': request.form.get('bmi'),
            'smoking_status': request.form.get('smoking_status')
        }
        
        # Validate required fields
        for key, value in form_data.items():
            if value is None or value == '':
                return jsonify({'error': f'Missing required field: {key}'})
        
        # Prepare the input data
        input_data = prepare_input_data(form_data)
        
        # Make prediction
        prediction, confidence = make_prediction(input_data)
        
        return jsonify({
            'prediction': prediction,
            'confidence': confidence,
            'risk_level': 'High' if prediction == 1 else 'Low',
            'message': 'Prediction completed successfully'
        })
        
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'})

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'preprocessor_loaded': preprocessor is not None,
        'model_loaded': model is not None,
        'preprocessor_type': str(type(preprocessor).__name__) if preprocessor else 'Not loaded',
        'model_type': str(type(model).__name__) if model else 'Not loaded',
        'ready_for_predictions': preprocessor is not None and model is not None
    })

@app.route('/model-info')
def model_info():
    """Get detailed information about the loaded model and preprocessor"""
    try:
        info = {
            'preprocessor_loaded': preprocessor is not None,
            'model_loaded': model is not None,
        }
        
        if preprocessor:
            info['preprocessor_info'] = {
                'type': str(type(preprocessor).__name__),
                'has_transform': hasattr(preprocessor, 'transform'),
            }
            
            # Get transformer details if it's a ColumnTransformer
            if hasattr(preprocessor, 'transformers'):
                info['preprocessor_info']['transformers'] = []
                for name, transformer, columns in preprocessor.transformers:
                    info['preprocessor_info']['transformers'].append({
                        'name': name,
                        'transformer_type': str(type(transformer).__name__),
                        'columns': columns if isinstance(columns, list) else str(columns)
                    })
        
        if model:
            info['model_info'] = {
                'type': str(type(model).__name__),
                'has_predict': hasattr(model, 'predict'),
                'has_predict_proba': hasattr(model, 'predict_proba'),
            }
            
            # Additional model info for RandomForest
            if hasattr(model, 'n_estimators'):
                info['model_info']['n_estimators'] = model.n_estimators
            if hasattr(model, 'max_depth'):
                info['model_info']['max_depth'] = model.max_depth
        
        return jsonify(info)
        
    except Exception as e:
        return jsonify({'error': f'Error getting model info: {str(e)}'})

@app.route('/test-prediction')
def test_prediction():
    """Test endpoint with sample data"""
    try:
        if preprocessor is None or model is None:
            return jsonify({'error': 'Model components not loaded'})
        
        # Sample test data
        test_data = {
            'gender': 'Male',
            'age': '45',
            'hypertension': '0',
            'heart_disease': '0',
            'ever_married': 'Yes',
            'work_type': 'Private',
            'Residence_type': 'Urban',
            'avg_glucose_level': '100.5',
            'bmi': '25.2',
            'smoking_status': 'never smoked'
        }
        
        # Prepare and predict
        input_data = prepare_input_data(test_data)
        prediction, confidence = make_prediction(input_data)
        
        return jsonify({
            'test_data': test_data,
            'prediction': prediction,
            'confidence': confidence,
            'risk_level': 'High' if prediction == 1 else 'Low',
            'status': 'Test prediction successful'
        })
        
    except Exception as e:
        return jsonify({'error': f'Test prediction failed: {str(e)}'})

# Initialize components when the app starts
@app.before_request
def before_first_request():
    global preprocessor, model
    if preprocessor is None or model is None:
        load_model_and_preprocessor()

if __name__ == '__main__':
    # Load preprocessor and model
    success = load_model_and_preprocessor()
    
    if success:
        print("\n🚀 Flask app starting...")
        print("📊 Preprocessor and Model loaded successfully!")
        print("🌐 Access the app at: http://localhost:5000")
        print("💊 Health check at: http://localhost:5000/health")
        print("📋 Model info at: http://localhost:5000/model-info")
        print("🧪 Test prediction at: http://localhost:5000/test-prediction")
    else:
        print("\n❌ Failed to load model components!")
        print("Make sure 'preprocessor.pkl' and 'model.pkl' exist in the current directory")
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)