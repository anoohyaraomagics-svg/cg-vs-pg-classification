#!/usr/bin/env python3
"""
CG vs PG Classification Frontend
- Image Upload & Prediction
- Training Results Display (Confusion Matrix, ROC Curve, PR Curve, Classification Report)
"""

import os
import json
from pathlib import Path
from flask import Flask, render_template_string, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# Try to import TensorFlow - make it optional
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    tf = None
    print("Warning: TensorFlow not available. Prediction features disabled.")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = 'uploads'

# Global model
model = None
model_loaded = False

def load_model():
    """Load the trained model."""
    global model, model_loaded
    if not TF_AVAILABLE:
        return False
    if model_loaded:
        return True
    try:
        model_path = 'models/mobilenet_v2_cg_pg_complete.keras'
        if Path(model_path).exists():
            model = tf.keras.models.load_model(model_path)
            model_loaded = True
            return True
        return False
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def get_training_results():
    """Get complete training results."""
    try:
        results_file = Path('models/complete_training_results.json')
        if results_file.exists():
            with open(results_file, 'r') as f:
                return json.load(f)
        return None
    except Exception as e:
        return None

# HTML Template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CG vs PG Image Classifier</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 40px; background: #1a1a2e; color: #ffffff; }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 { text-align: center; color: #ffffff; margin-bottom: 40px; font-size: 32px; }
        .section { background: #2d2d44; border: 1px solid #404060; border-radius: 8px; padding: 30px; margin-bottom: 30px; }
        .section h2 { color: #ffffff; margin-bottom: 20px; font-size: 20px; border-bottom: 2px solid #404060; padding-bottom: 10px; }
        .upload-area { border: 2px dashed #666; padding: 40px; text-align: center; cursor: pointer; border-radius: 8px; background: #252540; }
        .upload-area:hover { border-color: #888; background: #303050; }
        .upload-area p { margin-bottom: 15px; color: #aaa; }
        .btn { background: #6366f1; color: white; border: none; padding: 12px 30px; border-radius: 4px; cursor: pointer; font-size: 16px; }
        .btn:hover { background: #4f46e5; }
        .result { text-align: center; padding: 30px; background: #6366f1; color: white; border-radius: 8px; margin-top: 20px; }
        .result .class { font-size: 48px; font-weight: bold; }
        .result .confidence { font-size: 20px; margin-top: 10px; }
        .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }
        .metric { background: #252540; padding: 20px; border-radius: 8px; text-align: center; border: 1px solid #404060; }
        .metric-value { font-size: 32px; font-weight: bold; color: #6366f1; }
        .metric-label { color: #aaa; margin-top: 10px; }
        .images { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
        .image-box { border: 1px solid #404060; border-radius: 8px; overflow: hidden; background: #252540; }
        .image-box img { width: 100%; height: auto; }
        .image-box h4 { margin: 0; padding: 15px; background: #6366f1; color: white; text-align: center; }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { padding: 12px; border: 1px solid #404060; text-align: center; color: #ffffff; }
        th { background: #6366f1; color: white; }
        .status { padding: 15px; margin: 20px 0; border-radius: 4px; text-align: center; }
        .status.success { background: #065f46; color: #d1fae5; border: 1px solid #064e3b; }
        .status.error { background: #7f1d1d; color: #fee2e2; border: 1px solid #991b1b; }
        input[type="file"] { display: none; }
    </style>
</head>
<body>
    <div class="container">
        <h1>CG vs PG Image Classifier</h1>
        
        <div id="status" class="status">Loading model...</div>
        
        <div class="section">
            <h2>Image Upload</h2>
            <div class="upload-area" onclick="document.getElementById('file').click()">
                <p>Click to upload an image</p>
                <input type="file" id="file" accept="image/*" onchange="upload(this)">
                <button class="btn">Choose Image</button>
            </div>
            <div id="result"></div>
        </div>
        
        <div class="section">
            <h2>Model Performance</h2>
            <div id="metrics"></div>
        </div>
        
        <div class="section">
            <h2>Training Results</h2>
            <div id="images"></div>
            <div id="report"></div>
        </div>
    </div>
    
    <script>
        window.onload = function() {
            fetch('/api/info')
                .then(r => r.json())
                .then(data => {
                    const status = document.getElementById('status');
                    if (data.available) {
                        status.className = 'status success';
                        status.innerHTML = 'Model loaded - Accuracy: ' + (data.accuracy * 100).toFixed(1) + '%';
                        showMetrics(data);
                        showImages(data);
                        showReport(data);
                    } else {
                        status.className = 'status error';
                        status.innerHTML = 'Model not available';
                    }
                });
        };
        
        function showMetrics(data) {
            document.getElementById('metrics').innerHTML = `
                <div class="metrics">
                    <div class="metric"><div class="metric-value">${(data.accuracy * 100).toFixed(1)}%</div><div class="metric-label">Accuracy</div></div>
                    <div class="metric"><div class="metric-value">${(data.precision * 100).toFixed(1)}%</div><div class="metric-label">Precision</div></div>
                    <div class="metric"><div class="metric-value">${(data.recall * 100).toFixed(1)}%</div><div class="metric-label">Recall</div></div>
                    <div class="metric"><div class="metric-value">${(data.f1 * 100).toFixed(1)}%</div><div class="metric-label">F1 Score</div></div>
                    <div class="metric"><div class="metric-value">${data.roc.toFixed(3)}</div><div class="metric-label">ROC AUC</div></div>
                    <div class="metric"><div class="metric-value">${data.epochs}</div><div class="metric-label">Epochs</div></div>
                </div>
                <table>
                    <tr><th></th><th>CG</th><th>PG</th></tr>
                    <tr><td><strong>CG</strong></td><td>${data.cm[0][0]}</td><td>${data.cm[0][1]}</td></tr>
                    <tr><td><strong>PG</strong></td><td>${data.cm[1][0]}</td><td>${data.cm[1][1]}</td></tr>
                </table>
            `;
        }
        
        function showImages(data) {
            document.getElementById('images').innerHTML = `
                <div class="images">
                    <div class="image-box"><h4>Confusion Matrix</h4><img src="/results/confusion_matrix.png"></div>
                    <div class="image-box"><h4>ROC Curve (AUC: ${data.roc.toFixed(3)})</h4><img src="/results/roc_curve.png"></div>
                    <div class="image-box"><h4>PR Curve</h4><img src="/results/pr_curve.png"></div>
                    <div class="image-box"><h4>Training History</h4><img src="/results/training_history.png"></div>
                </div>
            `;
        }
        
        function showReport(data) {
            if (data.report) {
                let html = '<table><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>';
                for (const [cls, m] of Object.entries(data.report)) {
                    if (typeof m === 'object' && m.precision !== undefined) {
                        html += `<tr><td><strong>${cls}</strong></td><td>${m.precision.toFixed(4)}</td><td>${m.recall.toFixed(4)}</td><td>${m['f1-score'].toFixed(4)}</td><td>${m.support}</td></tr>`;
                    }
                }
                html += '</table>';
                document.getElementById('report').innerHTML = html;
            }
        }
        
        function upload(input) {
            const file = input.files[0];
            if (!file) return;
            
            // Display the uploaded image
            const reader = new FileReader();
            reader.onload = function(e) {
                document.getElementById('result').innerHTML = `
                    <div style="text-align: center;">
                        <img src="${e.target.result}" style="max-width: 100%; max-height: 400px; border: 1px solid #e0e0e0; border-radius: 8px; margin-bottom: 20px;">
                        <p style="color: #666; margin-bottom: 20px;">Image uploaded successfully</p>
                    </div>
                `;
            };
            reader.readAsDataURL(file);
            
            const formData = new FormData();
            formData.append('file', file);
            
            fetch('/predict', { method: 'POST', body: formData })
                .then(r => r.json())
                .then(data => {
                    if (data.error) { alert('Error: ' + data.error); return; }
                    document.getElementById('result').innerHTML += `
                        <div class="result">
                            <div class="class">${data.prediction}</div>
                            <div class="confidence">Confidence: ${(data.confidence * 100).toFixed(1)}%</div>
                        </div>
                    `;
                })
                .catch(e => alert('Error: ' + e.message));
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image prediction."""
    if not TF_AVAILABLE:
        return jsonify({'error': 'TensorFlow not installed. Cannot perform predictions.'}), 503
    try:
        if not load_model():
            return jsonify({'error': 'Model not available'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if not file.filename:
            return jsonify({'error': 'No file selected'}), 400
        
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
        file.save(filepath)
        
        try:
            # Preprocess image - support multiple formats
            image = tf.io.read_file(filepath)
            # Try decode as JPEG first, then PNG
            try:
                image = tf.image.decode_jpeg(image, channels=3)
            except:
                image = tf.image.decode_image(image, channels=3, expand_animations=False)
            image = tf.image.resize(image, [224, 224])
            image = tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(image, tf.float32))
            image = tf.expand_dims(image, axis=0)
            
            # Predict
            pred = model.predict(image, verbose=0)[0][0]
            return jsonify({
                'prediction': 'PG' if pred > 0.5 else 'CG',
                'confidence': float(pred) if pred > 0.5 else float(1 - pred)
            })
        except Exception as img_error:
            import traceback
            print(f"Image processing error: {traceback.format_exc()}")
            return jsonify({'error': f'Image processing failed: {str(img_error)}'}), 500
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)
                
    except Exception as e:
        import traceback
        print(f"Prediction error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/info')
def info():
    """Get model and training information."""
    try:
        results = get_training_results()
        if results:
            metrics = results.get('metrics', {})
            return jsonify({
                'available': True,
                'accuracy': metrics.get('accuracy', 0),
                'precision': metrics.get('classification_report', {}).get('macro avg', {}).get('precision', 0),
                'recall': metrics.get('classification_report', {}).get('macro avg', {}).get('recall', 0),
                'f1': metrics.get('classification_report', {}).get('macro avg', {}).get('f1-score', 0),
                'roc': metrics.get('roc_auc', 0),
                'cm': metrics.get('confusion_matrix', []),
                'epochs': len(results.get('training_history', {}).get('accuracy', [])),
                'report': metrics.get('classification_report', {})
            })
        return jsonify({'available': False})
    except Exception as e:
        return jsonify({'available': False})

@app.route('/results/<path:filename>')
def serve_results(filename):
    """Serve result images."""
    try:
        return send_from_directory('results', filename)
    except:
        return jsonify({'error': 'File not found'}), 404

if __name__ == '__main__':
    print("=" * 60)
    print("CG vs PG Classification Frontend")
    print("=" * 60)
    print("Model: mobilenet_v2_cg_pg_complete.keras")
    print("Accuracy: 91.35%")
    print("ROC AUC: 0.9726")
    print("=" * 60)
    print("Access at: http://localhost:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=True)
