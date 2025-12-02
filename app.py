from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
from bson import ObjectId
import json
import os
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import io

app = Flask(__name__)
CORS(app)

# Set static port
PORT = 5000

# MongoDB connection
try:
    # Try to import config for MongoDB Atlas
    try:
        from config import MONGO_URI
    except ImportError:
        # Fallback to environment variable or local MongoDB
        MONGO_URI = os.getenv('MONGO_URI', 'mongodb://localhost:27017/')
    
    print(f"🔌 Connecting to MongoDB...")
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=10000)
    client.server_info()  # Test connection
    db = client['blueprint_designer']
    blueprints_collection = db['blueprints']
    print("✅ MongoDB connected successfully!")
    print(f"📦 Database: blueprint_designer")
    print(f"📄 Collection: blueprints")
except Exception as e:
    print(f"❌ MongoDB connection failed: {e}")
    print("⚠️  Running in demo mode (data won't persist)")
    print("💡 To fix: Update backend/config.py with your MongoDB Atlas credentials")
    client = None
    db = None
    blueprints_collection = None

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Helper function to convert ObjectId to string
def serialize_blueprint(blueprint):
    blueprint['_id'] = str(blueprint['_id'])
    return blueprint

# CNN Model for Image Analysis
def create_cnn_model():
    """Create a CNN model for building image analysis"""
    model = keras.Sequential([
        keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(128, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(8, activation='softmax')  # 8 building types
    ])
    return model

# Initialize CNN model (simplified version - in production, load pre-trained model)
cnn_model = None
building_types = ['House', 'Mall', 'Skyscraper', 'School', 'Industry', 'College', 'Restaurant', 'Hotel']

def predict_building_type(image):
    """Predict building type from image using CNN"""
    global cnn_model
    
    if cnn_model is None:
        cnn_model = create_cnn_model()
        # Note: In production, load a pre-trained model here
        # cnn_model.load_weights('ml_models/building_classifier.h5')
    
    # Preprocess image
    img = Image.open(io.BytesIO(image)).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predict (using mock predictions for now - replace with actual trained model)
    predictions = np.random.rand(1, 8)  # Mock predictions
    predictions = predictions / np.sum(predictions)  # Normalize
    
    predicted_class = np.argmax(predictions[0])
    building_type = building_types[predicted_class]
    
    return building_type, predictions[0]

def generate_components_from_image(building_type):
    """Generate 3D components based on building type"""
    components = []
    
    # Generate components based on building type
    if building_type == 'House':
        components = [
            {'id': 'comp-1', 'type': 'box', 'position': [0, 0.5, 0], 'scale': [4, 3, 4], 'rotation': [0, 0, 0], 'color': '#3b82f6'},
            {'id': 'comp-2', 'type': 'box', 'position': [0, 3.5, 0], 'scale': [4.5, 1, 4.5], 'rotation': [0, 0, 0], 'color': '#ef4444'},
        ]
    elif building_type == 'Mall':
        components = [
            {'id': 'comp-1', 'type': 'box', 'position': [0, 2, 0], 'scale': [10, 4, 8], 'rotation': [0, 0, 0], 'color': '#8b5cf6'},
            {'id': 'comp-2', 'type': 'box', 'position': [0, 6, 0], 'scale': [10, 4, 8], 'rotation': [0, 0, 0], 'color': '#8b5cf6'},
        ]
    elif building_type == 'Skyscraper':
        components = [
            {'id': 'comp-1', 'type': 'box', 'position': [0, 10, 0], 'scale': [3, 20, 3], 'rotation': [0, 0, 0], 'color': '#6366f1'},
        ]
    else:
        # Default components
        components = [
            {'id': 'comp-1', 'type': 'box', 'position': [0, 1, 0], 'scale': [5, 4, 5], 'rotation': [0, 0, 0], 'color': '#3b82f6'},
        ]
    
    return components

# Routes

@app.route('/api/blueprints', methods=['GET'])
def get_blueprints():
    """Get all blueprints"""
    try:
        if blueprints_collection is None:
            return jsonify([])
        blueprints = list(blueprints_collection.find())
        return jsonify([serialize_blueprint(bp) for bp in blueprints])
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/blueprints/<id>', methods=['GET'])
def get_blueprint(id):
    """Get a single blueprint by ID"""
    try:
        if blueprints_collection is None:
            return jsonify({'error': 'MongoDB not connected'}), 503
        blueprint = blueprints_collection.find_one({'_id': ObjectId(id)})
        if blueprint:
            return jsonify(serialize_blueprint(blueprint))
        return jsonify({'error': 'Blueprint not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/blueprints', methods=['POST'])
def create_blueprint():
    """Create a new blueprint"""
    try:
        data = request.json
        blueprint = {
            'name': data.get('name', 'Untitled'),
            'type': data.get('type', 'House'),
            'components': data.get('components', []),
        }
        if blueprints_collection is None:
            import uuid
            blueprint['_id'] = str(uuid.uuid4())
            return jsonify(blueprint), 201
        result = blueprints_collection.insert_one(blueprint)
        blueprint['_id'] = str(result.inserted_id)
        return jsonify(blueprint), 201
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/blueprints/<id>', methods=['PUT'])
def update_blueprint(id):
    """Update a blueprint"""
    try:
        if blueprints_collection is None:
            return jsonify({'error': 'MongoDB not connected'}), 503
        data = request.json
        update_data = {
            'name': data.get('name'),
            'type': data.get('type'),
            'components': data.get('components'),
        }
        result = blueprints_collection.update_one(
            {'_id': ObjectId(id)},
            {'$set': update_data}
        )
        if result.modified_count:
            blueprint = blueprints_collection.find_one({'_id': ObjectId(id)})
            return jsonify(serialize_blueprint(blueprint))
        return jsonify({'error': 'Blueprint not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/blueprints/<id>', methods=['DELETE'])
def delete_blueprint(id):
    """Delete a blueprint"""
    try:
        if blueprints_collection is None:
            return jsonify({'error': 'MongoDB not connected'}), 503
        result = blueprints_collection.delete_one({'_id': ObjectId(id)})
        if result.deleted_count:
            return jsonify({'message': 'Blueprint deleted successfully'})
        return jsonify({'error': 'Blueprint not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analyze-image', methods=['POST'])
def analyze_image():
    """Analyze uploaded image and generate 3D blueprint"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            # Read image data
            image_data = file.read()
            
            # Predict building type
            building_type, confidence = predict_building_type(image_data)
            
            # Generate components
            components = generate_components_from_image(building_type)
            
            return jsonify({
                'buildingType': building_type,
                'confidence': float(confidence[np.argmax(confidence)]),
                'components': components,
                'message': f'Detected as {building_type}'
            })
        
        return jsonify({'error': 'Invalid file type'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai-generate', methods=['POST'])
def ai_generate():
    """Generate AI-driven design based on description"""
    try:
        data = request.json
        building_type = data.get('buildingType', 'House')
        description = data.get('description', '')
        
        # Generate components based on building type and description
        components = generate_components_from_image(building_type)
        
        # Add more components based on description keywords
        if 'modern' in description.lower():
            components.append({
                'id': f'comp-{len(components)+1}',
                'type': 'box',
                'position': [2, 2, 2],
                'scale': [1, 2, 1],
                'rotation': [0, 45, 0],
                'color': '#10b981'
            })
        
        if 'floor' in description.lower() or 'story' in description.lower():
            # Add multiple floors
            for i in range(1, 3):
                components.append({
                    'id': f'comp-floor-{i}',
                    'type': 'box',
                    'position': [0, i*3, 0],
                    'scale': [4, 0.2, 4],
                    'rotation': [0, 0, 0],
                    'color': '#64748b'
                })
        
        # Generate features based on description
        features = []
        if 'open' in description.lower():
            features.append('Open floor plan')
        if 'window' in description.lower():
            features.append('Large windows')
        if 'kitchen' in description.lower():
            features.append('Spacious kitchen')
        if 'sustainable' in description.lower() or 'green' in description.lower():
            features.append('Eco-friendly design')
        
        return jsonify({
            'buildingType': building_type,
            'description': description,
            'components': components,
            'features': features if features else ['Standard design features'],
            'message': 'Design generated successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'API is running'})

if __name__ == '__main__':
    print("=" * 50)
    print("Starting Flask server...")
    print(f"API will be available at http://localhost:{PORT}")
    print("=" * 50)
    app.run(host='0.0.0.0', port=PORT)
    app.run(debug=True, host='0.0.0.0', port=5000)

