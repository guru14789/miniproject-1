import os
# Force CPU usage to avoid GPU errors on Mac
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import cv2
import io
import time

# Configure TensorFlow for better compatibility
try:
    tf.config.set_visible_devices([], 'GPU')
except:
    pass

# Page configuration
st.set_page_config(
    page_title="EyeScreen AI - Multi-Disease Detection",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean, professional CSS for a medical dashboard look
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    :root {
        --primary-color: #2563eb;
        --secondary-color: #64748b;
        --success-color: #10b981;
        --warning-color: #f59e0b;
        --danger-color: #ef4444;
        --background-color: #f8fafc;
        --card-bg: #ffffff;
        --text-primary: #1e293b;
        --text-secondary: #64748b;
    }

    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Global App Style */
    .stApp {
        background-color: var(--background-color);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Layout Container */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 4rem;
        max-width: 1200px;
    }
    
    /* Hero Section */
    .hero-container {
        text-align: center;
        padding: 3rem 1rem;
        margin-bottom: 2rem;
        background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
        border-radius: 16px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        border: 1px solid #e2e8f0;
    }
    
    .hero-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 1rem;
        letter-spacing: -0.02em;
    }
    
    .hero-subtitle {
        font-size: 1.1rem;
        color: var(--text-secondary);
        max-width: 600px;
        margin: 0 auto;
        line-height: 1.6;
    }
    
    /* Upload Zone */
    .upload-container {
        background-color: var(--card-bg);
        border: 2px dashed #cbd5e1;
        border-radius: 12px;
        padding: 3rem 2rem;
        text-align: center;
        transition: all 0.3s ease;
        cursor: pointer;
    }
    
    .upload-container:hover {
        border-color: var(--primary-color);
        background-color: #eff6ff;
    }

    /* Result Cards */
    .disease-card {
        background: var(--card-bg);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        border: 1px solid #e2e8f0;
        transition: transform 0.2s ease;
    }
    
    .disease-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05);
    }
    
    .disease-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #f1f5f9;
    }
    
    .disease-name {
        font-size: 0.875rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-secondary);
    }
    
    .status-badge {
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    
    .diagnosis-text {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 0.5rem;
    }
    
    .confidence-text {
        font-size: 0.875rem;
        color: var(--text-secondary);
        margin-bottom: 1rem;
    }
    
    .recommendation-box {
        background-color: #f8fafc;
        border-radius: 8px;
        padding: 1rem;
        margin-top: 1rem;
        border-left: 4px solid var(--primary-color);
    }
    
    .rec-label {
        font-size: 0.75rem;
        font-weight: 700;
        color: var(--text-primary);
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    
    .rec-content {
        font-size: 0.9rem;
        color: var(--text-secondary);
        line-height: 1.5;
    }

    /* Status Colors */
    .status-normal { color: var(--success-color); }
    .status-warning { color: var(--warning-color); }
    .status-danger { color: var(--danger-color); }
    
    .bg-normal { background-color: #dcfce7; color: #166534; }
    .bg-warning { background-color: #fef3c7; color: #92400e; }
    .bg-danger { background-color: #fee2e2; color: #991b1b; }
    
    /* Buttons */
    .stButton > button {
        background-color: var(--primary-color);
        color: white;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        border: none;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2);
        transition: all 0.2s;
    }
    
    .stButton > button:hover {
        background-color: #1d4ed8;
        box-shadow: 0 6px 8px -1px rgba(37, 99, 235, 0.3);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    
    </style>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

DISEASE_CONFIG = {
    'Diabetic Retinopathy': {
        'model_files': ['multibranch_model_1.h5', 'cnn_model_1.h5', 'Model_DiabeticV3.h5'],
        'description': 'Detects signs of diabetic retinopathy including microaneurysms, hemorrhages, and exudates.',
        'classes': {
            0: {
                'name': 'No Diabetic Retinopathy',
                'short': 'No DR',
                'description': 'No signs of diabetic retinopathy detected.',
                'recommendation': 'Continue regular annual screening. Maintain healthy blood sugar levels.',
                'color_class': 'status-normal',
                'badge_class': 'bg-normal',
                'urgency': 'Routine'
            },
            1: {
                'name': 'Mild Diabetic Retinopathy',
                'short': 'Mild DR',
                'description': 'Early stage diabetic retinopathy detected.',
                'recommendation': 'Follow-up examination in 6-12 months recommended.',
                'color_class': 'status-warning',
                'badge_class': 'bg-warning',
                'urgency': 'Monitor'
            },
            2: {
                'name': 'Moderate Diabetic Retinopathy',
                'short': 'Moderate DR',
                'description': 'Moderate stage diabetic retinopathy detected.',
                'recommendation': 'Follow-up in 3-6 months. Consider treatment options.',
                'color_class': 'status-warning',
                'badge_class': 'bg-warning',
                'urgency': 'Important'
            },
            3: {
                'name': 'Severe Diabetic Retinopathy',
                'short': 'Severe DR',
                'description': 'Advanced diabetic retinopathy detected.',
                'recommendation': 'Urgent referral to ophthalmologist required within 1 week.',
                'color_class': 'status-danger',
                'badge_class': 'bg-danger',
                'urgency': 'Urgent'
            },
            4: {
                'name': 'Proliferative DR',
                'short': 'Proliferative',
                'description': 'Most severe stage diabetic retinopathy detected.',
                'recommendation': 'IMMEDIATE ophthalmologist consultation required.',
                'color_class': 'status-danger',
                'badge_class': 'bg-danger',
                'urgency': 'Emergency'
            }
        }
    },
    'Glaucoma': {
        'model_files': ['glaucoma_model.h5', 'glaucoma_v1.h5'],
        'description': 'Analyzes optic nerve head for signs of glaucomatous neuropathy.',
        'classes': {
            0: {
                'name': 'No Glaucoma Detected',
                'short': 'Healthy',
                'description': 'Optic nerve appears healthy.',
                'recommendation': 'Continue regular eye exams.',
                'color_class': 'status-normal',
                'badge_class': 'bg-normal',
                'urgency': 'Routine'
            },
            1: {
                'name': 'Glaucoma Detected',
                'short': 'Glaucoma',
                'description': 'Signs consistent with glaucoma detected.',
                'recommendation': 'Refer to ophthalmologist for visual field test.',
                'color_class': 'status-danger',
                'badge_class': 'bg-danger',
                'urgency': 'Urgent'
            }
        }
    },
    'Hypertension': {
        'model_files': ['final_hypertension_model.h5', 'hypertension_model.h5', 'hypertensive_retinopathy.h5'],
        'description': 'Detects vascular changes associated with systemic hypertension.',
        'classes': {
            0: {
                'name': 'No Hypertensive Retinopathy',
                'short': 'Normal',
                'description': 'Retinal vessels appear normal.',
                'recommendation': 'Continue monitoring blood pressure.',
                'color_class': 'status-normal',
                'badge_class': 'bg-normal',
                'urgency': 'Routine'
            },
            1: {
                'name': 'Hypertensive Retinopathy',
                'short': 'Detected',
                'description': 'Signs of hypertensive retinopathy detected.',
                'recommendation': 'Consult primary care physician for BP management.',
                'color_class': 'status-warning',
                'badge_class': 'bg-warning',
                'urgency': 'Important'
            }
        }
    }
}

# -----------------------------------------------------------------------------
# FUNCTIONS
# -----------------------------------------------------------------------------

@st.cache_resource
def load_all_models():
    """Load all available models for all diseases"""
    loaded_models = {}
    
    for disease_name, config in DISEASE_CONFIG.items():
        model = None
        for model_file in config['model_files']:
            if os.path.exists(model_file):
                try:
                    model = keras.models.load_model(model_file)
                    break
                except Exception as e:
                    print(f"Failed to load {model_file}: {e}")
        
        loaded_models[disease_name] = model
        
    return loaded_models

def preprocess_image(image, target_size=(224, 224)):
    """Preprocess fundus image for model prediction"""
    try:
        if image.mode != 'RGB':
            image = image.convert('RGB')
        img_array = np.array(image)
        img_resized = cv2.resize(img_array, target_size)
        if len(img_resized.shape) == 2:
            img_resized = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
        elif img_resized.shape[2] == 4:
            img_resized = cv2.cvtColor(img_resized, cv2.COLOR_RGBA2RGB)
        img_normalized = img_resized.astype('float32') / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        return img_batch
    except Exception as e:
        st.error(f"Error preprocessing image: {str(e)}")
        return None

def get_prediction(model, processed_image):
    """Get model prediction"""
    try:
        prediction = model.predict(processed_image, verbose=0)
        return prediction
    except Exception as e:
        return None

# -----------------------------------------------------------------------------
# MAIN APP
# -----------------------------------------------------------------------------

def main():
    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/2875/2875346.png", width=50)
        st.markdown("### EyeScreen AI")
        st.caption("v2.0.0 • Clinical Edition")
        
        st.markdown("---")
        
        st.markdown("#### System Status")
        models = load_all_models()
        for disease, model in models.items():
            status_color = "green" if model else "red"
            status_icon = "●"
            status_text = "Active" if model else "Offline"
            st.markdown(f"<span style='color:{status_color}'>{status_icon}</span> **{disease}**<br><small style='color:#666'>{status_text}</small>", unsafe_allow_html=True)
            st.markdown("")
            
        st.markdown("---")
        st.markdown("© 2025 EyeScreen AI")

    # Hero Section
    st.markdown("""
        <div class="hero-container">
            <h1 class="hero-title">Multi-Disease Eye Screening</h1>
            <p class="hero-subtitle">
                Advanced AI-powered analysis for early detection of Diabetic Retinopathy, Glaucoma, and Hypertension from fundus images.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Main Layout
    col1, col2 = st.columns([1, 1.5], gap="large")

    with col1:
        st.markdown("### 1. Upload Image")
        uploaded_file = st.file_uploader(
            "Upload Fundus Image",
            type=['jpg', 'jpeg', 'png'],
            label_visibility="collapsed"
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True, caption="Fundus Image Preview")
            
            st.markdown("### 2. Analysis")
            if st.button('Run Complete Screening', type='primary'):
                with st.spinner('Processing image through neural networks...'):
                    time.sleep(1.5) # UX delay
                    processed_img = preprocess_image(image)
                    
                    if processed_img is not None:
                        results = {}
                        for disease_name, model in models.items():
                            if model:
                                prediction = get_prediction(model, processed_img)
                                if prediction is not None:
                                    predicted_class = np.argmax(prediction[0])
                                    confidence = float(prediction[0][predicted_class]) * 100
                                    results[disease_name] = {
                                        'class': predicted_class,
                                        'confidence': confidence,
                                        'raw': prediction[0]
                                    }
                            else:
                                results[disease_name] = None
                        st.session_state['analysis_results'] = results
        else:
            st.markdown("""
                <div class="upload-container">
                    <div style="font-size: 2rem; margin-bottom: 1rem;">☁️</div>
                    <p style="font-weight: 600; color: #1e293b;">Click to Upload Fundus Image</p>
                    <p style="font-size: 0.9rem; color: #64748b;">Supports JPG, PNG (Max 200MB)</p>
                </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("### 3. Clinical Report")
        
        if 'analysis_results' in st.session_state:
            results = st.session_state['analysis_results']
            
            for disease_name, result in results.items():
                if result:
                    config = DISEASE_CONFIG[disease_name]['classes']
                    # Fallback
                    if result['class'] not in config:
                        res_info = config.get(0, {}) # Default to 0 if error
                        res_info.update({'name': 'Unknown Classification', 'description': 'Model output unclear.'})
                    else:
                        res_info = config[result['class']]
                    
                    st.markdown(f"""
                        <div class="disease-card">
                            <div class="disease-header">
                                <span class="disease-name">{disease_name}</span>
                                <span class="status-badge {res_info['badge_class']}">{result['confidence']:.1f}%</span>
                            </div>
                            
                            <div class="diagnosis-text {res_info['color_class']}">
                                {res_info['name']}
                            </div>
                            
                            <p style="color: #475569; margin: 0.5rem 0;">{res_info['description']}</p>
                            
                            <div class="recommendation-box">
                                <div class="rec-label">Recommendation</div>
                                <div class="rec-content">{res_info['recommendation']}</div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                     st.markdown(f"""
                        <div class="disease-card" style="opacity: 0.6; border-style: dashed;">
                            <div class="disease-header">
                                <span class="disease-name">{disease_name}</span>
                                <span class="status-badge" style="background: #e2e8f0; color: #64748b;">Offline</span>
                            </div>
                            <p style="color: #64748b;">Model not available. Please check system configuration.</p>
                        </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("Upload an image and run screening to generate the clinical report.")
            
            # Placeholder skeleton
            st.markdown("""
                <div style="opacity: 0.5; filter: blur(1px);">
                    <div class="disease-card">
                        <div class="disease-header">
                            <span class="disease-name">Diabetic Retinopathy</span>
                            <span class="status-badge" style="background: #e2e8f0; color: transparent;">Loading</span>
                        </div>
                        <div style="height: 20px; background: #e2e8f0; margin-bottom: 10px; border-radius: 4px;"></div>
                        <div style="height: 60px; background: #f1f5f9; border-radius: 4px;"></div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()