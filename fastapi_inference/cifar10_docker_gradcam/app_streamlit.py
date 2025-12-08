import streamlit as st
import requests
from PIL import Image
import io
import base64
import plotly.graph_objects as go
import pandas as pd
import os 

# API configuration - read from environment variable
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Page config
st.set_page_config(
    page_title="CIFAR-10 Image Classifier",
    page_icon="",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

def check_api_health():
    """Check if API is running"""
    try:
        response = requests.get(f"{API_URL}/")
        return response.status_code == 200
    except:
        return False

def predict_image(image_file):
    """Send image to API for prediction"""
    files = {"file": ("image.jpg", image_file, "image/jpeg")}
    response = requests.post(f"{API_URL}/predict", files=files)
    
    if response.status_code == 200:
        return response.json()
    else:
        st.error(f"Prediction failed: {response.text}")
        return None

def plot_probabilities(probs_dict):
    """Create bar chart of class probabilities"""
    classes = list(probs_dict.keys())
    probs = list(probs_dict.values())
    
    # Sort by probability
    sorted_pairs = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    classes, probs = zip(*sorted_pairs)
    
    fig = go.Figure(data=[
        go.Bar(
            x=probs,
            y=classes,
            orientation='h',
            marker=dict(
                color=probs,
                colorscale='Viridis',
                showscale=False
            ),
            text=[f"{p:.2%}" for p in probs],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Class Probabilities",
        xaxis_title="Confidence",
        yaxis_title="Class",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return fig

# Main app
def main():
    st.markdown('<h1 class="main-header"> CIFAR-10 Image Classifier</h1>', 
                unsafe_allow_html=True)
    
    # Check API health
    with st.sidebar:
        st.header("System Status")
        api_status = check_api_health()
        
        if api_status:
            st.success(" API is running")
        else:
            st.error(" API is not running")
            st.info("Start the API with:\n```uvicorn api:app --reload```")
            return
        
        st.markdown("---")
        st.header("About")
        st.info(
            "This app classifies images into 10 CIFAR-10 categories:\n\n"
            " Airplane\n"
            " Automobile\n"
            " Bird\n"
            " Cat\n"
            " Deer\n"
            " Dog\n"
            " Frog\n"
            " Horse\n"
            " Ship\n"
            " Truck"
        )
    
    # Main content
    st.subheader("Upload Image")
    
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=['jpg', 'jpeg', 'png'],
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        if st.button(" Classify", type="primary"):
            with st.spinner("Analyzing image..."):
                # Reset file pointer
                uploaded_file.seek(0)
                result = predict_image(uploaded_file)
                
                if result:
                    st.session_state['result'] = result
                    st.session_state['original_image'] = image
        
        # Display images side by side
        if 'result' in st.session_state and 'original_image' in st.session_state:
            st.subheader("Visual Analysis")
            
            img_col1, img_col2 = st.columns(2)
            
            with img_col1:
                st.markdown("**Original Image**")
                st.image(st.session_state['original_image'], width=None)
            
            with img_col2:
                st.markdown("**Grad-CAM Heatmap**")
                # Decode base64 overlay
                result = st.session_state['result']
                if 'gradcam_overlay' in result:
                    overlay_bytes = base64.b64decode(result['gradcam_overlay'])
                    overlay_image = Image.open(io.BytesIO(overlay_bytes))
                    st.image(overlay_image, width=None)
                else:
                    st.warning("Grad-CAM overlay not available")
        
        # Prediction Results
        if 'result' in st.session_state:
            result = st.session_state['result']
            
            st.subheader("Prediction Results")
            
            # Prediction box
            confidence = result['confidence']
            predicted_class = result['predicted_class']
            
            # Confidence styling
            if confidence > 0.8:
                conf_class = "confidence-high"
                conf_emoji = ""
            elif confidence > 0.5:
                conf_class = "confidence-medium"
                conf_emoji = ""
            else:
                conf_class = "confidence-low"
                conf_emoji = ""
            
            st.markdown(f"""
            <div class="prediction-box">
                <h2>{conf_emoji} Prediction: {predicted_class.upper()}</h2>
                <h3 class="{conf_class}">Confidence: {confidence:.2%}</h3>
            </div>
            """, unsafe_allow_html=True)
            
            # Probability chart
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.plotly_chart(
                    plot_probabilities(result['all_probabilities']),
                    use_container_width=True
                )
            
            with col2:
                # Detailed probabilities
                with st.expander(" View All Class Probabilities"):
                    probs_df = pd.DataFrame(
                        result['all_probabilities'].items(),
                        columns=['Class', 'Probability']
                    )
                    probs_df['Probability'] = probs_df['Probability'].apply(lambda x: f"{x:.4f}")
                    probs_df = probs_df.sort_values('Probability', ascending=False)
                    st.dataframe(probs_df, use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()
