import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import json
import plotly.express as px
import pandas as pd

# Page config
st.set_page_config(
    page_title="Garbage Classification System",
    page_icon="🗑️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f8ff;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .confidence-high {
        background-color: #d4edda;
        color: #155724;
        padding: 0.5rem;
        border-radius: 5px;
        font-weight: bold;
    }
    .confidence-low {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.5rem;
        border-radius: 5px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load model and cache it for better performance"""
    try:
        model = tf.keras.models.load_model("best_garbage_cnn_v2.keras")
        with open("class_names_v2.json", "r") as f:
            class_names = json.load(f)
        return model, class_names
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

def predict_image(image, model, class_names):
    """Predict garbage type from image with TTA"""
    try:
        # Preprocess image 
        img = ImageOps.exif_transpose(image).convert("RGB")
        
        # Center crop to square
        w, h = img.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        img = img.crop((left, top, left + s, top + s))
        
        # Resize to model input size
        img = img.resize((224, 224))
        
        # Convert to array
        arr = np.array(img).astype("float32")
        x = np.expand_dims(arr, axis=0)
        
        # Test Time Augmentation (TTA)
        with st.spinner("Processing image..."):
            p1 = model.predict(x, verbose=0)[0]
            x_flip = x[:, :, ::-1, :]  
            p2 = model.predict(x_flip, verbose=0)[0]
            probs = (p1 + p2) / 2.0
        
        return probs, class_names
        
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return None, None

def create_probability_chart(probs, class_names):
    """Create a horizontal bar chart for probabilities"""
    df = pd.DataFrame({
        'Class': class_names,
        'Probability': probs,
        'Percentage': probs * 100
    })
    df = df.sort_values('Probability', ascending=True)
    
    fig = px.bar(
        df, 
        x='Probability', 
        y='Class',
        orientation='h',
        title="Classification Probabilities",
        labels={'Probability': 'Confidence Score', 'Class': 'Garbage Type'},
        color='Probability',
        color_continuous_scale='viridis'
    )
    fig.update_layout(
        height=300,
        showlegend=False,
        yaxis={'categoryorder': 'total ascending'}
    )
    return fig

# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">🗑️ Garbage Classification System</h1>', unsafe_allow_html=True)
    
    # Sidebar with info
    with st.sidebar:
        st.markdown("## About")
        st.write("""
        This AI system classifies waste images into three categories:
        - **Metal**: Cans, metal containers
        - **Organic**: Food waste, biodegradable materials  
        - **Plastic**: Bottles, containers, bags
        """)
        
        st.markdown("## Model Info")
        st.write("""
        - **Architecture**: MobileNetV2
        - **Input Size**: 224×224 pixels
        - **Features**: Test Time Augmentation
        - **Training**: Transfer Learning + Fine-tuning
        """)
        
        st.markdown("## Instructions")
        st.write("""
        1. Upload a clear image of waste/garbage
        2. Supported formats: JPG, JPEG, PNG
        3. Best results with well-lit, focused images
        4. Image will be automatically processed
        """)
    
    # Load model
    model, class_names = load_model()
    st.success(f"Model loaded successfully! Classes: {', '.join(class_names)}")
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image file", 
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of garbage/waste for classification"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Image info
            st.write(f"**Image size**: {image.size[0]} × {image.size[1]} pixels")
            st.write(f"**File size**: {len(uploaded_file.getvalue())/1024:.1f} KB")
    
    with col2:
        if uploaded_file is not None:
            st.markdown("### Classification Results")
            
            # Make prediction
            probs, classes = predict_image(image, model, class_names)
            
            if probs is not None:
                # Get top prediction
                top_idx = np.argmax(probs)
                prediction = classes[top_idx]
                confidence = probs[top_idx]
                
                # Display main prediction
                confidence_class = "confidence-high" if confidence > 0.6 else "confidence-low"
                confidence_text = "High Confidence" if confidence > 0.6 else "Low Confidence"
                
                st.markdown(f"""
                <div class="prediction-box">
                    <h2>Predicted Class: {prediction}</h2>
                    <div class="{confidence_class}">
                        Confidence: {confidence:.1%} ({confidence_text})
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Detailed results
                st.markdown("### Detailed Probabilities")
                for i, (class_name, prob) in enumerate(zip(classes, probs)):
                    st.write(f"**{class_name}**: {prob:.1%}")
                    st.progress(float(prob))
                
                # Probability chart
                fig = create_probability_chart(probs, classes)
                st.plotly_chart(fig, use_container_width=True)
                
                # Additional info based on prediction
                st.markdown("### Disposal Guidelines")
                if prediction.lower() == "metal":
                    st.info("♻️ **Metal waste** can typically be recycled. Clean containers before recycling.")
                elif prediction.lower() == "organic":
                    st.info("🌱 **Organic waste** can be composted or disposed of in organic waste bins.")
                elif prediction.lower() == "plastic":
                    st.info("♻️ **Plastic waste** - check recycling codes. Clean before recycling when possible.")
        else:
            st.markdown("### 📤 Upload an image to get started")
            st.write("Select an image file using the uploader on the left to classify your garbage.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        Built with Streamlit • Powered by TensorFlow • Model: MobileNetV2
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()