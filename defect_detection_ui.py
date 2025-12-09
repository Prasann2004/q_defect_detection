import streamlit as st
import cv2
import numpy as np
import os
from pathlib import Path
import tempfile
from utils import quanv, complexModel
from PIL import Image

# Set page config
st.set_page_config(
    page_title="Quantum Defect Detection System", 
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🔬"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        font-weight: 600;
    }
    .upload-text {
        text-align: center;
        padding: 2rem;
        border: 2px dashed #4CAF50;
        border-radius: 10px;
        background-color: #f0f8f0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .success-box {
        padding: 1rem;
        border-radius: 10px;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .info-box {
        padding: 1rem;
        border-radius: 10px;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
    }
    h1 {
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        font-weight: 800 !important;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    </style>
    """, unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return complexModel()

def preprocess_image(image_path):
    """Preprocess image to 64x64 grayscale"""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (64, 64))
    img = img / 255.0  # Normalize
    img = np.expand_dims(img, axis=-1)  # Add channel dimension
    return img

def process_frame(image, model):
    """Process a single frame through quantum convolution and model"""
    # Apply quantum convolution
    quantum_output = quanv(image)
    
    # Predict using the model
    quantum_output_expanded = np.expand_dims(quantum_output, axis=0)
    prediction = model.predict(quantum_output_expanded, verbose=0)
    print(prediction)
    predicted_class = np.argmax(prediction[0])
    confidence = prediction[0][predicted_class]
    
    return predicted_class, confidence

def create_video_from_frames(frame_files, model, output_path, fps=10):
    """Create video with predictions overlaid on frames"""
    if not frame_files:
        return None
    
    # Read first frame to get dimensions
    first_frame = cv2.imread(str(frame_files[0]))
    if first_frame is None:
        return None
    
    height, width = first_frame.shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    frame_placeholder = st.empty()  # Placeholder for streaming frames
    
    results = []
    
    for idx, frame_path in enumerate(frame_files):
        # Read original frame for display
        display_frame = cv2.imread(str(frame_path))
        
        # Preprocess for model
        processed_img = preprocess_image(frame_path)
        
        if processed_img is not None and display_frame is not None:
            # Get prediction
            predicted_class, confidence = process_frame(processed_img, model)
            
            # Prepare overlay text
            label = "DEFECT" if predicted_class == 1 else "NO DEFECT"
            color = (0, 0, 255) if predicted_class == 1 else (0, 255, 0)  # Red for defect, Green for no defect
            
            # Add text overlay to frame
            cv2.putText(display_frame, f"{label}: {confidence:.2%}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(display_frame, f"Frame: {idx + 1}/{len(frame_files)}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Write frame to video
            out.write(display_frame)
            
            # Display the processed frame in real-time
            display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(display_frame_rgb, caption=f"Processing Frame {idx + 1}/{len(frame_files)} - {label}", use_container_width=True)
            
            # Store results
            results.append({
                'frame': idx + 1,
                'filename': frame_path.name,
                'prediction': label,
                'confidence': confidence
            })
        
        # Update progress
        progress = (idx + 1) / len(frame_files)
        progress_bar.progress(progress)
        status_text.text(f"Processing frame {idx + 1}/{len(frame_files)}...")
    
    out.release()
    progress_bar.empty()
    status_text.empty()
    frame_placeholder.empty()  # Clear the streaming placeholder
    
    return results

def main():
    # Header
    st.markdown("<h1>🔬 Quantum Defect Detection System</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Advanced defect detection using quantum convolution and deep learning</p>", unsafe_allow_html=True)
    
    # Add visual separator
    st.markdown("---")
    
    # Sidebar for settings and info
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/artificial-intelligence.png", width=80)
        st.title("⚙️ Settings")
        
        fps = st.slider("🎬 Output Video FPS", min_value=1, max_value=30, value=10, 
                       help="Frames per second for the output video")
        
        st.markdown("---")
        st.subheader("📊 System Info")
        st.info("**Model**: Quantum Convolutional Neural Network\n\n**Qubits**: 16\n\n**Status**: Ready ✅")
        
        st.markdown("---")
        st.subheader("📖 How to Use")
        st.markdown("""
        1. Enter the folder path containing your frame images
        2. Click **Load Frames** to preview
        3. Click **Process Frames** to analyze
        4. Download the annotated video
        """)
    
    # Main content area with tabs
    tab1, tab2, tab3 = st.tabs(["📁 Input & Processing", "🎥 Results", "📈 Analytics"])
    
    with tab1:
        col1, col2 = st.columns([1, 1], gap="large")
        
        with col1:
            st.subheader("📂 Load Frame Images")
            
            # Folder input with better styling
            folder_path = st.text_input(
                "Folder Path",
                placeholder="/path/to/your/frames",
                help="Enter the absolute path to the folder containing your frame images",
                label_visibility="collapsed"
            )
            
            st.caption("Supported formats: JPG, JPEG, PNG, BMP, TIFF")
            
            load_col1, load_col2 = st.columns([3, 1])
            with load_col1:
                load_button = st.button("🔍 Load Frames", type="primary", use_container_width=True)
            with load_col2:
                if st.button("🗑️ Clear", use_container_width=True):
                    if 'frame_files' in st.session_state:
                        del st.session_state.frame_files
                    if 'results' in st.session_state:
                        del st.session_state.results
                    if 'video_path' in st.session_state:
                        del st.session_state.video_path
                    st.rerun()
            
            if load_button:
                if folder_path and os.path.isdir(folder_path):
                    with st.spinner("🔄 Loading frames..."):
                        # Get all image files
                        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
                        frame_files = sorted([
                            Path(folder_path) / f for f in os.listdir(folder_path)
                            if Path(f).suffix.lower() in image_extensions
                        ])
                        
                        if frame_files:
                            st.session_state.frame_files = frame_files
                            st.markdown(f"""
                                <div class='success-box'>
                                    <strong>✅ Success!</strong> Loaded {len(frame_files)} frames
                                </div>
                            """, unsafe_allow_html=True)
                            
                            # Display sample frames in a grid
                            st.markdown("### 🖼️ Frame Preview")
                            num_samples = min(6, len(frame_files))
                            sample_cols = st.columns(3)
                            for i in range(num_samples):
                                with sample_cols[i % 3]:
                                    img = Image.open(frame_files[i])
                                    st.image(img, caption=f"Frame {i+1}", use_container_width=True)
                        else:
                            st.error("❌ No image files found in the specified folder")
                else:
                    st.error("❌ Invalid folder path. Please check and try again.")
        
        with col2:
            st.subheader("🚀 Process & Analyze")
            
            if 'frame_files' in st.session_state and st.session_state.frame_files:
                # Show frame count in a metric style
                st.markdown(f"""
                    <div class='info-box'>
                        <h3 style='margin:0; color: #0c5460;'>📊 Ready to Process</h3>
                        <h2 style='margin:0; color: #0c5460;'>{len(st.session_state.frame_files)} Frames</h2>
                    </div>
                """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                if st.button("🎯 Start Processing", type="primary", use_container_width=True):
                    with st.spinner("🔄 Initializing quantum model..."):
                        model = load_model()
                    
                    st.info(f"⚙️ Processing {len(st.session_state.frame_files)} frames with quantum convolution...")
                    
                    # Create temporary output file
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                        output_path = tmp_file.name
                    
                    # Process frames and create video
                    results = create_video_from_frames(
                        st.session_state.frame_files, 
                        model, 
                        output_path, 
                        fps
                    )
                    
                    if results:
                        st.session_state.results = results
                        st.session_state.video_path = output_path
                        st.balloons()
                        st.success("✅ Processing complete! Check the Results tab.")
                        st.rerun()
                    else:
                        st.error("❌ Error processing frames")
            else:
                st.markdown("""
                    <div class='info-box'>
                        <h3 style='margin:0; color: #0c5460;'>⬅️ Load Frames First</h3>
                        <p style='margin:0; color: #0c5460;'>Enter a folder path and click "Load Frames" to get started</p>
                    </div>
                """, unsafe_allow_html=True)
    
    with tab2:
        # Display results
        if 'video_path' in st.session_state and os.path.exists(st.session_state.video_path):
            st.subheader("🎬 Processed Video with Annotations")
            
            col1, col2 = st.columns([2, 1], gap="large")
            
            with col1:
                with open(st.session_state.video_path, 'rb') as video_file:
                    video_bytes = video_file.read()
                    st.video(video_bytes)
                
                # Download button with icon
                st.download_button(
                    label="📥 Download Processed Video",
                    data=video_bytes,
                    file_name="quantum_defect_detection_output.mp4",
                    mime="video/mp4",
                    use_container_width=True
                )
            
            with col2:
                st.subheader("📊 Quick Stats")
                if 'results' in st.session_state:
                    results = st.session_state.results
                    
                    defect_count = sum(1 for r in results if r['prediction'] == 'DEFECT')
                    no_defect_count = len(results) - defect_count
                    defect_rate = (defect_count / len(results)) * 100
                    
                    # Metrics with custom styling
                    st.metric("Total Frames Analyzed", len(results), delta=None)
                    st.metric("Defects Detected", defect_count, delta=f"{defect_rate:.1f}%")
                    st.metric("Clean Frames", no_defect_count, delta=f"{100-defect_rate:.1f}%")
                    
                    # Progress ring
                    st.markdown("### 🎯 Detection Summary")
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.markdown(f"""
                            <div style='text-align: center; padding: 1rem; background: #ff4444; border-radius: 10px; color: white;'>
                                <h2 style='margin: 0;'>{defect_count}</h2>
                                <p style='margin: 0;'>🔴 Defects</p>
                            </div>
                        """, unsafe_allow_html=True)
                    with col_b:
                        st.markdown(f"""
                            <div style='text-align: center; padding: 1rem; background: #00C851; border-radius: 10px; color: white;'>
                                <h2 style='margin: 0;'>{no_defect_count}</h2>
                                <p style='margin: 0;'>🟢 Clean</p>
                            </div>
                        """, unsafe_allow_html=True)
        else:
            st.info("📊 No results yet. Process some frames in the Input & Processing tab to see results here.")
    
    with tab3:
        if 'results' in st.session_state:
            results = st.session_state.results
            
            st.subheader("📈 Detailed Frame Analysis")
            
            # Create a DataFrame for better display
            import pandas as pd
            df = pd.DataFrame(results)
            df['confidence'] = df['confidence'].apply(lambda x: f"{x:.2%}")
            
            # Color code the predictions
            def highlight_defects(row):
                if row['prediction'] == 'DEFECT':
                    return ['background-color: #ffcccc'] * len(row)
                else:
                    return ['background-color: #ccffcc'] * len(row)
            
            styled_df = df.style.apply(highlight_defects, axis=1)
            st.dataframe(styled_df, use_container_width=True, height=400)
            
            # Download results as CSV
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name="defect_detection_results.csv",
                mime="text/csv",
                use_container_width=True
            )
            
            # Show confidence distribution
            st.markdown("### 📊 Confidence Distribution")
            confidence_values = [r['confidence'] for r in results]
            avg_confidence = np.mean(confidence_values)
            st.metric("Average Confidence", f"{avg_confidence:.2%}")
            
            # Show frame by frame results
            with st.expander("🔍 View Frame-by-Frame Results", expanded=False):
                for result in results:
                    if result['prediction'] == 'DEFECT':
                        st.markdown(f"🔴 **Frame {result['frame']}**: DEFECT detected ({result['confidence']:.2%} confidence)")
                    else:
                        st.markdown(f"🟢 **Frame {result['frame']}**: No defect ({result['confidence']:.2%} confidence)")
        else:
            st.info("📊 No analytics available yet. Process frames to see detailed analytics here.")

if __name__ == "__main__":
    main()
