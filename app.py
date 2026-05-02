import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import tempfile
import os

# GTSRB 43 Classes mapping
classes = {
    0: 'Speed limit (20km/h)', 1: 'Speed limit (30km/h)', 2: 'Speed limit (50km/h)',
    3: 'Speed limit (60km/h)', 4: 'Speed limit (70km/h)', 5: 'Speed limit (80km/h)',
    6: 'End of speed limit (80km/h)', 7: 'Speed limit (100km/h)', 8: 'Speed limit (120km/h)',
    9: 'No passing', 10: 'No passing for vehicles over 3.5 metric tons',
    11: 'Right-of-way at the next intersection', 12: 'Priority road', 13: 'Yield',
    14: 'Stop', 15: 'No vehicles', 16: 'Vehicles over 3.5 metric tons prohibited',
    17: 'No entry', 18: 'General caution', 19: 'Dangerous curve to the left',
    20: 'Dangerous curve to the right', 21: 'Double curve', 22: 'Bumpy road',
    23: 'Slippery road', 24: 'Road narrows on the right', 25: 'Road work',
    26: 'Traffic signals', 27: 'Pedestrians', 28: 'Children crossing',
    29: 'Bicycles crossing', 30: 'Beware of ice/snow', 31: 'Wild animals crossing',
    32: 'End of all speed and passing limits', 33: 'Turn right ahead',
    34: 'Turn left ahead', 35: 'Ahead only', 36: 'Go straight or right',
    37: 'Go straight or left', 38: 'Keep right', 39: 'Keep left',
    40: 'Roundabout mandatory', 41: 'End of no passing',
    42: 'End of no passing by vehicles over 3.5 metric tons'
}

@st.cache_resource
def load_keras_model():
    return tf.keras.models.load_model('gtsrb_final.keras')

model = load_keras_model()

def apply_clahe(img_rgb):
    """Applies CLAHE enhancement to an RGB image to match training data."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

def preprocess_image(image_array):
    """Resize to 32x32, apply CLAHE, and normalize."""
    img = cv2.resize(image_array, (32, 32))
    img = apply_clahe(img)
    img = np.expand_dims(img, axis=0)
    img = img.astype(np.float32) / 255.0
    return img

def predict_sign(image_array):
    processed_img = preprocess_image(image_array)
    predictions = model.predict(processed_img, verbose=0)
    class_idx = np.argmax(predictions)
    confidence = np.max(predictions)
    return classes[class_idx], confidence

def find_sign_rois(frame_rgb):
    """Detects Red and Blue regions that are roughly square-shaped."""
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)

    # 1. Mask for Red
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)

    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)

    # 2. Mask for Blue
    lower_blue = np.array([100, 100, 50])
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # Combine all masks
    mask = mask_red1 + mask_red2 + mask_blue

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rois = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 400: 
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / h
            
            if 0.7 <= aspect_ratio <= 1.3:
                padding = 5
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(frame_rgb.shape[1], x + w + padding)
                y2 = min(frame_rgb.shape[0], y + h + padding)

                cropped_sign = frame_rgb[y1:y2, x1:x2]
                rois.append(cropped_sign)
                
    return rois

st.title("Traffic Sign Classifier 🚦")
st.write("Upload an image or video to classify traffic signs.")

uploaded_file = st.file_uploader("Choose an image or video...", type=["jpg", "jpeg", "png", "mp4", "avi", "mov"])

if uploaded_file is not None:
    
    # -------------------
    # IMAGE PROCESSING
    # -------------------
    if "image" in uploaded_file.type:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        st.write("Classifying...")
        
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        if len(image_array.shape) == 2:
             image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
        elif image_array.shape[-1] == 4:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGBA2RGB)
            
        sign_name, conf = predict_sign(image_array)
        st.success(f"Prediction: **{sign_name}** (Confidence: {conf*100:.2f}%)")

    # -------------------
    # VIDEO PROCESSING
    # -------------------
    elif "video" in uploaded_file.type:
        st.video(uploaded_file)
        st.write("Scanning video for traffic signs... This will take a moment.")
        
        # Save video to a temporary file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") 
        tfile.write(uploaded_file.read())
        
        # CRITICAL FIX FOR WINDOWS: Close the file so Windows doesn't lock it
        tfile.close() 
        
        cap = cv2.VideoCapture(tfile.name)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0 or np.isnan(fps):
            fps = 30 
            
        frame_count = 0
        detected_signs = []
        
        progress_bar = st.progress(0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Process 1 frame every second (to keep things fast)
            if frame_count % int(fps) == 0:
                timestamp_sec = frame_count / fps
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Search the frame for potential signs
                potential_signs = find_sign_rois(rgb_frame)
                
                # If signs are found, pass only those crops to the model
                for cropped_sign in potential_signs:
                    if cropped_sign.size == 0: continue
                        
                    sign_name, conf = predict_sign(cropped_sign)
                    
                    # Log if confidence is high
                    if conf > 0.70:
                        time_str = f"{int(timestamp_sec // 60):02d}:{int(timestamp_sec % 60):02d}"
                        detected_signs.append(f"[{time_str}] - Detected: {sign_name} (Confidence: {conf*100:.1f}%)")
            
            frame_count += 1
            if total_frames > 0:
                progress_bar.progress(min(frame_count / total_frames, 1.0))
                
        cap.release()
        os.remove(tfile.name) # Safely delete the temporary file now
        
        st.success("Video processing complete!")
        
        if detected_signs:
            # Remove duplicates from the same second
            unique_logs = list(dict.fromkeys(detected_signs))
            txt_content = "\n".join(unique_logs)
            st.text_area("Detected Signs Log", txt_content, height=200)
            
            st.download_button(
                label="Download Results as TXT",
                data=txt_content,
                file_name="traffic_signs_detected.txt",
                mime="text/plain"
            )
        else:
            st.warning("No traffic signs detected in this video.")