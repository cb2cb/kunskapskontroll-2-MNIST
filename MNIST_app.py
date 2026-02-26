import streamlit as st
from streamlit_drawable_canvas import st_canvas
import joblib
import numpy as np
import cv2

# 1. Ladda modellen och scalern
@st.cache_resource
def load_data():
    model = joblib.load('mnist_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_data()

st.title("Siffer-igenkänning (MNIST-Standard)")
st.write("Rita en siffra centralt och stort för bäst resultat!")

# 2. Skapa ritytan
canvas_result = st_canvas(
    fill_color="rgba(255, 165, 0, 0.3)",
    stroke_width=20,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

def preprocess_mnist(raw_image):
    # Gråskala
    gray = cv2.cvtColor(raw_image.astype('uint8'), cv2.COLOR_RGBA2GRAY)
    
    # Hitta bounding box
    coords = cv2.findNonZero(gray)
    if coords is None:
        return np.zeros((28, 28))
    
    x, y, w, h = cv2.boundingRect(coords)
    digit_roi = gray[y:y+h, x:x+w]
    
    # Storleks-normalisering till 20x20
    aspect_ratio = w / h
    if w > h:
        new_w = 20
        new_h = int(20 / aspect_ratio)
    else:
        new_h = 20
        new_w = int(20 * aspect_ratio)
    
    digit_rescaled = cv2.resize(digit_roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Centrera i en 28x28 bild
    final_img = np.zeros((28, 28))
    start_x = (28 - new_w) // 2
    start_y = (28 - new_h) // 2
    final_img[start_y:start_y+new_h, start_x:start_x+new_w] = digit_rescaled
    
    return final_img

# 3. När användaren har ritat något
if canvas_result.image_data is not None:
    # Vi processar bilden i bakgrunden (st.image är borttagen här)
    processed_img = preprocess_mnist(canvas_result.image_data)
    
    if st.button('Förutsäg siffra'):
        # Omforma till 784 features
        features = processed_img.reshape(1, -1)
        
        # Skala datan
        features_scaled = scaler.transform(features)
        
        # Prediktion
        prediction = model.predict(features_scaled)
        probability = model.predict_proba(features_scaled)
        
        st.header(f"Resultat: {prediction[0]}")
        st.bar_chart(probability[0])