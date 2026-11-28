import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("plant_disease_model.keras")

class_names = [
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight"
]

st.title("Smart Agriculture")
st.subheader("Plant Disease Detection System")

st.write("Upload a Tomato leaf image to detect its condition.")

uploaded_file = st.file_uploader(
    "Choose a Tomato Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image")

    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    st.success("Prediction: " + predicted_class)
    st.write("Confidence:", round(float(confidence), 2), "%")
