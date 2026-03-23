import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np


model = tf.keras.models.load_model("model/cnn_cats_dogs.h5")


st.title("🐶🐱 Cat vs Dog Classifier")
st.write("Upload an image and the AI will predict whether it's a Cat or Dog.")


uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Image", use_column_width=True)

    
    img = image.resize((120, 120))     
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    
    prediction = model.predict(img_array)

    confidence = float(prediction[0][0])

    
    if confidence > 0.5:
        st.success(f"🐶 Dog ({confidence*100:.2f}% confidence)")
    else:
        st.success(f"🐱 Cat ({(1-confidence)*100:.2f}% confidence)")