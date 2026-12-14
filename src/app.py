import keras
import numpy as np
import streamlit as st
from PIL import Image

from model import IMAGE_SIZE

THRESHOLD = 0.5  # A score at or above this counts as a cliff


# Load the trained model only once, not every time the page refreshes
@st.cache_resource
def load_classifier():
    return keras.saving.load_model("models/practice_classifier.keras")


st.title("Roadside Cliff Detector")
st.write("Upload a road image to check for a cliff or drop-off.")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    # Open the picture and make sure it has 3 colors (red, green, blue)
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Your image")

    # Shrink it to the size the model expects and turn it into numbers
    small = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    batch = np.expand_dims(np.array(small, dtype="float32"), axis=0)

    # Ask the model for the hazard score
    model = load_classifier()
    score = float(model.predict(batch, verbose=0)[0][0])

    # Show the answer
    if score >= THRESHOLD:
        st.error(f"Cliff detected (hazard score: {score:.2f})")
    else:
        st.success(f"No cliff detected (hazard score: {score:.2f})")