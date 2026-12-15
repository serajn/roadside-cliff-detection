import keras
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from model import IMAGE_SIZE

THRESHOLD = 0.5  # A score at or above this counts as a cliff
DETECTION_THRESHOLD = 0.25


# Load the trained model only once, not every time the page refreshes
@st.cache_resource
def load_classifier():
    return keras.saving.load_model("../models/practice_classifier.keras")

@st.cache_resource
def load_detector():
    return YOLO("../models/runs/yolo26n_run1-2/weights/best.pt")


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

    # Run the object detection model
    st.subheader("Object Detection Results")

    detector = load_detector()

    results = detector.predict(
        source=image,
        conf=DETECTION_THRESHOLD,
        verbose=False
    )

    # Display the annotated image
    annotated_image = results[0].plot()
    st.image(
        annotated_image,
        caption="YOLO26 Detection Results",
        channels="BGR"
    )

    # Display detection information
    detections = results[0].boxes

    if detections is not None and len(detections) > 0:
        st.write(f"Detected {len(detections)} object(s):")

        for box in detections:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = detector.names[class_id]

            st.write(
                f"- {class_name}: {confidence:.2f} confidence"
            )
    else:
        st.info("No objects detected.")
