import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import io
import random

# Load the YOLOv8 model
model = YOLO("best.pt")  # Replace with the path to your YOLOv8 model

def load_css(css_file_path):
    with open(css_file_path, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Function to detect and grade cardamoms
def detect_and_grade(image):
    # Perform inference
    results = model.predict(image, imgsz=640)  # Resize for inference

    # Check if detections exist
    if len(results[0].boxes) == 0:
        return None, image  # No detections

    annotated_image = np.array(image.copy())

    for result in results[0].boxes:
        # Extract box details
        x1, y1, x2, y2 = map(int, result.xyxy.numpy()[0])  # Bounding box coordinates
        confidence = float(result.conf.numpy()[0]) * 100
        label = result.cls.numpy()[0]  # Class index
        class_name = model.names[int(label)]  # Map class index to name

        # Assign colors for each grade
        if class_name == "Premium":
            color = (0, 255, 0)  # Green
        elif class_name == "Standard":
            color = (0, 0, 255)  # Red
        elif class_name == "Substandard":
            color = (255, 0, 255)  # Orange
        elif class_name == "Defects":
            color = (255, 0, 0)  # Blue
        else:
            color = (128, 128, 128)  # Gray for unexpected classes

        # Draw bounding boxes and labels
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated_image,
            f"{class_name} {confidence:.1f}%",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
    return results[0].boxes, annotated_image

# Function to classify a single cardamom with detection and bounding box
def classify_single_cardamom(image):
    results = model.predict(image, imgsz=640)  # Perform inference

    # Check if any detections exist
    if len(results[0].boxes) == 0:
        return None, None, image  # No detections

    annotated_image = np.array(image.copy())

    # Process the first detected cardamom (assuming only one in the image)
    box = results[0].boxes[0]  # Taking the first detection
    x1, y1, x2, y2 = map(int, box.xyxy.numpy()[0])
    confidence = float(box.conf.numpy()[0]) * 100
    label = box.cls.numpy()[0]
    class_name = model.names[int(label)]

    # Assign color based on grade
    if class_name == "Premium":
        color = (0, 255, 0)  # Green
    elif class_name == "Standard":
        color = (0, 0, 255)  # Red
    elif class_name == "Substandard":
        color = (255, 0, 255)  # Orange
    elif class_name == "Defects":
        color = (255, 0, 0)  # Blue
    else:
        color = (128, 128, 128)  # Gray

    # Draw bounding box and label
    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        annotated_image,
        f"{class_name} {confidence:.1f}%",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        3,
        color,
        3,
    )

    return class_name, confidence, annotated_image

# Main Streamlit app
def main():
    st.title("🌿 Cardamom Quality Detection System")
    st.sidebar.title("Choose Mode")
    mode = st.sidebar.radio(
        "Select the functionality",
        options=["Detect and Grade Multiple Cardamoms", "Grade Single Cardamom"],
    )

    if mode == "Detect and Grade Multiple Cardamoms":
        st.header("Detecting and Grading Multiple Cardamoms")
        st.write("Upload an image to detect and grade multiple cardamoms.")

        uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            img = Image.open(io.BytesIO(uploaded_file.read()))
            img_np = np.array(img)

            # Detect and grade cardamom
            detections, output_img = detect_and_grade(img_np)

            if detections is None:
                st.warning("No cardamom detected in the uploaded image. Please try again with a cardamom image.")
            else:
                # Convert to PIL format for display
                output_img_pil = Image.fromarray(output_img)

                # Display results
                st.image(output_img_pil, caption="Grading Results", use_container_width=True)

    elif mode == "Grade Single Cardamom":
        st.header("Grading Single Cardamom")
        st.write("""
            Upload an image of a single cardamom, and our system will analyze and classify it into one of the following grades:
            - **Premium**
            - **Standard**
            - **Substandard**
            - **Defects**
        """)

        uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            img = Image.open(io.BytesIO(uploaded_file.read()))
            img_np = np.array(img)

            # Detect and classify single cardamom
            grade, confidence, output_img = classify_single_cardamom(img_np)

            if grade is None:
                st.warning("No cardamom detected in the uploaded image. Please try again with a cardamom image.")
            else:
                # Convert to PIL format for display
                output_img_pil = Image.fromarray(output_img)

                # Display results
                st.image(output_img_pil, caption="Grading Results", use_container_width=True)
                st.write(f"**Grade:** {grade}")
                st.write(f"**Confidence:** {confidence:.2f}%")

if __name__ == "__main__":
    main()
    