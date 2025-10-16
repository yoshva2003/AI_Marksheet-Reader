import streamlit as st
from PIL import Image
import numpy as np
import re
import easyocr
import pandas as pd
import os

# ========== OCR FUNCTION ==========
def extract_text_easyocr(image):
    """Extract text from an image using EasyOCR."""
    reader = easyocr.Reader(['en'])
    result = reader.readtext(np.array(image), detail=0)
    return ' '.join(result)

# ========== STREAMLIT APP ==========
st.title("📄 Tamil Nadu SSLC Marksheet Reader (Free Version)")

uploaded_file = st.file_uploader("Upload your scanned marksheet (image)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Marksheet", use_container_width=True)

    # Step 1: OCR using EasyOCR
    raw_text = extract_text_easyocr(image)

    st.subheader("📜 OCR Result:")
    st.write(raw_text)

    # Step 2: Extract marks
    subjects = {
        "TAMIL": r"TAMIL\s+(\d+)",
        "ENGLISH": r"ENGLISH\s+(\d+)",
        "MATHEMATICS": r"MATHEMATICS\s+(\d+)",
        "SCIENCE": r"SCIENCE\s+\d+\s+(\d+)",
        "SOCIAL SCIENCE": r"SOCIAL SCIENCE\s+(\d+)"
    }

    marks_data = {}
    total_marks = 0
    marks_found = True  # flag to check if all marks are detected

    for subject, pattern in subjects.items():
        match = re.search(pattern, raw_text, re.IGNORECASE)
        if match:
            marks = int(match.group(1))
            marks_data[subject] = marks
            total_marks += marks
        else:
            marks_data[subject] = "Not Found"
            marks_found = False

    st.subheader("📊 Extracted Marks:")
    for subject, marks in marks_data.items():
        st.write(f"**{subject}:** {marks}")

    # Compute total, average, and percentage if all marks found
    if marks_found:
        average = total_marks / len(marks_data)
        percentage = (total_marks / 500) * 100
        st.write(f"**Total Marks:** {total_marks}")
        st.write(f"**Average:** {average:.2f}")
        st.write(f"**Percentage:** {percentage:.2f}%")

        # Quick text explanation
        st.subheader("🗣️ Explanation:")
        if percentage >= 80:
            st.write("Excellent performance! You can opt for Science with Biology or Computer Science.")
        elif percentage >= 60:
            st.write("Good performance. Consider Science or Commerce stream based on your interests.")
        elif percentage >= 40:
            st.write("Average performance. Commerce or Arts might be a better fit.")
        else:
            st.write("You may want to focus on skill-based courses or vocational studies.")
    else:
        st.warning("⚠️ Some marks were not detected properly. Please try a clearer scan.")

    # ================= CSV SAVE =================
    try:
        # Prepare data for CSV
        csv_data = marks_data.copy()
        csv_data["Total"] = total_marks if marks_found else "Not Found"
        csv_data["Average"] = average if marks_found else "Not Found"
        csv_data["Percentage"] = percentage if marks_found else "Not Found"

        df = pd.DataFrame([csv_data])

        # Save to your specific folder
        folder_path = r"D:\ai_marksheet_reader"
        os.makedirs(folder_path, exist_ok=True)

        csv_file_path = os.path.join(folder_path, "marksheet_results.csv")

        # Append to CSV if exists
        if os.path.exists(csv_file_path):
            df.to_csv(csv_file_path, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_file_path, index=False)

        st.success(f"✅ Marks saved to CSV: {csv_file_path}")
    except Exception as e:
        st.error(f"⚠️ Failed to save CSV: {e}")
