import cv2
import easyocr
import pandas as pd
import os
import re
import numpy as np
MARKSHEET_FOLDER = 'marksheet_folder'  # Path to uploaded images
OUTPUT_CSV = 'marksheet_data.csv'  # CSV output path
reader = easyocr.Reader(['en'])



# -----------------------------
# PREPROCESSING FUNCTIONS
# -----------------------------

def preprocess_for_ocr(img):
    """Applies preprocessing to clean the image."""
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return thresh

def extract_text_from_coordinates(image, coordinates, mag_ratio=3.0):
    """Extracts text from specific coordinates with adjustable magnification."""
    if image is None:
        return ""
    x1, y1, x2, y2 = coordinates
    cropped_img = image[y1:y2, x1:x2]
    processed_region = preprocess_for_ocr(cropped_img)
    if processed_region is None:
        return ""
    result = reader.readtext(processed_region, detail=0, paragraph=False, mag_ratio=mag_ratio)
    return " ".join(result).strip()

# -----------------------------
# PRECISION COORDINATE PARSING
# -----------------------------

def parse_sample1(image, img_height, img_width):
    """Specific parser for sample1.png"""
    data = {'Board': 'MBA', 'Name': 'NA', 'Roll No': 'NA'}
    
    # Name is likely in the top section
    name_coords = (int(img_width * 0.4), int(img_height * 0.2), 
                   int(img_width * 0.8), int(img_height * 0.25))
    name_text = extract_text_from_coordinates(image, name_coords, 3.5)
    
    # Roll number near the name
    roll_coords = (int(img_width * 0.4), int(img_height * 0.25),
                   int(img_width * 0.8), int(img_height * 0.3))
    roll_text = extract_text_from_coordinates(image, roll_coords, 3.5)
    
    # Extract name and roll using precise patterns
    name_match = re.search(r'([A-Z][A-Z\s]{5,20})$', name_text)
    if name_match:
        data['Name'] = name_match.group(1).strip()
    
    roll_match = re.search(r'([A-Z0-9]{8,12})', roll_text)
    if roll_match:
        data['Roll No'] = roll_match.group(1).strip()
    
    return data

def parse_sample10(image, img_height, img_width):
    """Specific parser for sample10.png (CBSE)"""
    data = {'Board': 'CBSE', 'Name': 'NA', 'Roll No': 'NA'}
    
    # Name coordinates for CBSE format
    name_coords = (int(img_width * 0.15), int(img_height * 0.18), 
                   int(img_width * 0.6), int(img_height * 0.23))
    name_text = extract_text_from_coordinates(image, name_coords, 3.5)
    
    # Roll number coordinates
    roll_coords = (int(img_width * 0.7), int(img_height * 0.18),
                   int(img_width * 0.9), int(img_height * 0.23))
    roll_text = extract_text_from_coordinates(image, roll_coords, 3.5)
    
    # Extract using CBSE-specific patterns
    name_match = re.search(r'([A-Z][A-Z\s]{5,20})$', name_text)
    if name_match:
        data['Name'] = name_match.group(1).strip()
    
    roll_match = re.search(r'(\d{5,})', roll_text)
    if roll_match:
        data['Roll No'] = roll_match.group(1).strip()
    
    # Extract subjects from table
    table_coords = (int(img_width * 0.1), int(img_height * 0.35),
                    int(img_width * 0.9), int(img_height * 0.7))
    table_text = extract_text_from_coordinates(image, table_coords, 2.5)
    
    # CBSE subjects
    subjects = {
        'ENGLISH': r'ENGLISH.*?(\d{2,3})',
        'MATHEMATICS': r'MATH.*?(\d{2,3})',
        'PHYSICS': r'PHYSICS.*?(\d{2,3})',
        'CHEMISTRY': r'CHEMISTRY.*?(\d{2,3})',
        'COMPUTER': r'COMPUTER.*?(\d{2,3})'
    }
    
    for subject, pattern in subjects.items():
        match = re.search(pattern, table_text, re.IGNORECASE)
        if match:
            data[subject] = match.group(1)
    
    return data

def parse_generic(image, img_height, img_width):
    """Generic parser for other samples"""
    data = {'Board': 'Unknown', 'Name': 'NA', 'Roll No': 'NA'}
    
    # Try multiple regions for name and roll number
    regions = [
        # Top-center region (common for names)
        (int(img_width * 0.3), int(img_height * 0.15), 
         int(img_width * 0.7), int(img_height * 0.25)),
        # Left side (common for roll numbers)
        (int(img_width * 0.1), int(img_height * 0.2),
         int(img_width * 0.4), int(img_height * 0.3)),
        # Right side
        (int(img_width * 0.6), int(img_height * 0.2),
         int(img_width * 0.9), int(img_height * 0.3))
    ]
    
    all_text = ""
    for coords in regions:
        region_text = extract_text_from_coordinates(image, coords, 3.0)
        all_text += " " + region_text
    
    # Look for name patterns
    name_patterns = [
        r'([A-Z][A-Z\s]{5,20})(?=\s*(?:Roll|No|Number|$))',
        r'([A-Z][A-Z\s]{5,20})$'
    ]
    
    for pattern in name_patterns:
        match = re.search(pattern, all_text)
        if match:
            data['Name'] = match.group(1).strip()
            break
    
    # Look for roll number patterns
    roll_patterns = [
        r'(\b[A-Z0-9]{6,12}\b)',
        r'(\d{6,10})',
        r'([A-Z]{2,}\d{4,})'
    ]
    
    for pattern in roll_patterns:
        match = re.search(pattern, all_text)
        if match:
            data['Roll No'] = match.group(1).strip()
            break
    
    return data

# -----------------------------
# MAIN PROCESSING FUNCTION
# -----------------------------

def process_marksheet(image_path):
    """Process a single marksheet with appropriate parser"""
    image = cv2.imread(image_path)
    if image is None:
        return {'Filename': os.path.basename(image_path), 'Error': 'Could not read image'}
    
    img_height, img_width, _ = image.shape
    filename = os.path.basename(image_path)
    
    # Use specific parser for known samples, generic for others
    if 'sample1' in filename:
        data = parse_sample1(image, img_height, img_width)
    elif 'sample10' in filename:
        data = parse_sample10(image, img_height, img_width)
    elif 'sample11' in filename:
        data = parse_generic(image, img_height, img_width)
    elif 'sample12' in filename:
        data = parse_generic(image, img_height, img_width)
    elif 'sample13' in filename:
        data = parse_generic(image, img_height, img_width)
    else:
        data = parse_generic(image, img_height, img_width)
    
    data['Filename'] = filename
    return data

# -----------------------------
# PROCESS ALL MARKSHEETS
# -----------------------------
all_data = []

file_list = sorted([f for f in os.listdir(MARKSHEET_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

for filename in file_list:
    file_path = os.path.join(MARKSHEET_FOLDER, filename)
    print(f"\n--- Processing: {filename} ---")
    
    try:
        result = process_marksheet(file_path)
        all_data.append(result)
        
        # Print results
        print(f"  Name: {result.get('Name', 'NA')}")
        print(f"  Roll No: {result.get('Roll No', 'NA')}")
        
        # Print extracted subjects (excluding metadata fields)
        metadata_fields = ['Filename', 'Board', 'Name', 'Roll No', 'Error']
        subjects = [k for k in result.keys() if k not in metadata_fields and not k.startswith('_')]
        if subjects:
            print(f"  Subjects: {subjects}")
        
    except Exception as e:
        print(f"  Error processing {filename}: {str(e)}")
        all_data.append({'Filename': filename, 'Error': str(e)})

# -----------------------------
# SAVE RESULTS
# -----------------------------
if all_data:
    df = pd.DataFrame(all_data)
    
    # Reorder columns for better readability
    preferred_columns = ['Filename', 'Board', 'Name', 'Roll No']
    other_columns = [col for col in df.columns if col not in preferred_columns + ['Error']]
    df = df[preferred_columns + other_columns + (['Error'] if 'Error' in df.columns else [])]
    
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSuccess! Data saved to {OUTPUT_CSV}")
    print("\nFinal DataFrame:")
    print(df)
else:
    print("No data was extracted.")