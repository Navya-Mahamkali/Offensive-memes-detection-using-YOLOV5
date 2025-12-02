import os
import cv2
import easyocr

# Input/Output paths
images_dir = r"C:\Users\navya\Documents\OffensiveDetectionProject\datasets\KAU-Memes\images\train"
labels_dir = r"C:\Users\navya\Documents\OffensiveDetectionProject\datasets\KAU-Memes\labels\train"
os.makedirs(labels_dir, exist_ok=True)

# Load EasyOCR
reader = easyocr.Reader(['en'])

# Offensive keywords list
offensive_keywords = ['hate', 'kill', 'stupid', 'dumb', 'idiot', 'moron', 'bastard', 'fool', 'die']

def classify_text(text):
    return 0 if any(word in text.lower() for word in offensive_keywords) else 1
    # 0 = offensive, 1 = non-offensive

for img_file in os.listdir(images_dir):
    if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(images_dir, img_file)
    label_path = os.path.join(labels_dir, os.path.splitext(img_file)[0] + ".txt")

    try:
        img = cv2.imread(img_path)
        if img is None:
            print(f"Skipping unreadable image: {img_file}")
            continue
        h, w, _ = img.shape

        # Run OCR
        ocr_results = reader.readtext(img_path)

        with open(label_path, "w") as f:
            for (bbox, text, prob) in ocr_results:
                if prob < 0.4:  # confidence filter
                    continue

                # Convert OCR bbox → YOLO format
                (x1, y1), (x2, y2), (x3, y3), (x4, y4) = bbox
                xmin, xmax = min(x1, x2, x3, x4), max(x1, x2, x3, x4)
                ymin, ymax = min(y1, y2, y3, y4), max(y1, y2, y3, y4)

                # Bounding box dimensions
                x_center = ((xmin + xmax) / 2) / w
                y_center = ((ymin + ymax) / 2) / h
                box_w = (xmax - xmin) / w
                box_h = (ymax - ymin) / h

                cls = classify_text(text)

                # Save YOLO label
                f.write(f"{cls} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}\n")

        print(f"✅ Processed {img_file}")

    except Exception as e:
        print(f"❌ Error processing {img_file}: {e}")
