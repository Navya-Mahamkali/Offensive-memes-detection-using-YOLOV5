import os
import easyocr
import cv2

# --- SETTINGS ---
img_folder = r"C:\Users\navya\Documents\OffensiveDetectionProject\datasets\KAU-Memes\images\val"
label_folder = r"C:\Users\navya\Documents\OffensiveDetectionProject\datasets\KAU-Memes\Labels\val"
os.makedirs(label_folder, exist_ok=True)

reader = easyocr.Reader(['en'])

# Offensive keywords for simple classification
offensive_keywords = ['hate', 'kill', 'stupid', 'dumb', 'idiot', 'moron', 'bastard', 'fool', 'die']

# Function to check if text is offensive
def classify_text(text):
    return 0 if any(word.lower() in text.lower() for word in offensive_keywords) else 1

# Convert bounding box to YOLO format
def convert_to_yolo(x, y, w, h, img_w, img_h):
    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    return x_center, y_center, w / img_w, h / img_h

# Loop through all images
for img_name in os.listdir(img_folder):
    if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    txt_name = os.path.splitext(img_name)[0] + ".txt"
    txt_path = os.path.join(label_folder, txt_name)

    # Skip if label already exists
    if os.path.exists(txt_path):
        print(f"✅ Already labeled: {img_name}")
        continue

    img_path = os.path.join(img_folder, img_name)
    image = cv2.imread(img_path)
    if image is None:
        print(f"❌ Skipping invalid image: {img_name}")
        continue

    height, width = image.shape[:2]
    try:
    	results = reader.readtext(img_path)
    except Exception as e:
    	print(f"❌ EasyOCR failed on {img_name}: {e}")
    	continue

    with open(txt_path, 'w') as f:
        for (bbox, text, prob) in results:
            if prob < 0.4 or len(text.strip()) < 2:
                continue

            (tl, tr, br, bl) = bbox
            x_min = int(min(tl[0], bl[0]))
            y_min = int(min(tl[1], tr[1]))
            x_max = int(max(br[0], tr[0]))
            y_max = int(max(br[1], bl[1]))

            w = x_max - x_min
            h = y_max - y_min

            x_center, y_center, norm_w, norm_h = convert_to_yolo(x_min, y_min, w, h, width, height)
            label_class = classify_text(text)

            f.write(f"{label_class} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")

    print(f"✅ Labeled: {img_name}")
