import torch
import cv2
import easyocr

# Load YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'custom', path='yolov5/runs/train/ocd_yolov5/weights/best.pt')

# Load OCR
reader = easyocr.Reader(['en'])

offensive_keywords = ['hate', 'kill', 'stupid', 'dumb', 'idiot', 'moron', 'bastard', 'fool', 'die']

def classify_text(text):
    return "offensive" if any(word in text.lower() for word in offensive_keywords) else "non-offensive"

def process_image(image_path):
    results = model(image_path)
    results.save()  # save with bounding boxes

    # OCR extraction
    ocr_results = reader.readtext(image_path)
    texts = []
    for (bbox, text, prob) in ocr_results:
        if prob > 0.4:
            label = classify_text(text)
            texts.append({"text": text, "label": label})
    return texts

if __name__ == "__main__":
    img = "test.jpg"
    output = process_image(img)
    print(output)
