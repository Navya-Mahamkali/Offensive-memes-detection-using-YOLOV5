import os
import cv2
import easyocr
import re
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Paths
base_dir = r"C:\Users\navya\Documents\OffensiveDetectionProject\datasets\KAU-Memes"
sets = ["train", "val"]  # process both train and val

# Load EasyOCR
reader = easyocr.Reader(['en'])

# Initialize stemmer and lemmatizer
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# ✅ Extended offensive keywords list
offensive_keywords = [
    # General insults
    "stupid", "idiot", "dumb", "moron", "fool", "loser", "jerk", "trash", "garbage", "worthless",
    "ugly", "fat", "skinny", "bitch", "bastard", "asshole", "dick", "pussy", "cunt", "slut", "whore",
    "fuck", "shit", "bullshit", "crap", "damn", "hell", "motherfucker", "mf", "douche", "prick",

    # Racist / discriminatory
    "racist", "nigger", "nigga", "chink", "spic", "paki", "fag", "faggot", "queer", "dyke",
    "retard", "cripple", "handicapped", "illegal", "terrorist",

    # Sexual harassment / vulgar
    "sex", "sexy", "horny", "suck", "blowjob", "handjob", "cum", "semen", "dildo", "porn", "xxx",
    "rape", "rapist", "molest", "harass", "grope", "slap", "bang", "stripper",

    # Religion / hate
    "islamophobic", "jihad", "isis", "nazi", "hitler", "fascist", "supremacist", "extremist"
]

# Normalize offensive keywords (apply both stemming and lemmatization)
normalized_offensive_keywords = set()
for word in offensive_keywords:
    w = word.lower()
    normalized_offensive_keywords.add(stemmer.stem(w))
    normalized_offensive_keywords.add(lemmatizer.lemmatize(w))

# Function to check if text contains offensive words
def is_offensive(text):
    tokens = re.findall(r"\w+", text.lower())
    for token in tokens:
        if (stemmer.stem(token) in normalized_offensive_keywords or
                lemmatizer.lemmatize(token) in normalized_offensive_keywords):
            return True
    return False

# Process dataset
for s in sets:
    image_dir = os.path.join(base_dir, "images", s)
    label_dir = os.path.join(base_dir, "labels", s)
    os.makedirs(label_dir, exist_ok=True)

    for img_file in os.listdir(image_dir):
        img_path = os.path.join(image_dir, img_file)
        label_path = os.path.join(label_dir, os.path.splitext(img_file)[0] + ".txt")

        try:
            img = cv2.imread(img_path)
            if img is None:
                continue

            results = reader.readtext(img)

            with open(label_path, "w") as f:
                for (bbox, text, prob) in results:
                    if not text.strip():
                        continue

                    # Assign class (0 = offensive, 1 = non-offensive)
                    cls = 0 if is_offensive(text) else 1

                    # YOLO format: class x_center y_center width height (normalized)
                    (tl, tr, br, bl) = bbox
                    x_min = min([tl[0], bl[0]])
                    y_min = min([tl[1], tr[1]])
                    x_max = max([tr[0], br[0]])
                    y_max = max([bl[1], br[1]])

                    x_center = (x_min + x_max) / 2 / img.shape[1]
                    y_center = (y_min + y_max) / 2 / img.shape[0]
                    w = (x_max - x_min) / img.shape[1]
                    h = (y_max - y_min) / img.shape[0]

                    f.write(f"{cls} {x_center} {y_center} {w} {h}\n")
        except Exception as e:
            print(f"Error processing {img_file}: {e}")
