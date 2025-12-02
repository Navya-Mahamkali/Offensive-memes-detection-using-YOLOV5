from PIL import Image
import os

img_folder = r"C:\Users\navya\Documents\OffensiveDetectionProject\datasets\KAU-Memes\images\train"

for file in os.listdir(img_folder):
    path = os.path.join(img_folder, file)
    try:
        img = Image.open(path)
        img.verify()  # Checks integrity
        if img.format not in ["JPEG", "PNG"]:
            print(f"Removing unsupported format: {file}")
            os.remove(path)
    except Exception as e:
        print(f"Removing corrupted file: {file} | Reason: {e}")
        try:
            os.remove(path)
        except:
            print(f"Could not delete: {file}")
