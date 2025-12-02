from PIL import Image
import os

folder = 'datasets/KAU-Memes/images/train'  # or 'datasets/KAU-Memes/images/val'

for filename in os.listdir(folder):
    path = os.path.join(folder, filename)
    try:
        img = Image.open(path)
        img.verify()
    except:
        print(f"Removing corrupted file: {filename}")
        os.remove(path)
