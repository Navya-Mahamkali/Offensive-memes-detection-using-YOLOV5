import os
import cv2
import matplotlib.pyplot as plt

# Paths (update if needed)
images_path = r"C:\Users\navya\Documents\OffensiveDetectionProject\datasets\KAU-Memes\images\train"
labels_path = r"C:\Users\navya\Documents\OffensiveDetectionProject\datasets\KAU-Memes\labels\train"

def plot_image_with_boxes(img_file, label_file):
    img = cv2.imread(img_file)
    h, w, _ = img.shape

    if not os.path.exists(label_file):
        print(f"No label for {img_file}")
        return

    with open(label_file, "r") as f:
        for line in f.readlines():
            cls, x, y, bw, bh = map(float, line.strip().split())
            # Convert YOLO (normalized) → pixel coordinates
            x1 = int((x - bw / 2) * w)
            y1 = int((y - bh / 2) * h)
            x2 = int((x + bw / 2) * w)
            y2 = int((y + bh / 2) * h)

            # Draw box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, str(int(cls)), (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Show image
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()

# Pick a few random samples to check
sample_images = os.listdir(images_path)[:5]  # first 5 images
for img_file in sample_images:
    img_path = os.path.join(images_path, img_file)
    label_path = os.path.join(labels_path, os.path.splitext(img_file)[0] + ".txt")
    plot_image_with_boxes(img_path, label_path)
