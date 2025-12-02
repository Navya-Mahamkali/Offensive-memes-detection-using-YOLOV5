import os
import cv2

# Paths
base_dir = r"C:\Users\navya\Documents\OffensiveDetectionProject\datasets\KAU-Memes"
sets = ["train", "val"]  # process both train and val

# Output directory for visualized images
output_dir = os.path.join(base_dir, "visualized_labels")
os.makedirs(output_dir, exist_ok=True)

# Class names
class_names = {0: "offensive", 1: "non-offensive"}

# Process dataset
for s in sets:
    image_dir = os.path.join(base_dir, "images", s)
    label_dir = os.path.join(base_dir, "labels", s)

    save_subdir = os.path.join(output_dir, s)
    os.makedirs(save_subdir, exist_ok=True)

    for img_file in os.listdir(image_dir):
        img_path = os.path.join(image_dir, img_file)
        label_path = os.path.join(label_dir, os.path.splitext(img_file)[0] + ".txt")

        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not read {img_path}")
            continue

        if not os.path.exists(label_path):
            print(f"No label file for {img_file}")
            continue

        with open(label_path, "r") as f:
            labels = f.readlines()

        for lbl in labels:
            cls, x_center, y_center, w, h = map(float, lbl.strip().split())
            cls = int(cls)

            # Convert back to pixel coordinates
            h_img, w_img = img.shape[:2]
            x_center *= w_img
            y_center *= h_img
            w *= w_img
            h *= h_img

            x1 = int(x_center - w / 2)
            y1 = int(y_center - h / 2)
            x2 = int(x_center + w / 2)
            y2 = int(y_center + h / 2)

            # Draw rectangle and label
            color = (0, 0, 255) if cls == 0 else (0, 255, 0)  # Red=offensive, Green=non-offensive
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, class_names[cls], (x1, max(y1 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Save visualized image
        out_path = os.path.join(save_subdir, img_file)
        cv2.imwrite(out_path, img)
        print(f"Saved visualization: {out_path}")

print("\n✅ Visualization completed. Check the 'visualized_labels' folder inside your dataset directory.")
