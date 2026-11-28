import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torchvision.transforms as transforms
import cv2


# =======================================================
# 1. Path and basic setting
# =======================================================
LABELS_PATH = "cifar-10/trainLabels.csv"
IMAGE_DIR = "cifar-10/train"
OUTPUT_DIR = "cifar-10/data/processed"

os.makedirs(OUTPUT_DIR, exist_ok = True)


# =======================================================
# 2. Read labels
# =======================================================
df = pd.read_csv(LABELS_PATH)

# print("Numbers of image:", len(df))
# print("Classes", sorted(df["label"].unique()))


# =======================================================
# 3. Convert labels to numeric classes
# =======================================================
classes = sorted(df["label"].unique())

class_to_id = {
    class_name : idx
    for idx, class_name in enumerate(classes)
}

df["label_idx"] = df["label"].map(class_to_id)


# =======================================================
# 4. image quality helpful functions
# =======================================================
def calculate_noise_score(image):
    gray = np.array(image.convert("L"), dtype = np.uint8)
    filtered = cv2.medianBlur(gray, 3)
    residual = gray.astype(np.float32) - filtered.astype(np.float32)

    return float(np.std(residual) / 255)

def calculate_blur_score(image):
    image_array = np.array(image.convert("L"))
    return float(cv2.Laplacian(image_array, cv2.CV_64F).var())

def calculate_occlusion_score(image):
    gray = np.array(image.convert("L"), dtype=np.float32)

    height, width = gray.shape
    block_size = 4

    low_variance_blocks = 0
    total_blocks = 0

    for y in range(0, height - block_size + 1, block_size):
        for x in range(0, width - block_size + 1, block_size):
            block = gray[
                y:y + block_size,
                x:x + block_size
            ]

            if np.std(block) < 8.0:
                low_variance_blocks += 1

            total_blocks += 1

    if total_blocks == 0:
        return 0.0

    return float(low_variance_blocks / total_blocks)


# =======================================================
# 5. Check images
# =======================================================
valid_images = []
invalid_images = []
image_quality = []

for _, row in df.iterrows():
    image_id = int(row["id"])
    image_path = os.path.join(IMAGE_DIR, f"{image_id}.png")

    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            width, height = image.size

            noise = calculate_noise_score(image)
            blur = calculate_blur_score(image)
            occlusion = calculate_occlusion_score(image)

            image_quality.append({
                "id" : image_id,
                "width" : width,
                "height" : height,
                "noise_score" : noise,
                "blur_score" : blur,
                "occlusion_score" : occlusion,
            })

        valid_images.append(image_id)

    except Exception as error:
        print(f"Image {image_id} failed: {error}")
        invalid_images.append(image_id)

print("\nData cleaning results:")
print("Valid images:", len(valid_images))
print("Invalid images:", len(invalid_images))


# =======================================================
# 6. Remove null / erroneous images
# =======================================================
df = df[df["id"].isin(valid_images)].copy()


# =======================================================
# 7. Analyze blur, noise, occlusion, and resolution
# =======================================================
quality_df = pd.DataFrame(image_quality)

if not quality_df.empty:
    noise_threshold = quality_df["noise_score"].quantile(0.95)
    blur_threshold = quality_df["blur_score"].quantile(0.05)
    occlusion_threshold = quality_df["occlusion_score"].quantile(0.95)

    noise_flags = quality_df["noise_score"] >= noise_threshold
    blur_flags = quality_df["blur_score"] <= blur_threshold
    occlusion_flags = quality_df["occlusion_score"] >= occlusion_threshold
    resolution_flags = (quality_df["width"] != 32) | (quality_df["height"] != 32)

    print("\nImage quality screening:")
    print("Noisy images:", int(noise_flags.sum()))
    print("Blurry images:", int(blur_flags.sum()))
    print("Occluded images:", int(occlusion_flags.sum()))
    print("Unexpected resolution:", int(resolution_flags.sum()))


# =======================================================
# 8. Check image resolution
# =======================================================
resolution_counts = quality_df[["width", "height"]].value_counts()

print("\nImage resolutions:")
print(resolution_counts)


# =======================================================
# 9. Stratified train / validation / test split
# =======================================================
train_df, tem_df = train_test_split(df, test_size = 0.2, random_state = 42, stratify = df["label_idx"])

val_df, test_df = train_test_split(tem_df, test_size = 0.5, random_state = 42, stratify = tem_df["label_idx"])

train_df = train_df.copy()
val_df = val_df.copy()
test_df = test_df.copy()

train_df["split"] = "train"
val_df["split"] = "validation"
test_df["split"] = "test"

split_df = pd.concat([train_df, val_df, test_df], ignore_index = True)

split_df.to_csv(f"{OUTPUT_DIR}/cifar10_split.csv", index = False)


# =======================================================
# 10. Preprocessing/augmentation definitions
# =======================================================
train_transforms = transforms.Compose([
    transforms.RandomCrop(32, padding = 4),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p = 0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness = 0.4, contrast = 0.4, saturation = 0.4, hue = 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225])
])

eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225])
])


# =======================================================
# 11. Create serialized prepared dataset
# =======================================================
images = []
labels = []
splits = []
ids = []

for _, row in split_df.iterrows():
    image_path = os.path.join(IMAGE_DIR, f"{int(row['id'])}.png")

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image_array = np.array(image)
    images.append(image_array)
    labels.append(int(row["label_idx"]))
    splits.append(row["split"])
    ids.append(int(row["id"]))

images = np.array(images, dtype = np.uint8)
labels = np.array(labels, dtype = np.int64)
splits = np.array(splits)
ids = np.array(ids, dtype = np.int64)

np.savez_compressed(
    f"{OUTPUT_DIR}/cifar10_split.npz",
    images = images,
    labels = labels,
    splits = splits,
    ids = ids,
    class_names = np.array(classes)
)

print(f"\nSuccessfully saved prepared dataset to {OUTPUT_DIR}/cifar10_split.npz")