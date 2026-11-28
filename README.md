# CIFAR-10-Data-Cleaning

This repository documents the data cleaning, exploratory quality screening, and preprocessing pipeline implemented in a local Python environment for the CIFAR-10 image classification dataset.

> **Note on Data Availability & Academic Integrity:**  
> The raw CIFAR-10 dataset used in this project was provided exclusively through Western Governors University (WGU) coursework. In compliance with WGU academic policies, neither the raw dataset nor the generated output artifacts (`cifar10_split.csv`, `cifar10_split.npz`) are hosted in this repository. Only the preprocessing source code is provided.

---

## 1. Data Cleaning Process
The data cleaning pipeline validates file integrity, standardizes label encoding, and screens images for visual anomalies before splitting and serialization:
* **Image File Integrity Validation:** Each image file (`{id}.png`) is opened twice using Pillow—first with `Image.verify()` to detect corrupted headers or truncated files, and second with `.convert("RGB")` to enforce a uniform 3-channel color space. Any file raising an exception is logged in `invalid_images` and filtered out of the master DataFrame (`df = df[df["id"].isin(valid_images)]`).
* **Label Encoding:** String class names in `trainLabels.csv` are extracted, sorted alphabetically (`sorted(df["label"].unique())`), and mapped to zero-indexed integers (`0` through `9`) via a dictionary (`class_to_id`). This ensures that categorical labels are consistently represented as numeric class indices for downstream model training.
* **Noise Estimation:** Each image is converted to grayscale (`"L"`) and smoothed using a 3 × 3 median filter (`cv2.medianBlur`). The pixel-wise residual between the original and filtered image is computed, and the normalized standard deviation (σ / 255) serves as the `noise_score`. Images at or above the 95th percentile (`quantile(0.95)`) are flagged for potentially high-frequency noise or image variations.
* **Blurriness Estimation:** The variance of the Laplacian operator (`cv2.Laplacian(image_array, cv2.CV_64F).var()`) measures edge sharpness. Because blurry images lack sharp edges, samples at or below the 5th percentile (`quantile(0.05)`) are flagged as blurry.
* **Occlusion Estimation:** Images are divided into non-overlapping 4 × 4  pixel blocks. Any block with a pixel intensity standard deviation below `8.0` is counted as a flat/low-variance region. The ratio of low-variance blocks to total blocks forms the `occlusion_score`, flagging samples at or above the 95th percentile (`quantile(0.95)`) that may contain large uniform obstructions or blank patches.

These metrics are heuristic image-quality indicators. Flagged images are identified for further review rather than automatically classified as defective or removed from the dataset.

### 1a. Tools and Libraries Used
| Library / Module | Role in Pipeline |
| :--- | :--- |
| **`os`** | Directory creation (`os.makedirs`) and cross-platform file path construction (`os.path.join`). |
| **`pandas`** | Reading CSV metadata (`trainLabels.csv`), mapping class indices, filtering invalid IDs, and exporting split manifests. |
| **`numpy`** | Array conversions, pixel-level statistical calculations (`np.std`), and compressed `.npz` serialization. |
| **`Pillow` (`PIL.Image`)** | Image verification (`verify()`), RGB channel standardization, and dimension extraction. |
| **`OpenCV` (`cv2`)** | Median filtering (`cv2.medianBlur`) for noise estimation and Laplacian variance (`cv2.Laplacian`) for blur scoring. |
| **`scikit-learn`** | Stratified dataset partitioning via `train_test_split`. |
| **`torchvision.transforms`** | Composing spatial padding, resizing, data augmentation, and tensor normalization pipelines. |

---

## 2. Dataset Image Resolution and Training Resolution

* **Native Dataset Resolution:** The CIFAR-10 images have a native resolution of **32 × 32 pixels**, with three RGB color channels `(32 × 32 × 3)`. Image dimensions are checked during preprocessing, and images with unexpected dimensions are flagged using `resolution_flags`.
* **Training and Evaluation Resolution:** Images are resized to 224 × 224 pixels using `transforms.Resize((224, 224))` in both the training (`train_transforms`) and evaluation (`eval_transforms`) pipelines. This resolution follows the conventional input configuration used with ImageNet-pretrained CNN architectures such as ResNet-18. Although ResNet-18 can also accept smaller image dimensions, resizing to 224 × 224 maintains consistency with the pretrained model's standard input configuration.

---

## 3. Preprocessing, Normalization, and Augmentation
### Preprocessing Goals
1. **Improve Generalization:** Randomized geometric and photometric transformations introduce visual variations during training. These transformations encourage the model to learn more robust object features instead of relying on specific pixel positions or visual patterns.
2. **Ensure Architectural Compatibility:** Upscale native 32 × 32 images to 224 × 224 PyTorch tensors (`[C, H, W]`).
3. **Stabilize Gradient Descent:** Scale pixel intensities from `[0, 255]` to `[0.0, 1.0]` via `ToTensor()` and standardize each RGB channel using ImageNet channel statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`). Evaluation data undergoes deterministic resizing and normalization without randomized augmentation. This ensures consistent preprocessing during validation and testing. Data leakage is addressed separately by splitting the dataset before model training and evaluation.

### Packages & Code Used
The pipeline uses **`torchvision.transforms`** (`transforms.Compose`) to chain preprocessing operations.

> **Note:** The training and evaluation transformation pipelines are defined during preprocessing but are not applied when generating the compressed NPZ archive. The archive preserves the original RGB image arrays in uint8 format at their native 32 × 32 resolution. Resizing, augmentation, and normalization are applied later when images are loaded for model training and evaluation.

---

## 4. Padding Process & Execution Order
* **Padding Mechanism:** In `train_transforms`, `transforms.RandomCrop(32, padding=4)` adds a **4-pixel zero-padding border** around all four sides of the native 32 × 32 image, temporarily expanding its canvas to 40 × 40 pixels before randomly cropping a 32 × 32 region back out. This introduces slight translational shifts while maintaining a uniform 32 × 32 spatial footprint.
* **Order Relative to Resizing:** Padding occurs before image resizing (`RandomCrop(32, padding=4)` is executed immediately prior to `Resize((224, 224))`). Applying padding at the native 32 × 32 scale ensures the 4-pixel border represents a consistent 12.5% spatial shift before bilinear interpolation upscales the image to 224 × 224.

---

## 5. Output Categories and Final Classification Layer
* **Number of Categories:** 10 classes (`len(classes) == 10`), corresponding to the 10 mutually exclusive CIFAR-10 object categories `(airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)`, indexed `0` through `9`.
* **Final Classification Layer:** The ResNet-18 classification head is modified to output 10 values, one for each CIFAR-10 category. The final fully connected layer produces raw logits rather than applying Softmax directly. During training, `nn.CrossEntropyLoss()` accepts these raw logits and internally applies the equivalent of LogSoftmax followed by Negative Log-Likelihood Loss. Softmax can be applied separately during inference when class probabilities are needed.

---

## 6. Data Preparation & Splitting Strategy
1. **Label Indexing & Cleaning:** Validated image IDs are paired with their integer-encoded `label_idx`.
2. **Stratified 80 / 10 / 10 Partitioning:** Using `sklearn.model_selection.train_test_split` with a fixed seed (`random_state=42`) and `stratify=df["label_idx"]`, the dataset is divided into three class-balanced subsets:
   - **Training Set (80%):** First split removes 20% into a temporary holdout set (`test_size=0.2`), leaving 80% for model weight updates.
   - **Validation Set (10%):** The 20% temporary set (`tem_df`) is split evenly (`test_size=0.5`), allocating 10% of the total dataset for hyperparameter tuning and epoch-level evaluation.
   - **Test Set (10%):** The remaining half of `tem_df` (10% of the total dataset) is reserved for unbiased final evaluation.

3. **Manifest & Compressed Serialization:** Split assignments (`train, validation, test`) are saved to `cifar-10/data/processed/cifar10_split.csv`. The original RGB image arrays (`uint8`), integer labels (`int64`), split assignments, image IDs, and class names are bundled into a compressed archive (`cifar10_split.npz`) using `np.savez_compressed`. The archive preserves the original image resolution and provides a reusable dataset package for downstream model training and evaluation.
