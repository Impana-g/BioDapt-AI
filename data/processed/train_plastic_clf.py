"""
train_plastic_clf.py
────────────────────
Trains a MobileNetV2 image classifier on the Kaggle plastic-recycling-codes
dataset you already have at:
  C:\\Users\\Impana\\.cache\\kagglehub\\datasets\\piaoya\\plastic-recycling-codes\\versions\\9\\seven_plastics

Output:  BioDapt/models/plastic_clf.h5

Run once from the BioDapt project root:
  python train_plastic_clf.py

Requirements (install once):
  pip install tensorflow pillow scikit-learn
"""

import os, pathlib, numpy as np, json
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_DIR = pathlib.Path(
    r"C:\Users\Impana\.cache\kagglehub\datasets\piaoya"
    r"\plastic-recycling-codes\versions\9\seven_plastics"
)
OUTPUT_MODEL = pathlib.Path(__file__).parent / "models" / "plastic_clf.h5"
IMG_SIZE     = (224, 224)
BATCH_SIZE   = 32
EPOCHS_WARM  = 5     # train head only
EPOCHS_FINE  = 10    # unfreeze top layers

# Only 7 real plastic classes — skip folder 8 (no_plastic)
CLASS_MAP = {
    "1_polyethylene_terephthalate_PET": "PET",
    "2_high_density_polyethylene_PE-HD": "PE-HD",
    "3_polyvinylchloride_PVC": "PVC",
    "4_low_density_polyethylene_PE-LD": "PE-LD",
    "5_polypropylene_PP": "PP",
    "6_polystyrene_PS": "PS",
    "7_other_resins": "Other",
}
CLASS_NAMES = list(CLASS_MAP.values())   # ordered list

# ── Load image paths + labels ─────────────────────────────────────────────────
print("Scanning dataset…")
paths, labels = [], []
for folder, label in CLASS_MAP.items():
    folder_path = DATASET_DIR / folder
    if not folder_path.exists():
        print(f"  ⚠ Folder not found: {folder_path}")
        continue
    imgs = list(folder_path.glob("*.jpg")) + list(folder_path.glob("*.png"))
    paths.extend(imgs)
    labels.extend([CLASS_NAMES.index(label)] * len(imgs))
    print(f"  {label}: {len(imgs)} images")

print(f"\nTotal images: {len(paths)}  |  Classes: {len(CLASS_NAMES)}")

# ── Train / val split ─────────────────────────────────────────────────────────
X_train, X_val, y_train, y_val = train_test_split(
    paths, labels, test_size=0.2, stratify=labels, random_state=42
)
print(f"Train: {len(X_train)}  |  Val: {len(X_val)}")

# ── tf.data pipeline ─────────────────────────────────────────────────────────
import tensorflow as tf

def load_and_preprocess(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    return img, label

train_paths_t = tf.constant([str(p) for p in X_train])
train_labels_t = tf.constant(y_train)
val_paths_t   = tf.constant([str(p) for p in X_val])
val_labels_t  = tf.constant(y_val)

train_ds = (
    tf.data.Dataset.from_tensor_slices((train_paths_t, train_labels_t))
    .map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .map(augment,             num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(512)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = (
    tf.data.Dataset.from_tensor_slices((val_paths_t, val_labels_t))
    .map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# ── Build MobileNetV2 with transfer learning ──────────────────────────────────
print("\nBuilding model…")
base = tf.keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base.trainable = False   # freeze during warm-up

inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
x = base(inputs, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
x = tf.keras.layers.Dense(128, activation="relu")(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ── Phase 1: Warm-up (head only) ──────────────────────────────────────────────
print(f"\n── Phase 1: warm-up ({EPOCHS_WARM} epochs) ──")
model.fit(
    train_ds, validation_data=val_ds,
    epochs=EPOCHS_WARM,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
)

# ── Phase 2: Fine-tune top layers ────────────────────────────────────────────
print(f"\n── Phase 2: fine-tuning ({EPOCHS_FINE} epochs) ──")
base.trainable = True
# Freeze all except the top 30 layers
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(
    train_ds, validation_data=val_ds,
    epochs=EPOCHS_FINE,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, verbose=1),
    ],
)

# ── Evaluate ──────────────────────────────────────────────────────────────────
print("\n── Evaluation on validation set ──")
val_images, val_true = [], []
for img_b, lbl_b in val_ds:
    val_images.append(img_b.numpy())
    val_true.extend(lbl_b.numpy())
val_images = np.concatenate(val_images)
preds = np.argmax(model.predict(val_images, verbose=0), axis=1)
print(classification_report(val_true, preds, target_names=CLASS_NAMES))

# ── Save ──────────────────────────────────────────────────────────────────────
OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
model.save(str(OUTPUT_MODEL))
print(f"\n✅ Model saved to {OUTPUT_MODEL}")

# Also save class names alongside so inference never guesses order
names_path = OUTPUT_MODEL.parent / "plastic_clf_classes.json"
with open(names_path, "w") as f:
    json.dump(CLASS_NAMES, f)
print(f"   Class list saved to {names_path}")
