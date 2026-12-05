import os
import shutil
import random
from pathlib import Path
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Monkey patch legacy types for cross-environment compatibility
for attr, target in [('object', object), ('bool', bool), ('int', int), ('float', float)]:
    if not hasattr(np, attr):
        setattr(np, attr, target)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint, EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix

try:
    import splitfolders
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'split-folders'])
    import splitfolders


def main():
    print("=" * 60)
    print("FOOTWEAR MULTI-CLASS CLASSIFICATION PIPELINE")
    print("=" * 60)
    print(f"TensorFlow Version : {tf.__version__}")
    print(f"NumPy Version      : {np.__version__}")
    gpus = tf.config.list_physical_devices('GPU')
    print(f"Akselerator GPU    : {gpus if gpus else 'CPU Mode'}")

    # 1. Dataset Check
    dataset_dir = "./dataset"
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Folder '{dataset_dir}' tidak ditemukan!")

    total_images = 0
    for subdir in sorted(os.listdir(dataset_dir)):
        p = os.path.join(dataset_dir, subdir)
        if os.path.isdir(p):
            n = len([f for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"- Kelas '{subdir}': {n} citra")
            total_images += n
    print(f"Total Citra: {total_images}\n")

    # 2. Split Dataset
    split_dir = "./dataset_split"
    if not os.path.exists(split_dir):
        print("Membagi dataset (80% Train, 10% Val, 10% Test)...")
        splitfolders.ratio(dataset_dir, output=split_dir, seed=42, ratio=(0.8, 0.1, 0.1), move=False)

    train_dir = os.path.join(split_dir, "train")
    val_dir = os.path.join(split_dir, "val")
    test_dir = os.path.join(split_dir, "test")

    TARGET_SIZE = (128, 128)
    BATCH_SIZE = 32

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=TARGET_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=True
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir, target_size=TARGET_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
    )
    test_gen = test_datagen.flow_from_directory(
        test_dir, target_size=TARGET_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
    )

    num_classes = train_gen.num_classes
    class_labels = list(train_gen.class_indices.keys())

    # 3. Model Architecture
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3)),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.4),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # 4. Training
    callbacks = [
        ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1)
    ]

    EPOCHS = 12
    print("\n--- Memulai Proses Pelatihan ---")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )

    # 5. Visualisasi Training Curve
    epochs_range = range(1, len(history.history['accuracy']) + 1)
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history.history['accuracy'], label='Train Accuracy', marker='o')
    plt.plot(epochs_range, history.history['val_accuracy'], label='Val Accuracy', marker='s')
    plt.title('Training & Validation Accuracy')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history.history['loss'], label='Train Loss', marker='o')
    plt.plot(epochs_range, history.history['val_loss'], label='Val Loss', marker='s')
    plt.title('Training & Validation Loss')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig('accuracy_loss_plot.png', dpi=300)
    print("Grafik disimpan di accuracy_loss_plot.png")

    # 6. Evaluasi Data Uji
    print("\n--- Evaluasi Test Set ---")
    test_loss, test_acc = model.evaluate(test_gen, verbose=1)
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc * 100:.2f}%")

    test_gen.reset()
    y_pred = np.argmax(model.predict(test_gen, verbose=1), axis=1)
    y_true = test_gen.classes
    print("\nLaporan Klasifikasi:")
    print(classification_report(y_true, y_pred, target_names=class_labels, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix - Test Set')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    print("Confusion matrix disimpan di confusion_matrix.png")

    # 7. Model Serialization & Export
    submission_dir = "./submission"
    saved_model_dir = os.path.join(submission_dir, "saved_model")
    tflite_dir = os.path.join(submission_dir, "tflite")
    tfjs_dir = os.path.join(submission_dir, "tfjs_model")

    os.makedirs(saved_model_dir, exist_ok=True)
    os.makedirs(tflite_dir, exist_ok=True)
    os.makedirs(tfjs_dir, exist_ok=True)

    print("\n--- Mengekspor Format Model ---")
    # SavedModel
    try:
        model.export(saved_model_dir)
    except Exception:
        tf.saved_model.save(model, saved_model_dir)
    print(f"SavedModel : {saved_model_dir}")

    # TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_content = converter.convert()
    tflite_file = os.path.join(tflite_dir, "model.tflite")
    with open(tflite_file, "wb") as f:
        f.write(tflite_content)
    with open(os.path.join(tflite_dir, "label.txt"), "w") as f:
        for lbl in class_labels:
            f.write(f"{lbl}\n")
    print(f"TF-Lite    : {tflite_file}")

    # TFJS
    tfjs_done = False
    try:
        import tensorflowjs as tfjs
        tfjs.converters.save_keras_model(model, tfjs_dir)
        tfjs_done = True
        print(f"TFJS       : {tfjs_dir}")
    except Exception as e:
        try:
            import subprocess
            subprocess.run(f"tensorflowjs_converter --input_format=keras best_model.h5 {tfjs_dir}", shell=True, check=True)
            tfjs_done = True
            print(f"TFJS (cli) : {tfjs_dir}")
        except Exception:
            pass

    # 8. Inference Verification with TFLite
    print("\n--- Verifikasi Inferensi TFLite ---")
    interpreter = tf.lite.Interpreter(model_path=tflite_file)
    interpreter.allocate_tensors()
    inp_idx = interpreter.get_input_details()[0]['index']
    out_idx = interpreter.get_output_details()[0]['index']

    sample_images = []
    for cls in class_labels:
        p = os.path.join(test_dir, cls)
        flist = [f for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if flist:
            sample_images.append((os.path.join(p, random.choice(flist)), cls))

    plt.figure(figsize=(12, 4))
    for i, (fpath, true_lbl) in enumerate(sample_images):
        img = Image.open(fpath).convert('RGB').resize(TARGET_SIZE)
        inp_arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
        interpreter.set_tensor(inp_idx, inp_arr)
        interpreter.invoke()
        res = interpreter.get_tensor(out_idx)[0]
        pred_lbl = class_labels[np.argmax(res)]
        conf = np.max(res) * 100

        plt.subplot(1, len(sample_images), i + 1)
        plt.imshow(img)
        plt.title(f"True: {true_lbl}\nPred: {pred_lbl} ({conf:.1f}%)", color="green" if pred_lbl == true_lbl else "red")
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('inference_results.png', dpi=300)
    print("Hasil inferensi disimpan di inference_results.png")

    # 9. Packaging
    with open(os.path.join(submission_dir, "requirements.txt"), "w") as f:
        f.write("tensorflow>=2.15.0\ntensorflowjs>=4.17.0\nsplit-folders>=0.5.1\npillow>=10.0.0\nmatplotlib>=3.8.0\nseaborn>=0.13.0\nscikit-learn>=1.3.0\npandas>=2.0.0\nnumpy>=1.24.0\n")

    for nb_file in ["notebook.ipynb", "Template_Submission_Akhir.ipynb"]:
        if os.path.exists(nb_file):
            shutil.copy(nb_file, os.path.join(submission_dir, "notebook.ipynb"))
            print(f"Notebook disalin ke {submission_dir}/notebook.ipynb")
            break

    if os.path.exists("README.md"):
        shutil.copy("README.md", os.path.join(submission_dir, "README.md"))
        print(f"README.md disalin ke {submission_dir}/README.md")

    shutil.make_archive("submission", 'zip', submission_dir)
    print(f"\n[SUKSES] Seluruh berkas siap dikumpulkan di submission.zip!")


if __name__ == "__main__":
    main()
