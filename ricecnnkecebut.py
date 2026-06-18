import os

# ============================================================
# FIX: Nonaktifkan MKL oneDNN untuk mencegah crash MaxPooling
# Error: "could not create a memory object" di mkl_maxpooling_op.cc
# ============================================================
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

# ==============================================================================
# 1. KONFIGURASI UTAMA
# ==============================================================================
DATASET_PATH = "archive/Rice_Image_Dataset" 

# Hanya gunakan 3 dari 5 varietas beras agar training lebih cepat
SELECTED_CLASSES = ['Arborio', 'Basmati', 'Jasmine']

IMG_SIZE = (64, 64)   # Diperkecil dari 100x100 → hemat RAM & lebih cepat
BATCH_SIZE = 16       # Diturunkan dari 32 → 16 untuk mengurangi beban memori MKL
EPOCHS = 5            # 5 epoch sudah cukup untuk demo tugas

print("=== Mengonstruksi Pipeline Pengolahan Citra Custom CNN ===")

# ==============================================================================
# 2. MEMUAT DATASET LOKAL (DATA PIPELINING)
# ==============================================================================
# Memuat data training (80%)
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int',          # Label integer untuk sparse_categorical_crossentropy
    crop_to_aspect_ratio=True, # Crop gambar agar tidak distorsi
    class_names=SELECTED_CLASSES   # Filter hanya 3 kelas yang dipilih
)

# Memuat data validasi/testing (20%)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int',
    crop_to_aspect_ratio=True,
    class_names=SELECTED_CLASSES   # Harus sama dengan training
)

class_names = train_ds.class_names
print(f"\nVarietas Beras yang Terdeteksi: {class_names}")

# Optimalisasi performa loading data dari storage lokal laptop
# FIX: urutan shuffle dulu BARU cache, agar buffer tidak tumpang tindih di memori
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(500).cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==============================================================================
# 3. MEMBANGUN / MEMUAT ARSITEKTUR CUSTOM CNN
# ==============================================================================
MODEL_PATH   = "model_rice_cnn.keras"   # File model tersimpan
HISTORY_PATH = "model_rice_history.npy"  # File riwayat training tersimpan

if os.path.exists(MODEL_PATH) and os.path.exists(HISTORY_PATH):
    # ── MODE CEPAT: Model sudah dilatih sebelumnya, langsung load ──
    print("\n[✓] Model tersimpan ditemukan! Melewati training, memuat model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    history_data = np.load(HISTORY_PATH, allow_pickle=True).item()
    model.summary()
else:
    # ── MODE PERTAMA KALI: Bangun dan latih model dari nol ──
    print("\n=== Merakit Lapisan Jaringan Jaraf Tiruan Custom CNN ===")

    model = models.Sequential([
        # Input Layer menerima gambar 64x64 dengan 3 channel warna (RGB)
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),

        # Preprocessing: Mengubah skala piksel dari [0-255] menjadi [0-1]
        layers.Rescaling(1./255),

        # Blok Konvolusi 1: Mencari pola tepian kasar gambar beras
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Blok Konvolusi 2: Mencari pola kelengkungan geometri beras
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Blok Konvolusi 3: Ekstraksi fitur tekstur permukaan yang lebih detail
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Flatten: Mengubah matriks fitur 2D menjadi array 1D lurus
        layers.Flatten(),

        # Fully Connected Layer (Dense) untuk penalaran fitur klasifikasi
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5), # Regularisasi 50% untuk mencegah model menghafal data (overfitting)

        # Output Layer: neuron sejumlah kelas dengan Softmax untuk menghitung probabilitas tiap jenis beras
        layers.Dense(len(class_names), activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # ==============================================================================
    # 4. PROSES TRAINING DENGAN EARLY STOPPING
    # ==============================================================================
    print("\n=== Memulai Proses Pelatihan Jaringan (Training) ===")
    early_stop = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[early_stop]
    )

    # Simpan model dan riwayat training ke disk agar tidak perlu training ulang
    model.save(MODEL_PATH)
    np.save(HISTORY_PATH, history.history)
    history_data = history.history
    print(f"\n[✓] Model disimpan ke: {MODEL_PATH}")
    print(f"[✓] Riwayat training disimpan ke: {HISTORY_PATH}")

# ==============================================================================
# 5. VISUALISASI HASIL TRAINING (OTOMATIS JADI GAMBAR GRAFIK UNTUK LAPORAN)
# ==============================================================================
print("\n=== Membuat Grafik Riwayat Pelatihan ===")
acc = history_data['accuracy']
val_acc = history_data['val_accuracy']
loss = history_data['loss']
val_loss = history_data['val_loss']

epochs_range = range(len(acc))

plt.figure(figsize=(12, 5))
# Kurva Akurasi
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy', color='blue', lw=2)
plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='orange', linestyle='--', lw=2)
plt.title('Kurva Akurasi Model (Custom CNN)')
plt.xlabel('Epoch')
plt.ylabel('Akurasi')
plt.legend(loc='lower right')
plt.grid(True)

# Kurva Loss
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss', color='red', lw=2)
plt.plot(epochs_range, val_loss, label='Validation Loss', color='green', linestyle='--', lw=2)
plt.title('Kurva Kerugian (Loss) Model')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.grid(True)

plt.tight_layout()
plt.savefig("01_kurva_performa_rice.png", dpi=300) # File tersimpan otomatis di folder aktif
plt.show()

# ==============================================================================
# 6. CONFUSION MATRIX (WAJIB - Evaluasi Klasifikasi)
# ==============================================================================
print("\n=== Membuat Confusion Matrix pada Seluruh Data Validasi ===")
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Kumpulkan semua label aktual dan prediksi dari seluruh val_ds
all_labels = []
all_preds  = []

for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    all_labels.extend(labels.numpy())
    all_preds.extend(np.argmax(preds, axis=1))

all_labels = np.array(all_labels)
all_preds  = np.array(all_preds)

# Hitung confusion matrix
cm = confusion_matrix(all_labels, all_preds)

# Plot confusion matrix sebagai heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.5
)
plt.title('Confusion Matrix — Custom CNN Klasifikasi Beras', fontsize=14, fontweight='bold')
plt.ylabel('Label Aktual', fontsize=12)
plt.xlabel('Label Prediksi', fontsize=12)
plt.tight_layout()
plt.savefig("03_confusion_matrix.png", dpi=300)
plt.show()

# Cetak classification report (Precision, Recall, F1-Score per kelas)
print("\n--- Classification Report ---")
print(classification_report(all_labels, all_preds, target_names=class_names))

# ==============================================================================
# 7. VISUALISASI FEATURE MAP — Apa yang Dilihat Conv Layer 1
# ==============================================================================
print("\n=== Visualisasi Feature Map Conv Layer Pertama ===")

# Ambil satu gambar sampel dari val_ds
sample_images, sample_labels = next(iter(val_ds))
sample_img = sample_images[0:1]  # shape: (1, 64, 64, 3)

# Buat model "potongan" yang outputnya adalah Conv2D layer pertama
# Urutan layer Sequential: Rescaling(0) → Conv2D(1) → MaxPool(2) → ...
# FIX: Keras 3 membutuhkan model.inputs (plural) untuk Sequential model
feature_map_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=model.layers[1].output  # Output Conv2D layer pertama (index 1)
)

# Jalankan gambar sampel melalui model potongan
# Gambar tetap [0,255] — layer Rescaling dalam model yang akan normalisasi
feature_maps = feature_map_model.predict(sample_img)  # shape: (1, H, W, 32)

# Plot: gambar asli + 16 dari 32 feature map
fig, axes = plt.subplots(4, 5, figsize=(14, 12))
fig.suptitle(
    f'Feature Map Conv Layer 1 — "{class_names[sample_labels[0].numpy()]}"\n'
    '(32 filter, tampil 16 pertama)',
    fontsize=13, fontweight='bold'
)

# Panel 0: Gambar asli
axes[0, 0].imshow(sample_img[0].numpy().astype("uint8"))
axes[0, 0].set_title("Input Asli", fontsize=9, fontweight='bold')
axes[0, 0].axis("off")

# Panel 1–16: feature map tiap filter
for i in range(1, 17):
    row = i // 5
    col = i %  5
    ax  = axes[row, col]
    ax.imshow(feature_maps[0, :, :, i - 1], cmap='viridis')
    ax.set_title(f"Filter {i}", fontsize=8)
    ax.axis("off")

# Sembunyikan panel yang tidak terpakai (panel 17-19)
for unused in range(17, 20):
    r, c = unused // 5, unused % 5
    axes[r, c].axis("off")

plt.tight_layout()
plt.savefig("04_feature_map_conv1.png", dpi=300)
plt.show()

# ==============================================================================
# 8. VISUALISASI WEIGHT DISTRIBUTION — Distribusi Bobot Setiap Layer
# ==============================================================================
print("\n=== Visualisasi Distribusi Bobot (Weight Distribution) ===")

# Ambil semua layer yang punya bobot (Conv2D dan Dense)
weight_layers = [(layer.name, layer.get_weights()[0])
                 for layer in model.layers
                 if len(layer.get_weights()) > 0]

n = len(weight_layers)
fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
fig.suptitle('Distribusi Bobot (Weights) per Layer setelah Training',
             fontsize=13, fontweight='bold')

for idx, (name, weights) in enumerate(weight_layers):
    ax = axes[idx] if n > 1 else axes
    flat_weights = weights.flatten()
    ax.hist(flat_weights, bins=60, color='steelblue', edgecolor='none', alpha=0.8)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.2, label='w=0')
    ax.set_title(f"{name}\n(mean={flat_weights.mean():.3f}, std={flat_weights.std():.3f})",
                 fontsize=9)
    ax.set_xlabel("Nilai Bobot")
    ax.set_ylabel("Frekuensi")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("05_weight_distribution.png", dpi=300)
plt.show()

# ==============================================================================
# 9. DEMO INFERENSI VISUAL (BUKTI NYATA TEBAKAN AI UNTUK LAPORAN UAS)
# ==============================================================================
print("\n=== Melakukan Inferensi Visual Acak pada Data Uji ===")

for images, labels in val_ds.take(1):
    predictions = model.predict(images)

    plt.figure(figsize=(12, 12))
    for i in range(min(9, len(images))):
        ax = plt.subplot(3, 3, i + 1)
        # Gambar masih dalam rentang [0,255] — tampilkan apa adanya
        plt.imshow(images[i].numpy().astype("uint8"))

        pred_idx   = np.argmax(predictions[i])
        actual_idx = labels[i].numpy()

        pred_name   = class_names[pred_idx]
        actual_name = class_names[actual_idx]
        confidence  = predictions[i][pred_idx] * 100

        title_text  = f"Pred: {pred_name} ({confidence:.1f}%)\nAktual: {actual_name}"
        title_color = "green" if pred_idx == actual_idx else "red"

        plt.title(title_text, color=title_color, fontsize=10, fontweight='bold')
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("02_bukti_inferensi_beras.png", dpi=300)
    plt.show()

print("\n[✓] Selesai! Seluruh proses sukses dieksekusi.")
print("File output yang dihasilkan:")
print("  01_kurva_performa_rice.png     — Kurva Training/Validation Loss & Accuracy")
print("  02_bukti_inferensi_beras.png   — Inferensi Visual 9 Gambar Sampel")
print("  03_confusion_matrix.png        — Confusion Matrix Lengkap (WAJIB)")
print("  04_feature_map_conv1.png       — Feature Map Conv Layer 1 (WAJIB internal)")
print("  05_weight_distribution.png     — Distribusi Bobot per Layer (WAJIB internal)")