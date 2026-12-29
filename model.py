"""
Model module for Plant Disease Detection.
Contains logging setup, data loading, model architecture, training, evaluation, and prediction.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import EfficientNetB0
import tensorflow.keras.layers as L

import config

# ============================================================================
# SECTION 1 — LOGGING SETUP
# ============================================================================


def setup_logging() -> logging.Logger:
    """Configure logging and return the logger."""
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("plant_disease_detection")
    logger.setLevel(config.LOG_LEVEL)

    if not logger.handlers:
        formatter = logging.Formatter(config.LOG_FORMAT)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        file_handler = logging.FileHandler(str(config.LOG_PATH), encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


logger = setup_logging()


def _ensure_outputs_dir() -> None:
    """Create the outputs directory if it does not exist."""
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


_VALID_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


# ============================================================================
# SECTION 2 — DATA LOADING
# ============================================================================


PLANT_VILLAGE_CLASSES: List[str] = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry___Powdery_mildew", "Cherry___healthy",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot", "Corn___Common_rust",
    "Corn___Northern_Leaf_Blight", "Corn___healthy", "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
    "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus", "Tomato___healthy"
]


def generate_synthetic_data(data_dir: Path) -> None:
    """Create a minimal synthetic dataset when no real images are available."""
    logger.info("Generating synthetic dataset because no data was found.")
    data_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(config.SEED)

    for class_name in PLANT_VILLAGE_CLASSES:
        class_dir = data_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        for index in range(5):
            image_array = np.random.randint(0, 256, (config.IMAGE_SIZE[0], config.IMAGE_SIZE[1], 3), dtype=np.uint8)
            image_array[50:150, 50:150, 1] = np.random.randint(100, 256)
            image = Image.fromarray(image_array)
            image.save(class_dir / f"synthetic_{index}.jpg")

    logger.info(f"Generated synthetic dataset with {len(PLANT_VILLAGE_CLASSES)} classes.")


def get_augmentation_layer() -> tf.keras.Sequential:
    """Build the augmentation pipeline used only for training."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomRotation(config.ROTATION_FACTOR, seed=config.SEED),
        tf.keras.layers.RandomTranslation(config.HEIGHT_SHIFT_FACTOR, config.WIDTH_SHIFT_FACTOR, seed=config.SEED),
        tf.keras.layers.RandomZoom(config.ZOOM_FACTOR, seed=config.SEED),
        tf.keras.layers.RandomFlip("horizontal", seed=config.SEED),
    ], name="data_augmentation")


def load_data(
    data_dir: Path,
    batch_size: int = config.BATCH_SIZE
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, List[str]]:
    """Load the dataset, split into train/val/test, normalize, and augment training data."""
    try:
        if not data_dir.exists() or not any(data_dir.iterdir()):
            generate_synthetic_data(data_dir)

        dataset = tf.keras.utils.image_dataset_from_directory(
            directory=str(data_dir),
            labels="inferred",
            label_mode="int",
            image_size=config.IMAGE_SIZE,
            batch_size=1,
            shuffle=True,
            seed=config.SEED
        )

        class_names = dataset.class_names
        if not class_names:
            raise ValueError(f"No classes found in {data_dir}")

        _ensure_outputs_dir()
        with open(config.CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
            json.dump(class_names, f, indent=2)
        logger.info(f"Saved {len(class_names)} class names to {config.CLASS_NAMES_PATH}")

        dataset = dataset.unbatch()
        # Try to get cardinality from the tf.data pipeline. Some setups
        # return UNKNOWN (a negative value) which should not be treated
        # as "no files". Fall back to counting files on disk when
        # cardinality is unknown or non-positive.
        try:
            card = tf.data.experimental.cardinality(dataset).numpy()
        except Exception:
            card = -1

        if isinstance(card, (int, np.integer)) and card > 0:
            total_images = int(card)
        else:
            # Fallback: count image files on disk using valid extensions
            total_images = 0
            for p in data_dir.rglob("*"):
                try:
                    if p.suffix.lower() in _VALID_IMAGE_EXTENSIONS and p.is_file():
                        total_images += 1
                except Exception:
                    continue

        if total_images <= 0:
            raise ValueError(f"No valid images found in {data_dir}")

        test_size = int(total_images * config.TEST_SPLIT)
        val_size = int(total_images * config.VALIDATION_SPLIT)
        train_size = total_images - test_size - val_size
        logger.info(f"Dataset split sizes: train={train_size}, val={val_size}, test={test_size}")

        dataset = dataset.shuffle(buffer_size=total_images, seed=config.SEED)
        test_ds = dataset.take(test_size)
        remainder = dataset.skip(test_size)
        val_ds = remainder.take(val_size)
        train_ds = remainder.skip(val_size)

        rescaler = tf.keras.layers.Rescaling(1.0 / 255.0)
        train_ds = train_ds.map(lambda x, y: (rescaler(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.map(lambda x, y: (rescaler(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        test_ds = test_ds.map(lambda x, y: (rescaler(x), y), num_parallel_calls=tf.data.AUTOTUNE)

        augmentation = get_augmentation_layer()
        train_ds = train_ds.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )

        train_ds = train_ds.shuffle(buffer_size=1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        test_ds = test_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

        return train_ds, val_ds, test_ds, class_names

    except Exception as error:
        logger.error(f"Failed to load data: {error}")
        raise


# ============================================================================
# SECTION 3 — MODEL ARCHITECTURE
# ============================================================================


def build_model(num_classes: int) -> tf.keras.Model:
    """Create the EfficientNetB0 transfer learning architecture."""
    try:
        inputs = tf.keras.Input(shape=config.INPUT_SHAPE, name="input_image")
        base_model = EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=config.INPUT_SHAPE
        )

        base_model.trainable = False

        x = L.Rescaling(255.0, name="rescale_to_255")(inputs)
        x = base_model(x, training=False)
        x = L.GlobalAveragePooling2D(name="global_average_pooling")(x)
        x = L.BatchNormalization(name="batch_norm_head")(x)
        x = L.Dropout(config.DROPOUT_RATE, name="dropout_head")(x)
        outputs = L.Dense(num_classes, activation="softmax", name="predictions")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="PlantDiseaseDetector")
        logger.info("Built EfficientNetB0 model architecture")
        return model

    except Exception as error:
        logger.error(f"Failed to build model: {error}")
        raise


def _unfreeze_top_layers(model: tf.keras.Model) -> None:
    """Unfreeze the last UNFREEZE_LAYERS layers of the base model while keeping BatchNorm frozen."""
    base_model = None
    for candidate in model.layers:
        if isinstance(candidate, tf.keras.Model) and "efficientnet" in candidate.name:
            base_model = candidate
            break

    if base_model is None:
        raise ValueError("Could not locate the EfficientNetB0 base model")

    base_model.trainable = True
    unfreeze_start = max(0, len(base_model.layers) - config.UNFREEZE_LAYERS)

    for layer in base_model.layers[:unfreeze_start]:
        layer.trainable = False

    for layer in base_model.layers[unfreeze_start:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    trainable_layers = sum(1 for layer in base_model.layers if layer.trainable)
    logger.info(f"Unfroze {trainable_layers} layers of the base model")


# ============================================================================
# SECTION 4 — TRAINING
# ============================================================================


def _build_callbacks() -> List[tf.keras.callbacks.Callback]:
    """Create training callbacks used for both phases."""
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=config.EARLY_STOPPING_MONITOR,
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=config.REDUCE_LR_MONITOR,
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.MIN_LR,
            verbose=1
        ),
    ]


def train(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    num_classes: int
) -> Dict[str, Any]:
    """Train the model in two phases and save training history."""
    try:
        _ensure_outputs_dir()

        callbacks_phase1 = _build_callbacks()

        logger.info("Starting Phase 1 training with frozen base model")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=config.PHASE1_LR),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        history_phase1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.PHASE1_EPOCHS,
            callbacks=callbacks_phase1,
            verbose=1
        )

        history_dict: Dict[str, Any] = {
            "loss": [float(x) for x in history_phase1.history["loss"]],
            "accuracy": [float(x) for x in history_phase1.history["accuracy"]],
            "val_loss": [float(x) for x in history_phase1.history["val_loss"]],
            "val_accuracy": [float(x) for x in history_phase1.history["val_accuracy"]],
            "phase_transition_epoch": len(history_phase1.epoch)
        }

        _unfreeze_top_layers(model)
        logger.info("Starting Phase 2 fine-tuning")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=config.PHASE2_LR),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        callbacks_phase2 = _build_callbacks()
        history_phase2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.PHASE1_EPOCHS + config.PHASE2_EPOCHS,
            initial_epoch=config.PHASE1_EPOCHS,
            callbacks=callbacks_phase2,
            verbose=1
        )

        history_dict["loss"].extend([float(x) for x in history_phase2.history["loss"]])
        history_dict["accuracy"].extend([float(x) for x in history_phase2.history["accuracy"]])
        history_dict["val_loss"].extend([float(x) for x in history_phase2.history["val_loss"]])
        history_dict["val_accuracy"].extend([float(x) for x in history_phase2.history["val_accuracy"]])

        with open(config.HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(history_dict, f, indent=2)
        logger.info(f"Saved merged training history to {config.HISTORY_PATH}")

        return history_dict

    except Exception as error:
        logger.error(f"Failed during training: {error}")
        raise


# ============================================================================
# SECTION 5 — EVALUATION
# ============================================================================


def evaluate(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    class_names: List[str],
    history: Dict[str, Any]
) -> Tuple[float, float]:
    """Evaluate the trained model and save metrics plots and reports."""
    try:
        _ensure_outputs_dir()

        logger.info("Evaluating model on test dataset")
        results = model.evaluate(test_ds, verbose=0)
        test_loss, test_accuracy = float(results[0]), float(results[1])
        logger.info(f"Test loss: {test_loss:.4f}, Test accuracy: {test_accuracy:.4f}")

        y_true: List[int] = []
        y_pred: List[int] = []
        y_pred_probs: List[np.ndarray] = []
        misclassified: List[Dict[str, Any]] = []

        for batch_images, batch_labels in test_ds:
            batch_probs = model.predict(batch_images, verbose=0)
            batch_preds = np.argmax(batch_probs, axis=1)
            y_true.extend(batch_labels.numpy().tolist())
            y_pred.extend(batch_preds.tolist())
            y_pred_probs.extend(batch_probs.tolist())

            for idx, true_label in enumerate(batch_labels.numpy()):
                predicted_label = int(batch_preds[idx])
                if int(true_label) != predicted_label:
                    true_confidence = float(batch_probs[idx][int(true_label)])
                    misclassified.append({
                        "image": batch_images[idx].numpy(),
                        "true_label": int(true_label),
                        "pred_label": predicted_label,
                        "true_conf": true_confidence,
                    })

        _plot_training_curves(history)
        _plot_confusion_matrix(np.array(y_true), np.array(y_pred), class_names)
        _save_classification_report(np.array(y_true), np.array(y_pred), class_names)
        _plot_top10_misclassified(misclassified, class_names)

        return test_loss, test_accuracy

    except Exception as error:
        logger.error(f"Failed during evaluation: {error}")
        raise


def _plot_training_curves(history: Dict[str, Any]) -> None:
    """Plot training and validation loss and accuracy curves."""
    try:
        epochs = range(1, len(history["loss"]) + 1)
        transition = history.get("phase_transition_epoch")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(epochs, history["loss"], label="Train Loss")
        axes[0].plot(epochs, history["val_loss"], label="Val Loss")
        if transition and 0 < transition < len(history["loss"]):
            axes[0].axvline(x=transition, color="green", linestyle="--", label="Phase 2 Start")
        axes[0].set_title("Loss Curves")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, history["accuracy"], label="Train Accuracy")
        axes[1].plot(epochs, history["val_accuracy"], label="Val Accuracy")
        if transition and 0 < transition < len(history["accuracy"]):
            axes[1].axvline(x=transition, color="green", linestyle="--", label="Phase 2 Start")
        axes[1].set_title("Accuracy Curves")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(config.TRAINING_PLOT_PATH, bbox_inches="tight", dpi=150)
        plt.close()
        logger.info(f"Saved training curves to {config.TRAINING_PLOT_PATH}")

    except Exception as error:
        logger.error(f"Failed to plot training curves: {error}")
        raise


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> None:
    """Plot and save the confusion matrix heatmap."""
    try:
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(max(10, len(class_names) // 2), max(10, len(class_names) // 2)))
        sns.heatmap(
            cm,
            annot=len(class_names) <= 20,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(config.CONFUSION_MATRIX_PATH, bbox_inches="tight", dpi=150)
        plt.close()
        logger.info(f"Saved confusion matrix to {config.CONFUSION_MATRIX_PATH}")

    except Exception as error:
        logger.error(f"Failed to plot confusion matrix: {error}")
        raise


def _save_classification_report(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> None:
    """Save classification report to a text file."""
    try:
        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            digits=4,
            zero_division=0
        )
        with open(config.CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as f:
            f.write("=== Classification Report ===\n")
            f.write(report)
        logger.info(f"Saved classification report to {config.CLASSIFICATION_REPORT_PATH}")

    except Exception as error:
        logger.error(f"Failed to save classification report: {error}")
        raise


def _plot_top10_misclassified(misclassified_list: List[Dict[str, Any]], class_names: List[str]) -> None:
    """Plot the top 10 most severe misclassifications."""
    try:
        if not misclassified_list:
            logger.info("No misclassified examples to plot.")
            return

        misclassified_list = sorted(misclassified_list, key=lambda item: item["true_conf"])
        top_images = misclassified_list[:10]
        cols = 5
        rows = int(np.ceil(len(top_images) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
        axes = axes.flatten()

        for index, ax in enumerate(axes):
            if index < len(top_images):
                item = top_images[index]
                image = np.clip(item["image"], 0.0, 1.0)
                ax.imshow(image)
                true_name = class_names[item["true_label"]].split("___")[-1]
                pred_name = class_names[item["pred_label"]].split("___")[-1]
                ax.set_title(
                    f"True: {true_name}\nPred: {pred_name}\nConf: {item['true_conf']:.2%}",
                    fontsize=8,
                    color="red"
                )
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(config.MISCLASSIFIED_PLOT_PATH, bbox_inches="tight", dpi=150)
        plt.close()
        logger.info(f"Saved top misclassified images to {config.MISCLASSIFIED_PLOT_PATH}")

    except Exception as error:
        logger.error(f"Failed to plot misclassified images: {error}")
        raise


# ============================================================================
# SECTION 6 — PREDICTION
# ============================================================================


_cached_model: Optional[tf.keras.Model] = None
_cached_class_names: Optional[List[str]] = None


def _load_resources() -> None:
    """Load the trained model and class names if not already loaded."""
    global _cached_model, _cached_class_names

    if _cached_class_names is None:
        if not config.CLASS_NAMES_PATH.exists():
            raise FileNotFoundError(f"Class names file not found at {config.CLASS_NAMES_PATH}")
        with open(config.CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            _cached_class_names = json.load(f)
        logger.info(f"Loaded {len(_cached_class_names)} class names")

    if _cached_model is None:
        if not config.MODEL_PATH.exists():
            raise FileNotFoundError(f"Trained model not found at {config.MODEL_PATH}")
        _cached_model = tf.keras.models.load_model(str(config.MODEL_PATH))
        logger.info(f"Loaded trained model from {config.MODEL_PATH}")


def predict_single(image_path: str, show: bool = False) -> Dict[str, Any]:
    """Run inference on a single image file."""
    try:
        _load_resources()

        image_file = Path(image_path)
        if not image_file.exists():
            raise FileNotFoundError(f"Image not found at {image_file}")
        if image_file.suffix.lower() not in _VALID_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {image_file.suffix}")

        img = Image.open(image_file).convert("RGB")
        img = img.resize(config.IMAGE_SIZE)
        array = np.asarray(img, dtype=np.float32) / 255.0
        batch = np.expand_dims(array, axis=0)

        predictions = _cached_model.predict(batch, verbose=0)[0]
        top_indices = np.argsort(predictions)[::-1][:3]

        top3 = [
            {"class": _cached_class_names[idx], "confidence": float(predictions[idx])}
            for idx in top_indices
        ]

        result = {
            "class": top3[0]["class"],
            "confidence_pct": top3[0]["confidence"],
            "top3": top3
        }

        logger.info(f"Predicted {result['class']} with confidence {result['confidence_pct']:.2%}")

        if show:
            _plot_prediction(array, result, image_file.name)

        return result

    except Exception as error:
        logger.error(f"Failed to predict single image: {error}")
        raise


def _plot_prediction(image_array: np.ndarray, result: Dict[str, Any], filename: str) -> None:
    """Display and save a figure showing the image alongside its top-3 predictions."""
    try:
        _ensure_outputs_dir()

        fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(13, 6),
                                              gridspec_kw={"width_ratios": [1, 1.4]})
        fig.patch.set_facecolor("#f8f9fa")

        # --- Image ---
        ax_img.imshow(np.clip(image_array, 0.0, 1.0))
        ax_img.set_title(f"Fichier : {filename}", fontsize=10, color="#555555")
        ax_img.axis("off")

        # Cadre coloré autour de l'image
        for spine in ax_img.spines.values():
            spine.set_edgecolor("#27ae60")
            spine.set_linewidth(2)

        # --- Barres Top 3 ---
        classes = [item["class"].replace("___", "\n").replace("_", " ") for item in result["top3"]]
        confidences = [item["confidence"] * 100 for item in result["top3"]]
        colors = ["#27ae60", "#3498db", "#bdc3c7"]

        ax_bar.set_facecolor("#f8f9fa")
        bars = ax_bar.barh([2, 1, 0], confidences, color=colors,
                           edgecolor="white", height=0.55)
        ax_bar.set_yticks([2, 1, 0])
        ax_bar.set_yticklabels(classes, fontsize=10)
        ax_bar.set_xlabel("Confiance (%)", fontsize=10)
        ax_bar.set_title("Top 3 Prédictions", fontsize=12, fontweight="bold")
        ax_bar.set_xlim(0, 115)
        ax_bar.grid(axis="x", alpha=0.3, linestyle="--")
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

        for bar, conf in zip(bars, confidences):
            ax_bar.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2,
                        f"{conf:.1f}%", va="center", fontsize=11, fontweight="bold")

        # --- Informations sous l'image ---
        plant, disease = (result["class"].split("___") + [""])[:2]
        plant = plant.replace("_", " ")
        disease = disease.replace("_", " ") if disease else "healthy"

        info_text = (
            f"Plante  : {plant}\n"
            f"Maladie : {disease}\n"
            f"Confiance : {result['confidence_pct']:.1%}"
        )
        ax_img.text(0.5, -0.08, info_text, transform=ax_img.transAxes,
                    fontsize=10, ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#dfe6e9", alpha=0.8),
                    family="monospace")

        predicted_label = result["class"].replace("___", " — ").replace("_", " ")
        fig.suptitle(f"Résultat : {predicted_label}",
                     fontsize=14, fontweight="bold", color="#27ae60", y=1.01)

        plt.tight_layout()

        # Sauvegarder
        out_path = config.OUTPUTS_DIR / "prediction_display.png"
        plt.savefig(out_path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
        logger.info(f"Saved prediction display to {out_path}")
        print(f"\n  Image sauvegardee : {out_path}")

        # Afficher la fenetre
        plt.show()

    except Exception as error:
        logger.warning(f"Could not display prediction: {error}")


def predict_folder(folder_path: str) -> str:
    """Run batch inference on all images inside a folder and export CSV."""
    try:
        folder = Path(folder_path)
        if not folder.is_dir():
            raise NotADirectoryError(f"Folder not found: {folder}")

        image_files = sorted(
            [path for path in folder.iterdir() if path.suffix.lower() in _VALID_IMAGE_EXTENSIONS]
        )
        if not image_files:
            raise ValueError(f"No supported images found in {folder}")

        _load_resources()
        results: List[Dict[str, Any]] = []
        for image_file in image_files:
            try:
                prediction = predict_single(str(image_file))
                top3_text = ", ".join([
                    f"{item['class']}({item['confidence']:.2%})" for item in prediction["top3"]
                ])
                results.append({
                    "image_name": image_file.name,
                    "predicted_class": prediction["class"],
                    "confidence": prediction["confidence_pct"],
                    "top_3_predictions": top3_text
                })
            except Exception as inner_error:
                logger.warning(f"Skipping {image_file.name}: {inner_error}")

        _ensure_outputs_dir()
        csv_path = config.PREDICTIONS_CSV_PATH
        pd.DataFrame(results).to_csv(csv_path, index=False)
        logger.info(f"Exported batch predictions to {csv_path}")
        return str(csv_path)

    except Exception as error:
        logger.error(f"Failed to predict folder: {error}")
        raise
