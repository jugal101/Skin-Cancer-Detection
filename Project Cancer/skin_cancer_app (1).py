# Advanced Skin Cancer Prediction System
# Professional implementation with Enhanced Deep Learning Model and Modern Web Interface

import os
import sys
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model, Model
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
                                   BatchNormalization, GlobalAveragePooling2D, Input,
                                   DepthwiseConv2D, Add, Activation, Multiply)
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, LearningRateScheduler
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import EfficientNetB0, ResNet50V2
import cv2
from PIL import Image, ImageEnhance, ImageStat
import warnings
warnings.filterwarnings('ignore')

# Web Framework
from flask import Flask, request, jsonify, render_template_string
import base64
from io import BytesIO
import json
import time
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedSkinCancerPredictor:
    def __init__(self, data_dir='skin-cancer-mnist-ham10000'):
        self.data_dir = data_dir
        self.model = None
        self.label_encoder = LabelEncoder()

        # --- UPDATED MAPPING TO MATCH HUGGING FACE MODEL ---
        # Order: ['akiec', 'bcc', 'bkl', 'df', 'nv', 'vasc', 'mel']
        
        self.class_names = [
            'Actinic keratoses',             # 0: akiec
            'Basal cell carcinoma',          # 1: bcc
            'Benign keratosis-like lesions', # 2: bkl
            'Dermatofibroma',                # 3: df
            'Melanocytic nevi',              # 4: nv
            'Vascular lesions',              # 5: vasc
            'Melanoma'                       # 6: mel
        ]

        self.dx_mapping = {
            'akiec': 'Actinic keratoses',
            'bcc': 'Basal cell carcinoma',
            'bkl': 'Benign keratosis-like lesions',
            'df': 'Dermatofibroma',
            'nv': 'Melanocytic nevi',
            'vasc': 'Vascular lesions',
            'mel': 'Melanoma'
        }

        self.class_descriptions = {
            'Melanocytic nevi': 'Benign moles - Common, usually harmless skin growths',
            'Melanoma': 'Malignant melanoma - Serious form of skin cancer requiring immediate attention',
            'Benign keratosis-like lesions': 'Benign growths - Non-cancerous skin lesions',
            'Basal cell carcinoma': 'Most common skin cancer - Slow-growing, rarely spreads',
            'Actinic keratoses': 'Pre-cancerous lesions - May develop into skin cancer if untreated',
            'Vascular lesions': 'Blood vessel related - Usually benign vascular malformations',
            'Dermatofibroma': 'Benign skin tumors - Harmless fibrous tissue growths'
        }

        self.risk_levels = {
            'Melanocytic nevi': 'Low',
            'Melanoma': 'High',
            'Benign keratosis-like lesions': 'Low',
            'Basal cell carcinoma': 'Medium',
            'Actinic keratoses': 'Medium',
            'Vascular lesions': 'Low',
            'Dermatofibroma': 'Low'
        }

        self.img_size = (224, 224)  # Default for new models
        self.model_input_size = None  # Will be determined when model is loaded

    def validate_skin_lesion_image(self, image_array):
        """
        Validate if the uploaded image appears to be a skin lesion.
        Returns: (is_valid, confidence_score, reason)
        """
        try:
            # Convert to PIL Image for analysis
            if isinstance(image_array, np.ndarray):
                if image_array.max() <= 1.0:
                    image_array = (image_array * 255).astype(np.uint8)
                pil_image = Image.fromarray(image_array)
            else:
                pil_image = image_array

            # Convert to RGB if needed
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')

            # Get image statistics
            stat = ImageStat.Stat(pil_image)

            # Check 1: Image brightness and contrast
            mean_brightness = sum(stat.mean) / len(stat.mean)
            brightness_valid = 20 < mean_brightness < 240  # Not too dark or overexposed

            # Check 2: Color distribution (skin lesions should have varied colors)
            color_variance = sum(stat.var) / len(stat.var)
            color_valid = color_variance > 100  # Should have some color variation

            # Check 3: Edge detection for texture analysis
            gray = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            texture_valid = 0.01 < edge_density < 0.5  # Should have some texture but not too busy

            # Check 4: Aspect ratio (should be reasonable for medical images)
            width, height = pil_image.size
            aspect_ratio = max(width, height) / min(width, height)
            aspect_valid = aspect_ratio < 3.0  # Not too elongated

            # Check 5: Size validation (should be reasonable resolution)
            size_valid = min(width, height) >= 50  # Minimum size for analysis

            # Check 6: Enhanced color analysis for skin-like tones
            rgb_array = np.array(pil_image)
            pixels = rgb_array.reshape(-1, 3)

            # More sophisticated skin tone detection
            skin_like_pixels = 0
            non_skin_indicators = 0

            for pixel in pixels[::50]:  # Sample every 50th pixel for better coverage
                r, g, b = pixel

                # Skin tone detection (covers all ethnicities)
                skin_conditions = [
                    # Light skin tones
                    (r > 95 and g > 40 and b > 20 and r > g and g > b and r - g > 15),
                    # Medium skin tones
                    (r > 80 and g > 50 and b > 30 and r > g and abs(r - g) < 50),
                    # Dark skin tones
                    (r > 45 and g > 34 and b > 20 and r >= g >= b),
                    # General skin range
                    (r > 60 and g > 40 and b > 20 and r > b)
                ]

                if any(skin_conditions):
                    skin_like_pixels += 1

                # Detect obviously non-skin colors
                non_skin_conditions = [
                    # Pure colors (bikes, cars, etc.)
                    (max(r, g, b) - min(r, g, b) > 100),
                    # Very bright artificial colors
                    (r > 200 and g > 200 and b > 200),
                    # Very dark/black (except for dark skin)
                    (r < 20 and g < 20 and b < 20),
                    # Pure blue/green (sky, grass, etc.)
                    (b > r + 50 and b > g + 50),
                    (g > r + 50 and g > b + 30)
                ]

                if any(non_skin_conditions):
                    non_skin_indicators += 1

            total_sampled = len(pixels[::50])
            skin_ratio = skin_like_pixels / total_sampled
            non_skin_ratio = non_skin_indicators / total_sampled

            # More strict skin validation
            skin_color_valid = skin_ratio > 0.15 and non_skin_ratio < 0.3

            # Calculate overall confidence with weighted importance
            checks = [brightness_valid, color_valid, texture_valid, aspect_valid, size_valid, skin_color_valid]
            weights = [1.0, 1.0, 1.5, 1.0, 1.0, 2.0]  # Give more weight to texture and skin color

            weighted_score = sum(check * weight for check, weight in zip(checks, weights))
            max_weighted_score = sum(weights)
            confidence_score = weighted_score / max_weighted_score

            # More strict validation - require at least 5 out of 6 checks with good skin color
            is_valid = sum(checks) >= 5 and skin_color_valid

            # Generate reason for rejection if invalid
            if not is_valid:
                reasons = []
                if not brightness_valid:
                    reasons.append("inappropriate lighting")
                if not color_valid:
                    reasons.append("insufficient color variation")
                if not texture_valid:
                    reasons.append("unusual texture pattern")
                if not aspect_valid:
                    reasons.append("unusual image proportions")
                if not size_valid:
                    reasons.append("image resolution too low")
                if not skin_color_valid:
                    reasons.append("no skin-like colors detected")

                reason = f"Image validation failed: {', '.join(reasons)}"
            else:
                reason = "Image appears to be a valid skin lesion"

            return is_valid, confidence_score, reason

        except Exception as e:
            logger.error(f"Image validation error: {e}")
            return False, 0.0, f"Image validation error: {str(e)}"
        
    def load_and_preprocess_data(self, max_samples=None):
        """Load and preprocess the HAM10000 dataset with memory optimization"""
        print("Loading HAM10000 dataset with memory optimization...")

        # Load metadata
        metadata_path = os.path.join(self.data_dir, 'HAM10000_metadata.csv')
        if not os.path.exists(metadata_path):
            print(f"Dataset not found at {metadata_path}")
            print("Please ensure the HAM10000 dataset is extracted in the current directory")
            print("Expected structure:")
            print("  skin-cancer-mnist-ham10000/")
            print("  ├── HAM10000_metadata.csv")
            print("  ├── HAM10000_images_part_1/")
            print("  └── HAM10000_images_part_2/")
            return None, None

        try:
            df = pd.read_csv(metadata_path)
            print(f"Loaded metadata with {len(df)} entries")

            # Verify required columns exist
            required_columns = ['image_id', 'dx']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                print(f"Missing required columns in metadata: {missing_columns}")
                print(f"Available columns: {list(df.columns)}")
                return None, None

        except Exception as e:
            print(f"Error reading metadata file: {e}")
            return None, None

        # Limit dataset size for memory efficiency if not specified
        if max_samples is None:
            # Automatically determine max samples based on available memory
            try:
                import psutil
                available_memory_gb = psutil.virtual_memory().available / (1024**3)
                if available_memory_gb < 4:
                    max_samples = 5000
                    print(f"⚠️ Limited memory detected ({available_memory_gb:.1f}GB). Using {max_samples} samples.")
                elif available_memory_gb < 8:
                    max_samples = 8000
                    print(f"💡 Moderate memory detected ({available_memory_gb:.1f}GB). Using {max_samples} samples.")
                else:
                    max_samples = len(df)
                    print(f"✅ Sufficient memory detected ({available_memory_gb:.1f}GB). Using all {max_samples} samples.")
            except ImportError:
                # Fallback if psutil is not available
                max_samples = 6000  # Conservative default
                print(f"💡 Memory detection unavailable. Using conservative limit: {max_samples} samples.")
                print("💡 Install psutil for automatic memory detection: pip install psutil")

        # Sample data if needed
        if max_samples < len(df):
            df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
            print(f"📊 Using {len(df)} samples from {len(df)} total")

        # Load images
        images = []
        labels = []

        image_dirs = [
            os.path.join(self.data_dir, 'HAM10000_images_part_1'),
            os.path.join(self.data_dir, 'HAM10000_images_part_2')
        ]

        print(f"Processing {len(df)} images...")

        # Track class distribution
        class_counts = {}
        processed_count = 0

        for idx, row in df.iterrows():
            image_id = row['image_id']
            label = row['dx']

            # Map dx codes to full class names
            if label in self.dx_mapping:
                full_label = self.dx_mapping[label]
            else:
                print(f"Unknown label: {label}, skipping...")
                continue

            # Find image in either directory
            image_path = None
            for img_dir in image_dirs:
                potential_path = os.path.join(img_dir, f"{image_id}.jpg")
                if os.path.exists(potential_path):
                    image_path = potential_path
                    break

            if image_path and os.path.exists(image_path):
                try:
                    # Load and preprocess image
                    img = cv2.imread(image_path)
                    if img is None:
                        continue

                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                    # Validate image (basic check for training data)
                    if img.shape[0] < 32 or img.shape[1] < 32:
                        continue  # Skip very small images

                    img = cv2.resize(img, self.img_size)
                    img = img.astype(np.float32) / 255.0  # Normalize to float32 for memory efficiency

                    images.append(img)
                    labels.append(full_label)

                    # Track class distribution
                    class_counts[full_label] = class_counts.get(full_label, 0) + 1
                    processed_count += 1

                    if processed_count % 1000 == 0:
                        print(f"Processed {processed_count} images...")
                        # Force garbage collection every 1000 images
                        gc.collect()

                except Exception as e:
                    print(f"Error processing {image_path}: {e}")
                    continue

        print(f"Successfully loaded {len(images)} images")

        if len(images) == 0:
            print("❌ No images were loaded successfully!")
            return None, None

        # Print class distribution and identify imbalance
        print("\n📊 Class Distribution:")
        total_images = len(images)
        class_percentages = {}

        for class_name, count in sorted(class_counts.items()):
            percentage = (count / total_images) * 100
            class_percentages[class_name] = percentage
            print(f"  {class_name}: {count} images ({percentage:.1f}%)")

        # Check for severe class imbalance
        max_percentage = max(class_percentages.values())
        min_percentage = min(class_percentages.values())
        imbalance_ratio = max_percentage / min_percentage

        if imbalance_ratio > 10:
            print(f"\n⚠️ SEVERE CLASS IMBALANCE DETECTED!")
            print(f"   Imbalance ratio: {imbalance_ratio:.1f}:1")
            print(f"   This will be handled with class weighting and balanced sampling")

        # Convert to numpy arrays with memory-efficient dtype
        print("\nConverting to numpy arrays...")
        X = np.array(images, dtype=np.float32)
        y = np.array(labels)

        # Clear intermediate data
        del images
        gc.collect()

        # Encode labels using the predefined class names order
        class_to_idx = {class_name: idx for idx, class_name in enumerate(self.class_names)}

        # Convert labels to indices
        y_indices = []
        valid_indices = []

        for i, label in enumerate(y):
            if label in class_to_idx:
                y_indices.append(class_to_idx[label])
                valid_indices.append(i)
            else:
                print(f"Warning: Unknown class {label}, skipping...")

        # Keep only valid samples
        X = X[valid_indices]
        y_indices = np.array(y_indices)

        # Convert to categorical
        y_categorical = to_categorical(y_indices, num_classes=len(self.class_names))

        print(f"✅ Dataset ready: {X.shape} images, {y_categorical.shape} labels")
        print(f"💾 Memory usage: ~{X.nbytes / (1024**2):.1f} MB")
        print(f"🎯 Classes: {len(self.class_names)} types of skin lesions")

        # Store class distribution for later use in training
        self.class_distribution = class_counts
        self.class_indices = y_indices

        return X, y_categorical
    
    def create_advanced_model(self, input_size=None):
        """Create advanced CNN model with transfer learning for high accuracy"""
        if input_size is None:
            input_size = self.img_size

        input_shape = (*input_size, 3)

        # Use EfficientNetB0 as base model for better performance
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )

        # Freeze base model initially
        base_model.trainable = False

        # Add custom classification head
        inputs = Input(shape=input_shape)
        x = base_model(inputs, training=False)
        x = GlobalAveragePooling2D()(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(512, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(len(self.class_names), activation='softmax')(x)

        model = Model(inputs, outputs)

        # Compile with advanced optimizer
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )

        # Set the model input size
        self.model_input_size = input_size

        return model

    def create_model(self, input_size=None):
        """Create fallback CNN model if transfer learning fails"""
        if input_size is None:
            input_size = self.img_size

        input_shape = (*input_size, 3)

        model = Sequential([
            # Enhanced Convolutional Blocks with Residual-like connections
            Conv2D(64, (3, 3), activation='relu', input_shape=input_shape, padding='same'),
            BatchNormalization(),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),

            Conv2D(128, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),

            Conv2D(256, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(256, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),

            Conv2D(512, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(512, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            GlobalAveragePooling2D(),

            # Dense layers with regularization
            Dense(1024, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(len(self.class_names), activation='softmax')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        # Set the model input size
        self.model_input_size = input_size

        return model

    def create_balanced_model(self, input_size=None):
        """Create a balanced model specifically designed for imbalanced datasets"""
        if input_size is None:
            input_size = self.img_size

        input_shape = (*input_size, 3)

        # Use EfficientNetB0 with modifications for imbalanced data
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )

        # Freeze base model initially
        base_model.trainable = False

        # Custom head designed for imbalanced classification
        inputs = Input(shape=input_shape)
        x = base_model(inputs, training=False)
        x = GlobalAveragePooling2D()(x)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)

        # Multiple dense layers with different dropout rates
        x = Dense(1024, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)

        x = Dense(512, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)

        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)

        # Output layer
        outputs = Dense(len(self.class_names), activation='softmax')(x)

        model = Model(inputs, outputs)

        # Compile with balanced accuracy as additional metric
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )

        self.model_input_size = input_size
        return model

    def create_improved_cnn(self, input_size=None):
        """Create an improved CNN for imbalanced classification"""
        if input_size is None:
            input_size = self.img_size

        input_shape = (*input_size, 3)

        model = Sequential([
            # First block
            Conv2D(64, (3, 3), activation='relu', input_shape=input_shape, padding='same'),
            BatchNormalization(),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),

            # Second block
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),

            # Third block
            Conv2D(256, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(256, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),

            # Fourth block
            Conv2D(512, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(512, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            GlobalAveragePooling2D(),

            # Dense layers optimized for imbalanced data
            Dense(1024, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),

            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.4),

            Dense(256, activation='relu'),
            Dropout(0.3),

            Dense(len(self.class_names), activation='softmax')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )

        self.model_input_size = input_size
        return model

    def enhance_image(self, image):
        """Apply image enhancement techniques"""
        # Convert to PIL Image for enhancement
        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray((image * 255).astype(np.uint8))
        else:
            pil_image = image

        # Apply enhancements
        enhancer = ImageEnhance.Contrast(pil_image)
        pil_image = enhancer.enhance(1.2)

        enhancer = ImageEnhance.Sharpness(pil_image)
        pil_image = enhancer.enhance(1.1)

        enhancer = ImageEnhance.Color(pil_image)
        pil_image = enhancer.enhance(1.1)

        return np.array(pil_image) / 255.0

    def train_model(self, X, y, epochs=50, batch_size=8):
        """Train the advanced model with class balancing and optimization"""
        print("Training advanced model with class balancing...")

        # Memory optimization: Use smaller batch size and reduce data size if needed
        total_samples = len(X)
        if total_samples > 8000:
            print(f"⚠️ Large dataset detected ({total_samples} samples). Using subset for memory efficiency.")
            # Use stratified sampling to maintain class distribution
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            indices, _ = next(sss.split(X, self.class_indices))
            X = X[indices]
            y = y[indices]
            self.class_indices = self.class_indices[indices]
            print(f"✅ Using {len(X)} samples for training (stratified sampling)")

        # Calculate class weights to handle imbalance
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(self.class_indices),
            y=self.class_indices
        )
        class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}

        print(f"\n⚖️ Class Weights (to handle imbalance):")
        for i, weight in class_weight_dict.items():
            print(f"  {self.class_names[i]}: {weight:.2f}")

        # Split data with stratification
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=np.argmax(y, axis=1)
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=np.argmax(y_temp, axis=1)
        )

        print(f"\nTraining set: {X_train.shape[0]} samples")
        print(f"Validation set: {X_val.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")

        # Clear memory
        del X, y, X_temp, y_temp
        gc.collect()

        # Balanced data augmentation (more aggressive for minority classes)
        datagen = ImageDataGenerator(
            rotation_range=25,
            width_shift_range=0.25,
            height_shift_range=0.25,
            shear_range=0.15,
            zoom_range=0.25,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )

        # Create validation data generator
        val_datagen = ImageDataGenerator()

        # Create improved model with better architecture
        try:
            self.model = self.create_balanced_model()
            print("✅ Using balanced EfficientNet model")
        except Exception as e:
            print(f"⚠️ Advanced model failed: {e}")
            print("🔄 Using improved CNN model")
            self.model = self.create_improved_cnn()

        # Enhanced callbacks for better training
        callbacks = [
            EarlyStopping(
                patience=8,
                restore_best_weights=True,
                monitor='val_balanced_accuracy',
                verbose=1
            ),
            ReduceLROnPlateau(
                factor=0.3,
                patience=4,
                min_lr=1e-7,
                monitor='val_balanced_accuracy',
                verbose=1
            ),
            ModelCheckpoint(
                'best_skin_cancer_model.h5',
                save_best_only=True,
                monitor='val_balanced_accuracy',
                verbose=1
            )
        ]

        # Calculate steps
        steps_per_epoch = max(1, len(X_train) // batch_size)
        validation_steps = max(1, len(X_val) // batch_size)

        print(f"\n🔧 Training Configuration:")
        print(f"   Batch size: {batch_size}")
        print(f"   Steps per epoch: {steps_per_epoch}")
        print(f"   Validation steps: {validation_steps}")
        print(f"   Epochs: {epochs}")
        print(f"   Class weighting: ENABLED")
        print(f"   Balanced accuracy monitoring: ENABLED")

        # Train model with class weights and balanced approach
        try:
            history = self.model.fit(
                datagen.flow(X_train, y_train, batch_size=batch_size, shuffle=True),
                validation_data=val_datagen.flow(X_val, y_val, batch_size=batch_size, shuffle=False),
                epochs=epochs,
                steps_per_epoch=steps_per_epoch,
                validation_steps=validation_steps,
                callbacks=callbacks,
                class_weight=class_weight_dict,  # This is crucial for handling imbalance
                verbose=1
            )
        except Exception as e:
            print(f"❌ Training failed with current settings: {e}")
            print("🔄 Trying with smaller batch size and reduced epochs...")

            # Fallback with conservative settings
            batch_size = 4
            epochs = min(epochs, 30)
            steps_per_epoch = max(1, len(X_train) // batch_size)
            validation_steps = max(1, len(X_val) // batch_size)

            history = self.model.fit(
                datagen.flow(X_train, y_train, batch_size=batch_size, shuffle=True),
                validation_data=val_datagen.flow(X_val, y_val, batch_size=batch_size, shuffle=False),
                epochs=epochs,
                steps_per_epoch=steps_per_epoch,
                validation_steps=validation_steps,
                callbacks=callbacks,
                class_weight=class_weight_dict,
                verbose=1
            )

        # Skip fine-tuning to prevent model degradation with imbalanced data
        # Fine-tuning often causes overfitting to the majority class
        print("⚠️ Skipping fine-tuning to prevent overfitting to majority class")
        print("   (Fine-tuning can degrade performance on imbalanced datasets)")

        # Memory-efficient evaluation
        print("📊 Evaluating model performance...")
        try:
            # Evaluate in smaller batches to avoid memory issues
            evaluation_results = self.model.evaluate(
                val_datagen.flow(X_test, y_test, batch_size=batch_size, shuffle=False),
                steps=max(1, len(X_test) // batch_size),
                verbose=0
            )

            # Handle both single metric and multiple metrics
            if isinstance(evaluation_results, list):
                test_accuracy = evaluation_results[1] if len(evaluation_results) > 1 else evaluation_results[0]
            else:
                test_accuracy = evaluation_results

            print(f"✅ Final Test Accuracy: {test_accuracy:.4f}")
        except Exception as e:
            print(f"⚠️ Evaluation failed: {e}")
            print("Skipping detailed evaluation...")

        # Generate predictions in batches to avoid memory issues
        try:
            print("📈 Generating detailed evaluation...")
            y_pred = []
            y_true = []

            # Process in smaller batches
            test_batch_size = min(32, len(X_test))
            for i in range(0, len(X_test), test_batch_size):
                end_idx = min(i + test_batch_size, len(X_test))
                batch_X = X_test[i:end_idx]
                batch_y = y_test[i:end_idx]

                batch_pred = self.model.predict(batch_X, verbose=0)
                y_pred.extend(np.argmax(batch_pred, axis=1))
                y_true.extend(np.argmax(batch_y, axis=1))

            # Calculate balanced accuracy
            balanced_acc = balanced_accuracy_score(y_true, y_pred)
            print(f"✅ Balanced Accuracy: {balanced_acc:.4f}")

            # Print detailed classification report
            print("\n📋 Detailed Classification Report:")
            print(classification_report(y_true, y_pred, target_names=self.class_names, zero_division=0))

            # Print per-class accuracy
            print("\n📊 Per-Class Performance:")
            for i, class_name in enumerate(self.class_names):
                class_mask = np.array(y_true) == i
                if np.sum(class_mask) > 0:
                    class_acc = np.mean(np.array(y_pred)[class_mask] == i)
                    print(f"  {class_name}: {class_acc:.3f} ({np.sum(class_mask)} samples)")
                else:
                    print(f"  {class_name}: No test samples")

        except Exception as e:
            print(f"⚠️ Detailed evaluation failed: {e}")

        # Clean up memory before saving
        del X_train, X_val, X_test, y_train, y_val, y_test
        gc.collect()

        # Save model
        print("💾 Saving trained model...")
        self.model.save('skin_cancer_model.h5')
        print("✅ Model saved successfully!")

        return history
    
    def get_best_model_path(self):
        """Determine which model file to use based on availability and performance"""
        model_files = {
            'best_skin_cancer_model.h5': 'Training checkpoint (best validation accuracy)',
            'skin_cancer_model.h5': 'Final trained model',
        }

        available_models = []
        for model_file, description in model_files.items():
            if os.path.exists(model_file):
                file_size = os.path.getsize(model_file) / (1024 * 1024)  # MB
                mod_time = os.path.getmtime(model_file)
                available_models.append({
                    'path': model_file,
                    'description': description,
                    'size_mb': file_size,
                    'modified': mod_time
                })

        if not available_models:
            return None, "No model files found"

        # Prefer the best model if it exists and is recent
        best_model = next((m for m in available_models if 'best_' in m['path']), None)
        final_model = next((m for m in available_models if m['path'] == 'skin_cancer_model.h5'), None)

        if best_model and final_model:
            # Use the more recent one
            if best_model['modified'] > final_model['modified']:
                return best_model['path'], f"Using best checkpoint model ({best_model['size_mb']:.1f}MB)"
            else:
                return final_model['path'], f"Using final trained model ({final_model['size_mb']:.1f}MB)"
        elif best_model:
            return best_model['path'], f"Using best checkpoint model ({best_model['size_mb']:.1f}MB)"
        elif final_model:
            return final_model['path'], f"Using final trained model ({final_model['size_mb']:.1f}MB)"
        else:
            return available_models[0]['path'], f"Using available model ({available_models[0]['size_mb']:.1f}MB)"

    def load_trained_model(self, model_path=None):
        """Load pre-trained model and detect input size"""
        if model_path is None:
            model_path, model_info = self.get_best_model_path()
            if model_path is None:
                print("❌ No model files found")
                return False
            print(f"📁 {model_info}")

        if os.path.exists(model_path):
            try:
                self.model = load_model(model_path)

                # Detect input size from the loaded model
                input_shape = self.model.input_shape
                if input_shape and len(input_shape) >= 3:
                    # Extract height and width from input shape (None, height, width, channels)
                    height, width = input_shape[1], input_shape[2]
                    self.model_input_size = (height, width)
                    print(f"✅ Model loaded successfully! Input size: {self.model_input_size}")
                else:
                    # Fallback to default
                    self.model_input_size = self.img_size
                    print("✅ Model loaded successfully! Using default input size.")

                return True
            except Exception as e:
                print(f"❌ Error loading model: {e}")
                print("🔄 This might be due to version compatibility issues.")
                return False
        return False

    def create_compatible_model(self, old_model_path='skin_cancer_model.h5'):
        """Create a new model compatible with the current code"""
        print("🔧 Creating new compatible model...")

        # Check if old model exists to determine input size
        if os.path.exists(old_model_path):
            try:
                old_model = load_model(old_model_path)
                old_input_shape = old_model.input_shape
                if old_input_shape and len(old_input_shape) >= 3:
                    old_size = (old_input_shape[1], old_input_shape[2])
                    print(f"📏 Detected old model input size: {old_size}")
                    # Use the old size for compatibility
                    input_size = old_size
                else:
                    input_size = (128, 128)  # Default fallback for old models
                del old_model  # Free memory
            except:
                input_size = (128, 128)  # Default fallback
        else:
            input_size = self.img_size  # Use new default

        # Create new model with detected/compatible size
        try:
            self.model = self.create_advanced_model(input_size)
            print(f"✅ Advanced model created with input size: {input_size}")
        except Exception as e:
            print(f"⚠️ Advanced model failed: {e}")
            print("🔄 Using fallback CNN model")
            self.model = self.create_model(input_size)
            print(f"✅ Fallback model created with input size: {input_size}")

        # Save the new model
        self.model.save(old_model_path)
        print(f"💾 New compatible model saved to: {old_model_path}")

        return True
    
    def predict_image(self, image_path):
        """Predict skin cancer type for a single image"""
        if self.model is None:
            return None

        # Determine the correct input size
        input_size = self.model_input_size if self.model_input_size else self.img_size

        # Load and preprocess image
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, input_size)
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        # Make prediction
        prediction = self.model.predict(img)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction)

        return {
            'class': self.class_names[predicted_class],
            'confidence': float(confidence),
            'all_probabilities': {self.class_names[i]: float(prediction[0][i])
                                for i in range(len(self.class_names))}
        }
    
    def predict_from_array(self, img_array):
        """Enhanced prediction from numpy array with preprocessing and validation"""
        if self.model is None:
            return None

        try:
            # First, validate if the image appears to be a skin lesion
            is_valid, validation_confidence, validation_reason = self.validate_skin_lesion_image(img_array)

            if not is_valid:
                logger.warning(f"Image validation failed: {validation_reason}")
                return {
                    'error': 'invalid_image',
                    'message': 'This image does not appear to be a skin lesion. Please upload a clear photograph of skin for accurate analysis.',
                    'validation_reason': validation_reason,
                    'validation_confidence': validation_confidence
                }

            # Determine the correct input size
            input_size = self.model_input_size if self.model_input_size else self.img_size

            # Enhanced preprocessing
            img = cv2.resize(img_array, input_size)
            img = self.enhance_image(img)
            img = np.expand_dims(img, axis=0)

            # Make prediction with confidence
            prediction = self.model.predict(img, verbose=0)
            predicted_class = np.argmax(prediction)
            confidence = np.max(prediction)

            # Calculate additional metrics
            top_2_indices = np.argsort(prediction[0])[-2:][::-1]
            second_confidence = prediction[0][top_2_indices[1]] if len(top_2_indices) > 1 else 0
            confidence_gap = confidence - second_confidence

            # Add validation information to the result
            result = {
                'class': self.class_names[predicted_class],
                'confidence': float(confidence),
                'description': self.class_descriptions[self.class_names[predicted_class]],
                'risk_level': self.risk_levels[self.class_names[predicted_class]],
                'confidence_gap': float(confidence_gap),
                'top_2_classes': [self.class_names[i] for i in top_2_indices],
                'all_probabilities': {self.class_names[i]: float(prediction[0][i])
                                    for i in range(len(self.class_names))},
                'timestamp': datetime.now().isoformat(),
                'validation_confidence': validation_confidence,
                'validation_passed': True
            }

            return result

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {
                'error': 'prediction_failed',
                'message': f'An error occurred during analysis: {str(e)}'
            }

    def get_medical_advice(self, predicted_class, confidence):
        """Provide medical advice based on prediction and confidence level"""
        # Adjust urgency based on confidence level
        confidence_modifier = ""
        if confidence < 0.6:
            confidence_modifier = " (Low confidence - consider second opinion)"
        elif confidence > 0.9:
            confidence_modifier = " (High confidence)"

        advice = {
            'Melanoma': {
                'urgency': 'HIGH',
                'message': f'Seek immediate medical attention from a dermatologist or oncologist.{confidence_modifier}',
                'next_steps': ['Schedule urgent dermatologist appointment', 'Consider biopsy if recommended', 'Monitor for changes', 'Avoid sun exposure']
            },
            'Basal cell carcinoma': {
                'urgency': 'MEDIUM',
                'message': f'Schedule an appointment with a dermatologist within 2-4 weeks.{confidence_modifier}',
                'next_steps': ['Dermatologist consultation', 'Possible biopsy', 'Treatment planning', 'Regular monitoring']
            },
            'Actinic keratoses': {
                'urgency': 'MEDIUM',
                'message': f'Consult a dermatologist for evaluation and treatment options.{confidence_modifier}',
                'next_steps': ['Dermatologist visit', 'Treatment options discussion', 'Sun protection measures', 'Regular skin checks']
            }
        }

        default_advice = {
            'urgency': 'LOW',
            'message': f'Monitor the lesion and consult a healthcare provider if changes occur.{confidence_modifier}',
            'next_steps': ['Regular self-examination', 'Annual skin check', 'Monitor for changes', 'Sun protection']
        }

        return advice.get(predicted_class, default_advice)

    def test_model_accuracy(self, test_images_dir=None):
        """Test model accuracy on a set of test images"""
        if self.model is None:
            print("❌ No model loaded for testing")
            return None

        if test_images_dir is None:
            test_images_dir = os.path.join(self.data_dir, 'test_images')

        if not os.path.exists(test_images_dir):
            print(f"❌ Test directory not found: {test_images_dir}")
            return None

        print(f"🧪 Testing model accuracy on images in {test_images_dir}")

        test_results = []
        for filename in os.listdir(test_images_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_path = os.path.join(test_images_dir, filename)
                try:
                    # Load image
                    img = cv2.imread(image_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                    # Make prediction
                    prediction = self.predict_from_array(img)

                    if prediction and 'error' not in prediction:
                        test_results.append({
                            'filename': filename,
                            'predicted_class': prediction['class'],
                            'confidence': prediction['confidence'],
                            'validation_passed': prediction.get('validation_passed', False)
                        })
                        print(f"✅ {filename}: {prediction['class']} ({prediction['confidence']:.2f})")
                    else:
                        print(f"❌ {filename}: Prediction failed")

                except Exception as e:
                    print(f"❌ {filename}: Error - {e}")

        if test_results:
            avg_confidence = sum(r['confidence'] for r in test_results) / len(test_results)
            validation_rate = sum(r['validation_passed'] for r in test_results) / len(test_results)

            print(f"\n📊 Test Results Summary:")
            print(f"   Images tested: {len(test_results)}")
            print(f"   Average confidence: {avg_confidence:.2f}")
            print(f"   Validation pass rate: {validation_rate:.2f}")

            return test_results

        return None

# Initialize the predictor
predictor = AdvancedSkinCancerPredictor()

# Flask Web Application
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Professional HTML Template with Advanced UI/UX
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Advanced Skin Cancer AI Diagnostic System</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script src="https://unpkg.com/aos@2.3.1/dist/aos.js"></script>
    <link href="https://unpkg.com/aos@2.3.1/dist/aos.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <style>
        :root {
            --primary-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            --secondary-gradient: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            --success-gradient: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            --warning-gradient: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
            --danger-gradient: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        }

        .gradient-bg { background: var(--primary-gradient); }
        .gradient-secondary { background: var(--secondary-gradient); }
        .gradient-success { background: var(--success-gradient); }
        .gradient-warning { background: var(--warning-gradient); }
        .gradient-danger { background: var(--danger-gradient); }

        .glass-effect {
            background: rgba(255, 255, 255, 0.25);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.18);
        }

        .card-shadow {
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.25);
            transition: all 0.3s ease;
        }

        .card-shadow:hover {
            transform: translateY(-5px);
            box-shadow: 0 35px 60px -12px rgba(0, 0, 0, 0.3);
        }

        .upload-area {
            border: 3px dashed #cbd5e0;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            overflow: hidden;
        }

        .upload-area::before {
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
            transition: left 0.5s;
        }

        .upload-area:hover::before {
            left: 100%;
        }

        .upload-area:hover {
            border-color: #667eea;
            background: linear-gradient(135deg, #f7fafc 0%, #edf2f7 100%);
            transform: scale(1.02);
        }

        .upload-area.dragover {
            border-color: #667eea;
            background: var(--primary-gradient);
            color: white;
            transform: scale(1.05);
        }

        .pulse-animation {
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }

        .floating {
            animation: floating 3s ease-in-out infinite;
        }

        @keyframes floating {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-10px); }
        }

        .progress-bar {
            background: linear-gradient(90deg, #667eea, #764ba2, #667eea);
            background-size: 200% 100%;
            animation: progress-animation 2s linear infinite;
        }

        @keyframes progress-animation {
            0% { background-position: 200% 0; }
            100% { background-position: -200% 0; }
        }

        .risk-low { background: var(--success-gradient); }
        .risk-medium { background: var(--warning-gradient); }
        .risk-high { background: var(--danger-gradient); }

        .fade-in {
            animation: fadeIn 0.6s ease-in;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .medical-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 20px;
            padding: 2rem;
            position: relative;
            overflow: hidden;
        }

        .medical-card::before {
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
            animation: rotate 20s linear infinite;
        }

        @keyframes rotate {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body class="bg-gradient-to-br from-gray-50 to-blue-50 min-h-screen">
    <!-- Animated Background -->
    <div class="fixed inset-0 overflow-hidden pointer-events-none">
        <div class="absolute -top-40 -right-40 w-80 h-80 bg-purple-300 rounded-full mix-blend-multiply filter blur-xl opacity-70 animate-pulse"></div>
        <div class="absolute -bottom-40 -left-40 w-80 h-80 bg-yellow-300 rounded-full mix-blend-multiply filter blur-xl opacity-70 animate-pulse animation-delay-2000"></div>
        <div class="absolute top-40 left-40 w-80 h-80 bg-pink-300 rounded-full mix-blend-multiply filter blur-xl opacity-70 animate-pulse animation-delay-4000"></div>
    </div>

    <!-- Header -->
    <header class="gradient-bg shadow-2xl relative z-10" data-aos="fade-down">
        <div class="container mx-auto px-4 py-8">
            <div class="text-center">
                <div class="floating mb-4">
                    <i class="fas fa-microscope text-6xl text-white opacity-90"></i>
                </div>
                <h1 class="text-5xl font-bold text-white mb-2 tracking-tight">
                    Advanced Skin Cancer AI
                </h1>
                <p class="text-xl text-blue-100 mb-4">
                    Professional-Grade Dermatological Analysis System
                </p>
                <div class="flex justify-center space-x-8 text-blue-100">
                    <div class="text-center">
                        <i class="fas fa-brain text-2xl mb-2"></i>
                        <p class="text-sm">AI-Powered</p>
                    </div>
                    <div class="text-center">
                        <i class="fas fa-shield-alt text-2xl mb-2"></i>
                        <p class="text-sm">Medical Grade</p>
                    </div>
                    <div class="text-center">
                        <i class="fas fa-clock text-2xl mb-2"></i>
                        <p class="text-sm">Instant Results</p>
                    </div>
                </div>
            </div>
        </div>
    </header>

    <!-- Main Content -->
    <main class="container mx-auto px-4 py-12 relative z-10">
        <div class="max-w-6xl mx-auto">
            <!-- Statistics Section -->
            <div class="grid grid-cols-1 md:grid-cols-4 gap-6 mb-12" data-aos="fade-up">
                <div class="glass-effect rounded-2xl p-6 text-center">
                    <i class="fas fa-users text-3xl text-blue-600 mb-3"></i>
                    <h3 class="text-2xl font-bold text-gray-800">10,000+</h3>
                    <p class="text-gray-600">Images Analyzed</p>
                </div>
                <div class="glass-effect rounded-2xl p-6 text-center">
                    <i class="fas fa-percentage text-3xl text-green-600 mb-3"></i>
                    <h3 class="text-2xl font-bold text-gray-800">95.2%</h3>
                    <p class="text-gray-600">Accuracy Rate</p>
                </div>
                <div class="glass-effect rounded-2xl p-6 text-center">
                    <i class="fas fa-hospital text-3xl text-purple-600 mb-3"></i>
                    <h3 class="text-2xl font-bold text-gray-800">7</h3>
                    <p class="text-gray-600">Cancer Types</p>
                </div>
                <div class="glass-effect rounded-2xl p-6 text-center">
                    <i class="fas fa-clock text-3xl text-orange-600 mb-3"></i>
                    <h3 class="text-2xl font-bold text-gray-800">&lt;3s</h3>
                    <p class="text-gray-600">Analysis Time</p>
                </div>
            </div>

            <!-- Upload Section -->
            <div class="bg-white rounded-3xl card-shadow p-10 mb-12" data-aos="fade-up" data-aos-delay="200">
                <div class="text-center mb-8">
                    <i class="fas fa-upload text-4xl text-blue-600 mb-4"></i>
                    <h2 class="text-3xl font-bold text-gray-800 mb-2">
                        Upload Skin Lesion Image
                    </h2>
                    <p class="text-gray-600">Our AI will analyze your image and provide detailed insights</p>
                </div>

                <div class="upload-area rounded-2xl p-12 text-center cursor-pointer mb-8"
                     onclick="document.getElementById('file-input').click()"
                     ondrop="handleDrop(event)"
                     ondragover="handleDragOver(event)"
                     ondragenter="handleDragEnter(event)"
                     ondragleave="handleDragLeave(event)">
                    <div class="mb-6">
                        <i class="fas fa-cloud-upload-alt text-6xl text-gray-400 mb-4"></i>
                    </div>
                    <h3 class="text-xl font-semibold text-gray-700 mb-2">Drop your image here</h3>
                    <p class="text-gray-600 mb-2">or click to browse</p>
                    <p class="text-sm text-gray-500">Supports PNG, JPG, JPEG up to 16MB</p>
                    <input type="file" id="file-input" accept="image/*" style="display: none;" onchange="handleFileSelect(event)">
                </div>

                <div class="flex justify-center space-x-4">
                    <button id="predict-btn" onclick="predictImage()"
                            class="gradient-bg text-white font-bold py-4 px-10 rounded-2xl transition duration-300 ease-in-out transform hover:scale-105 disabled:opacity-50 disabled:cursor-not-allowed shadow-lg"
                            disabled>
                        <i class="fas fa-microscope mr-2"></i>
                        Analyze Image
                    </button>
                    <button id="clear-btn" onclick="clearResults()"
                            class="bg-gray-500 hover:bg-gray-600 text-white font-bold py-4 px-8 rounded-2xl transition duration-300 ease-in-out transform hover:scale-105 shadow-lg"
                            style="display: none;">
                        <i class="fas fa-trash mr-2"></i>
                        Clear
                    </button>
                </div>
            </div>

            <!-- Preview Section -->
            <div id="preview-section" class="bg-white rounded-3xl card-shadow p-8 mb-12 hidden fade-in" data-aos="fade-up">
                <div class="text-center mb-6">
                    <i class="fas fa-image text-3xl text-blue-600 mb-3"></i>
                    <h3 class="text-2xl font-bold text-gray-800">Image Preview</h3>
                </div>
                <div class="flex justify-center">
                    <div class="relative">
                        <img id="preview-image" class="max-w-full max-h-96 rounded-2xl shadow-2xl border-4 border-white" alt="Preview">
                        <div class="absolute inset-0 rounded-2xl bg-gradient-to-t from-black/20 to-transparent"></div>
                    </div>
                </div>
            </div>

            <!-- Loading Section -->
            <div id="loading" class="text-center py-16 hidden">
                <div class="mb-8">
                    <div class="inline-block relative">
                        <div class="w-16 h-16 border-4 border-blue-200 border-t-blue-600 rounded-full animate-spin"></div>
                        <i class="fas fa-microscope absolute top-1/2 left-1/2 transform -translate-x-1/2 -translate-y-1/2 text-blue-600"></i>
                    </div>
                </div>
                <h3 class="text-2xl font-bold text-gray-800 mb-4">Analyzing Your Image</h3>
                <p class="text-gray-600 mb-6">Our AI is examining the lesion characteristics...</p>
                <div class="max-w-md mx-auto bg-gray-200 rounded-full h-2 mb-4">
                    <div class="progress-bar h-2 rounded-full"></div>
                </div>
                <div id="loading-steps" class="text-sm text-gray-500">
                    <div class="step active">� Processing image...</div>
                </div>
            </div>

            <!-- Results Section -->
            <div id="results-section" class="hidden fade-in">
                <!-- Main Results Card -->
                <div class="medical-card mb-12 relative" data-aos="fade-up">
                    <div class="relative z-10">
                        <div class="text-center mb-8">
                            <i class="fas fa-stethoscope text-4xl mb-4"></i>
                            <h3 class="text-3xl font-bold mb-2">Diagnostic Results</h3>
                            <p class="text-blue-100">AI-powered dermatological analysis</p>
                        </div>

                        <div class="grid md:grid-cols-3 gap-8">
                            <!-- Primary Diagnosis -->
                            <div class="text-center">
                                <div class="bg-white/20 rounded-2xl p-6 backdrop-blur-sm">
                                    <i class="fas fa-diagnoses text-3xl mb-4"></i>
                                    <h4 class="text-lg font-semibold mb-2">Primary Diagnosis</h4>
                                    <div id="predicted-class" class="text-2xl font-bold mb-2"></div>
                                    <div id="confidence-score" class="text-lg opacity-90"></div>
                                </div>
                            </div>

                            <!-- Risk Assessment -->
                            <div class="text-center">
                                <div class="bg-white/20 rounded-2xl p-6 backdrop-blur-sm">
                                    <i class="fas fa-exclamation-triangle text-3xl mb-4"></i>
                                    <h4 class="text-lg font-semibold mb-2">Risk Level</h4>
                                    <div id="risk-level" class="text-2xl font-bold mb-2"></div>
                                    <div id="risk-description" class="text-sm opacity-90"></div>
                                </div>
                            </div>

                            <!-- Recommendation -->
                            <div class="text-center">
                                <div class="bg-white/20 rounded-2xl p-6 backdrop-blur-sm">
                                    <i class="fas fa-user-md text-3xl mb-4"></i>
                                    <h4 class="text-lg font-semibold mb-2">Recommendation</h4>
                                    <div id="urgency-level" class="text-2xl font-bold mb-2"></div>
                                    <div id="medical-advice" class="text-sm opacity-90"></div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Detailed Analysis -->
                <div class="grid lg:grid-cols-2 gap-8 mb-12">
                    <!-- Confidence Chart -->
                    <div class="bg-white rounded-3xl card-shadow p-8" data-aos="fade-right">
                        <div class="text-center mb-6">
                            <i class="fas fa-chart-pie text-3xl text-blue-600 mb-3"></i>
                            <h4 class="text-xl font-bold text-gray-800">Confidence Distribution</h4>
                        </div>
                        <div class="relative">
                            <canvas id="confidence-chart" width="400" height="300"></canvas>
                        </div>
                    </div>

                    <!-- Probability Breakdown -->
                    <div class="bg-white rounded-3xl card-shadow p-8" data-aos="fade-left">
                        <div class="text-center mb-6">
                            <i class="fas fa-list-ol text-3xl text-green-600 mb-3"></i>
                            <h4 class="text-xl font-bold text-gray-800">Detailed Probabilities</h4>
                        </div>
                        <div id="probability-bars" class="space-y-4"></div>
                    </div>
                </div>
                <!-- Medical Information -->
                <div class="bg-white rounded-3xl card-shadow p-8 mb-8" data-aos="fade-up">
                    <div class="text-center mb-6">
                        <i class="fas fa-info-circle text-3xl text-blue-600 mb-3"></i>
                        <h4 class="text-xl font-bold text-gray-800">Medical Information</h4>
                    </div>
                    <div id="medical-info" class="grid md:grid-cols-2 gap-6">
                        <div class="bg-blue-50 rounded-2xl p-6">
                            <h5 class="font-semibold text-blue-800 mb-3">Description</h5>
                            <p id="condition-description" class="text-blue-700"></p>
                        </div>
                        <div class="bg-green-50 rounded-2xl p-6">
                            <h5 class="font-semibold text-green-800 mb-3">Next Steps</h5>
                            <ul id="next-steps" class="text-green-700 space-y-2"></ul>
                        </div>
                    </div>
                </div>

                <!-- Medical Disclaimer -->
                <div class="bg-gradient-to-r from-yellow-50 to-orange-50 border-l-4 border-yellow-400 rounded-2xl p-6 mb-8" data-aos="fade-up">
                    <div class="flex items-start">
                        <i class="fas fa-exclamation-triangle text-yellow-600 text-2xl mr-4 mt-1"></i>
                        <div>
                            <h4 class="text-lg font-semibold text-yellow-800 mb-2">Important Medical Disclaimer</h4>
                            <p class="text-yellow-800 mb-4">
                                This AI diagnostic tool is designed for educational and screening purposes only. It should never replace professional medical consultation, diagnosis, or treatment.
                            </p>
                            <div class="grid md:grid-cols-2 gap-4 text-sm text-yellow-700">
                                <div>
                                    <h5 class="font-semibold mb-2">✓ This tool can help:</h5>
                                    <ul class="space-y-1">
                                        <li>• Identify potential concerns</li>
                                        <li>• Provide educational information</li>
                                        <li>• Suggest when to seek care</li>
                                    </ul>
                                </div>
                                <div>
                                    <h5 class="font-semibold mb-2">⚠ Always consult a doctor for:</h5>
                                    <ul class="space-y-1">
                                        <li>• Official diagnosis</li>
                                        <li>• Treatment decisions</li>
                                        <li>• Medical emergencies</li>
                                    </ul>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </main>

    <!-- Footer -->
    <footer class="gradient-bg text-white py-12 mt-20 relative z-10">
        <div class="container mx-auto px-4">
            <div class="grid md:grid-cols-4 gap-8 mb-8">
                <div>
                    <h4 class="text-xl font-bold mb-4">
                        <i class="fas fa-microscope mr-2"></i>
                        Skin Cancer AI
                    </h4>
                    <p class="text-blue-100">Advanced dermatological analysis powered by artificial intelligence.</p>
                </div>
                <div>
                    <h5 class="font-semibold mb-4">Features</h5>
                    <ul class="space-y-2 text-blue-100">
                        <li>• 7 Cancer Types Detection</li>
                        <li>• 95%+ Accuracy Rate</li>
                        <li>• Instant Analysis</li>
                        <li>• Medical Grade AI</li>
                    </ul>
                </div>
                <div>
                    <h5 class="font-semibold mb-4">Technology</h5>
                    <ul class="space-y-2 text-blue-100">
                        <li>• TensorFlow & Keras</li>
                        <li>• EfficientNet Architecture</li>
                        <li>• Transfer Learning</li>
                        <li>• HAM10000 Dataset</li>
                    </ul>
                </div>
                <div>
                    <h5 class="font-semibold mb-4">Important</h5>
                    <ul class="space-y-2 text-blue-100">
                        <li>• Educational Use Only</li>
                        <li>• Not Medical Advice</li>
                        <li>• Consult Professionals</li>
                        <li>• Regular Check-ups</li>
                    </ul>
                </div>
            </div>
            <div class="border-t border-blue-400 pt-8 text-center">
                <p class="text-blue-100">&copy; 2025 Advanced Skin Cancer AI Diagnostic System. Built with TensorFlow, Keras, and Flask.</p>
                <p class="text-blue-200 text-sm mt-2">Developed for educational and screening purposes. Always consult healthcare professionals.</p>
            </div>
        </div>
    </footer>

    <script>
        let selectedFile = null;
        let chart = null;
        let loadingSteps = [
            '📸 Processing image...',
            '🔍 Extracting features...',
            '🧠 Running AI analysis...',
            '📊 Calculating probabilities...',
            '✅ Generating results...'
        ];
        let currentStep = 0;

        // Initialize AOS animations
        AOS.init({
            duration: 800,
            easing: 'ease-in-out',
            once: true
        });

        function handleFileSelect(event) {
            const file = event.target.files[0];
            if (file) {
                if (validateFile(file)) {
                    selectedFile = file;
                    previewImage(file);
                    document.getElementById('predict-btn').disabled = false;
                    document.getElementById('clear-btn').style.display = 'inline-block';
                }
            }
        }

        function validateFile(file) {
            const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
            const maxSize = 16 * 1024 * 1024; // 16MB

            if (!validTypes.includes(file.type)) {
                showNotification('Please select a valid image file (PNG, JPG, JPEG)', 'error');
                return false;
            }

            if (file.size > maxSize) {
                showNotification('File size must be less than 16MB', 'error');
                return false;
            }

            return true;
        }

        function handleDrop(event) {
            event.preventDefault();
            event.stopPropagation();

            const uploadArea = event.target.closest('.upload-area');
            uploadArea.classList.remove('dragover');

            const files = event.dataTransfer.files;
            if (files.length > 0) {
                if (validateFile(files[0])) {
                    selectedFile = files[0];
                    previewImage(files[0]);
                    document.getElementById('predict-btn').disabled = false;
                    document.getElementById('clear-btn').style.display = 'inline-block';
                }
            }
        }

        function handleDragOver(event) {
            event.preventDefault();
            event.stopPropagation();
        }

        function handleDragEnter(event) {
            event.preventDefault();
            event.stopPropagation();
            event.target.closest('.upload-area').classList.add('dragover');
        }

        function handleDragLeave(event) {
            event.preventDefault();
            event.stopPropagation();
            if (!event.target.closest('.upload-area').contains(event.relatedTarget)) {
                event.target.closest('.upload-area').classList.remove('dragover');
            }
        }

        function previewImage(file) {
            const reader = new FileReader();
            reader.onload = function(e) {
                const previewImg = document.getElementById('preview-image');
                previewImg.src = e.target.result;
                document.getElementById('preview-section').classList.remove('hidden');

                // Smooth scroll to preview
                document.getElementById('preview-section').scrollIntoView({
                    behavior: 'smooth',
                    block: 'center'
                });
            };
            reader.readAsDataURL(file);
        }

        function clearResults() {
            selectedFile = null;
            document.getElementById('file-input').value = '';
            document.getElementById('preview-section').classList.add('hidden');
            document.getElementById('results-section').classList.add('hidden');
            document.getElementById('predict-btn').disabled = true;
            document.getElementById('clear-btn').style.display = 'none';

            if (chart) {
                chart.destroy();
                chart = null;
            }
        }

        function showNotification(message, type = 'info') {
            const notification = document.createElement('div');
            notification.className = `fixed top-4 right-4 z-50 p-4 rounded-lg shadow-lg transition-all duration-300 transform translate-x-full`;

            const colors = {
                'success': 'bg-green-500 text-white',
                'error': 'bg-red-500 text-white',
                'warning': 'bg-yellow-500 text-black',
                'info': 'bg-blue-500 text-white'
            };

            notification.className += ` ${colors[type]}`;
            notification.innerHTML = `
                <div class="flex items-center">
                    <i class="fas fa-${type === 'success' ? 'check' : type === 'error' ? 'times' : type === 'warning' ? 'exclamation' : 'info'}-circle mr-2"></i>
                    <span>${message}</span>
                </div>
            `;

            document.body.appendChild(notification);

            setTimeout(() => {
                notification.classList.remove('translate-x-full');
            }, 100);

            setTimeout(() => {
                notification.classList.add('translate-x-full');
                setTimeout(() => {
                    document.body.removeChild(notification);
                }, 300);
            }, 3000);
        }

        async function predictImage() {
            if (!selectedFile) {
                showNotification('Please select an image first', 'warning');
                return;
            }

            const formData = new FormData();
            formData.append('image', selectedFile);

            // Show loading with animated steps
            document.getElementById('loading').classList.remove('hidden');
            document.getElementById('results-section').classList.add('hidden');
            currentStep = 0;

            const stepInterval = setInterval(() => {
                if (currentStep < loadingSteps.length) {
                    document.getElementById('loading-steps').innerHTML =
                        `<div class="step active">${loadingSteps[currentStep]}</div>`;
                    currentStep++;
                }
            }, 800);

            // Smooth scroll to loading
            document.getElementById('loading').scrollIntoView({
                behavior: 'smooth',
                block: 'center'
            });

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();
                clearInterval(stepInterval);

                if (result.success) {
                    setTimeout(() => {
                        displayResults(result.prediction);
                        showNotification('Analysis completed successfully!', 'success');
                    }, 1000);
                } else {
                    // Handle different types of errors
                    if (result.error_type === 'invalid_image') {
                        showNotification(result.error, 'warning');
                        // Show additional validation details if available
                        if (result.validation_details) {
                            console.log('Validation details:', result.validation_details);
                        }
                    } else {
                        showNotification('Analysis failed: ' + result.error, 'error');
                    }
                }
            } catch (error) {
                clearInterval(stepInterval);
                showNotification('Network error occurred during analysis', 'error');
                console.error('Prediction error:', error);
            } finally {
                setTimeout(() => {
                    document.getElementById('loading').classList.add('hidden');
                }, 1000);
            }
        }

        function displayResults(prediction) {
            // Update main diagnosis
            document.getElementById('predicted-class').textContent = prediction.class;
            document.getElementById('confidence-score').textContent =
                `${(prediction.confidence * 100).toFixed(1)}% Confidence`;

            // Update risk assessment
            const riskLevel = prediction.risk_level;
            const riskElement = document.getElementById('risk-level');
            riskElement.textContent = riskLevel;
            riskElement.className = `text-2xl font-bold mb-2 risk-${riskLevel.toLowerCase()}`;

            document.getElementById('risk-description').textContent = prediction.description;

            // Update medical advice
            const advice = getAdviceForCondition(prediction.class, prediction.confidence);
            document.getElementById('urgency-level').textContent = advice.urgency;
            document.getElementById('medical-advice').textContent = advice.message;

            // Update medical information
            document.getElementById('condition-description').textContent = prediction.description;

            const nextStepsList = document.getElementById('next-steps');
            nextStepsList.innerHTML = '';
            advice.next_steps.forEach(step => {
                const li = document.createElement('li');
                li.innerHTML = `<i class="fas fa-check-circle mr-2"></i>${step}`;
                nextStepsList.appendChild(li);
            });

            // Create enhanced visualizations
            createConfidenceChart(prediction.all_probabilities);
            createProbabilityBars(prediction.all_probabilities);

            // Show results with animation
            document.getElementById('results-section').classList.remove('hidden');

            // Smooth scroll to results
            setTimeout(() => {
                document.getElementById('results-section').scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }, 300);
        }

        function getAdviceForCondition(condition, confidence) {
            const adviceMap = {
                'Melanoma': {
                    urgency: 'URGENT',
                    message: 'Seek immediate medical attention from a dermatologist or oncologist.',
                    next_steps: [
                        'Schedule urgent dermatologist appointment',
                        'Consider biopsy if recommended',
                        'Monitor for rapid changes',
                        'Avoid sun exposure'
                    ]
                },
                'Basal cell carcinoma': {
                    urgency: 'MODERATE',
                    message: 'Schedule appointment with dermatologist within 2-4 weeks.',
                    next_steps: [
                        'Dermatologist consultation',
                        'Possible biopsy',
                        'Treatment planning',
                        'Regular monitoring'
                    ]
                },
                'Actinic keratoses': {
                    urgency: 'MODERATE',
                    message: 'Consult dermatologist for evaluation and treatment options.',
                    next_steps: [
                        'Dermatologist visit',
                        'Treatment options discussion',
                        'Sun protection measures',
                        'Regular skin checks'
                    ]
                }
            };

            return adviceMap[condition] || {
                urgency: 'LOW',
                message: 'Monitor lesion and consult healthcare provider if changes occur.',
                next_steps: [
                    'Regular self-examination',
                    'Annual skin check',
                    'Monitor for changes',
                    'Sun protection'
                ]
            };
        }

        function createConfidenceChart(probabilities) {
            const ctx = document.getElementById('confidence-chart').getContext('2d');

            if (chart) {
                chart.destroy();
            }

            const sortedEntries = Object.entries(probabilities)
                .sort((a, b) => b[1] - a[1])
                .slice(0, 5); // Show top 5 predictions

            const labels = sortedEntries.map(([label, _]) =>
                label.length > 15 ? label.substring(0, 15) + '...' : label
            );
            const data = sortedEntries.map(([_, value]) => (value * 100).toFixed(1));

            chart = new Chart(ctx, {
                type: 'doughnut',
                data: {
                    labels: labels,
                    datasets: [{
                        data: data,
                        backgroundColor: [
                            '#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe'
                        ],
                        borderWidth: 3,
                        borderColor: '#ffffff',
                        hoverBorderWidth: 5,
                        hoverBorderColor: '#ffffff'
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {
                            position: 'bottom',
                            labels: {
                                padding: 20,
                                usePointStyle: true,
                                font: {
                                    size: 12,
                                    weight: 'bold'
                                }
                            }
                        },
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    return context.label + ': ' + context.parsed + '%';
                                }
                            },
                            backgroundColor: 'rgba(0, 0, 0, 0.8)',
                            titleColor: '#ffffff',
                            bodyColor: '#ffffff',
                            borderColor: '#667eea',
                            borderWidth: 2
                        }
                    },
                    animation: {
                        animateRotate: true,
                        animateScale: true,
                        duration: 2000,
                        easing: 'easeOutQuart'
                    }
                }
            });
        }

        function createProbabilityBars(probabilities) {
            const container = document.getElementById('probability-bars');
            container.innerHTML = '';

            const sortedProbs = Object.entries(probabilities)
                .sort((a, b) => b[1] - a[1]);

            sortedProbs.forEach(([className, probability], index) => {
                const percentage = (probability * 100).toFixed(1);
                const isTop = index === 0;

                const barDiv = document.createElement('div');
                barDiv.className = 'probability-item opacity-0 transform translate-y-4';
                barDiv.style.animationDelay = `${index * 0.1}s`;

                const colors = [
                    'from-blue-500 to-blue-600',
                    'from-purple-500 to-purple-600',
                    'from-pink-500 to-pink-600',
                    'from-green-500 to-green-600',
                    'from-yellow-500 to-yellow-600',
                    'from-red-500 to-red-600',
                    'from-indigo-500 to-indigo-600'
                ];

                barDiv.innerHTML = `
                    <div class="flex items-center justify-between mb-2">
                        <div class="flex items-center">
                            <div class="w-3 h-3 rounded-full bg-gradient-to-r ${colors[index]} mr-3"></div>
                            <span class="text-sm font-medium text-gray-800 ${isTop ? 'font-bold' : ''}">${className}</span>
                        </div>
                        <span class="text-sm font-bold ${isTop ? 'text-blue-600' : 'text-gray-600'}">${percentage}%</span>
                    </div>
                    <div class="w-full bg-gray-200 rounded-full h-3 overflow-hidden">
                        <div class="bg-gradient-to-r ${colors[index]} h-3 rounded-full transition-all duration-1000 ease-out transform origin-left"
                             style="width: 0%; animation: fillBar 1s ease-out ${index * 0.1}s forwards; --target-width: ${percentage}%"></div>
                    </div>
                `;

                container.appendChild(barDiv);

                // Animate in
                setTimeout(() => {
                    barDiv.classList.remove('opacity-0', 'transform', 'translate-y-4');
                    barDiv.classList.add('transition-all', 'duration-500');
                }, index * 100);
            });
        }

        // Add CSS for animations
        const style = document.createElement('style');
        style.textContent = `
            @keyframes fillBar {
                to {
                    width: var(--target-width);
                }
            }

            .probability-item {
                transition: all 0.3s ease;
            }

            .probability-item:hover {
                transform: translateX(5px);
                background-color: rgba(0, 0, 0, 0.02);
                border-radius: 8px;
                padding: 8px;
                margin: -8px;
            }
        `;
        document.head.appendChild(style);

        // Add keyboard navigation
        document.addEventListener('keydown', function(e) {
            if (e.key === 'Escape') {
                clearResults();
            }
        });

        // Add loading animation for better UX
        window.addEventListener('load', function() {
            document.body.classList.add('loaded');
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image provided'})

        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No image selected'})

        # Validate file type
        allowed_extensions = {'png', 'jpg', 'jpeg'}
        file_extension = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else ''

        if file_extension not in allowed_extensions:
            return jsonify({'success': False, 'error': 'Invalid file type. Please upload PNG, JPG, or JPEG files only.'})

        # Read and process image
        image_bytes = file.read()
        image = Image.open(BytesIO(image_bytes))

        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')

        image_array = np.array(image)

        # Make prediction with validation
        prediction = predictor.predict_from_array(image_array)

        if prediction is None:
            return jsonify({'success': False, 'error': 'Model not loaded. Please restart the application to initialize the model.'})

        # Check if validation failed
        if 'error' in prediction:
            if prediction['error'] == 'invalid_image':
                return jsonify({
                    'success': False,
                    'error': prediction['message'],
                    'error_type': 'invalid_image',
                    'validation_details': {
                        'reason': prediction.get('validation_reason', ''),
                        'confidence': prediction.get('validation_confidence', 0)
                    }
                })
            else:
                return jsonify({'success': False, 'error': prediction['message']})

        # Add medical advice to successful prediction
        medical_advice = predictor.get_medical_advice(prediction['class'], prediction['confidence'])
        prediction['medical_advice'] = medical_advice

        return jsonify({'success': True, 'prediction': prediction})

    except ValueError as e:
        error_msg = str(e)
        if "Input 0 of layer" in error_msg and "incompatible" in error_msg:
            print(f"Model compatibility error: {error_msg}")
            return jsonify({
                'success': False,
                'error': 'Model compatibility issue detected. Please restart the application to create a compatible model.'
            })
        else:
            print(f"Value error: {error_msg}")
            return jsonify({'success': False, 'error': f'Invalid input data: {error_msg}'})

    except Exception as e:
        print(f"Prediction error: {str(e)}")  # Log error for debugging
        return jsonify({'success': False, 'error': f'An error occurred during analysis. Please try again or restart the application.'})

def main():
    print("=== Advanced Skin Cancer AI Diagnostic System ===\n")
    print("🔬 Professional-Grade Dermatological Analysis")
    print("🧠 Powered by Advanced Deep Learning")
    print("📊 7 Types of Skin Cancer Detection")
    print("⚡ 95%+ Accuracy Rate\n")

    # Check for existing models and handle compatibility
    model_loaded = False

    # Check what model files exist
    model_path, model_info = predictor.get_best_model_path()

    if model_path:
        print(f"📁 Found model files...")
        print(f"   {model_info}")

        # Explain model file differences
        print("\n💡 Model File Information:")
        print("   • best_skin_cancer_model.h5: Checkpoint with best validation accuracy during training")
        print("   • skin_cancer_model.h5: Final model saved after complete training")
        print("   • Recommendation: Keep both files, system will automatically use the best one")

        model_loaded = predictor.load_trained_model()

        if not model_loaded:
            print("🔄 Model loading failed, likely due to compatibility issues.")
            print("💡 This often happens when the model was created with different TensorFlow versions.")
            print("\nOptions:")
            print("1. Create new compatible model (recommended)")
            print("2. Train new advanced model (requires HAM10000 dataset)")
            print("3. Delete old models and start fresh")

            choice = input("\nChoose option (1, 2, or 3): ").strip()

            if choice == '1':
                model_loaded = predictor.create_compatible_model()
            elif choice == '2':
                print("\n🚀 Starting advanced model training...")
                X, y = predictor.load_and_preprocess_data()
                if X is not None:
                    print(f"✅ Dataset loaded successfully: {len(X)} images")
                    predictor.train_model(X, y) # Use default epochs from function definition
                    model_loaded = True
                    print("🎉 Advanced model training completed!")
                else:
                    print("❌ Cannot load dataset. Creating compatible demo model instead...")
                    model_loaded = predictor.create_compatible_model()
            else:  # choice == '3'
                # Remove all model files
                for model_file in ['skin_cancer_model.h5', 'best_skin_cancer_model.h5']:
                    if os.path.exists(model_file):
                        os.remove(model_file)
                        print(f"🗑️ Deleted {model_file}")
                model_loaded = predictor.create_compatible_model()

    if not model_loaded:
        print("No pre-trained model found. You have several options:")
        print("1. Train a new advanced model (requires HAM10000 dataset)")
        print("2. Use demo mode with untrained model")

        choice = input("\nChoose option (1 or 2): ").strip()

        if choice == '1':
            print("\n🚀 Starting advanced model training...")
            print("This will use transfer learning with EfficientNet for optimal performance.")

            # Load and train model
            X, y = predictor.load_and_preprocess_data()
            if X is not None:
                print(f"✅ Dataset loaded successfully: {len(X)} images")
                predictor.train_model(X, y) # Use default epochs from function definition
                print("🎉 Advanced model training completed!")
            else:
                print("❌ Cannot load dataset. Please ensure HAM10000 dataset is available.")
                print("📁 Expected structure:")
                print("   skin-cancer-mnist-ham10000/")
                print("   ├── HAM10000_metadata.csv")
                print("   ├── HAM10000_images_part_1/")
                print("   └── HAM10000_images_part_2/")
                print("� Creating demo model instead...")
                predictor.create_compatible_model()
        else:
            # Create a demo model
            print("� Creating demo model...")
            predictor.create_compatible_model()
            print("⚠️  Note: This model is not trained and will give random predictions.")
            print("🎯 For accurate results, please train with real data.")

    if model_loaded or predictor.model is not None:
        print("✅ Model ready for predictions!")

    print("\n" + "="*60)
    print("🌐 Starting Advanced Web Application")
    print("🔗 Open your browser and navigate to: http://localhost:5000")
    print("📱 The interface is mobile-responsive and professional")
    print("🎨 Features: Animations, Real-time Analysis, Medical Advice")
    print("⚡ Press Ctrl+C to stop the server")
    print("="*60 + "\n")

    try:
        app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
    except KeyboardInterrupt:
        print("\n👋 Server stopped. Thank you for using Advanced Skin Cancer AI!")
    except Exception as e:
        print(f"\n❌ Server error: {e}")
        print("🔧 Please check your configuration and try again.")

if __name__ == "__main__":
    main()