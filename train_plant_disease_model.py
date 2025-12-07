import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import os
import ssl

# 1. Import Libraries
print("Imported required libraries")

# Workaround for SSL certificate issue on macOS
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    # Legacy Python that doesn't verify HTTPS certificates by default
    pass
else:
    # Handle target environment that doesn't support HTTPS verification
    ssl._create_default_https_context = _create_unverified_https_context

# 2. Load and Preprocess Data


def load_and_preprocess_data(train_dir, val_dir, img_size=(224, 224), batch_size=32):
    """
    Load and preprocess the plant disease dataset

    Args:
        train_dir (str): Path to training data directory
        val_dir (str): Path to validation data directory
        img_size (tuple): Target image size (width, height)
        batch_size (int): Batch size for training

    Returns:
        tuple: Training and validation generators
    """

    # Training data generator with augmentation
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # Validation data generator (only rescaling)
    val_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
    )

    # Create generators
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical'
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical'
    )

    return train_generator, val_generator

# 3. Build Model


def build_model(num_classes, img_size=(224, 224)):
    """
    Build a transfer learning model using MobileNetV2

    Args:
        num_classes (int): Number of disease classes
        img_size (tuple): Input image size

    Returns:
        model: Compiled Keras model
    """
    # Load pre-trained MobileNetV2 without top layers
    base_model = MobileNetV2(weights='imagenet',
                             include_top=False,
                             input_shape=(img_size[0], img_size[1], 3))

    # Freeze base model layers
    base_model.trainable = False

    # Add custom top layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    # Create the model
    model = Model(inputs=base_model.input, outputs=predictions)

    # Compile the model
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model

# Alternative simple CNN model (commented out)


def build_simple_cnn_model(num_classes, img_size=(224, 224)):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu',
                               input_shape=(img_size[0], img_size[1], 3)),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model


# 4. Train Model
def train_model(model, train_generator, val_generator, epochs=20):
    """
    Train the model with early stopping

    Args:
        model: Keras model to train
        train_generator: Training data generator
        val_generator: Validation data generator
        epochs (int): Maximum number of epochs

    Returns:
        history: Training history
    """

    # Early stopping callback
    early_stopping = EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True)

    # Train the model
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[early_stopping],
        verbose=1,
        steps_per_epoch=50,       # Reduced for faster execution
        validation_steps=20       # Reduced for faster execution
    )

    return history

# 5. Evaluate


def plot_training_history(history):
    """
    Plot training and validation accuracy and loss

    Args:
        history: Training history from model.fit()
    """
    # Plot accuracy
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

# 6. Convert to TFLite
def save_model_and_labels(model, class_indices, model_name='plant_disease_model'):
    """
    Save the model in h5 format and convert to TensorFlow Lite

    Args:
        model: Trained Keras model
        class_indices (dict): Class indices from data generator
        model_name (str): Base name for saved models
    """
    
    # Save Keras model
    model.save(f"{model_name}.h5")
    print(f"Keras model saved as {model_name}.h5")
    
    try:
        # Convert to TensorFlow Lite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        # Set experimental_new_converter to False to avoid MLIR issues
        converter.experimental_new_converter = False
        # Set optimizations
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        
        with open(f"{model_name}.tflite", "wb") as f:
            f.write(tflite_model)
        print(f"TensorFlow Lite model saved as {model_name}.tflite")
    except Exception as e:
        print(f"Failed to convert model to TensorFlow Lite: {e}")
        print("Continuing with only Keras model...")
    
    # Save class labels
    class_names = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]
    with open("labels.txt", "w") as f:
        for class_name in class_names:
            f.write(f"{class_name}\n")
    print("Labels saved as labels.txt")


# Optional: Test single image prediction (commented out)
"""
def predict_single_image(model, image_path, class_names):
    # Load and preprocess the image
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # Create batch axis
    img_array /= 255.0  # Normalize
    
    # Make prediction
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = np.max(predictions[0])
    
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.2f}")
    
    return predicted_class, confidence
"""

# Main execution
if __name__ == "__main__":
    # Define paths (adjust these to match your dataset structure)
    TRAIN_DIR = "dataset/train"
    VAL_DIR = "dataset/val"

    # Check if dataset directories exist
    if not os.path.exists(TRAIN_DIR) or not os.path.exists(VAL_DIR):
        print("Dataset directories not found!")
        print("Please ensure your dataset is organized as follows:")
        print("dataset/")
        print("  train/")
        print("    Apple___Black_rot/")
        print("    Apple___Scab/")
        print("    Tomato___Late_blight/")
        print("    Tomato___Early_blight/")
        print("    Healthy/")
        print("  val/")
        print("    (same structure as train)")
        exit(1)

    print("Loading and preprocessing data...")
    train_generator, val_generator = load_and_preprocess_data(
        TRAIN_DIR, VAL_DIR)

    # Get number of classes
    num_classes = train_generator.num_classes
    class_indices = train_generator.class_indices
    print(f"Number of classes: {num_classes}")
    print(f"Class indices: {class_indices}")

    print("Building model...")
    # Use MobileNetV2 model instead of simple CNN for better accuracy
    model = build_model(num_classes)

    # Display model architecture
    model.summary()

    print("Starting training...")
    history = train_model(model, train_generator, val_generator, epochs=5)

    print("Training completed!")

    # Plot training history
    print("Plotting training history...")
    plot_training_history(history)

    # Save model and labels
    print("Saving model and labels...")
    save_model_and_labels(model, class_indices)

    print("Model training and saving completed successfully!")
