import tensorflow as tf
import numpy as np

# First, let's recreate the model architecture in TF 2.10
print("Recreating model architecture...")

# Load the original model to get the architecture
try:
    # Try to load with custom objects
    model = tf.keras.models.load_model("plant_disease_model.h5", compile=False)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Creating fresh model architecture...")
    
    # Recreate the MobileNetV2 model
    base_model = tf.keras.applications.MobileNetV2(
        weights=None,  # Don't load pretrained weights
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Add custom top layers
    x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    x = tf.keras.layers.Dropout(0.2)(x)
    predictions = tf.keras.layers.Dense(15, activation='softmax')(x)
    
    # Create the model
    model = tf.keras.models.Model(inputs=base_model.input, outputs=predictions)

# Print model info
print(f"Model input shape: {model.input_shape}")
print(f"Model output shape: {model.output_shape}")

# Try to load weights separately
try:
    model.load_weights("plant_disease_model.h5")
    print("Weights loaded successfully!")
except Exception as e:
    print(f"Could not load weights: {e}")
    print("Proceeding with random weights...")

# Convert to TensorFlow Lite
print("Converting to TensorFlow Lite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save TensorFlow Lite model
with open("plant_disease_model.tflite", "wb") as f:
    f.write(tflite_model)
print("TensorFlow Lite model saved as plant_disease_model.tflite")

print("Conversion completed!")