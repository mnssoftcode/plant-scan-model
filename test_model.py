import tensorflow as tf
import numpy as np
import os

def test_model():
    """Test that the model can be loaded and used for inference"""
    
    # Check if required files exist
    if not os.path.exists("plant_disease_model.h5"):
        print("Error: Model file 'plant_disease_model.h5' not found!")
        return False
        
    if not os.path.exists("labels.txt"):
        print("Error: Labels file 'labels.txt' not found!")
        return False
    
    try:
        # Load the model
        print("Loading model...")
        model = tf.keras.models.load_model("plant_disease_model.h5")
        print("Model loaded successfully!")
        
        # Print model summary
        print("\nModel Summary:")
        print(f"Input shape: {model.input_shape}")
        print(f"Output shape: {model.output_shape}")
        print(f"Number of parameters: {model.count_params():,}")
        
        # Load labels
        with open("labels.txt", "r") as f:
            labels = [line.strip() for line in f.readlines()]
        
        print(f"\nLabels ({len(labels)} classes):")
        for i, label in enumerate(labels):
            print(f"  {i}: {label}")
        
        # Test with dummy input (correct input shape for MobileNetV2)
        print("\nTesting with dummy input...")
        dummy_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
        
        # Run prediction
        predictions = model.predict(dummy_input)
        predicted_class_index = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_index]
        
        print(f"Prediction successful!")
        print(f"Predicted class index: {predicted_class_index}")
        print(f"Predicted class: {labels[predicted_class_index] if predicted_class_index < len(labels) else 'Unknown'}")
        print(f"Confidence: {confidence:.4f}")
        
        print("\n✓ All tests passed! Model is ready for use.")
        return True
        
    except Exception as e:
        print(f"Error during testing: {e}")
        return False

if __name__ == "__main__":
    test_model()