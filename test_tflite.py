import tensorflow as tf
import numpy as np
import os

def test_tflite_model():
    """Test that the TensorFlow Lite model works correctly"""
    
    # Check if required files exist
    if not os.path.exists("plant_disease_model.tflite"):
        print("Error: TensorFlow Lite model file 'plant_disease_model.tflite' not found!")
        return False
        
    if not os.path.exists("labels.txt"):
        print("Error: Labels file 'labels.txt' not found!")
        return False
    
    try:
        # Load the TensorFlow Lite model
        print("Loading TensorFlow Lite model...")
        interpreter = tf.lite.Interpreter(model_path="plant_disease_model.tflite")
        interpreter.allocate_tensors()
        
        # Get input and output tensors
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print(f"Input details: {input_details}")
        print(f"Output details: {output_details}")
        
        # Load labels
        with open("labels.txt", "r") as f:
            labels = [line.strip() for line in f.readlines()]
        
        print(f"Labels loaded: {len(labels)} classes")
        
        # Test with dummy input
        print("Testing with dummy input...")
        input_shape = input_details[0]['shape']
        input_data = np.random.rand(*input_shape).astype(np.float32)
        
        # Run inference
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
        # Get output
        output_data = interpreter.get_tensor(output_details[0]['index'])
        predicted_class_index = np.argmax(output_data[0])
        confidence = output_data[0][predicted_class_index]
        
        print(f"Inference successful!")
        print(f"Input shape: {input_shape}")
        print(f"Output shape: {output_data.shape}")
        print(f"Predicted class index: {predicted_class_index}")
        print(f"Predicted class: {labels[predicted_class_index] if predicted_class_index < len(labels) else 'Unknown'}")
        print(f"Confidence: {confidence:.4f}")
        
        print("\n✅ All tests passed! TensorFlow Lite model is ready for use.")
        return True
        
    except Exception as e:
        print(f"Error during testing: {e}")
        return False

if __name__ == "__main__":
    test_tflite_model()