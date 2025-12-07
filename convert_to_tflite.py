import tensorflow as tf
import os

def convert_keras_to_tflite(keras_model_path="plant_disease_model.h5", 
                           tflite_model_path="plant_disease_model.tflite",
                           labels_path="labels.txt"):
    """
    Convert an existing Keras model to TensorFlow Lite format
    
    Args:
        keras_model_path (str): Path to the existing Keras model
        tflite_model_path (str): Path where to save the TFLite model
        labels_path (str): Path to the labels file
    """
    
    # Check if Keras model exists
    if not os.path.exists(keras_model_path):
        print(f"Error: Keras model not found at {keras_model_path}")
        print("Please train the model first using train_plant_disease_model.py")
        return False
    
    try:
        # Load the Keras model
        print(f"Loading Keras model from {keras_model_path}...")
        model = tf.keras.models.load_model(keras_model_path)
        print("Model loaded successfully!")
        
        # Print model information
        print(f"Model type: {type(model)}")
        print(f"Number of layers: {len(model.layers)}")
        
        # Get output shape correctly
        try:
            output_shape = model.output_shape
            print(f"Output shape: {output_shape}")
        except:
            print("Could not determine output shape directly")
        
        # Convert to TensorFlow Lite
        print("Converting model to TensorFlow Lite format...")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        # Set experimental_new_converter to False to avoid MLIR issues
        converter.experimental_new_converter = False
        # Enable fallback to older converter if needed
        converter.experimental_enable_resource_variables = False
        # Set optimizations
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        try:
            tflite_model = converter.convert()
            
            # Save TensorFlow Lite model
            with open(tflite_model_path, "wb") as f:
                f.write(tflite_model)
            print(f"TensorFlow Lite model saved as {tflite_model_path}")
        except Exception as conversion_error:
            print(f"Direct conversion failed: {conversion_error}")
            print("Trying alternative conversion method...")
            
            # Alternative approach: Save and reload model
            temp_saved_model_path = "temp_saved_model"
            try:
                # Save as SavedModel format first
                tf.saved_model.save(model, temp_saved_model_path)
                
                # Convert from SavedModel
                converter = tf.lite.TFLiteConverter.from_saved_model(temp_saved_model_path)
                converter.experimental_new_converter = False
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                tflite_model = converter.convert()
                
                # Save TensorFlow Lite model
                with open(tflite_model_path, "wb") as f:
                    f.write(tflite_model)
                print(f"TensorFlow Lite model saved as {tflite_model_path}")
                
                # Clean up temporary files
                import shutil
                shutil.rmtree(temp_saved_model_path)
            except Exception as alt_conversion_error:
                print(f"Alternative conversion also failed: {alt_conversion_error}")
                print("Skipping TensorFlow Lite conversion.")
        
        # Generate labels file
        print("Generating labels file...")
        # Since we don't have access to the original class indices,
        # we'll create a generic labels file based on the number of output classes
        try:
            # Get number of classes from the model's output shape
            output_shape = model.output_shape
            if isinstance(output_shape, list):
                num_classes = output_shape[0][-1]  # For models with multiple outputs
            else:
                num_classes = output_shape[-1]  # For models with single output
            
            print(f"Detected {num_classes} classes")
            
            # Create generic class names
            class_names = [f"class_{i}" for i in range(num_classes)]
            
            # Save class labels
            with open(labels_path, "w") as f:
                for class_name in class_names:
                    f.write(f"{class_name}\n")
            print(f"Labels saved as {labels_path}")
        except Exception as labels_error:
            print(f"Error generating labels file: {labels_error}")
            # Create a default labels file with 15 classes (based on the plant disease dataset)
            print("Creating default labels file with 15 classes...")
            class_names = [
                "Pepper__bell___Bacterial_spot",
                "Pepper__bell___healthy",
                "Potato___Early_blight",
                "Potato___Late_blight",
                "Potato___healthy",
                "Tomato_Bacterial_spot",
                "Tomato_Early_blight",
                "Tomato_Late_blight",
                "Tomato_Leaf_Mold",
                "Tomato_Septoria_leaf_spot",
                "Tomato_Spider_mites_Two_spotted_spider_mite",
                "Tomato__Target_Spot",
                "Tomato__Tomato_YellowLeaf__Curl_Virus",
                "Tomato__Tomato_mosaic_virus",
                "Tomato_healthy"
            ]
            
            with open(labels_path, "w") as f:
                for class_name in class_names:
                    f.write(f"{class_name}\n")
            print(f"Default labels saved as {labels_path}")
        
        print("\nConversion process completed!")
        print(f"- Keras model: {keras_model_path}")
        if os.path.exists(tflite_model_path):
            print(f"- TensorFlow Lite model: {tflite_model_path}")
        else:
            print("- TensorFlow Lite model: Conversion failed")
        print(f"- Labels file: {labels_path}")
        
        return True
        
    except Exception as e:
        print(f"Error during conversion: {e}")
        return False

if __name__ == "__main__":
    convert_keras_to_tflite()