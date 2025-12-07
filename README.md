# plant-scan-model
# Plant Disease Classification Model

This project trains a Convolutional Neural Network (CNN) model to classify plant leaf images into multiple disease categories using TensorFlow/Keras. The trained model is exported as a TensorFlow Lite (.tflite) model for use in mobile applications.

## 📁 Project Structure

The project should be organized as follows:

```
your_project/
  train_plant_disease_model.py
  dataset/
    train/
      Pepper__bell___Bacterial_spot/
      Pepper__bell___healthy/
      ...
    val/
      Pepper__bell___Bacterial_spot/
      Pepper__bell___healthy/
      ...
```

## ▶️ How to Run

(Optional but good) Create virtual env

```
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

Install required libs

```
pip install tensorflow matplotlib
```

Run your script

From the folder where the script is:

```
python train_plant_disease_model.py
```

## 📦 Output Files

After successful training, the script will generate:

- `plant_disease_model.h5`: Keras model file
- `plant_disease_model.tflite`: TensorFlow Lite model for mobile deployment
- `labels.txt`: Text file containing class names (one per line)
- `training_history.png`: Visualization of training accuracy and loss

## ⚙️ Model Architecture

The script uses MobileNetV2 with transfer learning for better accuracy while keeping the model size suitable for mobile deployment. A simpler CNN architecture option is also included but commented out.

## 🛠️ Customization

You can adjust the following parameters in the script:

- Image size (default: 224x224)
- Batch size (default: 32)
- Learning rate (default: 0.001)
- Number of epochs (default: 20 with early stopping)
- Data augmentation parameters

## 📱 Mobile Deployment

The TensorFlow Lite model (`plant_disease_model.tflite`) and labels file (`labels.txt`) can be integrated into mobile applications for real-time plant disease detection.