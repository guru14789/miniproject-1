import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import tensorflow as tf
from tensorflow import keras

try:
    model_path = 'multibranch_model_1.h5'
    if os.path.exists(model_path):
        print(f"Loading {model_path}...")
        model = keras.models.load_model(model_path)
        print("Model Summary:")
        model.summary()
        print("\nOutput Shape:", model.output_shape)
    else:
        print(f"{model_path} not found.")

    model_path_cnn = 'cnn_model_1.h5'
    if os.path.exists(model_path_cnn):
        print(f"\nLoading {model_path_cnn}...")
        model = keras.models.load_model(model_path_cnn)
        print("Model Summary:")
        model.summary()
        print("\nOutput Shape:", model.output_shape)

except Exception as e:
    print(f"Error: {e}")
