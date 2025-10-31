# edge_ai_small_model.py
# pip install tensorflow numpy pillow

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# Example: use CIFAR-10 as a stand-in; map some classes to "recyclable" vs "other"
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
# Create binary labels for demo (class 2 and 3 as recyclable example)
recyclable_classes = [2, 3]
y_train_bin = np.isin(y_train, recyclable_classes).astype('float32')
y_test_bin  = np.isin(y_test, recyclable_classes).astype('float32')

# Normalize
x_train = x_train.astype('float32') / 255.0
x_test  = x_test.astype('float32') / 255.0

# Tiny CNN
model = models.Sequential([
    layers.Input(shape=(32,32,3)),
    layers.Conv2D(16, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train_bin, epochs=5, batch_size=128, validation_split=0.1)

# Export to SavedModel
model.save("edge_model_saved")

# Convert to TFLite (post-training quantization for smaller model)
converter = tf.lite.TFLiteConverter.from_saved_model("edge_model_saved")
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
open("edge_model.tflite", "wb").write(tflite_model)
print("TFLite model saved: edge_model.tflite")


# tflite_infer.py
import numpy as np
import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path="edge_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Sample inference
sample = np.random.rand(1,32,32,3).astype('float32')
interpreter.set_tensor(input_details[0]['index'], sample)
interpreter.invoke()
out = interpreter.get_tensor(output_details[0]['index'])
print("Inference output:", out)


