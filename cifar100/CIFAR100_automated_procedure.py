import numpy as np
import tensorflow as tf
import gc
import matplotlib.pyplot as plt
from tensorflow import keras
from keras.callbacks import ReduceLROnPlateau, Callback, EarlyStopping
from keras.applications import EfficientNetB0
from keras.layers import Dense, GlobalAveragePooling2D
from keras.models import Sequential, Model
from keras.datasets import cifar100
from keras import backend as K

# Define a function to resize the images
def resize_images(image, label):
    image = tf.image.resize(image, [224, 224])
    return image, label

# Define a function to process images in batches
def process_in_batches(images, model, batch_size):
    embeddings = []
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size]
        resized_images = tf.image.resize(batch_images, [224, 224])
        batch_embeddings = model.predict(resized_images, verbose=0)
        embeddings.append(batch_embeddings)

        # Free up memory
        del batch_images, resized_images, batch_embeddings
        gc.collect()

    return np.concatenate(embeddings)

@tf.function
def weight_K(K, p=None):
    if p is None:
        return K / tf.cast(tf.shape(K)[0], tf.float32)
    else:
        return K * tf.tensordot(tf.sqrt(p), tf.sqrt(p), axes=0)

@tf.function
def normalize_K(K):
    d = tf.sqrt(tf.linalg.diag_part(K))
    return K / tf.tensordot(d, d, axes=0)

@tf.function
def entropy_q(p, q=1):
    p_ = tf.boolean_mask(p, p > 0)
    if q == 1:
        return -tf.reduce_sum(p_ * tf.math.log(p_))
    if q == "inf":
        return -tf.math.log(tf.reduce_max(p))
    return tf.math.log(tf.reduce_sum(p_ ** q)) / (1 - q)

@tf.function
def score_K(K, q=1, p=None, normalize=False):
    if normalize:
        K = normalize_K(K)
    K_ = weight_K(K, p)
    K_ = 0.5 * (K_ + tf.transpose(K_))  # Ensure K_ is self-adjoint
    K_ += tf.eye(tf.shape(K_)[0]) * 1e-7  # Add small constant to diagonal
    w = tf.linalg.eigvalsh(K_)
    return tf.exp(entropy_q(w, q=q))

@tf.function
def score_X(X, q=1, p=None, normalize=True):
    if normalize:
        X = tf.math.l2_normalize(X, axis=1)
    K = tf.linalg.matmul(X, X, transpose_b=True)
    return score_K(K, q=1, p=p)

#LR_scheduler_monitor = 'loss'

# Load the CIFAR-100 dataset
(_, train_labels), (_, test_labels) = cifar100.load_data(label_mode='coarse')

# Load the CIFAR-100 dataset with fine labels
(train_images, train_labels_fine), (test_images, test_labels_fine) = cifar100.load_data(label_mode='fine')

# Normalize pixel values to be between 0 and 1
train_images, test_images = train_images / 255.0, test_images / 255.0

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# parameters for data
height = 224
width = 224
channels = 3
input_shape = (height, width, channels)
n_metaclasses = 20
n_classes = 100

# parameters for training
embedding_dimension = 128
sensitivity_parameter = 1

# Convert the images and labels to a tf.data.Dataset
train_dataset = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
test_dataset = tf.data.Dataset.from_tensor_slices((test_images, test_labels))

# Apply the function to the datasets
train_dataset = train_dataset.map(resize_images)
test_dataset = test_dataset.map(resize_images)

# Batch the datasets
train_dataset = train_dataset.batch(32)
test_dataset = test_dataset.batch(32)

# Convert the images and labels to a tf.data.Dataset
train_dataset_fine = tf.data.Dataset.from_tensor_slices((train_images, train_labels_fine))
test_dataset_fine = tf.data.Dataset.from_tensor_slices((test_images, test_labels_fine))

# Apply the function to the datasets
train_dataset_fine = train_dataset_fine.map(resize_images)
test_dataset_fine = test_dataset_fine.map(resize_images)

# Batch the datasets
train_dataset_fine = train_dataset_fine.batch(32)
test_dataset_fine = test_dataset_fine.batch(32)

'''efnb0 = EfficientNetB0(weights='imagenet', include_top=False, classes=1000, classifier_activation=None, input_shape = input_shape)

model = Sequential()
model.add(efnb0)
model.add(GlobalAveragePooling2D())
model.add(Dense(embedding_dimension, activation = 'relu', name='embedding_layer'))
model.add(Dense(n_metaclasses, activation = 'softmax'))'''

efnb0 = EfficientNetB0(weights=None, include_top=False, pooling='avg', input_shape = input_shape)

model = Sequential()
model.add(efnb0)
model.add(Dense(embedding_dimension, activation = 'relu', name='embedding_layer'))
model.add(Dense(n_metaclasses, activation = 'softmax'))

# Compile the CNN
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

class EmbeddingManager(Callback):
    def __init__(self, embd_batch_size=32, sensitivity_parameter=1):
        super(EmbeddingManager, self).__init__()
        self.history = {'fine_class_accuracy': [], 'fine_class_val_accuracy': [], 'vendi_score_1': []}  # Initialize history
        self.embd_batch_size = embd_batch_size  # Number of embeddings computed at once for Vendi Score calculation
        self.sensitivity_parameter = sensitivity_parameter  # Sensitivity parameter for Vendi Score calculation

    def on_epoch_end(self, epoch, logs=None):

        # Create a new model with the output layer replaced
        fine_classes_classifier = Model(inputs=self.model.inputs, outputs=self.model.layers[-2].output)

        # Add all layers of the original model except the last one to the new model
        for layer in fine_classes_classifier.layers:
            layer.trainable = False

        # Add the new output layer
        fine_output_layer = Dense(n_classes, activation = 'softmax')(fine_classes_classifier.output)

        # Create a new model with the new output layer
        fine_classes_classifier = Model(inputs=fine_classes_classifier.inputs, outputs=fine_output_layer)

        # Compile the model
        fine_classes_classifier.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

        # Train the model
        print('\n\nTraining for fine classes prediction...')
        history = fine_classes_classifier.fit(train_dataset_fine, validation_data=test_dataset_fine, epochs=5, verbose=1)

        # Define the embedding model
        embedding_model = Model(inputs=self.model.inputs, outputs=self.model.layers[-2].output)

        # Define the batch size
        batch_size = self.embd_batch_size

        # Create a TensorFlow dataset and batch it
        train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(buffer_size=len(train_images)).batch(batch_size)

        # Initialize the scores
        total_vs_1 = tf.constant(0, dtype=tf.float32)

        # Iterate over each batch
        for batch in train_dataset:

            # Resize the images to 224x224
            batch = tf.image.resize(batch, [224, 224])

            # Generate the embeddings for the current batch
            embeddings = embedding_model(batch, training=False)

            # Compute the Vendi Score for the current batch
            vs_1 = score_X(embeddings, q = self.sensitivity_parameter)

            # Add the scores to the total scores
            total_vs_1 += vs_1

        # Compute the average Vendi Score
        avg_vs_1 = total_vs_1 / tf.data.experimental.cardinality(train_dataset).numpy()

        # Print the average Vendi Score of the embeddings
        print(f'\nAverage Vendi Score (order {sensitivity_parameter}) of the embeddings: {avg_vs_1}')

        # Save the average Vendi Score to history
        self.history['vendi_score_1'].append(avg_vs_1)

        # Save accuracy to history and print it
        self.history['fine_class_accuracy'].append(history.history["accuracy"][-1])
        self.history['fine_class_val_accuracy'].append(history.history["val_accuracy"][-1])

        print(f'\nFine classes prediction accuracy: {history.history["accuracy"][-1]}')
        print(f'\nFine classes prediction validation accuracy: {history.history["val_accuracy"][-1]}')


# Instantiate the custom callback
embedding_manager = EmbeddingManager(embd_batch_size=128, sensitivity_parameter=sensitivity_parameter)

# Create a ReduceLROnPlateau callback
#reduce_lr = ReduceLROnPlateau(monitor=LR_scheduler_monitor, factor=0.2, patience=4)

# Create an EarlyStopping callback
early_stopping = EarlyStopping(start_from_epoch=50, patience=4, monitor='loss', mode='min', min_delta=0.001)

# Train the model
history = model.fit(train_dataset, validation_data = test_dataset, epochs=100, verbose=1, callbacks = [embedding_manager])

'''# Save loss values
np.save(f'CIFAR100_LRsmonitor{LR_scheduler_monitor}_loss_values.npy', history.history['loss'])
np.save(f'CIFAR100_LRsmonitor{LR_scheduler_monitor}_val_loss_values.npy', history.history['val_loss'])

# Save accuracy values
np.save(f'CIFAR100_LRsmonitor{LR_scheduler_monitor}_accuracy_values.npy', history.history['accuracy'])
np.save(f'CIFAR100_LRsmonitor{LR_scheduler_monitor}_val_accuracy_values.npy', history.history['val_accuracy'])
np.save(f'CIFAR100_LRsmonitor{LR_scheduler_monitor}_fine_class_accuracy_values.npy', embedding_manager.history['fine_class_accuracy'])
np.save(f'CIFAR100_LRsmonitor{LR_scheduler_monitor}_fine_class_val_accuracy_values.npy', embedding_manager.history['fine_class_val_accuracy'])

# Save Vendi score values
np.save(f'CIFAR100_LRsmonitor{LR_scheduler_monitor}_vendi_score_values.npy', embedding_manager.history['vendi_score_1'])'''

# Save loss values
np.save(f'CIFAR100_fixedLR_loss_values_100.npy', history.history['loss'])
np.save(f'CIFAR100_fixedLR_val_loss_values_100.npy', history.history['val_loss'])

# Save accuracy values
np.save(f'CIFAR100_fixedLR_accuracy_values_100.npy', history.history['accuracy'])
np.save(f'CIFAR100_fixedLR_val_accuracy_values_100.npy', history.history['val_accuracy'])
np.save(f'CIFAR100_fixedLR_fine_class_accuracy_values_100.npy', embedding_manager.history['fine_class_accuracy'])
np.save(f'CIFAR100_fixedLR_fine_class_val_accuracy_values_100.npy', embedding_manager.history['fine_class_val_accuracy'])

# Save Vendi score values
np.save(f'CIFAR100_fixedLR_vendi_score_values_100.npy', embedding_manager.history['vendi_score_1'])

# Clear the session
K.clear_session()