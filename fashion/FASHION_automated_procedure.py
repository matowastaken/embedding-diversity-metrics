import numpy as np
import gc
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from keras.layers import Input, Flatten, Dense
from keras.callbacks import Callback, ReduceLROnPlateau, EarlyStopping
from keras.models import Model
from keras import backend as K

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
  try:
    for gpu in gpus:
      tf.config.experimental.set_memory_growth(gpu, True)
  except RuntimeError as e:
    print(e)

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

for batch_size in [256]:

    # Load the FASHION MNIST dataset
    fashion = tf.keras.datasets.fashion_mnist

    # Split the dataset into training and test sets
    (train_images, train_labels), (test_images, test_labels) = fashion.load_data()

    # Reshape the data to include the channel dimension
    train_images = train_images.reshape(-1, 28, 28, 1)
    test_images = test_images.reshape(-1, 28, 28, 1)

    # Normalize the pixel values
    train_images = train_images / 255.0
    test_images = test_images / 255.0

    # Create binary labels: 1 if the fine label is odd, 0 if the digit is even
    binary_train_labels = train_labels % 2
    binary_test_labels = test_labels % 2

    embedding_dimension = 16
    sensitivity_parameter = 1

    # Define the input
    inputs = Input(shape=(28, 28, 1))

    # Define the layers
    x = Flatten()(inputs)
    hidden_layer = Dense(16, activation='relu', name='hidden_layer_1')(x)
    embeddings = Dense(embedding_dimension, activation='relu', name='embedding_layer')(hidden_layer)
    predictions = Dense(2, activation='softmax', name='output_layer')(embeddings)

    # Define the model
    model = Model(inputs=inputs, outputs=predictions)

    # Compile the model
    model.compile(optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics='accuracy')

    class EmbeddingManager(Callback):
        def __init__(self, embd_batch_size=32, sensitivity_parameter=1):
            super(EmbeddingManager, self).__init__()
            self.history = {'fine_class_accuracy': [], 'fine_class_val_accuracy': [], 'train_vendi_score': [], 'test_vendi_score': []}  # Initialize history
            self.embd_batch_size = embd_batch_size  # Number of embeddings computed at once for Vendi Score calculation
            self.sensitivity_parameter = sensitivity_parameter  # Sensitivity parameter for Vendi Score calculation

        def on_epoch_end(self, epoch, logs):

            # Save the model weights
            self.model.save_weights('FASHION_model.weights.h5', overwrite=True)

            # Define the temporary model
            inputs = Input(shape=(28, 28, 1))
            x = Flatten()(inputs)
            hidden_layer = Dense(16, activation='relu', name='hidden_layer')(x)
            embeddings = Dense(embedding_dimension, activation='relu', name='embedding_layer')(hidden_layer)
            predictions = Dense(10, activation='softmax', name='fine_classifier_output')(embeddings)

            # Freeze the layers
            hidden_layer.trainable = False
            embeddings.trainable = False

            # Define the model
            fine_classes_classifier = Model(inputs=inputs, outputs=predictions)

            # Define the embedding model
            embedding_model = Model(inputs=inputs, outputs=embeddings)

            # Compile the temporary model
            fine_classes_classifier.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

            # Define the model
            fine_classes_classifier.load_weights('FASHION_model.weights.h5', skip_mismatch=True)
            embedding_model.load_weights('FASHION_model.weights.h5', skip_mismatch=True)

            # Define the batch size
            batch_size = self.embd_batch_size

            # Create a TensorFlow dataset and batch it for both training and testing datasets
            dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(buffer_size=len(train_images)).batch(batch_size)

            # Initialize the scores for both training and testing
            total_vs = tf.constant(0, dtype=tf.float32)

            # Iterate over each batch in the training dataset
            for batch in dataset:
                # Generate the embeddings for the current batch
                embeddings = embedding_model(batch, training=False)

                # Compute the Vendi Score for the current batch
                vs = score_X(embeddings, q = self.sensitivity_parameter)

                # Add the scores to the total scores
                total_vs += vs

            # Compute the average Vendi Score for the training dataset
            avg_vs = total_vs / tf.data.experimental.cardinality(dataset).numpy()

            # Save the average Vendi Score to history for the training dataset
            self.history['train_vendi_score'].append(avg_vs)

            # Print the average Vendi Score of the embeddings
            print(f'\nAverage Vendi Score (order {sensitivity_parameter}) of the train embeddings: {avg_vs}')

            # Create a TensorFlow dataset and batch it for the testing dataset
            dataset = tf.data.Dataset.from_tensor_slices(test_images).shuffle(buffer_size=len(test_images)).batch(batch_size)

            # Initialize the scores for both training and testing
            total_vs = tf.constant(0, dtype=tf.float32)

            # Iterate over each batch in the test dataset
            for batch in dataset:
                # Generate the embeddings for the current batch
                embeddings = embedding_model(batch, training=False)

                # Compute the Vendi Score for the current batch
                vs = score_X(embeddings, q = self.sensitivity_parameter)

                # Add the scores to the total scores
                total_vs += vs

            # Compute the average Vendi Score for the test dataset
            avg_vs = total_vs / tf.data.experimental.cardinality(dataset).numpy()

            # Save the average Vendi Score to history for the test dataset
            self.history['test_vendi_score'].append(avg_vs)

            # Print the average Vendi Score of the embeddings
            print(f'\nAverage Vendi Score (order {sensitivity_parameter}) of the test embeddings: {avg_vs}')

            # Train the model
            print('\n\nTraining for fine classes prediction...')
            history = fine_classes_classifier.fit(train_images, train_labels, batch_size=batch_size, validation_data=(test_images, test_labels), epochs=8, verbose=0)

            # Save accuracy to history
            self.history['fine_class_accuracy'].append(history.history["accuracy"][-1])
            self.history['fine_class_val_accuracy'].append(history.history["val_accuracy"][-1])

            # Print accuracy
            print(f'\nFine classes prediction accuracy: {history.history["accuracy"][-1]}')

    # Instantiate the callbacks
    embedding_manager = EmbeddingManager(embd_batch_size=256, sensitivity_parameter=sensitivity_parameter)
    #learning_rate_scheduler = ReduceLROnPlateau(monitor=LR_scheduler_monitor, factor=0.2, patience=5)
    early_stopping = EarlyStopping(start_from_epoch=200, patience=4, monitor='loss', mode='min', min_delta=0.001)


    # Fit the model
    history = model.fit(train_images, y=binary_train_labels, epochs=200, batch_size=batch_size, validation_data=(test_images, binary_test_labels), callbacks = [embedding_manager, early_stopping], verbose=1)

    # Save loss values
    np.save(f'FASHION_BS{batch_size}_fixedLR_loss_values_2VENDI.npy', history.history['loss'])
    np.save(f'FASHION_BS{batch_size}_fixedLR_val_loss_values_2VENDI.npy', history.history['val_loss'])

    # Save accuracy values
    np.save(f'FASHION_BS{batch_size}_fixedLR_accuracy_values_2VENDI.npy', history.history['accuracy'])
    np.save(f'FASHION_BS{batch_size}_fixedLR_val_accuracy_values_2VENDI.npy', history.history['val_accuracy'])
    np.save(f'FASHION_BS{batch_size}_fixedLR_fine_class_accuracy_values_2VENDI.npy', embedding_manager.history['fine_class_accuracy'])
    np.save(f'FASHION_BS{batch_size}_fixedLR_fine_class_val_accuracy_values_2VENDI.npy', embedding_manager.history['fine_class_val_accuracy'])

    # Save Vendi score values
    np.save(f'FASHION_BS{batch_size}_fixedLR_vendi_score_values_2VENDI.npy', embedding_manager.history['train_vendi_score'])
    np.save(f'FASHION_BS{batch_size}_fixedLR_vendi_score_test_values_2VENDI.npy', embedding_manager.history['test_vendi_score'])

    '''# Save loss values
    np.save(f'FASHION_BS{batch_size}_LRsmonitor{LR_scheduler_monitor}_loss_values.npy', history.history['loss'])
    np.save(f'FASHION_BS{batch_size}_LRsmonitor{LR_scheduler_monitor}_val_loss_values.npy', history.history['val_loss'])

    # Save accuracy values
    np.save(f'FASHION_BS{batch_size}_LRsmonitor{LR_scheduler_monitor}_accuracy_values.npy', history.history['accuracy'])
    np.save(f'FASHION_BS{batch_size}_LRsmonitor{LR_scheduler_monitor}_val_accuracy_values.npy', history.history['val_accuracy'])
    np.save(f'FASHION_BS{batch_size}_LRsmonitor{LR_scheduler_monitor}_fine_class_accuracy_values.npy', embedding_manager.history['fine_class_accuracy'])
    np.save(f'FASHION_BS{batch_size}_LRsmonitor{LR_scheduler_monitor}_fine_class_val_accuracy_values.npy', embedding_manager.history['fine_class_val_accuracy'])

    # Save Vendi score values
    np.save(f'FASHION_BS{batch_size}_LRsmonitor{LR_scheduler_monitor}_vendi_score_values.npy', embedding_manager.history['vendi_score_1'])'''

    # Clear keras session
    K.clear_session()

    # Clear memory
    gc.collect()