import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import load_model
from tensorflow.keras import Sequential 


# Parametry
BATCH_SIZE = 32
IMG_SIZE = 224
EPOCHS = 15
PATIENCE = 5  # Dla Early Stopping
MIN_DELTA = 0.01  # Minimalna zmiana uznawana za poprawe
LEARNING_RATE = 0.0005 
DATA_DIR = r'C:\Users\iamfo\Desktop\rzeczy\studia\Klasyfikacja_Obrazow_CNN_Krystian_Nowak\pliki\aibaza'

MODEL_PATH = r'C:\Users\iamfo\Desktop\rzeczy\studia\Klasyfikacja_Obrazow_CNN_Krystian_Nowak\pliki\best_animal_classifier.keras'

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
])

def load_data(data_dir):

    train_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, 'train'),
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=123
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, 'validation'),
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        seed=123
    )
    
    # Etykiety klas
    class_names = train_ds.class_names
    num_classes = len(class_names)
    
    # Optymalizacja wydajnosci
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    return train_ds, val_ds, class_names, num_classes

def create_model(num_classes):

    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Zamrazamy wagi
    
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    
    x = data_augmentation(inputs)
    
    # Normalizacja wedlug wymagan MobileNetV2
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    
    # Przekazanie przez model bazowy
    x = base_model(x, training=False)
    
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)  # Mniejszy dropout
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    # Tworzenie modelu
    model = tf.keras.Model(inputs, outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model, base_model

def train_model(model, train_ds, val_ds, epochs=EPOCHS):
    callbacks = [
        ModelCheckpoint(
            MODEL_PATH,
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=PATIENCE,
            restore_best_weights=True,
            min_delta=MIN_DELTA,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

def fine_tune_model(model, base_model, train_ds, val_ds, epochs=EPOCHS):
    # Odmrazamy ostatnie warstwy modelu bazowego
    base_model.trainable = True
    
    # Zamrazamy pierwsze 100 warstw
    for layer in base_model.layers[:100]:
        layer.trainable = False
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE/10),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        ModelCheckpoint(
            MODEL_PATH,
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=PATIENCE,
            restore_best_weights=True,
            min_delta=MIN_DELTA,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

def plot_training_results(history1, history2=None):
    
    acc = history1.history['accuracy']
    val_acc = history1.history['val_accuracy']
    loss = history1.history['loss']
    val_loss = history1.history['val_loss']
    
    if history2:
        acc += history2.history['accuracy']
        val_acc += history2.history['val_accuracy']
        loss += history2.history['loss']
        val_loss += history2.history['val_loss']
    
    epochs_range = range(len(acc))
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Dokladnosc treningu')
    plt.plot(epochs_range, val_acc, label='Dokladnosc walidacji')
    plt.legend()
    plt.title('Dokladnosc modelu')
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Strata treningu')
    plt.plot(epochs_range, val_loss, label='Strata walidacji')
    plt.legend()
    plt.title('Strata modelu')
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def main():
    print("Ladowanie danych...")
    train_ds, val_ds, class_names, num_classes = load_data(DATA_DIR)
    print(f"Zaladowano {num_classes} klas.")
    
    print("Tworzenie modelu...")
    model, base_model = create_model(num_classes)
    model.summary()
    
    print("Rozpoczynanie pierwszej fazy treningu...")
    history1 = train_model(model, train_ds, val_ds)
    
    print("Rozpoczynanie fine-tuningu...")
    history2 = fine_tune_model(model, base_model, train_ds, val_ds)
    
    print("Wizualizacja wynikow treningu...")
    plot_training_results(history1, history2)
    
    # Wczytanie najlepszego modelu
    best_model = load_model(MODEL_PATH, custom_objects={"Sequential": tf.keras.Sequential})

    
    # Ewaluacja na zbiorze walidacyjnym
    print("Ewaluacja modelu na zbiorze walidacyjnym:")
    val_loss, val_acc = best_model.evaluate(val_ds)
    print(f"Dokladnosc walidacyjna: {val_acc:.4f}")
    
    # Wczytanie zbioru testowego do ewaluacji
    test_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'test'),
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE
        
    )
    test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    
    # Ewaluacja na zbiorze testowym
    print("Ewaluacja modelu na zbiorze testowym:")
    test_loss, test_acc = best_model.evaluate(test_ds)
    print(f"Dokladnosc testowa: {test_acc:.4f}")
    
    print(f"Model zapisany jako {MODEL_PATH}")
    best_model.save(os.path.join(r'C:\Users\iamfo\Desktop\rzeczy\studia\Klasyfikacja_Obrazow_CNN_Krystian_Nowak\pliki', 'imageclassifier.keras'))

if __name__ == "__main__":
    # Ustawienie pamieci GPU
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # Ograniczenie zuzycia pamieci
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
    
    main()
    