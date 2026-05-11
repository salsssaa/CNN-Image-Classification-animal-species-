import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Rescaling, Dropout, RandomFlip, RandomRotation, RandomZoom, RandomContrast, BatchNormalization

# Augmentacja danych
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomFlip("vertical"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomContrast(0.2),
])

data_dir = r'C:\Users\iamfo\Desktop\rzeczy\studia\ai\20\aibaza20klas'
logdir = r'C:\Users\iamfo\Desktop\rzeczy\studia\ai\20\20logi'
train = tf.keras.utils.image_dataset_from_directory(r'C:\Users\iamfo\Desktop\rzeczy\studia\ai\20\aibaza20klas\train')
val = tf.keras.utils.image_dataset_from_directory(r'C:\Users\iamfo\Desktop\rzeczy\studia\ai\20\aibaza20klas\validation')
test = tf.keras.utils.image_dataset_from_directory(r'C:\Users\iamfo\Desktop\rzeczy\studia\ai\20\aibaza20klas\test')

# Rescaling danych
train = train.map(lambda x, y: (tf.keras.layers.Rescaling(1./255)(x), y))
val = val.map(lambda x, y: (tf.keras.layers.Rescaling(1./255)(x), y))
test = test.map(lambda x, y: (tf.keras.layers.Rescaling(1./255)(x), y))

# Model
model = Sequential()

# Warstwy Conv2D z BatchNormalization i MaxPooling2D
model.add(Conv2D(16, (3,3), 1, activation = 'relu', padding = 'same', input_shape = (224,224,3)))
model.add(BatchNormalization())
model.add(MaxPooling2D())

model.add(Conv2D(32, (3,3), 1, activation = 'relu', padding = 'same'))
model.add(BatchNormalization())
model.add(MaxPooling2D())

model.add(Flatten())

# Warstwy Dense z Dropout
model.add(Dense(12544, activation = 'relu'))
model.add(Dropout(0.5))
model.add(Dense(20, activation = 'softmax'))

# Kompilacja modelu
model.compile(optimizer = tf.keras.optimizers.Adam(learning_rate = 1e-5), loss = 'sparse_categorical_crossentropy', metrics = ['accuracy'])

# Callbacks
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir = logdir)
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=3,
    restore_best_weights=True
)
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=3,
    min_lr=1e-6
)

# Trening modelu
hist = model.fit(
    train,
    epochs=50,
    validation_data=val,
    callbacks=[tensorboard_callback, early_stopping, reduce_lr]
)

print(hist)
 