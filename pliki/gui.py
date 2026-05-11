import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PyQt6 import QtWidgets, QtGui, QtCore
from PyQt6.QtWidgets import QApplication, QMainWindow, QFileDialog, QLabel, QLineEdit, QPushButton
import sys
import os
import numpy as np

file_path = ''  

def predict(image_path, model):
    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)[0]
    return sorted(result.name for result in os.scandir(r"C:\Users\iamfo\Desktop\rzeczy\studia\Klasyfikacja_Obrazow_CNN_Krystian_Nowak\pliki\aibaza\train")if result.is_dir())[predicted_class]

def loadfilebuttonClicked(parent, button, label, txt_line, StartButton, result_txt):
    global file_path 
    file_path, _ = QFileDialog.getOpenFileName(
        parent,
        "Wybierz plik obrazu",
        "",
        "Obrazy (*.jpg *.png);;Wszystkie pliki (*)"
    )
    if file_path:
        StartButton.show()
        txt_line.show()
        result_txt.hide()
        pixmap = QtGui.QPixmap(file_path)
        if not pixmap.isNull():
            label.setPixmap(pixmap.scaled(label.width(), label.height(), aspectRatioMode=QtCore.Qt.AspectRatioMode.KeepAspectRatio))
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            txt_line.setText("Wybrano obraz: " + file_path)

def startButtonClicked(parent, start_button, result_txt, imageLabel, model):
    global file_path  # Użyj zmiennej globalnej do uzyskania ścieżki pliku
    start_button.hide()
    result_txt.show()
    
    if file_path:  # Jeśli ścieżka do pliku jest poprawna
        predicted_class = predict(file_path, model)
        result_txt.setText(f"Recognized: {predicted_class}")
    else:
        result_txt.setText("No file selected!")

def window():
    model = tf.keras.models.load_model(r'C:\Users\iamfo\Desktop\rzeczy\studia\Klasyfikacja_Obrazow_CNN_Krystian_Nowak\pliki\best_animal_classifier.keras')

    app = QApplication(sys.argv)
    
    win = QMainWindow()
    win.setFixedSize(600, 500)
    win.setWindowTitle("Klasyfikacja obrazów")

    screen = win.screen().availableGeometry()
    size = win.frameGeometry()
    center_point = screen.center()
    size.moveCenter(center_point)
    win.move(size.topLeft())

    imageLabel = QLabel(win)
    imageLabel.setGeometry(100, 100, 400, 300)

    result_txt = QLineEdit(win)
    result_txt.setGeometry(320, 50, 150, 30)

    filepath_txt = QLineEdit(win)
    filepath_txt.setGeometry(50, 420, 500, 30)

    StartButton = QPushButton("Start", win)
    StartButton.setGeometry(320, 50, 150, 30)
    StartButton.clicked.connect(lambda: startButtonClicked(win, StartButton, result_txt, imageLabel, model))

    LoadFileButton = QPushButton("Wybierz obraz", win)
    LoadFileButton.setGeometry(120, 50, 150, 30)
    LoadFileButton.clicked.connect(lambda: loadfilebuttonClicked(win, LoadFileButton, imageLabel, filepath_txt, StartButton, result_txt))

    win.show()
    sys.exit(app.exec())

window()
