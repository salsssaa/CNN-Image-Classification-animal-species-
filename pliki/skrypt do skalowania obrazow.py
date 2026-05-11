import os
from PIL import Image, ImageOps

# Ścieżka do folderu z oryginalnymi obrazami
input_folder = 'C:\Users\iamfo\Desktop\rzeczy\studia\ai\aibaza'

# Ścieżka do folderu, gdzie będą zapisane przeskalowane obrazy
output_folder = 'C:\Users\iamfo\Desktop\rzeczy\studia\ai\aibaza'

# Rozmiar docelowy
target_size = (256, 256)

# Upewnij się, że katalog docelowy istnieje
os.makedirs(output_folder, exist_ok=True)

# Przetwarzanie wszystkich obrazów
for root, dirs, files in os.walk(input_folder):
    for file in files:
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            # Pełna ścieżka do oryginalnego pliku
            input_path = os.path.join(root, file)

            # Ścieżka docelowa - zachowujemy strukturę folderów
            relative_path = os.path.relpath(input_path, input_folder)
            output_path = os.path.join(output_folder, relative_path)

            # Tworzymy folder docelowy, jeśli nie istnieje
