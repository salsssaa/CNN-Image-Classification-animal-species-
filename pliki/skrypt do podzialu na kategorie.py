import os
import shutil
import random

source_dir = r"C:\Users\iamfo\Desktop\rzeczy\studia\ai\aibaza"
output_dir = r"C:\Users\iamfo\Desktop\rzeczy\studia\ai\aibaza"

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

splits = ['train', 'validation', 'test']

# Tworzymy główne foldery
for split in splits:
    os.makedirs(os.path.join(output_dir, split), exist_ok=True)

categories = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]

for category in categories:
    img_dir = os.path.join(source_dir, category)
    images = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
    random.shuffle(images)

    n_total = len(images)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)

    train_imgs = images[:n_train]
    val_imgs = images[n_train:n_train + n_val]
    test_imgs = images[n_train + n_val:]

    for split, file_list in zip(splits, [train_imgs, val_imgs, test_imgs]):
        split_cat_dir = os.path.join(output_dir, split, category)
        os.makedirs(split_cat_dir, exist_ok=True)
        for img in file_list:
            shutil.copy2(os.path.join(img_dir, img), os.path.join(split_cat_dir, img))

print("Gotowe!")
