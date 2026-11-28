import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

dataset_path = "dataset"

classes = os.listdir(dataset_path)

print("Available Classes:", classes)

for class_name in classes:
    folder_path = os.path.join(dataset_path, class_name)

    images = os.listdir(folder_path)

    print(class_name, ":", len(images), "images")

    image_path = os.path.join(folder_path, images[0])

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = cv2.resize(image, (224, 224))

    plt.imshow(image)
    plt.title(class_name)
    plt.axis("off")
    plt.show()
    print("Image preprocessing completed successfully!")
print("Image Size: 224 x 224")
