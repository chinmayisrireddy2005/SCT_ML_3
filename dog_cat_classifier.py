import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Dataset path
dataset_path = "kagglecatsanddogs_3367a/PetImages"

data = []
labels = []

categories = ["Cat", "Dog"]

print("Loading images...")

for category in categories:
    path = os.path.join(dataset_path, category)
    label = categories.index(category)

    count = 0

    for img in os.listdir(path):
        try:
            img_path = os.path.join(path, img)

            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if image is None:
                continue

            image = cv2.resize(image, (64, 64))

            data.append(image.flatten())
            labels.append(label)

            count += 1

            # Use only first 1000 images per class for faster training
            if count >= 1000:
                break

        except Exception:
            pass

print("Images loaded successfully!")

X = np.array(data)
y = np.array(labels)

print("Dataset Shape:", X.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training SVM Model...")

svm = SVC(kernel='linear')

svm.fit(X_train, y_train)

print("Training Complete!")

# Prediction
y_pred = svm.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Test custom image
test_image = input("\nEnter image path to test (or press Enter to skip): ")

if test_image:
    try:
        img = cv2.imread(test_image, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (64, 64))
        img = img.flatten().reshape(1, -1)

        prediction = svm.predict(img)

        if prediction[0] == 0:
            print("Prediction: CAT")
        else:
            print("Prediction: DOG")

    except Exception as e:
        print("Error:", e)