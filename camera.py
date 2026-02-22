# =========================
# camera.py (Improved Version)
# =========================

import torch
import torch.nn as nn
import cv2
import numpy as np
import string

# -------------------------
# 1️⃣ Device
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# 2️⃣ CNN Architecture (Same as training)
# -------------------------
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)

        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 62)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

model = CNN().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

labels = list(string.digits + string.ascii_letters)

# -------------------------
# 3️⃣ Open Webcam
# -------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    x1, y1 = 100, 100
    x2, y2 = 300, 300

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    roi = frame[y1:y2, x1:x2]

    # -------------------------
    # 4️⃣ Improved Preprocessing
    # -------------------------

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    resized = cv2.resize(thresh, (28, 28))

    normalized = resized / 255.0
    normalized = (normalized - 0.5) / 0.5  # match training normalization

    tensor = torch.tensor(normalized, dtype=torch.float32)
    tensor = tensor.unsqueeze(0).unsqueeze(0).to(device)

    # -------------------------
    # 5️⃣ Prediction
    # -------------------------
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    predicted_char = labels[predicted.item()]
    conf_value = confidence.item()

    if conf_value > 0.5:
        text = f"{predicted_char} ({conf_value:.2f})"
    else:
        text = "Uncertain"

    cv2.putText(frame, f"Prediction: {text}",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2)

    cv2.imshow("Handwritten Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()