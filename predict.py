import torch
import torch.nn.functional as F
from torchvision import transforms
import timm
import cv2
from PIL import Image
import numpy as np

# -----------------------
# Classes
# -----------------------

classes = [
'A','B','C','D','E','F','G',
'H','I','J','K','L','M',
'N','O','P','Q','R','S',
'T','U','V','W','X','Y','Z',
'del','nothing','space'
]

# -----------------------
# Device
# -----------------------

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

# -----------------------
# Model
# -----------------------

model = timm.create_model(
    "swin_tiny_patch4_window7_224",
    pretrained=False,
    num_classes=29
)

model.load_state_dict(
    torch.load(
        "models/swin_sign_model.pth",
        map_location=device
    )
)

model.to(device)

model.eval()

# -----------------------
# Transform
# -----------------------

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# -----------------------
# Webcam
# -----------------------

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb)

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(device)

    with torch.no_grad():

        output = model(image)

        probs = F.softmax(
            output,
            dim=1
        )

        confidence = torch.max(
            probs
        ).item() * 100

        pred = torch.argmax(
            probs,
            dim=1
        ).item()

        label = classes[pred]

    cv2.putText(
        frame,
        f"{label} ({confidence:.2f}%)",
        (20,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow(
        "Swin Sign Language",
        frame
    )

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

cap.release()

cv2.destroyAllWindows()