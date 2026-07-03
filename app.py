from flask import Flask, render_template, Response
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import timm
import os

app = Flask(__name__)

# ----------------------------------
# Global Variables
# ----------------------------------

latest_prediction = ""
latest_confidence = 0

detection_history = []
last_saved_sign = ""

# ----------------------------------
# Classes
# ----------------------------------

CLASS_NAMES = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z',
    'del','nothing','space'
]

# ----------------------------------
# Device
# ----------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

# ----------------------------------
# Load Swin Transformer
# ----------------------------------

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

print("Swin Transformer Loaded")

# ----------------------------------
# Transform
# ----------------------------------

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# ----------------------------------
# Camera
# ----------------------------------

camera = cv2.VideoCapture(0)

os.makedirs("static", exist_ok=True)
os.makedirs("static/captures", exist_ok=True)

# ----------------------------------
# Generate Frames
# ----------------------------------

def generate_frames():

    global latest_prediction
    global latest_confidence
    global detection_history
    global last_saved_sign

    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame,1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = transform(rgb)

        image = image.unsqueeze(0)

        image = image.to(device)

        with torch.no_grad():

            outputs = model(image)

            probs = F.softmax(
                outputs,
                dim=1
            )

            confidence, predicted = torch.max(
                probs,
                1
            )

        confidence = float(
            confidence.item()*100
        )

        predicted_class = CLASS_NAMES[
            predicted.item()
        ]

        latest_prediction = predicted_class

        latest_confidence = round(
            confidence,
            2
        )

        cv2.putText(
            frame,
            f"{latest_prediction} ({latest_confidence:.2f}%)",
            (20,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        # Save detection

        if (
            latest_confidence >= 90
            and
            latest_prediction != last_saved_sign
        ):

            image_name = (
                f"capture_{len(detection_history)+1}.jpg"
            )

            image_path = (
                f"static/captures/{image_name}"
            )

            cv2.imwrite(
                image_path,
                frame
            )

            detection_history.append({

                "image": image_path,

                "prediction":
                latest_prediction,

                "confidence":
                latest_confidence
            })

            last_saved_sign = latest_prediction

            print(
                "Saved:",
                latest_prediction
            )

        ret, buffer = cv2.imencode(
            '.jpg',
            frame
        )

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame +
            b'\r\n'
        )

# ----------------------------------
# Routes
# ----------------------------------

@app.route('/')
def welcome():

    return render_template(
        "welcome.html"
    )

@app.route('/home')
def home():

    return render_template(
        "index.html"
    )

@app.route('/video_feed')
def video_feed():

    return Response(
        generate_frames(),
        mimetype=
        'multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/prediction')
def prediction():

    return latest_prediction

@app.route('/confidence')
def confidence():

    return str(
        latest_confidence
    )

@app.route('/result')
def result():

    return render_template(
        "result.html",
        history=detection_history
    )

# ----------------------------------
# Run
# ----------------------------------

if __name__ == "__main__":

    app.run(
        debug=True
    )