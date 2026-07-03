import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import timm
import os
import random

# --------------------------
# Device
# --------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)

# --------------------------
# Create Models Folder
# --------------------------

os.makedirs("models", exist_ok=True)

# --------------------------
# Image Transform
# --------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# --------------------------
# Load Dataset
# --------------------------

full_dataset = datasets.ImageFolder(
    "ASL_Alphabet_Dataset/asl_alphabet_train",
    transform=transform
)

print("Classes:", len(full_dataset.classes))
print("Total Images:", len(full_dataset))

# --------------------------
# Use Small Subset
# --------------------------

subset_size = 10000

indices = random.sample(
    range(len(full_dataset)),
    subset_size
)

train_dataset = Subset(
    full_dataset,
    indices
)

print("Training Images:", len(train_dataset))

# --------------------------
# Data Loader
# --------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

# --------------------------
# Swin Transformer
# --------------------------

model = timm.create_model(
    "swin_tiny_patch4_window7_224",
    pretrained=True,
    num_classes=len(full_dataset.classes)
)

model = model.to(device)

# --------------------------
# Loss Function
# --------------------------

criterion = nn.CrossEntropyLoss()

# --------------------------
# Optimizer
# --------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)

# --------------------------
# Training
# --------------------------

epochs = 1

print("\nTraining Started...\n")

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 100 == 0:

            print(
                f"Epoch {epoch+1} | Batch {batch_idx} | Loss {loss.item():.4f}"
            )

    print("\nEpoch Completed!")

    print(
        f"Total Loss: {running_loss:.4f}"
    )

# --------------------------
# Save Model
# --------------------------

torch.save(
    model.state_dict(),
    "models/swin_sign_model.pth"
)

print("\nModel Saved Successfully!")

print(
    "Saved To: models/swin_sign_model.pth"
)