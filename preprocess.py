from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder(
    "ASL_Alphabet_Dataset/asl_alphabet_train",
    transform=transform
)

print("Classes Found:")
print(train_dataset.classes)

print()

print("Total Classes:")
print(len(train_dataset.classes))

print()

print("Training Images:")
print(len(train_dataset))