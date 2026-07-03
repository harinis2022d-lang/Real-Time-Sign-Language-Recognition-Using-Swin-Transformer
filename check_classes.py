from torchvision import datasets

dataset = datasets.ImageFolder(
    "ASL_Alphabet_Dataset/asl_alphabet_train"
)

print(dataset.classes)
print("Total Classes:", len(dataset.classes))