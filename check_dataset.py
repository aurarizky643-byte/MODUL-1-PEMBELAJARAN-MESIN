import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

print("Current working directory:", os.getcwd())
print("Isi folder root:", os.listdir("."))

if os.path.exists("data"):
    print("Isi folder data:", os.listdir("data"))

# ganti path otomatis pakai absolute path
DATASET_PATH = r"data/MNIST/raw/data/data/dataset_kustom"

print("Dataset path:", DATASET_PATH)
print("Path exists?:", os.path.exists(DATASET_PATH))

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(root=DATASET_PATH, transform=transform)

print("Kelas:", dataset.classes)
print("Jumlah data:", len(dataset))

loader = DataLoader(dataset, batch_size=4, shuffle=True)

for images, labels in loader:
    print("Shape gambar:", images.shape)
    print("Label batch:", labels)
    break