import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# path dataset
DATASET_PATH = r"data/MNIST/raw/data/data/dataset_kustom"

# transform
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

# dataset
dataset = datasets.ImageFolder(root=DATASET_PATH, transform=transform)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# model sederhana
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(64*64*3, 128),
    nn.ReLU(),
    nn.Linear(128, 3)  # 3 kelas
)

# loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# training
for epoch in range(3):
    total_loss = 0
    for images, labels in loader:
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")
    
    # uji model (prediksi)
model.eval()

for images, labels in loader:
    outputs = model(images)
    _, preds = torch.max(outputs, 1)

    print("Label asli:", labels)
    print("Prediksi:", preds)
    break

torch.save(model.state_dict(), "custom_cnn.pth")
print("Model buah berhasil disimpan sebagai custom_cnn.pth")

model.eval()
contoh_input = torch.randn(1, 3, 64, 64)
traced_model = torch.jit.trace(model, contoh_input)
traced_model.save("custom_cnn.pt")
print("Model buah berhasil disimpan sebagai custom_cnn.pt")