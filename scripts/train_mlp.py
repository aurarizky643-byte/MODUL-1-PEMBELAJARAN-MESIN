import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset
from models.mlp import SimpleMLP


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


N = 500
X = torch.randn(N,2)
y = (X[:,0]*X[:,1] > 0).long()


dataset = TensorDataset(X,y)
loader = DataLoader(dataset,batch_size=32,shuffle=True)


model = SimpleMLP().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(),lr=0.1)


for epoch in range(50):

    total_loss = 0
    correct = 0
    total = 0

    for xb,yb in loader:

        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)

        loss = criterion(logits,yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        _,preds = torch.max(logits,1)

        correct += (preds==yb).sum().item()
        total += yb.size(0)

    acc = correct/total

    print(f"Epoch {epoch+1} Loss {total_loss:.4f} Acc {acc:.4f}")