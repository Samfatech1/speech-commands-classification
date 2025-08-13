import torch
from torch import nn, optim
from utils import load_data
from model import AudioClassifier

def train():
    train_loader, val_loader = load_data(batch_size=32)
    model = AudioClassifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(5):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), "checkpoints/model.pth")
    print("Training complete. Model saved.")

if __name__ == "__main__":
    train()
