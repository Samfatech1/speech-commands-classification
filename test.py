import torch
from utils import load_data
from model import AudioClassifier

def test():
    _, val_loader = load_data(batch_size=32)
    model = AudioClassifier()
    model.load_state_dict(torch.load("checkpoints/model.pth"))
    model.eval()

    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    test()
