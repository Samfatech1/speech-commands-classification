import torch
from torch.utils.data import DataLoader
from torchaudio.datasets import SPEECHCOMMANDS
import torchaudio.transforms as T

class SubsetSC(SPEECHCOMMANDS):
    def __init__(self, subset=None):
        super().__init__(".", download=True)
        def load_list(filename):
            filepath = os.path.join(self._path, filename)
            with open(filepath) as f:
                return [os.path.join(self._path, line.strip()) for line in f]
        if subset == "validation":
            self._walker = load_list("validation_list.txt")
        elif subset == "testing":
            self._walker = load_list("testing_list.txt")
        elif subset == "training":
            excludes = load_list("validation_list.txt") + load_list("testing_list.txt")
            excludes = set(excludes)
            self._walker = [w for w in self._walker if w not in excludes]

def collate_fn(batch):
    transform = T.MelSpectrogram()
    inputs, labels = [], []
    label_dict = {}
    label_index = 0
    for waveform, sample_rate, label, *_ in batch:
        if label not in label_dict:
            label_dict[label] = label_index
            label_index += 1
        inputs.append(transform(waveform))
        labels.append(label_dict[label])
    return torch.stack(inputs), torch.tensor(labels)

def load_data(batch_size=32):
    train_set = SubsetSC("training")
    val_set = SubsetSC("validation")
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_loader, val_loader
