import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import torch
from torch.utils.data import DataLoader, TensorDataset

class NetworkTraffic:
    def __init__(self, count=20000, features=40):
        self.count = count
        self.features = features
        self.scaler = MinMaxScaler()

    def get_data(self):
        data, labels = make_classification(
            n_samples=self.count,
            n_features=self.features,
            n_informative=25,
            n_redundant=10,
            n_classes=2,
            weights=[0.95, 0.05],
            random_state=42,
            flip_y=0.01
        )

        train_x, test_x, train_y, test_y = train_test_split(data, labels, test_size=0.2, stratify=labels)

        train_x = self.scaler.fit_transform(train_x)
        test_x = self.scaler.transform(test_x)

        return self.make_loaders(train_x, train_y, test_x, test_y)

    def make_loaders(self, train_x, train_y, test_x, test_y, batch=64):
        train_set = TensorDataset(
            torch.tensor(train_x, dtype=torch.float32),
            torch.tensor(train_y, dtype=torch.long)
        )
        test_set = TensorDataset(
            torch.tensor(test_x, dtype=torch.float32),
            torch.tensor(test_y, dtype=torch.long)
        )

        train_loader = DataLoader(train_set, batch_size=batch, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=batch, shuffle=False)

        return train_loader, test_loader