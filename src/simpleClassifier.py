
# Novo SimpleClassifier usando o encoder modificado

import torch.nn as nn

class SimpleClassifier(nn.Module):
    def __init__(self, input_dim=784, hidden_dim1=400, hidden_dim2=200, hidden_dim3=100, hidden_dim4=40, num_classes=10):
        super(SimpleClassifier, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.SiLU(),
            nn.BatchNorm1d(hidden_dim1),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.SiLU(),
            nn.BatchNorm1d(hidden_dim2),
            nn.Linear(hidden_dim2, hidden_dim3),
            nn.SiLU(),
            nn.BatchNorm1d(hidden_dim3),
            nn.Linear(hidden_dim3, hidden_dim4),
            nn.SiLU(),
            nn.BatchNorm1d(hidden_dim4)
        )
        self.classifier = nn.Linear(hidden_dim4, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        features = self.encoder(x)
        logits = self.classifier(features)
        return logits