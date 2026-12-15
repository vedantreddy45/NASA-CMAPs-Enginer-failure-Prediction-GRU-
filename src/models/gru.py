import torch.nn as nn


class GRUModel(nn.Module):

    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):

        output, hidden = self.gru(x)

        last_output = output[:, -1, :]

        predictions = self.fc(last_output)

        return predictions.squeeze(-1)