## Lstm class

import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self,X):
        output, (hidden, cell)=self.lstm(X)
        last_outout = output[:,-1:]
        predictions = self.fc(last_outout)

        return predictions.squeeze(-1)

        