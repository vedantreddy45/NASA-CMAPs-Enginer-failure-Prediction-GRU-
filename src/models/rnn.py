import torch.nn as nn

#model class
class RNNModel(nn.Module):
    def __init__(self,input_size, hidden_size, num_layers):
        super().__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, X):
            output, hidden = self.rnn(X)
            prediction = self.fc(output[:, -1, :])
            return prediction.squeeze(-1)