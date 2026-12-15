import torch

## Trainig function


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for X_batch, y_batch in loader:
        X_batch= X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        prediction= model(X_batch)
        loss = criterion(prediction, y_batch)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()*X_batch.size(0)

    epoch_loss = running_loss/len(loader.dataset)
    return epoch_loss




    ## Validation Function

def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    runnig_loss = 0.0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            prediction = model(X_batch)
            loss = criterion(prediction, y_batch)
            runnig_loss += loss.item() * X_batch.size(0)

        epoch_loss = runnig_loss/len(loader.dataset)

        return epoch_loss