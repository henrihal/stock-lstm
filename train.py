import torch
import torch.nn as nn


def train_model(model, train_loader, test_loader, device, epochs=100, lr=1e-3, weight_decay=1e-4):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)
    train_losses = []
    val_losses = []


    for epoch in range(epochs):
        model.train()
        batch_losses = []

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = sum(batch_losses) / len(batch_losses)
        train_losses.append(train_loss)

        model.eval()
        val_batch_losses = []

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                predictions = model(batch_X)
                loss = criterion(predictions, batch_y)
                val_batch_losses.append(loss.item())

        val_loss = sum(val_batch_losses) / len(val_batch_losses)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Train loss: {train_loss:.6f} | Val loss: {val_loss:.6f}")

    return train_losses, val_losses
