import numpy as np
import torch

from dataProcess import runPipeline
from model import StockLSTM
from train import train_model

if __name__ == "__main__":
    device = torch.device('mps' if torch.mps.is_available() else 'cpu') # type: ignore

    train_loader, test_loader, target_scaler = runPipeline()
    model = StockLSTM(
        input_size=7,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    ).to(device)

    train_model(model, train_loader, test_loader, device, epochs=100)
    torch.save(model.state_dict(), "./test_model.pth")

    model.eval()
    all_preds = []
    all_actuals = []

    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            preds = model(batch_X)
            all_preds.extend(preds.cpu().numpy())
            all_actuals.extend(batch_y.cpu().numpy())

    all_preds = target_scaler.inverse_transform(np.array(all_preds).reshape(-1, 1))
    all_actuals = target_scaler.inverse_transform(np.array(all_actuals).reshape(-1, 1))

    mae = np.mean(np.abs(all_preds - all_actuals))
    directional_accuracy = np.mean(
        np.sign(all_preds.flatten()) == np.sign(all_actuals.flatten())
    ) * 100

    print(f"MAE: {mae * 100:.4f}%")
    print(f"Directional accuracy: {directional_accuracy:.1f}%")
