import torch
from torch import nn

from pathlib import Path
from model_prac import model_prac
from train_prac import wave

def main():
    path = Path(__file__).resolve().parent/"day14.pt"
    model = model_prac();
    model.load_state_dict(torch.load(path, map_location = "cpu", weights_only = True))
    
    sensor_x = torch.linspace(0,1,16).view(1,16)
    sensor_u = torch.sin(2*torch.pi*1.5*sensor_x +0.5)+ 3* sensor_x * sensor_x
    
    query_x = torch.linspace(0,1,41).view(1,41,1)
    true_u = torch.sin(2*torch.pi *1.5*query_x +0.5)+ 3* query_x*query_x
    model.eval()
    with torch.no_grad():
        pred_u,z = model(sensor_u, query_x)
        mse = torch.mean((pred_u-true_u)**2).item()
        assert pred_u.shape == true_u.shape
        rmse = torch.sqrt(torch.mean((pred_u-true_u)**2)).item()
        max_error = torch.max(torch.abs(pred_u-true_u)).item()

print(f"RMSE: {rmse:.6f}")
print(f"Max error: {max_error:.6f}")
        
    print(f" infer mse: {mse:4f}")
    


if __name__ == "__main__":
    main()