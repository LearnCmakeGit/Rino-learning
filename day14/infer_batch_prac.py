import torch
from pathlib import Path

from model_prac import model_prac
from train_prac import MakeData

def main():
    
    save_pt = Path(__file__).resolve().parent/"day14_latent3.pt"
    model = model_prac()
    model.load_state_dict(torch.load(save_pt,map_location="cpu", weights_only=True))
    torch.manual_seed(2026)
    sensor_u,query_x,query_u = MakeData(num_samp=512, num_input=16,num_points=101)
    model.eval()
    with torch.no_grad():
        pred_u, z = model(sensor_u, query_x)
        assert pred_u.shape == query_u.shape
        
        error = pred_u - query_u
        mse = error.square().mean().item()
        rms = mse**0.5
        max_error=error.abs().max().item()
        print(f"mse: {mse:.4f}, rms:{rms:.4f}, max_error: {max_error:.4f}")
    

if __name__ == "__main__":
    main()