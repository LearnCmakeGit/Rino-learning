import torch
from torch import nn

from pathlib import Path
from model_prac import model_prac
from train_prac import wave

def main():
    path = Path(__file__).resolve().parent/"day14.pt"
    model = model_prac();
    model.load_state_dict(torch.load(path), map_location = "cpu", weights_only = True))
    
    infer_x = torch.linspace(0,1,41)
    infer_u = 2*torch.sin(2*torch.pic* 1.5*infer_x +0.5).view(1,41)
    query_x = infer_x.view(1,41,1)

    model.eval()
    with torch.no_grad():
        pred_u,_ = model(infer_u, query_x)
        mse = nn.MSELoss(pred_u, infer_u)


if __name__ == "__main__":
    main()