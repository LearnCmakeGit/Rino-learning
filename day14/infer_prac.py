import torch
from torch import nn

from pathlib import Path
from model_prac import model_prac

def main():
    path = Path(__file__).resolve().parent/"day14.pt"
    model = model_prac();
    torch.load(model.state_dict(),path)

    model.eval()
    with torch.no_grad():
        


if __name__ == "__main__":
    main()