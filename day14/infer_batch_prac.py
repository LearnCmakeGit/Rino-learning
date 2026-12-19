import torch
from pathlib import Path

from model_prac import model_prac
from train_prac import MakeData

def main():
    torch.manual_seed(2026)
    model = model_prac()
    
    sensor_u,query_x,query_x = MakeData(num_samp=512, num_input=16,num_points=101)
    



if __name__ == "__main__":
    main()