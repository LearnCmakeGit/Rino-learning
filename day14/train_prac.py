import torch
from torch import nn

from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from model_prac import model_prac

def wave(freq,phase, input_x):
    return torch.sin(2*torch.pi*freq * input_x +phase) + 3*input_x*input_x

def MakeData(num_samp = 512, num_input = 16,num_points=24):
    input_x = torch.linspace(0,1,num_input).view(1,num_input)
    freq = 0.5 + 2.5* torch.rand(num_samp,1)
    phase = torch.rand(num_samp,1)
    input_u = wave(freq, phase, input_x)
    
    query_x = torch.rand(num_samp,num_points).unsqueeze(-1)
    query_u = wave(freq,phase,query_x[...,0]).unsqueeze(-1)
    return input_u,query_x,query_u

def main():
    torch.manual_seed(0)
    
    input_u, query_x, query_u = MakeData()
    dataset = TensorDataset(input_u, query_x, query_u)
    loader = DataLoader(dataset, batch_size = 32, shuffle = True)
    
    model=model_prac()
    model.train()
    ls_fn = nn.MSELoss()
    opt=torch.optim.Adam(model.parameters(),lr=0.001)
    
    num_steps=800
    for step in range(num_steps):
        epoch_loss = 0.0
        for batch_u, batch_query_x, batch_query_u in loader:
            batch_pred_u, batch_z = model(batch_u,batch_query_x)
            assert(batch_pred_u.shape == batch_query_u.shape)
            ls = ls_fn(batch_pred_u, batch_query_u)
            opt.zero_grad()
            ls.backward()
            opt.step()
            epoch_loss += ls.item()*batch_u.shape[0]
        if(step % 100 == 0 or step == num_steps-1):
            print(f"step {step:4d}, epoch_loss {epoch_loss/len(dataset):4f}")
    with torch.no_grad():
        samp_u = input_u[0:1,...]
        samp_x = torch.linspace(0,1,16).view(1,16,1)
        pred_1, _= model(samp_u,samp_x)
        mse = ls_fn(pred_1[...,0],samp_u).item()
        print(f"samp_u shape, {tuple(samp_u.shape)}")
        print(f"samp_x shape, {tuple(samp_x.shape)}")
        print(f"pred_1 shape, {tuple(pred_1.shape)}")
        print(f"mse {mse:5f}")
    
    path = Path(__file__).resolve().parent/"day14_latent5.pt"
    torch.save(model.state_dict(),path)
    print("save path: ", path)
    
    
        
        

if __name__=="__main__":
    main()