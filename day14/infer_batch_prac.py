import torch
from pathlib import Path

from model_prac import model_prac
from train_prac import MakeData

def main():
    
    save_pt = Path(__file__).resolve().parent/"day14_latent2.pt"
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

        # Per-sample (one function) errors: error shape [B, Q, 1].
        # Reduce over query and output-feature dimensions, NOT over batch.
        sample_mse = error.square().mean(dim=(1, 2))  # [B]
        sample_rmse = sample_mse.sqrt()                # [B]
        sample_max_error = error.abs().amax(dim=(1, 2))  # [B]

        print("\nPer-sample error statistics:")
        print(f"  number of functions: {sample_mse.numel()}")
        print(f"  mean sample MSE:   {sample_mse.mean().item():.6f}")
        print(f"  median sample MSE: {sample_mse.median().item():.6f}")
        print(f"  std sample MSE:    {sample_mse.std(unbiased=False).item():.6f}")
        print(f"  worst sample MSE:  {sample_mse.max().item():.6f}")
        worst_sample_id = sample_mse.argmax().item()
        print(f"  worst-MSE sample index (0-based): {worst_sample_id}")
        print(f"  mean sample RMSE:  {sample_rmse.mean().item():.6f}")
        print(f"  median sample RMSE:{sample_rmse.median().item():.6f}")
        print(f"  worst sample max absolute error: {sample_max_error.max().item():.6f}")

        # Find the global worst prediction among all B*Q scalar values.
        # The current model predicts one scalar value per query: [B, Q, 1].
        # Flattening [B, Q] and dividing by Q maps it back to sample and query indices.
        assert error.ndim == 3 and error.shape[-1] == 1
        query_count = query_x.shape[1]
        flat_index = error.abs().reshape(-1).argmax().item()
        sample_id = flat_index // query_count
        point_id = flat_index % query_count

        print("\nLargest pointwise absolute error:")
        print(f"  sample index (0-based): {sample_id}")
        print(f"  query index  (0-based): {point_id}")
        print(f"  query x:              {query_x[sample_id, point_id, 0].item():.6f}")
        print(f"  prediction:           {pred_u[sample_id, point_id, 0].item():.6f}")
        print(f"  truth:                {query_u[sample_id, point_id, 0].item():.6f}")
        print(f"  signed error:         {error[sample_id, point_id, 0].item():+.6f}")
        print(f"  absolute error:       {error[sample_id, point_id, 0].abs().item():.6f}")
        print(f"  sample-level MSE:     {sample_mse[sample_id].item():.6f}")
        print(f"  sample-level RMSE:    {sample_rmse[sample_id].item():.6f}")

        # Optional diagnostic: inspect first five sample-level MSEs.
        print("\nFirst five sample MSE values:")
        for i in range(min(5, sample_mse.numel())):
            print(f"  sample {i}: MSE={sample_mse[i].item():.6f}, RMSE={sample_rmse[i].item():.6f}")
    

if __name__ == "__main__":
    main()