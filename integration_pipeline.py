import torch
import numpy as np
import time
import os
import sys


# 1. MEMBER 2 (The Supplier)
from kitti_loader import get_streaming_dataloader, create_mock_bin_files

# 2. YOU (The Brain)
from avrlm.models import PointwiseSNN

# 3. MEMBER 3 (The Consumer)
from handoff import generate_2_5d_grid, memory_metrics

CHECKPOINT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snn_weights.pth")


def load_trained_model(device, checkpoint_path=CHECKPOINT_PATH):
    """Builds PointwiseSNN and loads the trained weights. Fails loudly: v1 ran
    this pipeline on a randomly initialised network without saying so."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Trained weights not found at {checkpoint_path}. "
            "Train with `python synthetic_train_loop_v5.py` or copy snn_weights.pth here.")
    model = PointwiseSNN(num_steps=10).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    return model


def run_ugv_perception():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ai_model = load_trained_model(device)
    
    # Generate local LiDAR files using Member 2's mock function to test the pipeline
    print("Generating mock LiDAR hardware files...")
    mock_dir = os.path.join("mock_kitti", "velodyne")
    bin_files = create_mock_bin_files(mock_dir, count=5)
    dataloader = get_streaming_dataloader(bin_files, batch_size=1) 
    
    print("UGV Perception Engine Online...")
    
    with torch.no_grad():
        for frame_idx, batch in enumerate(dataloader):
            start_time = time.perf_counter()
            
            # --- A. INGESTION (Member 2) ---
            inputs = batch["norm_tensor"].to(device) 
            raw_metrics = batch["raw_coords"].squeeze(0).cpu().numpy() 
            
            # --- B. INFERENCE (You) ---
            spk_rec = ai_model(inputs) 
            
            total_spikes_tensor = spk_rec.sum(dim=0) 
            predictions_tensor = torch.argmax(total_spikes_tensor, dim=1) 
            activity_tensor = total_spikes_tensor.sum(dim=1) 
            
            labels_np = predictions_tensor.squeeze().cpu().numpy()
            spikes_np = activity_tensor.squeeze().cpu().numpy()
            
            # --- C. SPATIAL MAPPING (Member 3) ---
            active_map = generate_2_5d_grid(
                points=raw_metrics, 
                labels=labels_np, 
                spikes=spikes_np
            )
            
            # --- D. DASHBOARD METRICS ---
            mem_stats = memory_metrics()
            
            fps = 1.0 / (time.perf_counter() - start_time)
            print(f"Frame {frame_idx} | Speed: {fps:.1f} FPS | Active Cells: {mem_stats['active_cell_count']}")

if __name__ == "__main__":
    run_ugv_perception()