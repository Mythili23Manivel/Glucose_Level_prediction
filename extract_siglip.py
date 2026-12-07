"""
extract_siglip.py - Extracts and caches frozen SigLIP embeddings for the 1,375 clean meals.
Model: google/siglip-base-patch16-224 (768-dim L2-normalized).
"""

import os
import time
import torch
import numpy as np
import pandas as pd
from PIL import Image
from transformers import AutoProcessor, AutoModel

def main():
    t0 = time.time()
    clean_csv_path = r"e:\international\data\meals_clean.csv"
    cache_out_path = r"e:\international\data\features_siglip.npz"
    
    # Load meals and drop fiber > 100
    df = pd.read_csv(clean_csv_path)
    df = df[df['fiber'] <= 100].copy().reset_index(drop=True)
    n_meals = len(df)
    print(f"[extract_siglip.py] Processing {n_meals} meals...")

    proc = AutoProcessor.from_pretrained('google/siglip-base-patch16-224')
    model = AutoModel.from_pretrained('google/siglip-base-patch16-224')
    model.eval()

    image_paths = df['image_path'].tolist()
    batch_size = 32
    n_batches = int(np.ceil(n_meals / batch_size))
    
    siglip_embeds_list = []
    
    with torch.no_grad():
        for b_idx in range(n_batches):
            b_start = b_idx * batch_size
            b_end = min(b_start + batch_size, n_meals)
            batch_paths = image_paths[b_start:b_end]
            
            batch_imgs = []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert('RGB')
                except Exception as e:
                    print(f"Warning: could not open image {p}: {e}. Blank image fallback.")
                    img = Image.new('RGB', (224, 224), color='black')
                batch_imgs.append(img)
                
            inputs = proc(images=batch_imgs, return_tensors='pt', padding=True)
            out = model.get_image_features(**inputs)
            feats = out.pooler_output if hasattr(out, 'pooler_output') else out
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            siglip_embeds_list.append(feats.cpu().numpy().astype(np.float32))
            
            if (b_idx + 1) % 10 == 0 or (b_idx + 1) == n_batches:
                elapsed = time.time() - t0
                print(f"  Processed batch {b_idx + 1}/{n_batches} ({b_end}/{n_meals} images, {elapsed:.1f}s)")

    siglip_embeds = np.vstack(siglip_embeds_list)
    print(f"[extract_siglip.py] SigLIP embeddings extracted in {time.time()-t0:.1f}s. Shape: {siglip_embeds.shape}")

    np.savez_compressed(
        cache_out_path,
        siglip_embeds=siglip_embeds,
        meal_ids=df['meal_id'].values.astype(str)
    )
    print(f"Saved to {cache_out_path} ({os.path.getsize(cache_out_path)/(1024*1024):.2f} MB)")

if __name__ == "__main__":
    main()
