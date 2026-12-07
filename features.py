"""
features.py - Feature extraction and caching pipeline for GlucoCopilot.
Extracts frozen CLIP ViT-B/32 image embeddings, Sentence-Transformer text embeddings,
raw nutritional macros, and pre-meal CGM glucose dynamics.
Caches all multimodal representations to disk for reproducible modeling.
"""

import os
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from sentence_transformers import SentenceTransformer

def extract_and_cache_features(
    csv_path=r"e:\international\data\meals_clean.csv",
    cache_path=r"e:\international\data\features_cache.npz",
    batch_size=32
):
    print(f"[features.py] Loading cleaned meals from {csv_path}...")
    df = pd.read_csv(csv_path)
    n_meals = len(df)
    print(f"[features.py] Total meals to process: {n_meals}")

    # 1. Text Embeddings via Sentence-Transformers
    print("\n[features.py] Extracting Text Embeddings with all-MiniLM-L6-v2...")
    text_model = SentenceTransformer('all-MiniLM-L6-v2')
    text_list = df['meal_text'].fillna("Meal").tolist()
    
    t0 = time.time()
    text_embeds = text_model.encode(text_list, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    text_embeds = np.asarray(text_embeds, dtype=np.float32)
    print(f"Text embeddings extracted in {time.time()-t0:.2f}s. Shape: {text_embeds.shape}")

    # 2. Image Embeddings via Frozen CLIP ViT-B/32
    print("\n[features.py] Extracting Image Embeddings with frozen CLIP ViT-B/32...")
    clip_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
    clip_proc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
    clip_model.eval()

    image_paths = df['image_path'].tolist()
    image_embeds_list = []
    
    n_batches = int(np.ceil(n_meals / batch_size))
    t0_img = time.time()
    
    with torch.no_grad():
        for b_idx in range(n_batches):
            b_start = b_idx * batch_size
            b_end = min(b_start + batch_size, n_meals)
            batch_paths = image_paths[b_start:b_end]
            
            batch_images = []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert('RGB')
                except Exception as e:
                    print(f"Warning: could not open image {p}: {e}. Using blank image.")
                    img = Image.new('RGB', (224, 224), color='black')
                batch_images.append(img)
                
            inputs = clip_proc(images=batch_images, return_tensors='pt', padding=True)
            out = clip_model.get_image_features(**inputs)
            feats = out.pooler_output if hasattr(out, 'pooler_output') else out
            # L2 normalize
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            image_embeds_list.append(feats.cpu().numpy().astype(np.float32))
            
            if (b_idx + 1) % 10 == 0 or (b_idx + 1) == n_batches:
                elapsed = time.time() - t0_img
                print(f"  Processed batch {b_idx + 1}/{n_batches} ({b_end}/{n_meals} images, {elapsed:.1f}s)")

    image_embeds = np.vstack(image_embeds_list)
    print(f"Image embeddings extracted in {time.time()-t0_img:.2f}s. Shape: {image_embeds.shape}")

    # 3. Raw Nutritional Macros (Carbs, Protein, Fat, Fiber)
    macro_cols = ['carbs', 'protein', 'fat', 'fiber']
    macro_features = df[macro_cols].fillna(0.0).values.astype(np.float32)
    print(f"\n[features.py] Macro features shape: {macro_features.shape}")

    # 4. Glucose Dynamics (mean_glucose, last_glucose, glucose_slope)
    glucose_cols = ['mean_glucose', 'last_glucose', 'glucose_slope']
    glucose_features = df[glucose_cols].fillna(0.0).values.astype(np.float32)
    print(f"[features.py] Pre-meal glucose features shape: {glucose_features.shape}")

    # 5. Targets and Metadata
    targets = df['glucose_rise'].values.astype(np.float32)
    carbs = df['carbs'].fillna(0.0).values.astype(np.float32)
    splits = df['split'].values.astype(str)
    participant_ids = df['participant_id'].values.astype(str)
    meal_ids = df['meal_id'].values.astype(str)

    # 6. Save cache to disk
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        image_embeds=image_embeds,
        text_embeds=text_embeds,
        macro_features=macro_features,
        glucose_features=glucose_features,
        targets=targets,
        carbs=carbs,
        splits=splits,
        participant_ids=participant_ids,
        meal_ids=meal_ids
    )
    print(f"\n[features.py] All features successfully cached to {cache_path}")
    print(f"Cache file size: {os.path.getsize(cache_path) / (1024*1024):.2f} MB")

def load_features(cache_path=r"e:\international\data\features_cache.npz"):
    """
    Loads cached feature dictionary.
    """
    data = np.load(cache_path, allow_pickle=True)
    return {k: data[k] for k in data.files}

if __name__ == "__main__":
    extract_and_cache_features()
