"""
prep.py - Data preparation pipeline for GlucoCopilot.
Extracts pre-meal glucose dynamics, post-meal glucose rise target, meal photos,
and macronutrient text descriptions from the CGMacros dataset.
Splits data by participant (70% train, 15% val, 15% test).
"""

import os
import glob
import numpy as np
import pandas as pd

def extract_glucose_series(window_df):
    """
    Extract glucose series using Dexcom GL as primary and Libre GL as fallback.
    Returns pandas Series of valid glucose readings.
    """
    g = window_df['Dexcom GL'].dropna() if 'Dexcom GL' in window_df.columns else pd.Series(dtype=float)
    if len(g) == 0 and 'Libre GL' in window_df.columns:
        g = window_df['Libre GL'].dropna()
    return g

def compute_glucose_slope(time_series, glucose_series):
    """
    Computes linear slope (mg/dL per minute) of pre-meal glucose trend.
    """
    if len(glucose_series) < 2:
        return 0.0
    minutes = (time_series - time_series.iloc[0]).dt.total_seconds() / 60.0
    # Linear fit
    coeffs = np.polyfit(minutes, glucose_series, deg=1)
    return float(coeffs[0])

def prepare_dataset(data_dir=r"e:\international\CGMacros_dateshifted365\CGMacros",
                    output_dir=r"e:\international\data",
                    seed=42):
    os.makedirs(output_dir, exist_ok=True)
    p_dirs = sorted([d for d in os.listdir(data_dir) 
                     if os.path.isdir(os.path.join(data_dir, d)) and d.startswith("CGMacros-")])
    
    print(f"[prep.py] Found {len(p_dirs)} participant directories.")

    total_meal_candidates = 0
    dropped_no_image = 0
    dropped_overlap = 0
    dropped_glucose = 0
    
    records = []
    
    for p in p_dirs:
        csv_file = os.path.join(data_dir, p, f"{p}.csv")
        if not os.path.exists(csv_file):
            continue
        
        df = pd.read_csv(csv_file)
        df.columns = [c.strip() for c in df.columns]
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df = df.sort_values('Timestamp').reset_index(drop=True)
        
        # Meals are rows where Meal Type or Image path is specified
        meal_mask = df['Meal Type'].notna() & df['Image path'].notna()
        meal_rows = df[meal_mask].sort_values('Timestamp').reset_index(drop=True)
        
        for i, r in meal_rows.iterrows():
            total_meal_candidates += 1
            t0 = r['Timestamp']
            
            # Check image existence
            img_rel = r['Image path']
            img_full = os.path.join(data_dir, p, img_rel)
            if not os.path.exists(img_full):
                dropped_no_image += 1
                continue
                
            # Check 2-hour overlap with next meal
            if i + 1 < len(meal_rows):
                next_t = meal_rows.iloc[i + 1]['Timestamp']
                diff_sec = (next_t - t0).total_seconds()
                if diff_sec < 2 * 3600:
                    dropped_overlap += 1
                    continue
            
            # Pre-meal window: 30 minutes before meal start
            pre_df = df[(df['Timestamp'] >= t0 - pd.Timedelta(minutes=30)) & (df['Timestamp'] <= t0)]
            # Post-meal window: 2 hours after meal start
            post_df = df[(df['Timestamp'] > t0) & (df['Timestamp'] <= t0 + pd.Timedelta(hours=2))]
            
            pre_g = extract_glucose_series(pre_df)
            post_g = extract_glucose_series(post_df)
            
            if len(pre_g) < 15 or len(post_g) < 60:
                dropped_glucose += 1
                continue
                
            # Pre-meal features
            mean_glucose = float(np.mean(pre_g))
            last_glucose = float(pre_g.iloc[-1])
            pre_times = pre_df.loc[pre_g.index, 'Timestamp']
            glucose_slope = compute_glucose_slope(pre_times, pre_g)
            
            # Post-meal target: peak glucose rise (mg/dL)
            peak_glucose = float(np.max(post_g))
            glucose_rise = float(peak_glucose - last_glucose)
            
            # Macronutrient features
            meal_type = str(r['Meal Type']).strip() if pd.notna(r['Meal Type']) else "Meal"
            cal = float(r['Calories']) if ('Calories' in r and pd.notna(r['Calories'])) else 0.0
            carbs = float(r['Carbs']) if ('Carbs' in r and pd.notna(r['Carbs'])) else 0.0
            prot = float(r['Protein']) if ('Protein' in r and pd.notna(r['Protein'])) else 0.0
            fat = float(r['Fat']) if ('Fat' in r and pd.notna(r['Fat'])) else 0.0
            fiber = float(r['Fiber']) if ('Fiber' in r and pd.notna(r['Fiber'])) else 0.0
            
            # Text description
            meal_text = (f"{meal_type}: {cal:.0f} calories, {carbs:.1f}g carbs, "
                         f"{prot:.1f}g protein, {fat:.1f}g fat, {fiber:.1f}g fiber.")
            
            records.append({
                "meal_id": f"{p}_{i:03d}",
                "participant_id": p,
                "timestamp": str(t0),
                "meal_type": meal_type,
                "image_path": img_full,
                "calories": cal,
                "carbs": carbs,
                "protein": prot,
                "fat": fat,
                "fiber": fiber,
                "mean_glucose": round(mean_glucose, 2),
                "last_glucose": round(last_glucose, 2),
                "glucose_slope": round(glucose_slope, 4),
                "peak_glucose": round(peak_glucose, 2),
                "glucose_rise": round(glucose_rise, 2),
                "meal_text": meal_text
            })
            
    meals_df = pd.DataFrame(records)
    
    print("\n" + "="*50)
    print("DATA PREPARATION SUMMARY")
    print("="*50)
    print(f"Total candidate meal rows:        {total_meal_candidates}")
    print(f"Dropped due to missing image:     {dropped_no_image}")
    print(f"Dropped due to 2h meal overlap:   {dropped_overlap}")
    print(f"Dropped due to missing glucose:   {dropped_glucose}")
    print(f"Valid, high-quality meals kept:   {len(meals_df)}")
    print(f"Unique participants with meals:   {meals_df['participant_id'].nunique()}")
    
    # Split by participant
    rng = np.random.RandomState(seed)
    unique_p = np.array(sorted(meals_df['participant_id'].unique()))
    rng.shuffle(unique_p)
    
    n_total = len(unique_p)
    n_train = int(round(n_total * 0.70))
    n_val = int(round(n_total * 0.15))
    
    train_p = set(unique_p[:n_train])
    val_p = set(unique_p[n_train:n_train + n_val])
    test_p = set(unique_p[n_train + n_val:])
    
    def get_split(pid):
        if pid in train_p:
            return "train"
        elif pid in val_p:
            return "val"
        else:
            return "test"
            
    meals_df['split'] = meals_df['participant_id'].apply(get_split)
    
    train_count = (meals_df['split'] == 'train').sum()
    val_count = (meals_df['split'] == 'val').sum()
    test_count = (meals_df['split'] == 'test').sum()
    
    print(f"\nParticipant-level split (seed={seed}):")
    print(f"  Train: {len(train_p)} participants ({train_count} meals, {train_count/len(meals_df)*100:.1f}%)")
    print(f"  Val:   {len(val_p)} participants ({val_count} meals, {val_count/len(meals_df)*100:.1f}%)")
    print(f"  Test:  {len(test_p)} participants ({test_count} meals, {test_count/len(meals_df)*100:.1f}%)")
    
    # Save files
    out_csv = os.path.join(output_dir, "meals_clean.csv")
    meals_df.to_csv(out_csv, index=False)
    print(f"\nSaved clean dataset to {out_csv}")
    
    return meals_df

if __name__ == "__main__":
    prepare_dataset()
