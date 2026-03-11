import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import defaultdict

from models.face_model import FaceEmbedder
from utils.image_utils import load_image
import torch

def read_identity_file(identity_file):
    """Read identity_CelebA.txt and return mapping of filename to person_id"""
    identity_map = {}
    with open(identity_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            filename = parts[0]
            person_id = int(parts[1])
            identity_map[filename] = person_id
    return identity_map

def group_by_identity(identity_map):
    """Group filenames by person_id"""
    groups = defaultdict(list)
    for filename, person_id in identity_map.items():
        groups[person_id].append(filename)
    return groups

def main():
    # Configuration
    identity_file = "data/images/celeba/archive/identity_CelebA.txt"
    orig_dir = "data/images/celeba/archive/img_align_celeba/img_align_celeba"
    prot_dir = "experiments/protected_images"
    output_dir = "outputs/same_person_metrics"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Read identity mapping
    print("Reading identity file...")
    identity_map = read_identity_file(identity_file)
    
    # Group by identity
    print("Grouping images by identity...")
    identity_groups = group_by_identity(identity_map)
    
    # Filter to only groups with 2+ images
    multi_image_identities = {pid: files for pid, files in identity_groups.items() if len(files) >= 2}
    print(f"Found {len(multi_image_identities)} identities with 2+ images")
    
    # Initialize embedder
    print("Loading face embedder...")
    embedder = FaceEmbedder(device="cpu")
    
    # Compute similarities between protected and original for same person
    similarities_same_person = []
    similarities_diff_person = []
    
    count = 0
    max_samples = 1000  # Limit to first 100 identities
    
    for person_id, filenames in tqdm(list(multi_image_identities.items())[:max_samples], 
                                      desc="Evaluating same person"):
        # Take first two images of this person
        img1_file = filenames[0]
        img2_file = filenames[1]
        
        # Check if protected images exist
        img1_orig_path = os.path.join(orig_dir, img1_file)
        img2_orig_path = os.path.join(orig_dir, img2_file)
        img1_prot_path = os.path.join(prot_dir, "_8_" + img1_file)
        img2_prot_path = os.path.join(prot_dir, "_8_" + img2_file)
        Test = os.path.exists(img1_orig_path)
        Test2 = os.path.exists(img2_orig_path)
        Test3 = os.path.exists(img1_prot_path)
        Test4 = os.path.exists(img2_prot_path)

        if not all(os.path.exists(p) for p in [img1_orig_path, img2_orig_path, img1_prot_path, img2_prot_path]):
            continue
        
        # Load images
        img1_orig = load_image(img1_orig_path)
        img2_orig = load_image(img2_orig_path)
        img1_prot = load_image(img1_prot_path)
        img2_prot = load_image(img2_prot_path)
        
        if any(img is None for img in [img1_orig, img2_orig, img1_prot, img2_prot]):
            continue
        
        # Get embeddings
        try:
            # Original images
            emb1_orig = embedder.get_embedding(img1_orig)
            emb2_orig = embedder.get_embedding(img2_orig)
            
            # Protected images
            emb1_prot = embedder.get_embedding(img1_prot)
            emb2_prot = embedder.get_embedding(img2_prot)
            
            if any(e is None for e in [emb1_orig, emb2_orig, emb1_prot, emb2_prot]):
                continue
            
            # Normalize embeddings
            emb1_orig = emb1_orig / np.linalg.norm(emb1_orig)
            emb2_orig = emb2_orig / np.linalg.norm(emb2_orig)
            emb1_prot = emb1_prot / np.linalg.norm(emb1_prot)
            emb2_prot = emb2_prot / np.linalg.norm(emb2_prot)
            
            # Calculate similarities
            # Same person similarity (original)
            sim_orig = np.dot(emb1_orig, emb2_orig)
            
            # Same person similarity (protected)
            sim_prot = np.dot(emb1_prot, emb2_prot)
            
            similarities_same_person.append({
                'person_id': person_id,
                'img1': img1_file,
                'img2': img2_file,
                'sim_original': sim_orig,
                'sim_protected': sim_prot,
                'drop': sim_orig - sim_prot
            })
            
            count += 1
        except Exception as e:
            print(f"Error processing person {person_id}: {e}")
            continue
    
    if not similarities_same_person:
        print("No valid pairs found!")
        return
    
    # Convert to numpy arrays for statistics
    sims_orig = np.array([s['sim_original'] for s in similarities_same_person])
    sims_prot = np.array([s['sim_protected'] for s in similarities_same_person])
    drops = np.array([s['drop'] for s in similarities_same_person])
    
    # Print statistics
    print(f"\n{'='*60}")
    print(f"Evaluated {len(similarities_same_person)} same-person image pairs")
    print(f"{'='*60}")
    
    print(f"\nOriginal (Before Protection):")
    print(f"  Mean Similarity: {sims_orig.mean():.4f}")
    print(f"  Std Dev:        {sims_orig.std():.4f}")
    print(f"  Min:            {sims_orig.min():.4f}")
    print(f"  Max:            {sims_orig.max():.4f}")
    
    print(f"\nProtected (After Protection):")
    print(f"  Mean Similarity: {sims_prot.mean():.4f}")
    print(f"  Std Dev:        {sims_prot.std():.4f}")
    print(f"  Min:            {sims_prot.min():.4f}")
    print(f"  Max:            {sims_prot.max():.4f}")
    
    print(f"\nSimilarity Drop:")
    print(f"  Mean Drop:      {drops.mean():.4f}")
    print(f"  Std Dev:        {drops.std():.4f}")
    print(f"  Min Drop:       {drops.min():.4f}")
    print(f"  Max Drop:       {drops.max():.4f}")
    print(f"{'='*60}")
    
    # Save results to CSV
    import csv
    csv_path = os.path.join(output_dir, "same_person_similarity.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['person_id', 'img1', 'img2', 'sim_original', 'sim_protected', 'drop'])
        writer.writeheader()
        writer.writerows(similarities_same_person)
    print(f"\nResults saved to: {csv_path}")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Histogram comparison
    axes[0].hist(sims_orig, bins=20, alpha=0.5, label='Original', edgecolor='black')
    axes[0].hist(sims_prot, bins=20, alpha=0.5, label='Protected', edgecolor='black')
    axes[0].set_xlabel('Cosine Similarity (Same Person)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Same-Person Similarity Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Scatter plot: Original vs Protected
    axes[1].scatter(sims_orig, sims_prot, alpha=0.6)
    axes[1].plot([0, 1], [0, 1], 'r--', lw=2, label='No change')
    axes[1].set_xlabel('Original Similarity')
    axes[1].set_ylabel('Protected Similarity')
    axes[1].set_title('Original vs Protected (Same Person)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "same_person_similarity.png")
    plt.savefig(plot_path, dpi=200)
    print(f"Plot saved to: {plot_path}")
    plt.close()

if __name__ == "__main__":
    main()
