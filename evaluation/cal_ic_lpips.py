"""
CUDA_VISIBLE_DEVICES=3 python scripts/stage30_RMP_sep/cal_ic_lpips.py \
  --mvtec_path /home/binnnnary/Drive/data/mvtec \
  --gen_path output/stage30_RMP_sep/final_500/mvtec_ad \
  --output_path output/stage30_RMP_sep/final_500/mvtec_ad \
  --category bottle capsule cable carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper
"""

# IC-LPIPS (intra-cluster LPIPS): measures the DIVERSITY of a generated image set.
# A higher score means the generated images differ more from each other.
#
# Procedure for one (category, defect type) pair:
#   1. Take the first 1/3 of the real test images as cluster centers ("anchors").
#   2. Assign every generated image to its nearest anchor under LPIPS.
#   3. Inside each cluster, average the LPIPS over all pairs of generated images
#      (at most `cluster_size` images per cluster).
#   4. Average the per-cluster means, ignoring clusters that produced NaN.
# Per category: the unweighted mean over its defect types, written as one CSV row.
#
# Expected directory layout:
#   Real:      <mvtec_path>/<category>/test/<defect>/<number>.<ext>
#   Generated: <gen_path>/<category>/<defect>/image/*.{png,jpg,jpeg}

import argparse
import random
import torch
import torch.nn as nn
from torchvision import utils
from tqdm import tqdm
import sys
import csv
import lpips
from torchvision import transforms, utils
from torch.utils import data
import os
from PIL import Image
import numpy as np

# VGG-backed LPIPS, built at import time on the GPU selected by CUDA_VISIBLE_DEVICES.
# The constructor already switches the module to eval mode (eval_mode=True by default).
lpips_fn = lpips.LPIPS(net='vgg').cuda()
# Every image is resized to 256x256 regardless of its source resolution.
# ToTensor gives [0, 1]; Normalize with 0.5/0.5 maps it to the [-1, 1] range LPIPS expects.
preprocess = transforms.Compose([
    transforms.Resize([256, 256]),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
device = 'cuda'

# Returns the IC-LPIPS score (0-dim tensor) of one defect type of one category.
def ic_lpips(mvtec_path, gen_path, sample_name, anomaly_name):
    print(sample_name, anomaly_name)
    tar_path = '%s/%s/%s/%s' % (gen_path, sample_name, anomaly_name, "image")  # generated images
    ori_path = '%s/%s/test/%s' % (mvtec_path, sample_name, anomaly_name)  # real defect images

    # Evaluation only: no gradients are needed anywhere below.
    with torch.no_grad():
        # 추가
        # List real images, skipping hidden files such as .DS_Store.
        ori_files = [
            f for f in os.listdir(ori_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg')) and not f.startswith('.')
        ]
        # Sort numerically so the anchor choice is deterministic.
        # Raises ValueError if any file stem is not an integer.
        ori_files = sorted(
            ori_files,
            key=lambda x: int(os.path.splitext(x)[0])
        )  # "010.JPG" -> 10 으로 보고 정렬

        # l = len(os.listdir(ori_path)) // 3  # number of original images
        # l = len([f for f in os.listdir(ori_path) if f.lower() != '.ds_store']) // 3
        # 수정
        # l = number of anchors (= number of clusters): the first third of the real images.
        l = len(ori_files) // 3 # 변경

        # One mean pairwise distance per cluster, filled in by the last loop.
        avg_dist = torch.zeros([l, ])
        
        # files_list = [f for f in os.listdir(tar_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        # files_list = [f for f in os.listdir(tar_path)
        #       if f.lower().endswith(('.png', '.jpg', '.jpeg')) and f.lower() != '.ds_store']
        # 수정
        # All generated image file names for this defect type.
        files_list = [
            f for f in os.listdir(tar_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg')) and not f.startswith('.')
        ]

        input_tensors1 = []  # preprocessed anchor images, kept in GPU memory
        clusters = [[] for _ in range(l)]  # clusters[k] = generated image paths assigned to anchor k

        # # Load original reference images
        # for k in range(l):
        #     # VISA 임시 수정
        #     # input1_path = os.path.join(ori_path, '%03d.png' % k)
        #     input1_path = os.path.join(ori_path, '%03d.JPG' % k)
        #     input_image1 = Image.open(input1_path).convert('RGB')
        #     input_tensor1 = preprocess(input_image1)
        #     input_tensor1 = input_tensor1.to(device)
        #     input_tensors1.append(input_tensor1)
        # 수정: k를 파일명으로 직접 매핑 (000.JPG 가정 제거)
        for k in range(l):
            input1_path = os.path.join(ori_path, ori_files[k])  # CHANGED
            input_image1 = Image.open(input1_path).convert('RGB')
            input_tensor1 = preprocess(input_image1)
            input_tensor1 = input_tensor1.to(device)
            input_tensors1.append(input_tensor1)

        # Assign each generated image to the closest original image
        # Cost: (number of generated images) x l LPIPS evaluations.
        for i in range(len(files_list)):
            min_dist = float('inf')
            input2_path = os.path.join(tar_path, files_list[i])
            input_image2 = Image.open(input2_path).convert('RGB')
            input_tensor2 = preprocess(input_image2).to(device)
            for k in range(l):
                # Inputs are CHW without a batch dimension. This still works because
                # LPIPS's ScalingLayer broadcasts them against its 1x3x1x1 shift buffer,
                # which adds the batch dimension implicitly.
                dist = lpips_fn(input_tensors1[k], input_tensor2)
                # Despite its name, max_ind holds the index of the NEAREST anchor.
                # With `<=`, a tie goes to the later anchor.
                if dist <= min_dist:
                    max_ind = k
                    min_dist = dist
            clusters[max_ind].append(input2_path)

        # Maximum images used per cluster, i.e. at most 50*49/2 = 1225 pairs.
        cluster_size = 50

        # Compute LPIPS distance within each cluster
        for k in range(l):
            print(k)
            # Note: this rebinds files_list, which held file names above, to full paths.
            files_list = clusters[k]
            # Unseeded shuffle: when a cluster has more than cluster_size images, the
            # subset (and so the score) can differ slightly between runs.
            random.shuffle(files_list)
            files_list = files_list[:cluster_size]
            dists = []
            # All unordered pairs (i < j) inside the cluster.
            for i in range(len(files_list)):
                for j in range(i + 1, len(files_list)):
                    input1_path = files_list[i]
                    input2_path = files_list[j]

                    # Images are re-read from disk for every pair (no caching), so this
                    # loop dominates the runtime on slow storage such as the CIFS mount.
                    # Unlike the assignment step, there is no .convert('RGB') here.
                    input_image1 = Image.open(input1_path)
                    input_image2 = Image.open(input2_path)

                    input_tensor1 = preprocess(input_image1).to(device)
                    input_tensor2 = preprocess(input_image2).to(device)

                    dist = lpips_fn(input_tensor1, input_tensor2)
                    dists.append(dist)

            # A cluster with fewer than 2 images has no pairs: the mean of the empty
            # tensor is NaN.
            dists = torch.tensor(dists)
            avg_dist[k] = dists.mean()

        # Average over the clusters that had at least one pair.
        return avg_dist[~torch.isnan(avg_dist)].mean()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--mvtec_path", help="Path to MVTec dataset")
    parser.add_argument("--gen_path", help="Path to generated dataset")
    parser.add_argument("--category", type=str, nargs="+", default=None)
    parser.add_argument("--output_path", type=str)
    args = parser.parse_args()

    # Without --category, fall back to all 15 MVTec AD categories.
    if args.category is not None:
        sample_names = args.category
    else:
        sample_names = [
            'bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather',
            'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
        ]

    for sample_name in sample_names:
        dis = 0  # running sum of per-defect-type scores
        cnt = 0  # number of defect types evaluated

        # Defect types are discovered from the GENERATED directory, so a defect type
        # that was never generated is silently left out of the category mean.
        generated_dir = os.path.join(args.gen_path, sample_name)
        for anomaly_name in os.listdir(generated_dir):
            if anomaly_name.startswith('.') or anomaly_name.lower() == 'thumbs.db':
                continue
            if not os.path.isdir(os.path.join(generated_dir, anomaly_name)):
                continue

            dis += ic_lpips(args.mvtec_path, args.gen_path, sample_name, anomaly_name)
            cnt += 1
        
        # Write one "category,score" row right after each category finishes.
        # Append mode: re-running the script adds rows instead of replacing old ones.
        # The file name comes from the last component of --gen_path, so a trailing
        # slash on that argument produces a file named just "_results.csv".
        os.makedirs(args.output_path, exist_ok=True)
        basename = os.path.basename(args.gen_path)
        with open(f"{args.output_path}/{basename}_results.csv", "a") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([sample_name, str(float(dis / cnt))])

# python evaluation/cal_ic_lpips.py --num_iter 500 --mvtec_path mvtecad --gen_path generate/editing_0820
