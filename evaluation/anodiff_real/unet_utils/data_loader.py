import os
import numpy as np
from torch.utils.data import Dataset
import torch
import cv2
from torchvision import transforms
import random
from PIL import Image
from unet_utils.augmentations import apply_augment
# [DefectFill-real] 실제 학습 결함 이미지(MVTec test/<defect>의 파일 번호순 앞 1/3 + ground_truth 마스크)를 반환.
#   테스트(MVTecDRAEMTestDataset_partial, MVTec_classification_test)는 같은 규칙으로 앞 1/3을 제외하므로 겹치지 않음.
#   FLUX_mvtec7의 train/<defect>(DefectFill 생성 모델 학습 데이터)와 동일한 이미지.
def real_train_pairs(mvtec_path, sample_name, anomaly_name):
    img_dir = os.path.join(mvtec_path, sample_name, 'test', anomaly_name)
    gt_dir = os.path.join(mvtec_path, sample_name, 'ground_truth', anomaly_name)
    _EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
    files = [f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in _EXTS]
    files.sort(key=lambda x: int(os.path.splitext(x)[0]))
    files = files[:len(files) // 3]
    pairs = []
    for f in files:
        stem = os.path.splitext(f)[0]
        mask = os.path.join(gt_dir, stem + '_mask.png')
        if not os.path.isfile(mask):
            mask = os.path.join(gt_dir, stem + '.png')
        pairs.append((os.path.join(img_dir, f), mask))
    return pairs

class MVTecDRAEMTestDataset_partial(Dataset):

    def __init__(self, root_dir, resize_shape=None, anomaly_filter=None):
        self.root_dir = root_dir
        self.resize_shape=resize_shape
        self.images=[]
        _IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
        self.anomaly_names = os.listdir(self.root_dir)
        # [MODIFIED] optionally restrict to 'good' + specified defect classes only
        if anomaly_filter is not None:
            self.anomaly_names = [n for n in self.anomaly_names
                                  if n == 'good' or n in anomaly_filter]
        for idx, anomaly_name in enumerate(self.anomaly_names):
            img_path=os.path.join(root_dir,anomaly_name)
            img_files = [f for f in os.listdir(img_path)
                         if os.path.splitext(f)[1].lower() in _IMG_EXTS]
            img_files.sort(key=lambda x: int(os.path.splitext(x)[0]))
            l = len(img_files) // 3
            if anomaly_name=='good':
                l = 0
            self.images += [os.path.join(img_path, file_name) for file_name in img_files[l:]]
    def __len__(self):
        return len(self.images)

    def transform_image(self, image_path, mask_path):
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if mask_path is not None:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            mask = np.zeros((image.shape[0],image.shape[1]))
        if self.resize_shape != None:
            image = cv2.resize(image, dsize=(self.resize_shape[1], self.resize_shape[0]))
            mask = cv2.resize(mask, dsize=(self.resize_shape[1], self.resize_shape[0]))

        image = image / 255.0
        mask = mask / 255.0

        image = np.array(image).reshape((image.shape[0], image.shape[1], 3)).astype(np.float32)
        mask = np.array(mask).reshape((mask.shape[0], mask.shape[1], 1)).astype(np.float32)

        image = np.transpose(image, (2, 0, 1))
        mask = np.transpose(mask, (2, 0, 1))
        return image, mask

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_path = self.images[idx]
        dir_path, file_name = os.path.split(img_path)
        base_dir = os.path.basename(dir_path)
        if base_dir == 'good':
            image, mask = self.transform_image(img_path, None)
            has_anomaly = np.array([0], dtype=np.float32)
        else:
            mask_path = os.path.join(dir_path, '../../ground_truth/')
            mask_path = os.path.join(mask_path, base_dir)
            # [ORIGINAL] if 'mvtec' in img_path:
            # [ORIGINAL]     mask_file_name = file_name.split(".")[0]+"_mask.png"
            # [ORIGINAL] else:
            # [ORIGINAL]     mask_file_name = file_name.split(".")[0] + ".png"
            # [CONTROLLABLE] the 'mvtec' in img_path heuristic broke for FLUX_visa3/
            # FLUX_mvtec3d2 paths (they don't contain the substring "mvtec"), even though
            # their ground_truth masks are ALSO named "<idx>_mask.png" (confirmed for
            # FLUX_mvtec7, FLUX_visa3, and FLUX_mvtec3d2 alike -- see
            # reference_mvtec3d_dataset_paths.md memory) -- crashed pcb1's
            # train-localization with a cv2.resize "empty ssize" error since it looked for
            # "007.png" instead of "007_mask.png". Every dataset here uses "_mask.png", so
            # just always use it.
            # [CONTROLLABLE] 2026-09-09: that "always _mask.png" fix only holds for the
            # FLUX_* (project-converted) trees -- once callers pass a genuine raw dataset
            # root instead (see stage30_RMP_sep/config.py's RAW_DATASET_REGISTRY, added so
            # evaluation runs against the real benchmark instead of the project's own
            # working copies), the convention is no longer uniform: verified the raw
            # "Drive/data/mvtec" (mvtec_ad) and "mvtec_loco_mvtec_format_1024_padded"
            # (mvtec_loco) trees still use "<idx>_mask.png", but the raw
            # "visa_mvtec_format_the_other_class" (visa) and "mvtec_ad_from_3d" (mvtec3d)
            # trees use the bare "<idx>.png" convention instead (no "_mask" suffix). Try
            # "_mask.png" first (still correct for mvtec_ad/mvtec_loco and every FLUX_*
            # tree), and fall back to the bare "<idx>.png" form only if that file doesn't
            # exist, instead of hardcoding either one.
            mask_file_name = file_name.split(".")[0] + "_mask.png"
            mask_path_candidate = os.path.join(mask_path, mask_file_name)
            if not os.path.isfile(mask_path_candidate):
                mask_file_name = file_name.split(".")[0] + ".png"
                mask_path_candidate = os.path.join(mask_path, mask_file_name)
            mask_path = mask_path_candidate
            image, mask = self.transform_image(img_path, mask_path)
            has_anomaly = np.array([1], dtype=np.float32)

        sample = {'image': image, 'has_anomaly': has_anomaly,'mask': mask, 'idx': idx}

        return sample

class MVTec_Anomaly_Detection(Dataset):
    def __init__(self, args,sample_name,length=5000,anomaly_id=None,recon=False):
        self.recon=recon
        self.good_path='%s/%s/train/good'%(args.mvtec_path,sample_name)
        _IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
        self.good_files=[os.path.join(self.good_path,i) for i in os.listdir(self.good_path)
                         if os.path.splitext(i)[1].lower() in _IMG_EXTS]
        self.root_dir = '%s/%s'%(args.generated_data_path,sample_name)
        self.anomaly_names=os.listdir(self.root_dir)
        if anomaly_id!=None:
            self.anomaly_names=self.anomaly_names[anomaly_id:anomaly_id+1]
            print('training subsets',self.anomaly_names)
        l=len(self.anomaly_names)
        self.anomaly_num = l
        self.img_paths=[]
        self.mask_paths=[]
        # [MODIFIED] configurable mask directory name (default: 'mask')
        mask_dir_name = getattr(args, 'mask_dir', 'mask')
        for idx,anomaly in enumerate(self.anomaly_names):
            img_path=[]
            mask_path=[]
            # [MODIFIED] support any image extension (.jpg or .png) by sorting actual files
            img_dir  = os.path.join(self.root_dir, anomaly, 'image')
            mask_dir = os.path.join(self.root_dir, anomaly, mask_dir_name)
            _EXTS = {'.jpg', '.jpeg', '.png'}
            img_files  = sorted([f for f in os.listdir(img_dir)  if os.path.splitext(f)[1].lower() in _EXTS],
                                 key=lambda f: int(os.path.splitext(f)[0]) if os.path.splitext(f)[0].isdigit() else f)
            mask_files = sorted([f for f in os.listdir(mask_dir) if os.path.splitext(f)[1].lower() in _EXTS],
                                 key=lambda f: int(os.path.splitext(f)[0]) if os.path.splitext(f)[0].isdigit() else f)
            # [원본] for i in range(min(len(mask_files), 500)):
            # [DefectFill] 종류별 사용 장수를 --max_per_class로 지정 (기본 1000, 원본은 500)
            max_per_class = getattr(args, 'max_per_class', 500)
            for i in range(min(len(mask_files), len(img_files), max_per_class)):
                img_path.append(os.path.join(img_dir,  img_files[i]))
                mask_path.append(os.path.join(mask_dir, mask_files[i]))
            # [DefectFill-real] 생성 이미지에 실제 학습 결함 이미지를 합침 (--add_real_train)
            if getattr(args, 'add_real_train', False):
                for rp, rm in real_train_pairs(args.mvtec_path, sample_name, anomaly):
                    img_path.append(rp)
                    mask_path.append(rm)
            self.img_paths.append(img_path.copy())
            self.mask_paths.append(mask_path.copy())
        for i in range(l):
            print(len(self.img_paths[i]),len(self.mask_paths[i]))
        self.loader=transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize([256,256])
        ])
        self.augment = getattr(args, 'augment', 'none')
        # [DefectFill] epoch 길이(length=500)가 고정이라 원본의 idx % len 방식은 0~length-1번 이미지만 사용함.
        #   'random': 결함 이미지 인덱스를 클래스 내에서 균등 랜덤 선택 (전체 이미지 사용, epoch 길이/학습량은 원본과 동일)
        #   'idx'   : 원본 동작
        self.gen_index = getattr(args, 'gen_index', 'idx')
        self.length=length
        if self.length is None:
            self.length=len(self.good_files)
    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if random.random()>0.5:
            image=self.loader(Image.open(self.good_files[idx%len(self.good_files)]).convert('RGB'))
            mask=torch.zeros((1,image.size(-2),image.size(-1)))
            image, _ = apply_augment(image, None, self.augment)
            has_anomaly = np.array([0], dtype=np.float32)
            sample = {'image': image, 'has_anomaly': has_anomaly, 'mask': mask, 'anomay_id': -1}
            if self.recon:
                sample['source']=image
        else:
            anomaly_id=random.randint(0,self.anomaly_num-1)
            # [원본] img_path=self.img_paths[anomaly_id][idx% len(self.mask_paths[anomaly_id])]
            # [원본] mask_path = self.mask_paths[anomaly_id][idx % len(self.mask_paths[anomaly_id])]
            if self.gen_index == 'random':
                gen_idx = random.randint(0, len(self.mask_paths[anomaly_id]) - 1)
            else:
                gen_idx = idx % len(self.mask_paths[anomaly_id])
            img_path=self.img_paths[anomaly_id][gen_idx]
            image = self.loader(Image.open(img_path).convert('RGB'))
            mask_path = self.mask_paths[anomaly_id][gen_idx]
            mask = self.loader(Image.open(mask_path).convert('L'))
            mask=(mask>0.5).float()
            image, mask = apply_augment(image, mask, self.augment)
            mask = (mask > 0.5).float()   # re-binarize after rotation interpolation
            if mask.sum()==0:
                has_anomaly = np.array([0], dtype=np.float32)
                anomaly_id=-1
            else:
                has_anomaly = np.array([1], dtype=np.float32)
            sample = {'image': image, 'has_anomaly': has_anomaly, 'mask': mask, 'anomay_id': anomaly_id}
            if self.recon:
                img_path = self.img_paths[anomaly_id][gen_idx]  # [원본] [idx % len(self.mask_paths[anomaly_id])]
                img_path=img_path.replace('image','recon')
                ori_image = self.loader(Image.open(img_path).convert('RGB'))
                sample['source']=ori_image
        return sample

class MVTec_classification_train(Dataset):
    def __init__(self, args,sample_name):
        self.root_dir = '%s/%s'%(args.generated_data_path,sample_name)
        self.root_dir = '%s/%s'%(args.generated_data_path,sample_name)
        self.anomaly_names=os.listdir(self.root_dir)
        self.img_paths=[]
        self.labels=[]
        _EXTS = {'.jpg', '.jpeg', '.png'}
        for idx,anomaly in enumerate(self.anomaly_names):
            img_dir  = os.path.join(self.root_dir, anomaly, 'image')
            mask_dir = os.path.join(self.root_dir, anomaly, 'mask')
            img_files = sorted(
                [f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in _EXTS],
                key=lambda f: int(os.path.splitext(f)[0]) if os.path.splitext(f)[0].isdigit() else f
            )
            # [원본] n = min(len(os.listdir(mask_dir)), 500, len(img_files))
            n = min(len(os.listdir(mask_dir)), getattr(args, 'max_per_class', 500), len(img_files))  # [DefectFill]
            for i in range(n):
                self.img_paths.append(os.path.join(img_dir, img_files[i]))
                self.labels.append(idx)
            # [DefectFill-real] 실제 학습 결함 이미지 추가 (--add_real_train)
            if getattr(args, 'add_real_train', False):
                for rp, _ in real_train_pairs(args.mvtec_path, sample_name, anomaly):
                    self.img_paths.append(rp)
                    self.labels.append(idx)
        self.loader=transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize([256,256])
        ])
        self.augment = getattr(args, 'augment', 'none')
        self.length=len(self.img_paths)
    def __len__(self):
        return self.length*5
    def class_num(self):
        return len(self.anomaly_names)
    def return_anomaly_names(self):
        return self.anomaly_names
    def __getitem__(self, idx):
        image=self.loader(Image.open(self.img_paths[idx%len(self.img_paths)]).convert('RGB'))
        image, _ = apply_augment(image, None, self.augment)
        label=self.labels[idx%len(self.img_paths)]
        return image,label

class MVTec_classification_test(Dataset):
    def __init__(self, args,sample_name,anomaly_names):
        root_dir = '%s/%s/test'%(args.mvtec_path,sample_name)
        self.anomaly_names=anomaly_names
        self.img_paths=[]
        self.labels=[]
        _EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
        for idx, anomaly_name in enumerate(self.anomaly_names):
            img_path=os.path.join(root_dir,anomaly_name)
            img_files = [f for f in os.listdir(img_path) if os.path.splitext(f)[1].lower() in _EXTS]
            img_files.sort(key=lambda x: int(os.path.splitext(x)[0]))
            l = len(img_files) // 3
            self.img_paths += [os.path.join(img_path, file_name) for file_name in img_files[l:]]
            self.labels+=[idx for file_name in img_files[l:]]
        self.loader=transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize([256,256])
        ])
        self.length=len(self.img_paths)
    def __len__(self):
        return self.length
    def class_num(self):
        return len(self.anomaly_names)
    def __getitem__(self, idx):
        image=self.loader(Image.open(self.img_paths[idx%len(self.img_paths)]).convert('RGB'))
        label=self.labels[idx%len(self.img_paths)]
        return image,label