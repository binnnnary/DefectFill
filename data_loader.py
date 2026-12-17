import os
import cv2
import numpy as np
import albumentations as A
from torch.utils.data import Dataset, DataLoader
from albumentations.pytorch import ToTensorV2


IMAGE_EXTS = ('.png', '.jpg', '.jpeg')

# MVTec AD 원본 폴더 구조
#   <root>/<obj>/train/good/NNN.png                    정상 이미지 (생성 입력)
#   <root>/<obj>/test/<type>/NNN.png                   결함 이미지 ('good' 제외)
#   <root>/<obj>/ground_truth/<type>/NNN_mask.png      결함 마스크


def list_images(directory):
    """이미지 파일명을 정렬해서 반환 (Thumbs.db, readme.txt 등 이미지가 아닌 파일과 숨김 파일 제외)"""
    if not os.path.isdir(directory):
        return []
    return sorted(f for f in os.listdir(directory)
                  if f.lower().endswith(IMAGE_EXTS) and not f.startswith('.'))


def get_good_dir(root_dir, object_class):
    return os.path.join(root_dir, object_class, "train", "good")


def get_defect_dirs(root_dir, object_class, defect_type):
    """(결함 이미지 폴더, 마스크 폴더)"""
    return (os.path.join(root_dir, object_class, "test", defect_type),
            os.path.join(root_dir, object_class, "ground_truth", defect_type))


def list_defect_types(root_dir, object_class):
    """test/ 아래 결함 종류 목록 ('good' 제외)"""
    test_dir = os.path.join(root_dir, object_class, "test")
    if not os.path.isdir(test_dir):
        return []
    return sorted(d for d in os.listdir(test_dir)
                  if d != "good" and os.path.isdir(os.path.join(test_dir, d)))


def split_defect_files(img_files):
    """
    [논문 반영] Sec. 4 Dataset: 결함 image-mask 쌍의 1/3로 학습하고,
    나머지 2/3의 마스크는 정상 이미지에 적용해 생성(평가)에 사용.

    파일명순 정렬 후 앞 N//3장을 학습, 나머지를 held-out으로 사용 (shuffle 없음, 내림).
    AnomalyDiffusion 평가 코드의 split(test에서 앞 len//3 제외)과 같고,
    기존 FLUX_mvtec7 학습 데이터와도 파일 단위로 일치함.

    Returns:
        (train_files, heldout_files)
    """
    files = sorted(img_files)
    n_train = len(files) // 3
    return files[:n_train], files[n_train:]


def find_mask_path(mask_dir, img_file):
    """결함 이미지 파일명에 대응하는 마스크 경로 반환 (`<base>_mask.png` 우선, 없으면 base 포함 파일)"""
    base_name = os.path.splitext(img_file)[0]
    mask_path = os.path.join(mask_dir, f"{base_name}_mask.png")
    if os.path.exists(mask_path):
        return mask_path
    possible_masks = sorted([f for f in os.listdir(mask_dir) if base_name in f])
    return os.path.join(mask_dir, possible_masks[0]) if possible_masks else None


class MVTecDefectDataset(Dataset):
    def __init__(self, root_dir, object_class, transform=None, defect_type=None, target_size=512):
        """
        MVTec AD 원본에서 학습용 결함 image-mask 쌍(각 결함 종류의 앞 1/3)을 로드합니다.

        Args:
            root_dir (str): MVTec AD 루트 (<root>/<obj>/test/<type> 구조)
            object_class (str): Object class (e.g., 'bottle', 'cable', etc.)
            transform: Optional transform to be applied
            defect_type (str): 특정 결함 종류만 로드 (e.g., 'broken_large'). None이면 전체
            target_size (int): 모든 이미지를 이 크기로 resize한 뒤 augmentation
        """
        self.root_dir = os.path.normpath(root_dir)
        self.object_class = object_class
        self.transform = transform
        self.target_size = target_size

        print(f"Initializing Dataset: root_dir={self.root_dir}, object_class={object_class}")

        all_defect_types = list_defect_types(self.root_dir, object_class)
        if not all_defect_types:
            raise FileNotFoundError(
                f"결함 종류를 찾을 수 없습니다: {os.path.join(self.root_dir, object_class, 'test')} "
                f"(MVTec AD 원본 구조인지 확인하세요)")
        if defect_type is None:
            self.defect_types = all_defect_types
        elif defect_type in all_defect_types:
            self.defect_types = [defect_type]
        else:
            raise ValueError(f"결함 종류 '{defect_type}'가 없습니다. 사용 가능: {all_defect_types}")
        print(f"Defect types: {self.defect_types}")

        self.images = []
        self.masks = []
        for dtype_name in self.defect_types:
            img_dir, mask_dir = get_defect_dirs(self.root_dir, object_class, dtype_name)
            img_files = list_images(img_dir)
            train_files, heldout_files = split_defect_files(img_files)
            print(f"  {dtype_name}: {len(img_files)}장 → 학습 {len(train_files)} / held-out {len(heldout_files)} (생성용 마스크)")

            for img_file in train_files:
                mask_path = find_mask_path(mask_dir, img_file) if os.path.isdir(mask_dir) else None
                if mask_path is None:
                    print(f"  Warning: No mask found for {dtype_name}/{img_file}, skipping")
                    continue
                self.images.append(os.path.join(img_dir, img_file))
                self.masks.append(mask_path)

        print(f"Total loaded: {len(self.images)} train image-mask pairs")
        if len(self.images) == 0:
            raise RuntimeError("학습할 결함 image-mask 쌍이 없습니다 (결함 이미지가 3장 미만이면 1/3 split 결과가 0장).")

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = self.masks[idx]
        
        # Load image (OpenCV loads BGR, convert to RGB)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load ground truth mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = mask.astype(np.float32) / 255.0  # Normalize to [0, 1]
        
        h, w = image.shape[:2]
        target_size = self.target_size

        # [논문 반영] 모든 이미지를 target_size로 resize (이후 x[1.0, 1.125] scale + 원래 크기로 crop)
        if (h, w) != (target_size, target_size):
            interp = cv2.INTER_AREA if (h > target_size or w > target_size) else cv2.INTER_CUBIC
            image = cv2.resize(image, (target_size, target_size), interpolation=interp)
            mask = cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)

        # Apply Albumentations transformations
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        return {
            'image': image,
            'mask': mask,
            'object_class': self.object_class
        }

def get_data_loaders(root_dir, object_class, batch_size=4, defect_type=None, num_workers=4):
    """Creates the training DataLoader with preprocessing pipeline (MVTec AD 원본, 결함 쌍의 앞 1/3)"""
    # Training pipeline: Includes random scaling for better generalization
    train_transform = A.Compose([
        A.RandomScale(scale_limit=(0.0, 0.125), p=1.0),  # Random scale between 1.0 and 1.125
        A.RandomCrop(height=512, width=512),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2()
    ])
    
    train_dataset = MVTecDefectDataset(
        root_dir=root_dir,
        object_class=object_class,
        transform=train_transform,
        defect_type=defect_type
    )

    # 결함 이미지 수가 batch_size보다 적으면(예: wood/color 2장) 복원 추출로 batch를 채움
    train_sampler = None
    if 0 < len(train_dataset) < batch_size:
        from torch.utils.data import RandomSampler
        train_sampler = RandomSampler(train_dataset, replacement=True, num_samples=batch_size)
        print(f"[DataLoader] 학습 이미지 {len(train_dataset)}장 < batch {batch_size} → 복원 추출로 batch 채움")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader
