
import torch
from torch import optim
from unet_utils.tensorboard_visualizer import TensorboardVisualizer
from unet_utils.loss import FocalLoss, SSIM
import os
from unet_utils.data_loader import MVTec_Anomaly_Detection,MVTecDRAEMTestDataset_partial
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from unet_utils.model_unet import DiscriminativeSubNetwork
import os
from unet_utils.au_pro_util import calculate_au_pro
def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)
def test(args,obj_name, model_seg):
    mvtec_path = args.mvtec_path
    obj_ap_pixel_list = []
    obj_auroc_pixel_list = []
    obj_ap_image_list = []
    obj_auroc_image_list = []
    img_dim = 256
    model_seg.eval()
    # [MODIFIED] filter test classes to 'good' + args.test_defect if specified
    anomaly_filter = [args.test_defect] if getattr(args, 'test_defect', None) else None
    dataset = MVTecDRAEMTestDataset_partial(mvtec_path +'/'+ obj_name + "/test/", resize_shape=[img_dim, img_dim], anomaly_filter=anomaly_filter)
    dataloader = DataLoader(dataset, batch_size=1,
                            shuffle=False, num_workers=0)

    total_pixel_scores = np.zeros((img_dim * img_dim * len(dataset)))
    total_gt_pixel_scores = np.zeros((img_dim * img_dim * len(dataset)))
    mask_cnt = 0

    anomaly_score_gt = []
    anomaly_score_prediction = []

    gt_masks=[]
    predicted_masks=[]

    for i_batch, sample_batched in enumerate(dataloader):

        gray_batch = sample_batched["image"].cuda()
        gray_batch=gray_batch[:,[2,1,0],:,:]

        is_normal = sample_batched["has_anomaly"].detach().numpy()[0 ,0]
        anomaly_score_gt.append(is_normal)
        true_mask = sample_batched["mask"]
        true_mask_cv = true_mask.detach().numpy()[0, :, :, :].transpose((1, 2, 0))
        out_mask = model_seg(gray_batch)
        out_mask_sm = torch.softmax(out_mask, dim=1)

        out_mask_cv = out_mask_sm[0 ,1 ,: ,:].detach().cpu().numpy()
        out_mask_averaged = torch.nn.functional.avg_pool2d(out_mask_sm[: ,1: ,: ,:], 21, stride=1,
                                                           padding=21 // 2).cpu().detach().numpy()
        image_score = np.max(out_mask_averaged)
        anomaly_score_prediction.append(image_score)

        flat_true_mask = true_mask_cv.flatten()
        flat_out_mask = out_mask_cv.flatten()
        gt_masks.append(true_mask_cv.squeeze())
        predicted_masks.append(out_mask_cv.squeeze())

        total_pixel_scores[mask_cnt * img_dim * img_dim:(mask_cnt + 1) * img_dim * img_dim] = flat_out_mask
        total_gt_pixel_scores[mask_cnt * img_dim * img_dim:(mask_cnt + 1) * img_dim * img_dim] = flat_true_mask
        mask_cnt += 1

    anomaly_score_prediction = np.array(anomaly_score_prediction)
    anomaly_score_gt = np.array(anomaly_score_gt)
    auroc = roc_auc_score(anomaly_score_gt, anomaly_score_prediction)
    ap = average_precision_score(anomaly_score_gt, anomaly_score_prediction)

    total_gt_pixel_scores = total_gt_pixel_scores.astype(np.uint8)
    total_gt_pixel_scores = total_gt_pixel_scores[:img_dim * img_dim * mask_cnt]
    total_pixel_scores = total_pixel_scores[:img_dim * img_dim * mask_cnt]
    auroc_pixel = roc_auc_score(total_gt_pixel_scores, total_pixel_scores)
    ap_pixel = average_precision_score(total_gt_pixel_scores, total_pixel_scores)
    pro_pixel, _ = calculate_au_pro(gt_masks, predicted_masks)
    obj_ap_pixel_list.append(ap_pixel)
    obj_auroc_pixel_list.append(auroc_pixel)
    obj_auroc_image_list.append(auroc)
    obj_ap_image_list.append(ap)
    print(obj_name)
    print("AUC Image:  " +str(auroc))
    print("AP Image:  " +str(ap))
    print("AUC Pixel:  " +str(auroc_pixel))
    #print("AUC Pixel:  " +str(auroc_pixel))
    print("AP Pixel:  " +str(ap_pixel))
    print('PRO Pixel:' +str(pro_pixel))
    print("==============================")
    return float(auroc),float(auroc_pixel),float(ap_pixel),float(pro_pixel)


def train_on_device(obj_names, args):

    save_path = os.path.join(args.save_path, args.data_name + '_' + args.augment, 'bs_'+str(args.bs))
    # if not os.path.exists(argsave_path):
    #     os.makedirs(args.save_path)
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    if not os.path.exists(args.log_path):
        os.makedirs(args.log_path)

    for obj_name in obj_names:

        run_name = obj_name
        ckpt_file = os.path.join(save_path, run_name + ".pckl")
        
        if os.path.exists(ckpt_file):
            print(f"Model for {obj_name} already exists. Skipping training.")
            continue

        model_seg = DiscriminativeSubNetwork(in_channels=3, out_channels=2)
        model_seg.cuda()
        model_seg.apply(weights_init)

        optimizer = torch.optim.Adam([
                                      {"params": model_seg.parameters(), "lr": args.lr}])

        scheduler = optim.lr_scheduler.MultiStepLR(optimizer,[args.epochs*0.8,args.epochs*0.9],gamma=0.2, last_epoch=-1)

        loss_focal = FocalLoss()

        # [원본] dataset = MVTec_Anomaly_Detection(args,obj_name,length=500)
        # [DefectFill] epoch 길이를 --loc_length로 지정 (기본 1000 = 생성 이미지 장수, 원본 500). 샘플은 원본처럼 50% 정상 / 50% 결함
        dataset = MVTec_Anomaly_Detection(args,obj_name,length=args.loc_length)
        dataloader = DataLoader(dataset, batch_size=args.bs,
                                shuffle=True, num_workers=16)

        n_iter = 0
        last_sum=0
        for epoch in range(args.epochs):
            model_seg.train()
            print("Epoch: "+str(epoch))
            for i_batch, sample_batched in enumerate(dataloader):
                aug_gray_batch = sample_batched["image"].cuda()
                anomaly_mask = sample_batched["mask"].cuda()
                out_mask = model_seg(aug_gray_batch)
                out_mask_sm = torch.softmax(out_mask, dim=1)
                segment_loss = loss_focal(out_mask_sm, anomaly_mask)
                loss = segment_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                n_iter +=1
            scheduler.step()

            auroc,auroc_px,ap_px,pro_px=test(args,obj_name, model_seg)
            sum_metric=auroc+auroc_px+ap_px+pro_px
            if sum_metric>last_sum:
                # torch.save(model_seg.state_dict(), os.path.join(args.save_path, run_name + ".pckl"))
                torch.save(model_seg.state_dict(), os.path.join(save_path, run_name + ".pckl"))
                last_sum=sum_metric

if __name__=="__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--sample_name', type=str, default='all')
    parser.add_argument('--generated_data_path', action='store', type=str, required=True)
    parser.add_argument('--save_path', default='checkpoints/localization', type=str)
    parser.add_argument('--mvtec_path', action='store', type=str, required=True)
    parser.add_argument('--bs', action='store', type=int,default=8, required=False)
    parser.add_argument('--lr', action='store', type=float,default=0.0001, required=False)
    parser.add_argument('--epochs', action='store', type=int,default=200, required=False)
    parser.add_argument('--gpu_id', action='store', type=int, default=0, required=False)
    parser.add_argument('--log_path', action='store', type=str,default='./logs/ ', required=False)
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--test_separately', action='store_true',default=False)
    parser.add_argument('--reverse', action='store_true',default=False)
    parser.add_argument('--data_name',type=str, default='text_inversion')
    parser.add_argument('--mask_dir', type=str, default='mask',
                        help='Mask subdirectory name inside each defect class folder (default: mask)')
    parser.add_argument('--augment', type=str, default='none',
                        choices=['none', 'rotation', 'gaussian_noise', 'pixel_dropout', 'colorjitter'],
                        help='Training augmentation type (default: none)')
    # [MODIFIED] restrict test evaluation to 'good' + this defect class only
    parser.add_argument('--test_defect', type=str, default=None,
                        help='If set, evaluate only on good + this defect class (e.g. crack, manipulated_front)')

    parser.add_argument('--max_per_class', type=int, default=1000,
                        help='[DefectFill] 결함 종류별 학습에 사용할 생성 이미지 수 (원본 코드는 500 고정)')
    parser.add_argument('--gen_index', type=str, default='random', choices=['random', 'idx'],
                        help="[DefectFill] 결함 이미지 선택 방식. random: 클래스 내 랜덤 (전체 사용), idx: 원본(idx %% len)")

    parser.add_argument('--add_real_train', action='store_true', default=False,
                        help='[DefectFill-real] 생성 이미지에 실제 학습 결함 이미지(MVTec test 앞 1/3 + GT 마스크)를 합쳐 학습')
    parser.add_argument('--loc_length', type=int, default=1000,
                        help='[DefectFill] localization epoch당 샘플 수 (원본 코드는 500 고정)')
    args = parser.parse_args()

    obj_batch =  [
                    'bottle',
                    'capsule',
                     'carpet',
                     'leather',
                     'pill',
                     'transistor',
                     'tile',
                     'cable',
                     'zipper',
                     'toothbrush',
                     'metal_nut',
                     'hazelnut',
                     'screw',
                     'grid',
                     'wood'
                     ]
    if args.reverse:
        obj_batch=reversed(obj_batch)
    if args.sample_name!='all':
        obj_list=[args.sample_name]
        picked_classes = obj_list
    else:
        picked_classes = obj_batch

    with torch.cuda.device(args.gpu_id):
        train_on_device(picked_classes, args)
#python train-unet.py --data_path $path_to_the_generated_data  --save_path ./ --mvtec_path=$path_to_mvtec --sample_name=capsule



