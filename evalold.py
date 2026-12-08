
# evaluate.py
import argparse
from typing import Dict, Sequence, Tuple
import torch
from torch.utils.data import DataLoader

from dataset import TrafficDataset, collate_traffic_batch
from mainold import build_scrfd_traffic_model

def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))
    lt = torch.maximum(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1=((boxes1[:,2]-boxes1[:,0]).clamp(min=0)*(boxes1[:,3]-boxes1[:,1]).clamp(min=0))
    area2=((boxes2[:,2]-boxes2[:,0]).clamp(min=0)*(boxes2[:,3]-boxes2[:,1]).clamp(min=0))
    union=area1[:,None]+area2-inter
    return inter/union.clamp(min=1e-7)

def average_precision(recalls, precisions):
    if recalls.numel()==0:
        return 0.0
    recall_levels=torch.linspace(0,1,101)
    ap=recalls.new_zeros(())
    for r in recall_levels:
        m=recalls>=r
        if m.any():
            ap+=precisions[m].max()
    return float(ap/101)

def compute_class_ap(detections, gt_by_image:Dict[int,torch.Tensor], num_gt:int, iou_threshold:float):
    if num_gt==0: return float("nan")
    if not detections: return 0.0
    dets=sorted(detections,key=lambda x:x[1],reverse=True)
    matched={k:torch.zeros(len(v),dtype=torch.bool) for k,v in gt_by_image.items()}
    tp=torch.zeros(len(dets)); fp=torch.zeros(len(dets))
    for i,(img,score,box) in enumerate(dets):
        g=gt_by_image.get(img)
        if g is None or g.numel()==0:
            fp[i]=1; continue
        ious=box_iou(box[None,:],g).squeeze(0)
        biou,bidx=ious.max(0)
        if biou>=iou_threshold and not matched[img][bidx]:
            tp[i]=1; matched[img][bidx]=True
        else:
            fp[i]=1
    tp=tp.cumsum(0); fp=fp.cumsum(0)
    rec=tp/max(1,num_gt)
    prec=tp/(tp+fp).clamp(min=1e-7)
    return average_precision(rec,prec)

@torch.no_grad()
def evaluate_detector(model, loader, device, num_classes,
                      score_threshold=0.05,nms_threshold=0.45,max_detections=100):
    model.eval()
    ious=torch.linspace(0.5,0.95,10)
    det_by_cls=[[] for _ in range(num_classes)]
    gt_by_cls=[{} for _ in range(num_classes)]
    num_gt=[0]*num_classes
    image_idx=0
    for batch in loader:
        preds=model.predict(batch["images"].to(device),
                            score_threshold=score_threshold,
                            nms_threshold=nms_threshold,
                            max_detections=max_detections)
        for pred,gt_boxes,gt_labels in zip(preds,batch["boxes"],batch["labels"]):
            gt_boxes=gt_boxes.cpu(); gt_labels=gt_labels.cpu(); pred=pred.cpu()
            for c in range(num_classes):
                g=gt_boxes[gt_labels==c]
                if g.numel():
                    gt_by_cls[c][image_idx]=g
                    num_gt[c]+=g.shape[0]
            if pred.numel():
                pl=pred[:,5].long()
                for c in range(num_classes):
                    cp=pred[pl==c]
                    for r in cp:
                        det_by_cls[c].append((image_idx,float(r[4]),r[:4]))
            image_idx+=1
    maps=[]; map50=[]; per={}
    for c in range(num_classes):
        aps=[compute_class_ap(det_by_cls[c],gt_by_cls[c],num_gt[c],float(t)) for t in ious]
        valid=[a for a in aps if a==a]
        m=sum(valid)/len(valid) if valid else float("nan")
        per[c]={"ap":m,"ap50":aps[0],"num_gt":num_gt[c]}
        if m==m: maps.append(m)
        if aps[0]==aps[0]: map50.append(aps[0])
    return {"map":sum(maps)/len(maps) if maps else 0,
            "map50":sum(map50)/len(map50) if map50 else 0,
            "per_class_ap":per}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--weight",required=True)
    p.add_argument("--annotations",required=True)
    p.add_argument("--image-root",required=True)
    p.add_argument("--size",type=int,default=640)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--device",default="")
    args=p.parse_args()

    device=torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    ds=TrafficDataset(args.annotations,args.image_root,image_size=args.size,augment=False)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,collate_fn=collate_traffic_batch)

    model=build_scrfd_traffic_model().to(device)
    ckpt=torch.load(args.weight,map_location=device)
    if isinstance(ckpt,dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    m=evaluate_detector(model,loader,device,model.head.num_classes)
    print("="*60)
    print(f"mAP50-95 : {m['map']:.4f}")
    print(f"mAP50    : {m['map50']:.4f}")
    print("="*60)
    for c,v in m["per_class_ap"].items():
        ap="nan" if v["ap"]!=v["ap"] else f"{v['ap']:.4f}"
        ap50="nan" if v["ap50"]!=v["ap50"] else f"{v['ap50']:.4f}"
        print(f"Class {c}: AP={ap} AP50={ap50} GT={v['num_gt']}")

if __name__=="__main__":
    main()
