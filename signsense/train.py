"""Reproducible transfer learning for classifier and single-class detector."""
import argparse
import csv
import hashlib
import time
from pathlib import Path
from .common import read_json, write_json, descriptions


def train_classifier(args):
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    from .model import build_classifier, transform, seed_all, device_for, PREPROCESS
    seed_all(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    root=Path(args.data).resolve()
    manifest_path=root/"processed/gtsrb.json"
    manifest=read_json(manifest_path)
    device=device_for(args.device)

    class Images(Dataset):
        def __init__(self, rows, training):
            self.rows,self.tf=rows,transform(training=training)
        def __len__(self): return len(self.rows)
        def __getitem__(self, i):
            r=self.rows[i]
            with Image.open(root/r["path"]) as image:
                return self.tf(image.convert("RGB")),r["label"]

    # workers=0 is Windows safe even for local Dataset classes, and avoids excess disk readers.
    generator=torch.Generator().manual_seed(args.seed)
    loaders={p:DataLoader(Images(manifest[p],p=="train"),batch_size=args.batch,
                         shuffle=p=="train",num_workers=0,pin_memory=device.type=="cuda",generator=generator) for p in ("train","val")}
    torch.hub.set_dir(str(Path(args.output).resolve()/"pretrained/torch"))
    model=build_classifier(pretrained=not args.resume).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    start,best,history=0,-1.,[]
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    manifest_hash=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if args.resume:
        ckpt=torch.load(args.resume,map_location="cpu",weights_only=True)
        if ckpt["manifest_sha256"] != manifest_hash:
            raise ValueError("Resume manifest differs from checkpoint")
        model.load_state_dict(ckpt["state_dict"]); optimizer.load_state_dict(ckpt["optimizer"])
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v): state[k]=v.to(device)
        start,best,history=ckpt["epoch"]+1,ckpt["best_val_accuracy"],ckpt["history"]
        torch.set_rng_state(ckpt["torch_rng"])
        generator.set_state(ckpt["loader_rng"])
        if torch.cuda.is_available() and ckpt.get("cuda_rng"):
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    loss_fn=torch.nn.CrossEntropyLoss()
    print(f"Classifier on {device}: {len(manifest['train'])} train, {len(manifest['val'])} validation",flush=True)
    for epoch in range(start,args.epochs):
        row={"epoch":epoch+1}; began=time.perf_counter()
        for part,loader in loaders.items():
            model.train(part=="train")
            total,correct,loss_sum=0,0,0.
            with torch.set_grad_enabled(part=="train"):
                for images,labels in loader:
                    images,labels=images.to(device),labels.to(device)
                    if part=="train": optimizer.zero_grad(set_to_none=True)
                    logits=model(images); loss=loss_fn(logits,labels)
                    if part=="train":
                        loss.backward(); optimizer.step()
                    total+=len(labels); correct+=(logits.argmax(1)==labels).sum().item()
                    loss_sum+=loss.item()*len(labels)
            row[part+"_loss"]=loss_sum/total; row[part+"_accuracy"]=correct/total
        row["seconds"]=time.perf_counter()-began
        history.append(row)
        improved=row["val_accuracy"]>best
        best=max(best,row["val_accuracy"])
        ckpt={"architecture":"mobilenet_v3_small","state_dict":model.state_dict(),"optimizer":optimizer.state_dict(),
              "epoch":epoch,"best_val_accuracy":best,"history":history,"class_ids":list(range(43)),"class_mapping":descriptions(),
              "preprocess":PREPROCESS,"args":vars(args),"manifest_sha256":manifest_hash,
              "torch_rng":torch.get_rng_state(),"loader_rng":generator.get_state(),
              "cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
              "transfer_source":"torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1","torch_version":str(torch.__version__)}
        torch.save(ckpt,out/"classifier_last.pt")
        if improved: torch.save(ckpt,out/"classifier.pt")
        write_json(out/"classifier_training.json", {k:v for k,v in ckpt.items() if k not in ("state_dict","optimizer","torch_rng","loader_rng","cuda_rng")})
        print(row,flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for p in ("train","val"):
        axes[0].plot([r["epoch"] for r in history],[r[p+"_loss"] for r in history],label=p)
        axes[1].plot([r["epoch"] for r in history],[r[p+"_accuracy"] for r in history],label=p)
    axes[0].set_title("Cross entropy"); axes[1].set_title("Accuracy")
    for ax in axes: ax.legend(); ax.set_xlabel("Epoch")
    fig.tight_layout(); fig.savefig(out/"classifier_curves.png"); plt.close(fig)


def train_detector(args):
    from ultralytics import YOLO
    import yaml
    from .model import device_for,seed_all,yolo_device
    seed_all(args.seed)
    root=Path(args.data).resolve()/"processed/gtsdb"
    cfg=yaml.safe_load((root/"dataset.yaml").read_text())
    cfg["path"]=str(root)
    runtime=root/"dataset_runtime.yaml"
    runtime.write_text(yaml.safe_dump(cfg),encoding="utf-8")
    pretrained=Path(args.output)/"pretrained/yolo11n.pt"
    pretrained.parent.mkdir(parents=True,exist_ok=True)
    model=YOLO(args.resume or str(pretrained))
    model.train(data=str(runtime),epochs=args.epochs,imgsz=args.size,batch=args.batch,
                device=yolo_device(device_for(args.device)),seed=args.seed,deterministic=True,workers=0,
                project="runs/detect",name="signsense",exist_ok=True,patience=15,
                fliplr=0.,flipud=0.,degrees=8.,perspective=.0001,hsv_h=.01,hsv_s=.2,hsv_v=.2,
                resume=bool(args.resume),plots=True)
    import shutil
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    source=Path(model.trainer.best)
    if not source.exists(): raise RuntimeError("Training did not produce best.pt")
    shutil.copy2(source,out/"detector.pt")
    write_json(out/"detector_training.json",{"args":vars(args),"source":"Ultralytics YOLO11n COCO pretrained, fine-tuned single class on GTSDB development split", "checkpoint":str(source), "data_manifest_sha256":hashlib.sha256((root/"ground_truth.json").read_bytes()).hexdigest(),"split":read_json(root/"integrity.json"),"license":"AGPL-3.0; dataset rights separate"})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=["classifier","detector"])
    p.add_argument("--data",default="data"); p.add_argument("--output",default="models")
    p.add_argument("--epochs",type=int); p.add_argument("--batch",type=int)
    p.add_argument("--lr",type=float,default=.001); p.add_argument("--size",type=int,default=640)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--device",default="auto")
    p.add_argument("--resume")
    args=p.parse_args()
    args.epochs=args.epochs or (15 if args.model=="classifier" else 60)
    args.batch=args.batch or (128 if args.model=="classifier" else 8)
    if args.epochs<1 or args.batch<1: p.error("epochs and batch must be positive")
    (train_classifier if args.model=="classifier" else train_detector)(args)


if __name__=="__main__": main()
