"""Final evaluation only. Do not tune checkpoints or thresholds using these outputs."""
import argparse
import time
from collections import Counter
from pathlib import Path
from .common import load_config,read_json,write_json,descriptions,iou


def match_boxes(predictions,truth,threshold=.5):
    """Class-agnostic greedy descending IoU, one-to-one at IoU >= threshold."""
    candidates=sorted([(iou(p["box"],t[:4]),i,j) for i,p in enumerate(predictions) for j,t in enumerate(truth)],reverse=True)
    matched_p,matched_t,pairs=set(),set(),[]
    for overlap,i,j in candidates:
        if overlap>=threshold and i not in matched_p and j not in matched_t:
            matched_p.add(i); matched_t.add(j); pairs.append((i,j))
    return pairs,matched_p,matched_t


def classifier_eval(args):
    import torch
    import numpy as np
    from PIL import Image
    from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix,ConfusionMatrixDisplay
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .model import load_classifier,device_for
    cfg=load_config(args.config); device=device_for(cfg["device"])
    model,tf,metadata=load_classifier(cfg["classifier"],device)
    root=Path(args.data).resolve(); rows=read_json(root/"processed/gtsrb.json")["test"]
    y,pred=[],[]
    for start in range(0,len(rows),128):
        items=rows[start:start+128]; images=[]
        for r in items:
            with Image.open(root/r["path"]) as image: images.append(tf(image.convert("RGB")))
        with torch.inference_mode():
            values=model(torch.stack(images).to(device)).argmax(1).cpu().tolist()
        y.extend(r["label"] for r in items); pred.extend(values)
    names=[r["name_en"] for r in descriptions()]
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    result={"dataset":"official GTSRB test","samples":len(y),"accuracy":accuracy_score(y,pred),
            "macro_f1":f1_score(y,pred,average="macro",labels=list(range(43)),zero_division=0),
            "per_class":classification_report(y,pred,labels=list(range(43)),target_names=names,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(y,pred,labels=list(range(43))).tolist(),"class_names":names,
            "checkpoint_epoch":metadata["epoch"]+1,"note":"Argmax classifier accuracy on benchmark crops, without rejection thresholds"}
    write_json(output/"classifier_metrics.json",result)
    fig,ax=plt.subplots(figsize=(23,21))
    ConfusionMatrixDisplay(np.array(result["confusion_matrix"]),display_labels=names).plot(ax=ax,xticks_rotation=90,include_values=False,colorbar=False,cmap="Blues")
    ax.tick_params(labelsize=7); fig.tight_layout(); fig.savefig(output/"confusion_matrix.png",dpi=150); plt.close(fig)
    write_json(output/"classifier_failures.json",[{"path":r["path"],"true":a,"predicted":b} for r,a,b in zip(rows,y,pred) if a!=b])
    print(f"Classifier accuracy={result['accuracy']:.5f} macro F1={result['macro_f1']:.5f}")


def detector_eval(args):
    from ultralytics import YOLO
    import yaml
    from .model import device_for,yolo_device
    cfg=load_config(args.config)
    root=Path(args.data).resolve()/"processed/gtsdb"
    data=yaml.safe_load((root/"dataset.yaml").read_text()); data["path"]=str(root)
    runtime=root/"dataset_evaluation.yaml"; runtime.write_text(yaml.safe_dump(data),encoding="utf-8")
    model=YOLO(cfg["detector"])
    metrics=model.val(data=str(runtime),split="test",imgsz=cfg["detector_size"],device=yolo_device(device_for(cfg["device"])),
                      workers=0,project=str(Path(args.output).resolve()),name="detector",plots=True)
    write_json(Path(args.output)/"detector_metrics.json",{"dataset":"official GTSDB 600..899", "precision":float(metrics.box.mp),
               "recall":float(metrics.box.mr),"mAP50":float(metrics.box.map50),"mAP50_95":float(metrics.box.map),
               "note":"Ultralytics PR summary uses its validation operating point; this does not change the application thresholds."})


def pipeline_eval(args):
    import cv2
    import numpy as np
    from .pipeline import Pipeline
    cfg=load_config(args.config); model=Pipeline(cfg)
    root=Path(args.data).resolve()/"processed/gtsdb"
    gt=read_json(root/"ground_truth.json")
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    images=sorted((root/"images/test").glob("*.png"))
    if len(images)!=300: raise ValueError("Expected 300 official GTSDB test scenes")
    warmup=cv2.imread(str(images[0]))
    for _ in range(3): model.process(warmup,track=False)
    totals=Counter(); sizes={k:Counter() for k in ("small","medium","large")}
    failures=[]; timings=[]
    for path in images:
        began=time.perf_counter(); image=cv2.imread(str(path))
        if image is None: raise ValueError(f"Unreadable {path}")
        rendered,obs,stats=model.process(image,track=False)
        timings.append((time.perf_counter()-began)*1000)
        # Convert inclusive source pixel indices to edge coordinates before IoU.
        truth=[(x1,y1,x2+1,y2+1,cls) for x1,y1,x2,y2,cls in gt.get(path.stem+".ppm",[])]
        pairs,used_p,used_t=match_boxes(obs,truth,args.iou)
        totals["ground_truth"]+=len(truth); totals["predictions"]+=len(obs); totals["localized"]+=len(pairs)
        by_truth={j:i for i,j in pairs}
        correct=0
        for j,t in enumerate(truth):
            area=(t[2]-t[0])*(t[3]-t[1]); group="small" if area<32**2 else "medium" if area<96**2 else "large"
            sizes[group]["ground_truth"]+=1
            if j in by_truth:
                sizes[group]["localized"]+=1
                if obs[by_truth[j]]["class_id"]==t[4]:
                    correct+=1; sizes[group]["correct_class_and_localization"]+=1
        totals["correct_class_and_localization"]+=correct
        missed=len(truth)-len(used_t); false=len(obs)-len(used_p)
        wrong=sum(obs[i]["accepted"] and obs[i]["class_id"]!=truth[j][4] for i,j in pairs)
        rejected=sum(not obs[i]["accepted"] for i,j in pairs)
        totals["missed"]+=missed; totals["false_detections"]+=false
        totals["wrong_class"]+=wrong; totals["uncertain_localized"]+=rejected
        if missed or false or wrong or rejected:
            failures.append({"image":path.name,"missed":missed,"false_detections":false,"wrong_class":wrong,"uncertain":rejected,"predictions":obs,"ground_truth":truth})
            if len(failures)<=12:
                cv2.imwrite(str(output/f"failure_{path.stem}.jpg"),rendered)
    correct=totals["correct_class_and_localization"]
    report={"counts":dict(totals),"iou_threshold":args.iou,"matching":"Class-agnostic descending IoU greedy one-to-one; uncertain is incorrect; classification error counts as FP and FN for joint precision/recall",
            "joint_precision":correct/totals["predictions"] if totals["predictions"] else 0.,
            "joint_recall":correct/totals["ground_truth"] if totals["ground_truth"] else 0.,
            "size_bins":{k:dict(v) for k,v in sizes.items()},"size_rule":"GT area small <32², medium <96², large >=96² pixels",
            "mean_latency_ms":float(np.mean(timings)),"p95_latency_ms":float(np.percentile(timings,95)),"processed_fps":1000/float(np.mean(timings)),
            "timing_scope":"Warmed up; image decode + inference + crop classification + descriptions + annotation; excludes disk export, GUI and camera waiting",
            "config":cfg,"hardware":hardware_info(),"limitations":"Benchmark scenes only; no independent Moroccan/international coverage claim. No test-based threshold tuning."}
    write_json(output/"pipeline_metrics.json",report); write_json(output/"pipeline_failures.json",failures)
    print(report)


def hardware_info():
    import platform
    import torch
    return {"os":platform.platform(),"processor":platform.processor(),"torch":str(torch.__version__),
            "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"cuda":torch.version.cuda}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",choices=["classifier","detector","pipeline"])
    p.add_argument("--config"); p.add_argument("--data",default="data"); p.add_argument("--output",default="outputs/evaluation")
    p.add_argument("--iou",type=float,default=.5)
    args=p.parse_args()
    if not 0<args.iou<=1: p.error("IoU must be in (0,1]")
    {"classifier":classifier_eval,"detector":detector_eval,"pipeline":pipeline_eval}[args.target](args)


if __name__=="__main__": main()
