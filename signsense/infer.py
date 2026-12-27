"""CLI for images, video and webcams; JSONL contains separate model confidences."""
import argparse
import json
import time
from pathlib import Path
import cv2
from .common import load_config,write_json
from .pipeline import Pipeline
from .media import LatestCamera,video_writer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,help="Image/video path or camera:0")
    p.add_argument("--config"); p.add_argument("--output",default="outputs/inference")
    p.add_argument("--max-frames",type=int,default=0); p.add_argument("--display",action="store_true")
    args=p.parse_args()
    pipeline=Pipeline(load_config(args.config))
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    source=args.source; camera=source.startswith("camera:")
    image=None if camera else cv2.imread(source)
    if image is not None:
        # Warm-up does not affect tracking or reported timed call.
        pipeline.process(image,track=False)
        start=time.perf_counter(); rendered,obs,stats=pipeline.process(image,track=False)
        if not cv2.imwrite(str(out/"annotated.jpg"),rendered): raise RuntimeError("Image export failed")
        stats["infer_render_export_ms"]=(time.perf_counter()-start)*1000
        write_json(out/"image.json",{"source":source,"detections":obs,"timing":stats})
        print(json.dumps(stats)); return
    cap=LatestCamera(int(source.split(":")[1])) if camera else cv2.VideoCapture(source)
    writer=None; sequence=-1; count=0; timings=[]
    try:
        if not camera and not cap.isOpened(): raise RuntimeError(f"Unreadable media: {source}")
        fps=25. if camera else cap.get(cv2.CAP_PROP_FPS)
        with (out/"predictions.jsonl").open("w",encoding="utf-8") as log:
            while True:
                start=time.perf_counter()
                if camera:
                    frame,sequence=cap.read(sequence)
                    if frame is None: break
                else:
                    ok,frame=cap.read()
                    if not ok: break
                if count==0: pipeline.process(frame,track=False)
                rendered,obs,stats=pipeline.process(frame,track=camera or count>0)
                if writer is None and not camera:
                    writer=video_writer(out/"annotated.mp4",fps,rendered.shape[1],rendered.shape[0])
                if writer is not None: writer.write(rendered)
                stats["end_to_end_ms"]=(time.perf_counter()-start)*1000
                if count>0: timings.append(stats["end_to_end_ms"])
                log.write(json.dumps({"frame":count,"detections":obs,"timing":stats})+"\n")
                count+=1
                if args.display:
                    cv2.imshow("SignSense - Q to stop",rendered)
                    if cv2.waitKey(1)&255==ord("q"): break
                if args.max_frames and count>=args.max_frames: break
        if not count: raise RuntimeError("No readable frames")
        import numpy as np
        report={"frames":count,"source_fps":fps,"timed_frames_after_warmup":len(timings),
                "mean_latency_ms":float(np.mean(timings)) if timings else None,
                "p95_latency_ms":float(np.percentile(timings,95)) if timings else None,
                "processed_fps":1000/float(np.mean(timings)) if timings else None,
                "timing_scope":"Decode/capture + inference + rendering + video write; excludes GUI display and JSON serialization. First frame excluded.",
                "video_timing":"Recorded input frames retained at original FPS (25 FPS fallback for invalid metadata). Webcam logs only; no misleading fixed-FPS webcam export."}
        write_json(out/"benchmark.json",report); print(json.dumps(report,indent=2))
    finally:
        cap.release()
        if writer is not None: writer.release()
        cv2.destroyAllWindows()


if __name__=="__main__": main()
