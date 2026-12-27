"""Report discovered hardware/dependencies without requiring model packages."""
import importlib.util
import json
import os
import platform
import shutil
import subprocess
from .common import load_config,write_json


def main():
    packages=["torch","torchvision","cv2","PIL","ultralytics","tkinter","sklearn","matplotlib"]
    result={"python":platform.python_version(),"os":platform.platform(),"cpu":os.environ.get("PROCESSOR_IDENTIFIER",platform.processor()),
            "logical_cpus":os.cpu_count(),"free_disk_gb":round(shutil.disk_usage('.').free/2**30,1),
            "packages":{p:importlib.util.find_spec(p) is not None for p in packages}}
    try:
        import psutil
        result["ram_gb"]=round(psutil.virtual_memory().total/2**30,1)
    except ImportError: pass
    try:
        import torch
        result["torch_version"]=str(torch.__version__); result["cuda_available"]=torch.cuda.is_available()
        if torch.cuda.is_available(): result["gpu"]=torch.cuda.get_device_name(0)
    except Exception as exc: result["torch_error"]=str(exc)
    try:
        result["nvidia_smi"]=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],capture_output=True,text=True,timeout=10).stdout.strip()
    except (OSError,subprocess.TimeoutExpired): pass
    from pathlib import Path
    cfg=load_config(); result["models"]={k:Path(cfg[k]).is_file() for k in ("detector","classifier")}
    print(json.dumps(result,indent=2)); write_json("docs/environment.json",result)
    if not all(result["packages"].values()): raise SystemExit(1)


if __name__=="__main__": main()
