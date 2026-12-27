"""Source-only bundle for optional training on a free GPU runtime."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent.parent
out=root/'outputs/signsense-source.zip'
out.parent.mkdir(parents=True,exist_ok=True)
files=[root/p for p in ('README.md','requirements.txt','config.json','LICENSE','launch.bat','.gitignore','models/README.md')]
for directory in ('signsense','tests','scripts','docs','notebooks'):
    files.extend(p for p in (root/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(files):
        if path.exists(): archive.write(path,path.relative_to(root))
print(out)
