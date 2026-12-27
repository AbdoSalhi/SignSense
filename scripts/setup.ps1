param([ValidateSet('cuda','cpu')][string]$Compute = 'cuda')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment.' }
}
$pythonExe = Join-Path (Get-Location) '.venv\Scripts\python.exe'
# pip 25.2 supports resuming interrupted downloads within the current run.
# The CUDA wheel is several GB; allow longer pauses on slow connections.
& $pythonExe -m pip install --upgrade pip==25.2 --timeout 120 --retries 10
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed. Check your connection and run setup again.' }
$wheelIndex = if ($Compute -eq 'cuda') { 'https://download.pytorch.org/whl/cu128' } else { 'https://download.pytorch.org/whl/cpu' }
& $pythonExe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url $wheelIndex --timeout 120 --retries 10 --resume-retries 20
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed. For a ReadTimeout, use a stable connection and rerun setup. See the pip error above.' }
& $pythonExe -m pip install -r requirements.txt --timeout 120 --retries 10 --resume-retries 20
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& $pythonExe -m pip freeze | Set-Content -Encoding utf8 requirements-installed.txt
& $pythonExe -m signsense.doctor
if ($LASTEXITCODE -ne 0) { throw 'Environment verification failed.' }
