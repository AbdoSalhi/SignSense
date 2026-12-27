$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$pythonExe = Join-Path (Get-Location) '.venv\Scripts\python.exe'
foreach ($action in @('download','prepare')) {
    & $pythonExe -m signsense.data $action
    if ($LASTEXITCODE -ne 0) { throw "Dataset step failed: $action" }
}
foreach ($model in @('classifier','detector')) {
    & $pythonExe -m signsense.train $model
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $model" }
}
foreach ($target in @('classifier','detector','pipeline')) {
    & $pythonExe -m signsense.evaluate $target
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $target" }
}
