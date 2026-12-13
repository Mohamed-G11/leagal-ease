# Windows wrapper around deploy.py:  .\deploy\deploy.ps1 deploy staging <sha>
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { $python = 'python' }
& $python (Join-Path $PSScriptRoot 'deploy.py') @args
exit $LASTEXITCODE
