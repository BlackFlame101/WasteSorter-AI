$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    Write-Host 'Wait for the WasteSorter AI URL below, then open it in Chrome or Edge. Ctrl+C stops the server.'
    & .\.venv\Scripts\python.exe -m app.studio
} finally {
    Pop-Location
}
