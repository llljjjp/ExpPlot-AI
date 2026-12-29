$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) { $py = 'python' }
Write-Host 'ExpPlot-AI | http://127.0.0.1:7860 | Ctrl+C to stop'
& $py -c "from src.web_app import app; import uvicorn, webbrowser, threading; threading.Timer(2, webbrowser.open, args=['http://127.0.0.1:7860']).start(); uvicorn.run(app, host='127.0.0.1', port=7860)"
