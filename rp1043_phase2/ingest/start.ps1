# Start the local analysis app with the project Python environment.
param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$oldPath = $env:PYTHONPATH
Push-Location -LiteralPath $root
try {
    $deps = Join-Path $root ".local\classification"
    if (Test-Path -LiteralPath $deps) {
        $env:PYTHONPATH = $deps + [System.IO.Path]::PathSeparator + $oldPath
    }
    & $Python -B -m streamlit run ingest/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
    if ($LASTEXITCODE -ne 0) { throw "Streamlit could not start. Check the selected Python environment." }
}
finally {
    $env:PYTHONPATH = $oldPath
    Pop-Location
}
