$ErrorActionPreference = "Stop"

Write-Host "=== Setting up Hybrid Inference Environment (Python 3.13) ===" -ForegroundColor Cyan

# 1. Resolve root directory
$rootDir = $PSScriptRoot
if (-not $rootDir) {
    $rootDir = (Get-Location).Path
}

# 2. Check for Python 3.13 availability
$pyCmd = $null

$pyLauncher = Get-Command "py.exe" -ErrorAction SilentlyContinue
if ($pyLauncher) {
    $ver = & py -3.13 --version 2>&1
    if ($LASTEXITCODE -eq 0 -and $ver -match "3\.13") {
        $pyCmd = "py -3.13"
        Write-Host "[OK] Detected $ver via Python Launcher" -ForegroundColor Green
    }
}

if (-not $pyCmd) {
    $pySys = Get-Command "python.exe" -ErrorAction SilentlyContinue
    if ($pySys) {
        $ver = & python --version 2>&1
        if ($LASTEXITCODE -eq 0 -and $ver -match "3\.13") {
            $pyCmd = "python"
            Write-Host "[OK] Detected system $ver" -ForegroundColor Green
        }
    }
}

if (-not $pyCmd) {
    Write-Host "[ERROR] Python 3.13 was not found in PATH or via 'py -3.13'." -ForegroundColor Red
    Write-Host "Please install Python 3.13 (64-bit) and ensure it is registered in PATH." -ForegroundColor Red
    exit 1
}

# 3. Create required directory tree
$folders = @("models", "configs", "core", "web\static", "web\templates")
foreach ($folder in $folders) {
    $fullPath = Join-Path $rootDir $folder
    if (-not (Test-Path $fullPath)) {
        New-Item -ItemType Directory -Path $fullPath -Force | Out-Null
        Write-Host "[DIR] Created: $folder" -ForegroundColor Yellow
    }
}

# 4. Initialize virtual environment (.venv)
$venvDir = Join-Path $rootDir ".venv"
if (-not (Test-Path $venvDir)) {
    Write-Host "[VENV] Creating virtual environment (.venv)..." -ForegroundColor Cyan
    if ($pyCmd -eq "py -3.13") {
        & py -3.13 -m venv $venvDir
    } else {
        & python -m venv $venvDir
    }
} else {
    Write-Host "[VENV] Virtual environment already exists." -ForegroundColor Green
}

$venvPython = Join-Path $venvDir "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[ERROR] Virtualenv python not found: $venvPython" -ForegroundColor Red
    exit 1
}

# 5. Upgrade pip and install production dependencies
Write-Host "[PIP] Upgrading pip, setuptools, wheel..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip setuptools wheel

$reqFile = Join-Path $rootDir "requirements.txt"
if (Test-Path $reqFile) {
    Write-Host "[PIP] Installing dependencies from requirements.txt..." -ForegroundColor Cyan
    & $venvPython -m pip install -r $reqFile
} else {
    Write-Host "[WARN] requirements.txt not found in $rootDir" -ForegroundColor Yellow
}

# 6. Generate template .env configuration if missing
$envFile = Join-Path $rootDir ".env"
if (-not (Test-Path $envFile)) {
    Write-Host "[CFG] Generating default .env file..." -ForegroundColor Cyan
    $envLines = @(
        "APP_HOST=127.0.0.1",
        "APP_PORT=8000",
        "LLAMA_SERVER_BIN=llama-server.exe",
        "LLAMA_HOST=127.0.0.1",
        "LLAMA_PORT=8080",
        "DEFAULT_CTX_SIZE=4096",
        "GPU_LAYERS=99",
        "GOOGLE_API_KEY=",
        "DEFAULT_GOOGLE_MODEL=gemini-3.5-flash-lite"
    )
    Set-Content -Path $envFile -Value $envLines -Encoding Ascii
    Write-Host "[CFG] Created .env with default NVIDIA device profile." -ForegroundColor Green
}

Write-Host ""
Write-Host "=== Setup completed successfully! ===" -ForegroundColor Green
Write-Host "Place your .gguf models into .\models\ and run:" -ForegroundColor White
Write-Host ".\.venv\Scripts\python.exe main.py" -ForegroundColor Yellow