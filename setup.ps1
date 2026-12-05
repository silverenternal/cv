# Windows PowerShell 5.1+ or PowerShell 7 and x64 Python 3.12.
[CmdletBinding()]
param(
    [ValidateSet('None', 'CPU', 'CUDA')] [string]$Inference = 'None',
    [string]$Python
)
$ErrorActionPreference = 'Stop'
function Invoke-Checked($Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE" }
}

$priorOpenCL = $env:OPENCV_OPENCL_RUNTIME
$priorUtf8 = $env:PYTHONUTF8
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYTHONUTF8 = '1'
    $env:OPENCV_OPENCL_RUNTIME = 'disabled'
    $bundled = Test-Path -LiteralPath 'windows-package.json' -PathType Leaf
    if ($bundled) {
        if ($Inference -eq 'CUDA') { throw 'This deployment package uses the CPU backend. Choose -Inference CPU.' }
        foreach ($path in @('stereo-calib/stereo_calib/__init__.py', 'stereo-calib/models/coco.names', 'LiteAnyStereo/core/models.py', 'LiteAnyStereo/download_checkpoint.py')) {
            if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
                throw "The deployment package is incomplete. Extract the ZIP again. Missing $path."
            }
        }
    }
    $venv = Join-Path $PSScriptRoot '.venv-windows/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $venv)) {
        $prefix = @()
        if (-not $Python) {
            if (Get-Command py -ErrorAction SilentlyContinue) {
                $Python = 'py'
                $prefix = @('-3.12')
            } else { $Python = 'python' }
        }
        Invoke-Checked $Python ($prefix + @('-c', 'import sys; assert sys.version_info[:2] == (3,12) and sys.maxsize > 2**32'))
        Invoke-Checked $Python ($prefix + @('-m', 'venv', '.venv-windows'))
    }
    Invoke-Checked $venv @('-c', 'import sys; assert sys.version_info[:2] == (3,12) and sys.maxsize > 2**32')

    if (-not $bundled) {
        # The deployment ZIP includes the prepared sources. A Git checkout prepares them here.
        $gitDir = Get-Item -LiteralPath (git --exec-path)
        if ($LASTEXITCODE -ne 0) { throw 'Install Git for Windows.' }
        while ($gitDir -and -not (Test-Path -LiteralPath (Join-Path $gitDir.FullName 'bin/bash.exe'))) {
            $gitDir = $gitDir.Parent
        }
        if (-not $gitDir) { throw 'Cannot locate bin/bash.exe in Git for Windows.' }
        $bash = Join-Path $gitDir.FullName 'bin/bash.exe'
        Invoke-Checked $bash @('prepare.sh', 'stereo-calib')
    }
    Invoke-Checked $venv @('-m', 'pip', 'install', '-r', 'requirements/calibration.txt')
    Invoke-Checked $venv @('-c', "import cv2; assert hasattr(cv2.aruco, 'calibrateCameraCharuco') and hasattr(cv2, 'ximgproc')")
    if ($Inference -ne 'None') {
        if (-not $bundled) { Invoke-Checked $bash @('prepare.sh', 'LiteAnyStereo') }
        $index = if ($Inference -eq 'CUDA') { 'cu128' } else { 'cpu' }
        Invoke-Checked $venv @('-m', 'pip', 'install', "torch==2.10.0+$index", "torchvision==0.25.0+$index", '--index-url', "https://download.pytorch.org/whl/$index")
        Invoke-Checked $venv @('-m', 'pip', 'install', 'timm==1.0.30', 'huggingface-hub')
        Invoke-Checked $venv @('LiteAnyStereo/download_checkpoint.py', '--files', 'LAS2_S.pth', '--dest_dir', 'LiteAnyStereo/checkpoints')
    }
    Write-Host 'Ready. To check the sample measurements, run .\run.ps1 measure'
} finally {
    $env:OPENCV_OPENCL_RUNTIME = $priorOpenCL
    $env:PYTHONUTF8 = $priorUtf8
    Pop-Location
}
