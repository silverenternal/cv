[CmdletBinding()]
param(
    [Parameter(Mandatory, Position=0)]
    [ValidateSet('demo', 'live', 'capture', 'calibrate', 'cloud', 'infer', 'measure')] [string]$Task,
    [ValidateRange(0, 255)] [int]$Camera = 0,
    [string]$Data = 'stereo-calib/runs/board',
    [string]$Results = 'stereo-calib/runs/calib',
    [string]$Pair = '00',
    [double]$MaxDepth = 3,
    [switch]$Mesh,
    [string]$Manifest,
    [switch]$Synthetic,
    [switch]$UseCamera,
    [string]$Pairs,
    [string]$Las2,
    [ValidateRange(256, 1280)] [int]$Las2Width = 480,
    [ValidateRange(1, 16)] [int]$CpuThreads = 2,
    [ValidateRange(1, 10)] [int]$Hz = 3,
    [string]$Yolo,
    [string]$YoloInput,
    [ValidateRange(1, 6)] [int]$DetectEvery = 3,
    [ValidateSet('neural', 'yolo', 'board', 'manifest')] [string]$Measurement = 'neural',
    [string]$Target,
    [string]$SaveCalib,
    [ValidateRange(1, 65535)] [int]$Port = 8765,
    [string]$Calib,
    [string]$Left,
    [string]$Right,
    [string]$OutDir,
    [ValidateSet('auto', 'cpu', 'cuda')] [string]$Device = 'cpu'
)
$ErrorActionPreference = 'Stop'
# Resolve relative paths from the repository root for every task.
$priorOpenCL = $env:OPENCV_OPENCL_RUNTIME
$priorUtf8 = $env:PYTHONUTF8
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Task -eq 'demo') {
        Write-Output (Get-Item -LiteralPath 'docs/demo/index.html').FullName
        return
    }
    $env:PYTHONUTF8 = '1'
    $env:OPENCV_OPENCL_RUNTIME = 'disabled'
    $python = Join-Path $PSScriptRoot '.venv-windows/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $python)) { throw 'Run .\setup.ps1 first.' }
    $dataPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Data)
    $resultPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Results)
    switch ($Task) {
        'live' {
            $callArgs = @((Join-Path $PSScriptRoot 'scripts/live_server.py'), '--port', "$Port",
                '--las2-width', "$Las2Width", '--cpu-threads', "$CpuThreads", '--hz', "$Hz",
                '--measurement', $Measurement.ToLowerInvariant(), '--detect-every', "$DetectEvery")
            if ($UseCamera) { $callArgs += @('--camera', "$Camera") }
            if ($Target) { $callArgs += @('--target', $Target) }
            if ($YoloInput) { $callArgs += @('--yolo-input', $YoloInput) }
            foreach ($parameter in @(
                @{Flag='--pairs'; Value=$Pairs}, @{Flag='--manifest'; Value=$Manifest},
                @{Flag='--calib'; Value=$Calib}, @{Flag='--las2'; Value=$Las2},
                @{Flag='--yolo'; Value=$Yolo}, @{Flag='--save-calib'; Value=$SaveCalib}
            )) {
                if ($parameter.Value) {
                    $path = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($parameter.Value)
                    $callArgs += @($parameter.Flag, $path)
                }
            }
        }
        'capture'   { $callArgs = @('-m', 'examples.capture_stereo', '--device', "$Camera", '--out', $dataPath) }
        'calibrate' { $callArgs = @('-m', 'examples.perform_calibration', '--data-path', $dataPath, '--output-path', $resultPath) }
        'cloud' {
            $callArgs = @('-m', 'examples.export_metric_cloud', '--results', $resultPath, '--pair', $Pair, '--max-depth', $MaxDepth.ToString([CultureInfo]::InvariantCulture))
            if ($Mesh) { $callArgs += '--mesh' }
        }
        'infer' {
            if ([bool]$Left -ne [bool]$Right) { throw 'Supply both -Left and -Right for offline inference.' }
            if (-not $Calib) { $Calib = Join-Path $resultPath 'calibration_results.json' }
            $calibFile = (Get-Item -LiteralPath $Calib).FullName
            if (-not $OutDir) { $OutDir = 'stereo-calib/runs/las2' }
            $output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
            $callArgs = @('-m', 'examples.run_lite_stereo_rocm', '--device', $Device, '--no-compile', '--calib', $calibFile, '--out-dir', $output)
            if ($Left) {
                $callArgs += @('--left', (Get-Item -LiteralPath $Left).FullName, '--right', (Get-Item -LiteralPath $Right).FullName, '--no-display')
            } else {
                $callArgs += @('--camera', "$Camera")
            }
        }
        'measure' {
            if ($Synthetic -and ($Manifest -or $Calib)) { throw 'Use -Synthetic alone, or supply -Manifest and -Calib.' }
            if (([bool]$Manifest) -ne ([bool]$Calib)) { throw 'Supply -Manifest and -Calib together.' }
            if ($Synthetic -or $Manifest) {
                if (-not $OutDir) { $OutDir = 'stereo-calib/runs/measurement' }
                $output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
                $callArgs = @((Join-Path $PSScriptRoot 'scripts/measurement.py'), '--output', $output)
                if ($Synthetic) { $callArgs += '--demo' }
                else { $callArgs += @('--manifest', (Get-Item -LiteralPath $Manifest).FullName, '--calib', (Get-Item -LiteralPath $Calib).FullName) }
            } else {
                $callArgs = @((Join-Path $PSScriptRoot 'scripts/check_measurement.py'))
            }
        }
    }
    Set-Location -LiteralPath (Join-Path $PSScriptRoot 'stereo-calib')
    & $python @callArgs
    if ($LASTEXITCODE -ne 0) { throw "$Task exited with code $LASTEXITCODE" }
} finally {
    $env:OPENCV_OPENCL_RUNTIME = $priorOpenCL
    $env:PYTHONUTF8 = $priorUtf8
    Pop-Location
}
