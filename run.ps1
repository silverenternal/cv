[CmdletBinding()]
param(
    [Parameter(Mandatory, Position=0)]
    [ValidateSet('capture', 'calibrate', 'cloud', 'infer', 'measure')] [string]$Task,
    [ValidateRange(0, 255)] [int]$Camera = 0,
    [string]$Data = 'stereo-calib/runs/board',
    [string]$Results = 'stereo-calib/runs/calib',
    [string]$Pair = '00',
    [double]$MaxDepth = 3,
    [string]$Calib,
    [string]$Left,
    [string]$Right,
    [string]$OutDir = 'stereo-calib/runs/las2',
    [ValidateSet('auto', 'cpu', 'cuda')] [string]$Device = 'auto'
)
$ErrorActionPreference = 'Stop'
# Resolve relative paths from the repository root for every task.
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYTHONUTF8 = '1'
    $python = Join-Path $PSScriptRoot '.venv-windows/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $python)) { throw 'Run .\setup.ps1 first.' }
    $dataPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Data)
    $resultPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Results)
    switch ($Task) {
        'capture'   { $callArgs = @('-m', 'examples.capture_stereo', '--device', "$Camera", '--out', $dataPath) }
        'calibrate' { $callArgs = @('-m', 'examples.perform_calibration', '--data-path', $dataPath, '--output-path', $resultPath) }
        'cloud'     { $callArgs = @('-m', 'examples.export_metric_cloud', '--results', $resultPath, '--pair', $Pair, '--max-depth', $MaxDepth.ToString([CultureInfo]::InvariantCulture)) }
        'infer' {
            if ([bool]$Left -ne [bool]$Right) { throw 'Supply both -Left and -Right for offline inference.' }
            if (-not $Calib) { $Calib = Join-Path $resultPath 'calibration_results.json' }
            $calibFile = (Get-Item -LiteralPath $Calib).FullName
            $output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
            $callArgs = @('-m', 'examples.run_lite_stereo_rocm', '--device', $Device, '--no-compile', '--calib', $calibFile, '--out-dir', $output)
            if ($Left) {
                $callArgs += @('--left', (Get-Item -LiteralPath $Left).FullName, '--right', (Get-Item -LiteralPath $Right).FullName, '--no-display')
            } else {
                $callArgs += @('--camera', "$Camera")
            }
        }
        'measure' { $callArgs = @((Join-Path $PSScriptRoot 'scripts/check_measurement.py')) }
    }
    Set-Location -LiteralPath (Join-Path $PSScriptRoot 'stereo-calib')
    & $python @callArgs
    if ($LASTEXITCODE -ne 0) { throw "$Task exited with code $LASTEXITCODE" }
} finally { Pop-Location }
