# Only one phase per invocation. Never starts training or feature extraction.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Check','Infer','Score')]
    [string]$Phase
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$out = Join-Path $root 'task6_seedcheck\paired_v2\devtest_C'
$envs = Join-Path $env:USERPROFILE 'miniconda3\envs'
$det = Join-Path $envs 'dl_mid\python.exe'
$rr = Join-Path $envs 'MLenv\python.exe'
if (Test-Path -LiteralPath (Join-Path $out 'COMPLETE.json')) { throw 'Already complete.' }
foreach ($file in @('design.json','features.json')) {
    if (-not (Test-Path -LiteralPath (Join-Path $out $file))) { throw "Missing $file" }
}

function Invoke-DevtestStep {
    param([string]$Python, [string]$Script, [string]$Marker, [string]$Mode)
    $receipt = Join-Path $out "$Marker.json"
    if (Test-Path -LiteralPath $receipt) {
        Write-Output "Existing receipt $Marker. The next step will verify it."
        return
    }
    $path = Join-Path $PSScriptRoot $Script
    $log = Join-Path $out ("{0}_{1}_{2}.log" -f $Marker,(Get-Date -Format 'yyyyMMdd_HHmmss'),$PID)
    $options = @('-B','-X','utf8','-u',$path)
    if ($Mode) { $options += $Mode }
    Write-Output "Starting $Marker. Log $log"
    & $Python @options | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) { throw "$Marker failed. Exit code $LASTEXITCODE" }
    if (-not (Test-Path -LiteralPath $receipt)) { throw "No receipt for $Marker" }
}

Push-Location -LiteralPath $root
try {
    switch ($Phase) {
        'Check' {
            Invoke-DevtestStep $det 'predict_detector.py' 'detector_check' '--check'
            Invoke-DevtestStep $rr 'rank.py' 'rank_check' '--check'
        }
        'Infer' {
            Invoke-DevtestStep $det 'predict_detector.py' 'detectors_ready' '--predict'
            Invoke-DevtestStep $rr 'rank.py' 'predictions_ready' '--predict'
        }
        'Score' {
            Invoke-DevtestStep $rr 'score.py' 'COMPLETE' ''
        }
    }
} finally {
    Pop-Location
}
