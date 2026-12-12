[CmdletBinding()]
param(
    [string]$ProjectPath,
    [string]$TerminalPath = 'C:\Program Files\Gaitame Finest MetaTrader 5 Terminal\terminal64.exe',
    [ValidateRange(1, 288)]
    [int]$Samples = 121,
    [ValidateRange(5, 300)]
    [int]$IntervalSeconds = 15
)

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($ProjectPath)) {
    $ProjectPath = [System.IO.Path]::GetDirectoryName($PSCommandPath)
}

$project = (Resolve-Path -LiteralPath $ProjectPath).ProviderPath
$python = Join-Path $project '.venv\Scripts\python.exe'
foreach ($requiredFile in @($python, (Join-Path $project 'monitor.py'), $TerminalPath)) {
    if (-not (Test-Path -LiteralPath $requiredFile -PathType Leaf)) {
        throw "必要なファイルが見つかりません。$requiredFile"
    }
}

$owners = @(Get-NetTCPConnection -LocalPort 8513 -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique)
if ($owners.Count -gt 0) {
    foreach ($ownerId in $owners) {
        $owner = Get-Process -Id $ownerId -ErrorAction SilentlyContinue
        Write-Host "8513番ポートを使用中: PID $ownerId ($($owner.ProcessName))"
    }
    throw '8513番ポートが使用中です。前回の監視画面なら、その起動ウィンドウで Ctrl+C を押してから再実行してください。'
}

$login = (Read-Host 'デモ口座番号').Trim()
if ($login -notmatch '^[1-9][0-9]*$') {
    throw 'デモ口座番号を半角数字で入力してください。'
}

$runId = '{0}-{1}' -f (Get-Date -Format 'yyyyMMdd-HHmmss'), ([guid]::NewGuid().ToString('N'))
$output = "artifacts\mt5-phone-$runId"
$dashboardArgs = @(
    '-m', 'streamlit', 'run', 'monitor.py',
    '--server.address', '127.0.0.1', '--server.port', '8513',
    '--server.headless', 'true', '--browser.gatherUsageStats', 'false',
    '--', '--market-directory', $output
)

$dashboard = Start-Process -FilePath $python -WorkingDirectory $project -ArgumentList $dashboardArgs -PassThru
$ready = $false
$deadline = (Get-Date).AddSeconds(30)
do {
    $dashboard.Refresh()
    if ($dashboard.HasExited) {
        throw '監視画面が起動中に終了しました。8513番ポートとStreamlitのセットアップを確認してください。'
    }
    try {
        $response = Invoke-WebRequest -Uri 'http://127.0.0.1:8513/_stcore/health' -UseBasicParsing -TimeoutSec 2
        $ready = $response.StatusCode -eq 200
    } catch {
        Start-Sleep -Milliseconds 500
    }
} until ($ready -or (Get-Date) -ge $deadline)

if (-not $ready) {
    throw '監視画面の起動を確認できませんでした。別ウィンドウの表示を確認してください。'
}

Write-Host "出力先 $output"
Write-Host 'デモ口座の読み取りを開始します。'
$collectorArgs = @(
    '-m', 'project_genesis_v2.market_monitor',
    '--terminal', $TerminalPath, '--login', $login,
    '--server', 'GaitameFinest-Demo', '--symbol', 'USDJPY-',
    '--output-directory', $output, '--include-positions',
    '--samples', $Samples, '--interval', $IntervalSeconds
)

Push-Location -LiteralPath $project
try {
    & $python @collectorArgs
    $exitCode = $LASTEXITCODE
    Write-Host "取得終了コード $exitCode"
    if ($exitCode -ne 0) {
        throw 'データ取得が異常終了しました。上のメッセージを確認してください。'
    }
} finally {
    Pop-Location
}
