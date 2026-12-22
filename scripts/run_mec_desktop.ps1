# 5G MEC 兩層聚合：桌機真實資料一次跑完（每組 3 seed、20 輪；同一支腳本內含單層對照組）。
# 用法（repo 根目錄）：powershell -ExecutionPolicy Bypass -File scripts/run_mec_desktop.ps1
# 輸出：results/mec/<情境>/summary.csv、summary.md；已有 summary.csv 的情境會略過。
# 預估：純 numpy，32 VD 每個設定每個 seed 約 0.5～2 分鐘（未實測），全部約 1～2 小時。
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$repo = Split-Path $PSScriptRoot -Parent
$py = Join-Path $repo '..\UnivProject-run\.venv\Scripts\python.exe'
$d32 = Join-Path $repo '..\UnivProject-run\data\processed_28d_32'
$d64 = Join-Path $repo '..\UnivProject-run\data\processed_28d_64'   # 64 台含南北向，direction 分組才有意義
$runs = [ordered]@{
    'clean32'   = @('--data-dir', $d32)
    'spread6'   = @('--data-dir', $d32, '--attack-spread', '6')
    'conc3_s8'  = @('--data-dir', $d32, '--attack-concentrate', '3', '--attack-groups', 'size:8')
    'conc8'     = @('--data-dir', $d32, '--attack-concentrate', '8')
    'collude10' = @('--data-dir', $d32, '--attack-spread', '10', '--attack-type', 'collude', '--attack-scale', '1.0')
    'loss32'    = @('--data-dir', $d32, '--vd-loss', '0.1', '--cell-outage', '0.05')
    'clean64'   = @('--data-dir', $d64, '--configs', 'flat-fedavg', 'mec:direction-fedavg', 'flat-multikrum',
                    'mec:direction-multikrum-secagg', 'mec:direction-multikrum-cap-secagg')
}
Set-Location $repo
foreach ($k in $runs.Keys) {
    $out = Join-Path $repo "results\mec\$k"
    if (Test-Path (Join-Path $out 'summary.csv')) { Write-Output "skip $k"; continue }
    if (Test-Path (Join-Path $repo 'docs\review\STOP')) { Write-Output 'STOP file present; stopping.'; break }
    Write-Output "$(Get-Date -Format s) start $k"
    & $py 'scripts\mec_sim.py' @($runs[$k]) '--out' $out '--seeds' 1 2 3 '--rounds' 20
    Write-Output "$(Get-Date -Format s) done $k exit=$LASTEXITCODE"
}
