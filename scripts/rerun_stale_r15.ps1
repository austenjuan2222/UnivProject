# 重跑 README 標記「尚未用修正後程式重跑」的舊數字（2026-12-14 Codex 第 13～15 輪修正後）：
#   (A) night5 那幾組「伺服器裁剪＋有回覆被擋」：串通偵測、隱藏壅塞＋偵測／驗證（README 第 628 行附近）
#   (B) 自適應裁剪兩個數字（README「兩層 DP 同時開」表下方，原本用 Flower 原版、方向相反）
# 每組都用同一版程式補沒攻擊／沒偵測的對照，3 seed（B 照原本 2 seed）。
# 用法（repo 根目錄）：powershell -ExecutionPolicy Bypass -File scripts/rerun_stale_r15.ps1
# 輸出：results/night26/stale_r15/<label>/<時間>/summary.csv；已有 summary.csv 的 label 會略過。
# ⚠ 設定是依 README 文字重建的（原始指令沒存下來），跑之前請對照 README 對應段落確認：
#   hidejam 攻擊者 3 台、改高 30 km/h、放大 3 倍；串通 attack-scale=1.0；validation-dir 用 _256 資料夾。
#   B 的 128 VD 資料夾名稱假設是 processed_28d_128，不存在就略過。
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$repo = Split-Path $PSScriptRoot -Parent
$py = Join-Path $repo '..\UnivProject-run\.venv\Scripts\python.exe'
$data = Join-Path $repo '..\UnivProject-run\data\processed_28d_32'
$d128 = Join-Path $repo '..\UnivProject-run\data\processed_28d_128'
$d256 = (Resolve-Path (Join-Path $repo '..\UnivProject-run\data\processed_28d_256') -ErrorAction SilentlyContinue).Path
$cm = "client-dp-noise=0.01 client-dp-clip=0.2 aggregator='median'"   # 裁剪＋中位數
$hj = "attack-clients=3 attack-type='hidejam' attack-scale=3.0 attack-shift-kmh=30.0"
$runs = [ordered]@{
    'cm_a0'          = $cm
    'cm_c10'         = "$cm attack-clients=10 attack-type='collude' attack-scale=1.0"
    'cm_c10_cf'      = "$cm attack-clients=10 attack-type='collude' attack-scale=1.0 collusion-filter=true"
    'cm_a0_cfz2'     = "$cm collusion-filter=true collusion-z=2.0"
    'cm_c6'          = "$cm attack-clients=6 attack-type='collude' attack-scale=1.0"
    'cm_c6_cfz2'     = "$cm attack-clients=6 attack-type='collude' attack-scale=1.0 collusion-filter=true collusion-z=2.0"
    'cm_hj'          = "$cm $hj"
    'cm_hj_cfz3'     = "$cm $hj collusion-filter=true collusion-z=3.0"
    'cm_hj_cfz2'     = "$cm $hj collusion-filter=true collusion-z=2.0"
}
if ($d256) {
    $runs['cm_hj_val'] = "$cm $hj validation-dir='$($d256 -replace '\\','/')'"
    $runs['cm_a0_val'] = "$cm validation-dir='$($d256 -replace '\\','/')'"
} else { Write-Output 'processed_28d_256 not found; skip validation rows' }
Set-Location $repo
foreach ($k in $runs.Keys) {
    $out = Join-Path $repo "results\night26\stale_r15\$k"
    if (Get-ChildItem $out -Recurse -Filter summary.csv -ErrorAction SilentlyContinue) { Write-Output "skip $k"; continue }
    if (Test-Path (Join-Path $repo 'docs\review\STOP')) { Write-Output 'STOP file present; stopping.'; break }
    Write-Output "$(Get-Date -Format s) start $k"
    & $py 'scripts\run_experiments.py' '--data-dir' $data '--results-dir' $out '--sigmas' '1.1' '--skip-nodp' '--seeds' 1 2 3 '--extra' $runs[$k]
    Write-Output "$(Get-Date -Format s) done $k exit=$LASTEXITCODE"
}
# (B) 自適應裁剪（128 VD、2 seed），固定裁剪對照同版重跑
if (Test-Path $d128) {
    $b = [ordered]@{
        'ad_cl4_fixed'    = @('--sigmas', '--client-sigmas', '4', '--extra', 'use-dp=true noise-multiplier=0 client-dp-clip=0.05')
        'ad_cl4_adaptive' = @('--sigmas', '--client-sigmas', '4', '--extra', 'use-dp=true noise-multiplier=0 client-dp-clip=0.05 client-dp-adaptive=true')
        'ad_both_fixed'   = @('--sigmas', '1.1', '--extra', 'client-dp-noise=4 client-dp-clip=0.2')
        'ad_both_adaptive'= @('--sigmas', '1.1', '--extra', 'client-dp-noise=4 client-dp-clip=0.05 client-dp-adaptive=true')
    }
    foreach ($k in $b.Keys) {
        $out = Join-Path $repo "results\night26\stale_r15\$k"
        if (Get-ChildItem $out -Recurse -Filter summary.csv -ErrorAction SilentlyContinue) { Write-Output "skip $k"; continue }
        Write-Output "$(Get-Date -Format s) start $k"
        & $py 'scripts\run_experiments.py' '--data-dir' $d128 '--results-dir' $out '--skip-nodp' '--seeds' 1 2 @($b[$k])
        Write-Output "$(Get-Date -Format s) done $k exit=$LASTEXITCODE"
    }
} else { Write-Output "processed_28d_128 not found; skip adaptive clipping rows" }
