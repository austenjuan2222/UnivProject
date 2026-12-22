#!/usr/bin/env bash
# 連假資料下載佇列：等同機其他高公局下載（預設 data/raw_n3）結束才開始，不增加同時連線數。
# 在 UnivProject-run 底下執行；可重跑（.done 會跳過）。N3 主線順便留著，之後測國道 3 號連假不用重抓。
set -u
export PYTHONUTF8=1
WT=$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)
busy() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | ? { \$_.CommandLine -match 'download_vd' -and \$_.CommandLine -notmatch 'raw_holiday' }).Count" | tr -d '\r'; }
idle=0
while [ "$idle" -lt 2 ]; do          # 連續兩次（隔 5 分鐘）都沒人在下載才算結束
  n=$(busy); echo "$(date '+%F %T') 其他下載程序：$n"
  if [ "$n" = "0" ]; then idle=$((idle+1)); else idle=0; fi
  [ "$idle" -lt 2 ] && sleep 300
done
dl() { .venv/Scripts/python.exe "$WT/scripts/download_vd.py" --start "$1" --days "$2" --vd-pattern '^VD-N[13]-[NS]-.*-M-' --out data/raw_holiday --workers 3; }
dl 2024-04-01 8 ; a=$?      # 清明
dl 2024-01-10 26 ; b=$?     # 春節前的訓練期（2/5 起已有）
echo "$(date '+%F %T') 完成：清明 exit=$a 春節 exit=$b"; exit $((a+b))
