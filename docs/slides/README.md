# 期末簡報與 AI 配音講解影片（2026-12-28，雲端產生）

成品（.pptx、PDF 預覽、MP4 影片）放在 Claude Duet 專案資料夾 `UnivProject/`，**沒有放進這個公開 repo**：封面有姓名與學號，影片也太大。這裡只放產生它們的程式和講稿，方便之後改字重做。

| 檔案 | 用途 |
|---|---|
| `docs/slides/notes.json` | 16 頁講稿（`lead`＝投影片上講的部分，`demo`＝切到程式畫面時講的部分），簡報備忘稿和影片配音都從這裡來 |
| `scripts/slides/deck.js` | pptxgenjs 產生 16 頁簡報（字型：微軟正黑體）。封面姓名用環境變數 `STUDENT_LINE`、`STUDENT_NAME` 帶入 |
| `scripts/slides/gen_audio.py`、`tts.py`、`norm.py` | 本機語音合成：sherpa-onnx ＋ Kokoro v1.1-zh（離線，不連外）。`norm.py` 把數字、英文縮寫轉成好念的形式 |
| `scripts/slides/term.py`、`build_video.py` | 投影片圖片＋配音＋終端機畫面合成 1080p MP4（ffmpeg） |

## 數字從哪來

全部取自 repo 既有檔案，沒有新跑實驗：README 第 5 節（準確度、攻擊 10 seed 主表）、`docs/report_section3_5g.md`（MEC 兩層、5G 估算）、`docs/reports/final_demo_2026-12-22/`（桌機實跑截圖與回測輸出）。避開 README／EXPERIMENTS 標「尚未重跑」的 night5 舊數字。

## 影片裡的 Demo 畫面

| 段落 | 畫面來源 |
|---|---|
| 即時預測網頁 | 2026-12-22 桌機實跑截圖（雲端沒有訓練好的模型檔，也連不到高公局開放資料） |
| 回測 | 2026-12-22 桌機實跑的真實輸出（`forecast_backtest.txt`） |
| 資安事件紀錄 | 2026-12-28 雲端實跑 `scripts/security_demo.py`，結果和 12-21 紀錄逐字相同 |
| 5G 通訊時間 | 2026-12-28 雲端實跑 `scripts/fiveg_budget.py`，和 12-22 桌機輸出逐字相同 |

終端機畫面是把真實輸出排成終端機樣式動畫，數字沒有改動。

## 版本

- 2026-12-28 第 3 版（目前）：台灣華語語音 MediaTek Breeze2-VITS（HuggingFace，離線），再用 OpenVoice V2 音色轉換器轉成男聲（參考音色取自第 2 版男聲），語速 ×1.086，影片 10:18，燒錄字幕並另附 SRT（字幕用原講稿）。流程：`gen_audio_tw.py` → `TARGET=618 PAD=1.0 PAUSE_SCALE=0.8 assemble_tw.py` → `AUDIO_DIR=…/audio_tw PAD=1.0 build_video.py` → ffmpeg subtitles 燒錄。台灣模型不會念英文，`norm_tw.py` 把縮寫改成中文說法（VD→偵測器、MEC→邊緣節點、5G→五基等），所以字幕和念法有少數不同。OpenVoice 需改 `openvoice/api.py` 第 103 行，把 enable_watermark 從傳給父類別的參數拿掉。
- 2026-12-28 第 2 版（目前）：男聲（Kokoro v1.1-zh 第 70 號聲音）、語速 1.55 倍，影片 10:13。`AUDIO_DIR=... SID=70 SPEED=1.55 PAUSE_SCALE=0.7 python3 scripts/slides/gen_audio.py`，再 `PAD=1.2 python3 scripts/slides/build_video.py`。
- 第 1 版：女聲（第 45 號）、原速，影片 14:20。

## 重做步驟（雲端環境路徑，桌機要自行調整）

```bash
pip install sherpa-onnx opencc-python-reimplemented soundfile
# 模型：github.com/k2-fsa/sherpa-onnx/releases 的 tts-models/kokoro-multi-lang-v1_1.tar.bz2
python3 scripts/slides/gen_audio.py          # 產生每段配音與 dur.json
python3 scripts/slides/build_video.py        # 合成影片，寫出 times.json
STUDENT_LINE="資訊工程學系　姓名　學號" node scripts/slides/deck.js deck.pptx   # 備忘稿會帶入影片時間點
```
