![llama.cpp Windows 便攜啟動器](images/llama-cpp.webp)

<p align="right">
  🌐 <a href="./README.md"><b>EN</b></a> |
  <b>漢</b>
</p>

# llama.cpp Windows 便攜啟動器

雙擊 `start.bat`，就能在瀏覽器裡和本地大模型對話。第一次啟動時，啟動器會**自動偵測你的硬件，下載對應的官方 [llama.cpp](https://github.com/ggml-org/llama.cpp) 版本**（CUDA 13 / CUDA 12 / Vulkan / CPU）到同一個資料夾，然後啟動伺服器。不需要另外安裝任何東西：不用 CUDA Toolkit、CMake、Git 或 winget。

> **需求：** Windows 11 x64（Windows 10 x64 理論上也可以，但尚未測試）、Windows PowerShell 5.1（系統內建）、第一次啟動時需要網路，以及至少一個 `.gguf` 模型。

## 快速開始

1. 下載本倉庫（Code -> Download ZIP），解壓到任意位置。
2. 把模型放進 `models\`（詳見 `models\README.txt`）。
3. 雙擊 **`start.bat`**。瀏覽器會自動打開，在左上角的下拉選單選擇模型即可。

## 特色

- 依顯卡與 NVIDIA 驅動版本，自動選擇合適的後端
- 所有東西都在同一個資料夾：整個複製到另一台電腦，會重新偵測硬件
- Router 模式：不用重啟，直接在網頁切換模型
- 依顯存自動設定上下文長度、KV 快取與 GPU 卸載等合理的預設值
- 可透過 `presets.ini` 做單個模型的進階設定（第一次啟動時自動生成）

## 更新

雙擊 **`update.bat`**，把已安裝的 runtime 更新到最新官方版。它會比對 `runtime\<backend>\runtime-info.json` 裡的已安裝版本和線上最新版，先下載、校驗完再替換，更新中途失敗也不會讓你沒得用。已經是最新版就不下載。下載用 Windows 11 自帶的 `curl.exe`，每個文件 16 個並行 Range 請求（有 CUDA 包時共 32 個連接），並顯示進度條（MB、百分比、速度、剩餘時間）；沒有 `curl.exe` 時自動退回單線程下載。雙擊 `start.bat` 啟動時不會檢查更新，斷網也能正常啟動。注意：`update.bat` 不在源碼裡，第一次啟動時由 `start.bat` 自動生成到根目錄。

## 文檔

- 安裝指南: [漢](docs/setup_tw.md) | [EN](docs/setup.md)
- 模型文件夾結構（視覺模型、presets.ini）: [漢](docs/Vision_Multimodal_Setup_tw.md) | [EN](docs/Vision_Multimodal_Setup.md)
- 博客文章: [漢](https://renvder.com/blog/llama-cpp-windows-one-click-setup/) | [EN](https://renvder.com/en/blog/llama-cpp-windows-one-click-setup/)

## 注意事項

- 伺服器只監聽 `127.0.0.1`。請勿把 llama.cpp 的 router 模式暴露給不受信任的網路。
- 啟動器會從官方 [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) 下載執行檔，並在 GitHub 提供 SHA-256 時進行校驗。本倉庫不內含 llama.cpp。
- 本倉庫不含任何模型。使用模型時請遵守各模型自己的授權條款。
- 本專案與 llama.cpp 專案沒有隸屬關係。

## 授權

[MIT](LICENSE)
## presets.ini（自動生成）

如果 `start.bat` 旁邊沒有 `presets.ini`，啟動器會生成一次——第一次安裝、更新後、或下次啟動時——依據檢測到的硬件（顯卡、顯存、內存、虛擬內存、CUDA 後端）和 `models\` 裡的模型。每個模型的 `ctx-size` 是固定數字，由 llama.cpp 自帶的 `llama-fit-params` 工具針對這張顯卡和這個模型量出來的，mmproj 文件大小會加進預留量（自動適配不計 mmproj 顯存）。量測時先要求顯存檔位上下文（16GB 檔位是 32768），大 MoE 模型會把專家權重卸載到內存（`presets.ini` 裏的 `override-tensor` / `n-gpu-layers` 行），而不是把上下文壓到 fit 的 4096 下限；實在塞不下才逐步降低目標（16384、8192）。結果不會超過顯存檔位上限。採樣參數按模型家族的官方表填（Qwen3 非思考模式：temp 0.7、top-p 0.8、top-k 20、min-p 0、presence-penalty 1.5），沒見過的家族不填採樣行。模型沒有變化時，啟動不會重新計算，文件可以隨便改。如果文件裡的 `model` / `mmproj` 路徑找不到，或 `models\` 裡的 `.gguf` 文件有增加、刪除、替換，啟動器會把舊文件另存為 `presets.ini.bak`，並自動生成新的。刪掉文件頭部的 `; models-signature:` 那一行，就不再檢查模型變化（路徑缺失時仍會重新生成）。換了硬件後，刪掉 `presets.ini` 即可重新生成。
## v1.3.1

修復：自動生成的 `presets.ini` 以前總是退回顯存檔位值（16GB 顯存是 32768），而不是量出來的值。原因是 `llama-fit-params` 會把日誌寫到 stderr，在腳本的 `$ErrorActionPreference = "Stop"` 下會中斷調用。現在改為在 `Continue` 下運行，所以會用上量出來的 `ctx-size`。

## v1.3.2

新增：`presets.ini` 現在會跟着模型變化。每次啟動，啟動器都會檢查自動生成的文件：如果裡面的 `model` / `mmproj` 路徑找不到，或 `models\` 裡的 `.gguf` 文件有增加、刪除、替換（靠文件頭部的 `models-signature` 行識別），就把舊文件另存為 `presets.ini.bak`，並按原有規則重新生成（實測 `ctx-size`、模型家族採樣表）。換模型後不用再手動刪 `presets.ini`。沒有 signature 行的手寫文件只檢查路徑是否缺失。

注意：舊版本生成的 `presets.ini` 沒有 signature 行，重新生成一次之前只會檢查路徑缺失。

## DSpark 推測解碼（實驗性）

Inkling-2-Mini 可以搭配 DSpark 草稿模型使用（llama.cpp PR #32218，官方已合併）。把主模型和 mainline 版的 `dspark-*` 草稿文件（都從 `.gguf_file` 改名為 `.gguf`）放在 `models\\` 下。啟動器會把草稿文件移到 `models\\_drafters\\`（避免 llama.cpp 自己配對），檢查當前 llama.cpp 能否讀取它，然後針對每個模型、每張顯卡、每個 llama.cpp 版本量一次：不開 DSpark，對比 n-max 2 和 3，測英文寫作、中文寫作和代碼。結果寫進 `presets.ini`，有三種：全部更快則直接開啟；只有代碼更快則保留普通條目，另外多一個 `<model>-dspark` 條目；沒有明顯優勢則不用。結果緩存在 `dspark-tune.json`，之後啟動不再重測。DSpark 用不了時，模型照常加載，只是沒有它。速度取決於顯卡、模型量化和輸出語言，長篇自由寫作時可能比不開更慢。想關掉，把 `llama-oneclick.ps1` 頂部的 `$DSPARK = "auto"` 改成 `"off"`。如果官方版本還不能用 DSpark，可以把自己編譯的 `llama-server.exe`（連同它的 DLL）放進 `runtime\\dspark\\`（或 `runtime\\dspark-<backend>\\`，例如 `runtime\\dspark-cuda13\\`），啟動器會先試用它，再用官方版本。

## v1.3.3

新增：Inkling-2-Mini 的 DSpark 推測解碼（mainline 版 GGUF 加 `dspark-*` 草稿文件）。啟動器會找到草稿文件，把它放在 `models\\_drafters\\`，檢查運行時能否讀取，做一次性測量（英文寫作、中文寫作、代碼；n-max 2 和 3），並把結果寫進 `presets.ini`：開啟、額外多一個 `-dspark` 條目，或不用。結果緩存在 `dspark-tune.json`。Inkling-2-Mini 使用官方推薦的採樣參數（temp 1.0、top-p 1.0、top-k 0、min-p 0）。DSpark 用不了時，模型照常加載。需要包含 DSpark 合併的 llama.cpp 版本，`update.bat` 也會檢查這一點。

新增：顯卡、後端或 llama.cpp 版本變化時，`presets.ini` 會自動重新生成（新增 `env-signature` 行），整個文件夾複製到另一台電腦後，不會再沿用上一台機器量出來的 `ctx-size`。舊版啟動器生成的 `presets.ini` 會重新生成一次。

修復：`update.bat` 在運行時更新成功後可能會報錯退出，原因是調用了還沒定義的函數。

修復：同時放了 Q8_0 和 BF16 兩種草稿文件時，啟動器可能選到 BF16；現在優先選 Q8_0（官方推薦），再選最小的文件。DSpark 調優緩存和 `presets.ini` 的 signature 現在包含 n-max 候選值和速度閾值，改了這些參數會重新測量，不會沿用舊結果。

注意：只在一台機器上測試過（RTX 4080 SUPER、CUDA 13、llama.cpp b12760）。Vulkan、CPU、AMD、Intel 的流程沒有改動，但沒有重新測試。

## v1.3.4

修復：更新 llama.cpp 後，`presets.ini` 可能被重新生成出一個無法使用的 `ctx-size`（實測：Inkling-2-Mini 在 16GB 顯卡上被寫成 72704），生成卡住直到網頁界面斷開連接（終端報 `Failed to read connection`）。現在量出來的上下文以顯存檔位值封頂，預留量從 1GB 提高到 2GB。用這個版本第一次啟動時，`presets.ini` 會自動重新生成一次（舊文件另存為 `presets.ini.bak`），v1.3.3 寫進去的過大 `ctx-size` 會被自動替換，不用手動改。

注：只在一台機器上測試（RTX 4080 SUPER，CUDA 13），其他後端未改動。

## v1.3.5

修復：大 MoE 模型（實測：Gemma 4 26B A4B IQ4_XS 加 mmproj，16GB 顯卡）在自動生成的 `presets.ini` 裏被寫成 `ctx-size = 4096`。原因是 llama.cpp 的 fit 會先把上下文壓到 4096 下限、再卸載權重，而啟動器只保留了 ctx 數字，把 fit 選好的專家卸載方案丟掉了。現在啟動器先要求顯存檔位上下文（16GB 是 32768），讓專家／層卸載到內存，把方案寫進 `presets.ini`（`n-gpu-layers`、`override-tensor`），草稿測速也用同一方案，塞不下才逐步降低目標（16384、8192）。用這個版本第一次啟動時 `presets.ini` 會自動重新生成一次（舊文件另存為 `presets.ini.bak`），4096 的 ctx 會被自動替換。

新增：MTP 推測解碼（例如 Gemma 4 搭配 `mtp-*` 草稿文件）。把主模型、`mmproj`（視覺模型）和 `mtp-*` 草稿文件放進同一個模型文件夾。啟動器會把草稿文件移到 `models\\_drafters\\`（避免 llama.cpp 自己配對），檢查當前 llama.cpp 是否支持 `draft-mtp` 並能讀取草稿文件，然後針對每個模型、每張顯卡、每個 llama.cpp 版本量一次：不開 MTP，對比 n-max 3 和 4，測英文寫作、中文寫作和代碼。結果寫進 `presets.ini`（`spec-type = draft-mtp`、`spec-draft-model`、`spec-draft-n-max`），有三種：全部更快則直接開啟；只有代碼更快則保留普通條目，另外多一個 `<model>-mtp` 條目；沒有明顯優勢則不用。結果緩存在 `dspark-tune.json`，之後啟動不再重測。MTP 用不了時，模型照常加載，其他模型不受影響。想關掉，把 `llama-oneclick.ps1` 頂部的 `$MTP = "auto"` 改成 `"off"`。用這個版本第一次啟動時，`presets.ini` 會自動重新生成一次（舊文件另存為 `presets.ini.bak`）。

新增：推測解碼類型自動探測。啟動器不再寫死類型列表：啟動時解析運行時自己的 `--help`，讀出這個版本支持的 `--spec-type` 值，掃描 `models\\` 下的草稿文件（已知前綴如 `dflash-*`／`eagle3-*`／`draft-*`，未來 `draft-<type>` 同樣按此慣例，以及文件名帶 draft／drafter／assistant 標記的疑似草稿），逐個與主模型配對，探測運行時能否加載，量一次速度，只在測得更快時啟用；用不了的只對該模型降級為不用草稿。官方出新推測類型時，運行 `update.bat` 更新運行時即可，不需要改啟動器。`ngram-*` 類型不需要草稿文件，只報告、不自動啟用。想關掉 DSpark／MTP 以外的探測，把 `llama-oneclick.ps1` 頂部的 `$SPEC_AUTO = "auto"` 改成 `"off"`。

注：尚未在實機測試，首次啟動請留意自動測速的輸出數字。
