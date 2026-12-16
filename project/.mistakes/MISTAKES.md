# CIS342 專案錯誤紀錄

> 本檔僅記錄 `cis342/project`（車牌辨識 LPR group project）發生的錯誤。
> 對應的全局紀錄：`C:/Users/honok/.copilot/mistake-log/MISTAKES.md`

---

## 📝 錯誤記錄

### 錯誤：改寫 markdown cell 時用固定索引，把內容寫進 code cell 並覆蓋掉另一個 cell

- **時間**：2026-02-XX（CIS342 LPR notebook 建置期間）
- **來源專檔**：cis342/project（CIS342 車牌辨識 LPR group project）
- **分類**：`假設錯誤` / `工具誤用` / `邏輯缺陷`
- **任務描述**：修改 `notebooks/lpr_dev.ipynb` 的 markdown cell（例如把 AI 使用聲明改成組員姓名劃分、把分工上移）
- **錯誤描述**：
  - 我用 `C = nb["cells"]` 拿到原始索引後，直接以 `setmd(C[13], ...)` 之類的固定索引寫入
  - 但前一步已經做過 cell 重排／插入，`C` 的索引與「畫面上看到的第 N 個 cell」已經不一致
  - 結果：(a) markdown 內容被寫進 `cell_type == "code"` 的 cell；(b) insert 造成索引位移，後續寫入把 `[EV-01]` 的 code cell 整個蓋掉
- **根本原因**：把「陣列索引」當成「穩定識別碼」在用，而 notebook 的 cell 順序正是我這幾輪在改的東西。沒有每次重新載入檔案、沒有用內容比對定位。
- **修正方式**：
  - 改為每次從檔案重新 `json.load`，並用**內容比對**定位 cell：
    ```python
    idx = next(i for i,c in enumerate(nb["cells"])
               if "".join(c["source"]).startswith("## AI 使用聲明（Ho Nok Hei）"))
    ```
  - 寫入前 assert `c["cell_type"] == "ma"`（markdown）
  - 修改後用 `nbformat.validate()` + 檢查 `cell id` 是否全唯一 + 印出所有 cell 標題清單核對
- **預防措施**：
  1. **Notebook 一律用「內容」定位 cell，不用索引**；索引只在同一次、同一個 list 物件內、且沒有 insert/delete 時才可用
  2. 寫入 markdown 前 assert 該 cell 的 `cell_type`
  3. 每次寫回後印出「索引 → cell_type → 首行標題」全表，人工核對數量與順序
  4. 結構性操作（重排、插入、刪除）與內容修改**分開兩次執行**
- **經驗教訓**：在會被自己重排的容器裡，索引是會過期的假設；能當識別碼的只有內容。


### 錯誤：重寫 markdown cell 後，舊版 cell 沒刪除，造成同一節出現兩份

- **時間**：2026-02-XX（CIS342 LPR notebook，AI 使用聲明改寫）
- **來源專檔**：cis342/project
- **分類**：`邏輯缺陷` / `過度簡化`
- **任務描述**：把「AI 使用聲明（Ho Nok Hei）」由 6 列改寫、並把「Li Chi Shing」改為空白模板
- **錯誤描述**：
  - 我先用「複製 → 修改 → 附加」的方式產生新版 AI 聲明 cell，但沒有刪掉舊的兩份
  - `nbconvert --execute` 成功、`nbformat.validate()` 也通過（格式沒問題），但 cell 數從 45 變成 47
  - 直到印出各 cell 首行標題才發現 `## AI 使用聲明（Ho Nok Hei）` 與 `## AI 使用聲明（Li Chi Shing）` 各出現兩次
- **根本原因**：把「驗證通過」等同於「內容正確」。validate 只檢查 nbformat schema，完全不檢查語意重複。我沒有在寫回後做「標題唯一性」檢查。
- **修正方式**：
  - 寫一段去重邏輯：以 markdown 的第一個 `## ` 標題為 key，重複者只保留第一次出現的
  - 修正後 cell 數回到 45，並重新 `nbconvert --execute` 確認 0 error cell
- **預防措施**：
  1. 修改既有節點應為 **in-place 覆寫 source**，不要「新增一份新的」再刪舊的
  2. 每次寫回後執行**標題重複檢查**：
     ```python
     heads = [next((l for l in "".join(c["source"]).splitlines() if l.startswith("## ")), None) for c in nb["cells"]]
     assert len(heads) == len(set(h for h in heads if h))
     ```
  3. 同時檢查 cell 總數是否符合預期（增删前後都要有預期值）
- **經驗教訓**：schema 驗證通過 ≠ 文件正確；結構性修改後必須驗「語意不變量」（數量、唯一性、順序），不能只驗格式。

---


### 錯誤：先開 'w' 再讀同一個檔案，導致檔案被清空

- **時間**：2026-11-20 11:49
- **來源專檔**：cis342/project（CIS342 車牌辨識 LPR group project）
- **分類**：`邏輯缺陷` / `路徑錯誤` / `工具誤用`
- **任務描述**：在 `notebooks/AI_EDIT_LOG.md` 回填 commit hash（把 `PLACEHOLDER` 換成實際 hash）
- **錯誤描述**：
  - 寫成單行：
    ```python
    io.open(p,"w",encoding="utf-8").write(io.open(p,encoding="utf-8").read().replace("PLACEHOLDER","65b4913"))
    ```
  - Python 求值順序：先建立 `open(p,"w")` 物件（**此刻檔案已被 truncate 成 0 bytes**），才去執行 `open(p).read()`
  - 結果讀到空字串，寫回空字串 → **整個 68 行的紀錄檔被清空**
  - 而 commit 仍成功（`1 file changed, 68 deletions(-)`），若沒看 stat 就會直接進歷史
- **根本原因**：在同一個運算式裡同時做「寫入開檔」與「讀取同檔」。`'w'` 模式開檔即截斷，這是 Python 的基本行為，我卻用單行鏈式寫法把它藏起來了。
- **修正方式**：
  - 先 `git checkout 65b4913 -- project/notebooks/AI_EDIT_LOG.md` 還原
  - 改成分離步驟：
    ```python
    text = io.open(p, encoding="utf-8").read()   # 先完整讀
    text = text.replace(...)                      # 在記憶體中處理
    io.open(p, "w", encoding="utf-8").write(text) # 最後才寫
    ```
  - 並在寫入前後印出字元數（`before: 2316 -> after: 2312`）作為斷言依據
- **預防措施**：
  1. **讀檔與寫檔永遠分成兩個語句**，絕不在同一個運算式裡同時出現
  2. 要保證安全就用 `io.open(p, "r+")` 或先寫暫存檔再 `os.replace()`
  3. **每次 commit 後檢查 `git show --stat`**：若出現「只有刪除、沒有新增」且數量很大，就是內容被清空的徵兆
  4. 對「只做字串替換」的操作，可以加 assert 確認替換前後的長度差異合理
- **經驗教訓**：`open(p, 'w')` 是**破壞性操作**，它與讀取同一個檔案不能放在同一個運算式裡 —— Python 的求值順序會讓你先清空檔案，再讀到空白。


### 錯誤：commit 後未檢查 stat，讓「清空檔案」的變更進入歷史

- **時間**：2026-11-20 11:49
- **來源專檔**：cis342/project
- **分類**：`過度簡化` / `工具誤用`
- **任務描述**：將 commit hash 回填至 `AI_EDIT_LOG.md` 並 commit
- **錯誤描述**：
  - commit 輸出 `1 file changed, 68 deletions(-)`，**只有刪除沒有新增**
  - 我當下仍回報「backfilled」並繼續下一步，直到下一輪才因為好奇而發現
- **根本原因**：把 `git commit` 的成功訊息（有 commit hash）等同於「變更內容正確」。實際上 git 只負責記錄，不負責判斷內容合不合理。
- **修正方式**：從 `65b4913` 還原檔案，重新以「先讀後寫」方式回填，並再次驗證行數（68 行）
- **預防措施**：
  1. **看到 `N deletions(-)` 而 `insertions(+)` 為 0 或明顯偏少時，必須先 `git show --stat` / `git show HEAD -- <file>` 檢查**
  2. 對「只改一兩個字」的操作，預期 diff 應該是小幅增減；若顯示大量刪除就是異常
  3. 重要檔案在同一次操作前後都應記錄行數或大小
- **經驗教訓**：git 的成功只代表「已記錄」，不代表「記錄了正確的東西」；`--stat` 是免費的防呆檢查，不該跳過。

### 錯誤：`edit` 工具把 new_str 的縮排加寬，造成 IndentationError

- **時間**：2026-11-29 13:40
- **來源專檔**：cis342/project（bridgekit v4 重寫）
- **分類**：`工具誤用` / `邏輯缺陷`
- **任務描述**：以 `edit` 工具修改 `tools/bridgekit/runtime.py`、`cli/__init__.py`、`cli/cmd_migrate.py`、`tools/test_bridge.py`
- **錯誤描述**：
  - 對深層縮排（12 空格以上）的區塊做 `old_str`/`new_str` 取代後，寫入檔案的縮排比預期多出 4 空格
  - 結果是一連串 `IndentationError: unexpected indent`，而且錯誤行號與我的認知不符，浪費好幾輪才定位
- **根本原因**：`edit` 在處理含前導空白的多行字串時，縮排被再次套用（推測依 old_str 首行縮排重新 indent 整段）。我預設它會逐字元忠實取代，實際上不是
- **修正方式**：
  - 改用 Python 腳本做字串取代後 `ast.parse()` 驗證再寫檔：
    `t = t.replace(old, new); ast.parse(t); io.open(p,"w",encoding="utf-8",newline="
").write(t)`
  - 深層縮排的整段重寫改用 `create` 整檔重建
- **預防措施**：
  1. 縮排敏感的檔案（Python）**優先用腳本 + `ast.parse` 驗證**，不要用 `edit` 做大段多行取代
  2. 用完 `edit` 立刻 `py -c "import ast;ast.parse(...)"` 驗證，不要等跑測試才發現
  3. 若 `edit` 後出現 IndentationError，第一件事是 `view` 實際內容，不要憑記憶推斷哪裡錯
- **經驗教訓**：文字編輯工具不是「逐字元取代」，對縮排敏感的語言要用能驗證語法的寫檔方式。

### 錯誤：PowerShell `Set-Content -NoNewline` 配字串陣列，把整個檔案壓成一行

- **時間**：2026-11-29 13:52
- **來源專檔**：cis342/project
- **分類**：`工具誤用` / `路徑錯誤`
- **任務描述**：修補 `tools/bridgekit/cli/__init__.py` 的縮排錯位
- **錯誤描述**：
  - 用 `Set-Content -Path x -Value $lines -NoNewline` 想「逐行寫回不換行」
  - `$lines` 是陣列時，`-NoNewline` 讓 PowerShell 把**整個陣列串接成一行**寫入
  - 檔案從 ~200 行變成 1 行，只能整檔重建
- **根本原因**：誤解 `-NoNewline` 的語意（它是「輸出不附加結尾換行」，不是「不加分隔」），且對陣列輸入的行為沒先驗證
- **修正方式**：改用 .NET API 一次寫入完整字串：
  `[System.IO.File]::WriteAllText($path, $body, (New-Object System.Text.UTF8Encoding($false)))`
- **預防措施**：
  1. 寫檔案一律用 `[System.IO.File]::WriteAllText`，不要用 `Set-Content`/`Out-File` 拼陣列
  2. 破壞性寫檔前先 `Copy-Item` 備份，或先寫到 `.tmp` 再 `Move-Item -Force`
  3. 寫完立刻 `Get-Content | Measure-Object -Line` 確認行數沒有異常
- **經驗教訓**：`-NoNewline` 是「結尾不換行」，不是「不要分隔符」；批次寫檔用 .NET API 最不會出事。

### 錯誤：`create` 工具吃掉檔案第一行的前導空白

- **時間**：2026-11-29 13:58
- **來源專檔**：cis342/project
- **分類**：`工具誤用`
- **任務描述**：用 `create` 建立 `bridgekit/adapters/notify.py`
- **錯誤描述**：檔案內容第一行原本要保留縮排（例如 `    def ...` 或刻意留白的常數區塊），寫入後該行的前導空白消失
- **根本原因**：`create` 在拼接內容時推測有 strip 首行的行為；我假設它逐字寫入
- **修正方式**：改用 `[System.IO.File]::WriteAllText` 寫入，並先 `Test-Path` 避免覆蓋
- **預防措施**：需要精確保留格式（縮排、BOM、行尾）的檔案，一律用 `WriteAllText` 建立
- **經驗教訓**：不同寫檔工具對空白處理不同，格式敏感的檔案用最低階 API。

### 錯誤：`Runtime` 的資料根目錄沒有凍結，跨 home 測試時讀到別人的身分

- **時間**：2026-11-29 14:33
- **來源專檔**：cis342/project
- **分類**：`邏輯缺陷` / `假設錯誤`
- **任務描述**：寫 `TestNodeAndSync`（兩個 `BRIDGE_HOME` 同時存在、各自起節點）
- **錯誤描述**：
  - `Runtime` 每次呼叫 `config.identity_path()` / `state_path()` 都重新讀環境變數 `BRIDGE_HOME`
  - 測試把 `BRIDGE_HOME` 切到 B 之後，早先建立的 A runtime 的 `identity` 變成 B 的身分
  - 症狀：`/health` 回傳 `member=shing`，但那個伺服器是 A 的
- **根本原因**：把「可變的全域環境」當成「物件狀態」使用。單一身分時看不出來，多 home 才爆
- **修正方式**：
  - 新增 `config.Paths`（凍結 root 的路徑物件），`Runtime.__init__` 取一次 `self.paths = config.paths()`
  - 所有 runtime 內的路徑改用 `self.paths.*`；`JsonlStore(self.paths.channels)`；注入器 `build_injector(cfg, root)` 也吃 root
  - 修正後 47 個測試全綠
- **預防措施**：
  1. 物件在建構時就固定它的資料來源，不要在方法裡重讀環境變數
  2. 任何「全域可變」都當成注入參數傳進去，測試才隔離得乾淨
  3. 寫多實例測試（兩個 home、兩個 store）比讀程式碼更容易抓出這類耦合
- **經驗教訓**：一個物件 = 一個資料根目錄。環境變數只在最外層讀一次。

> 補記（同一工作階段再次發生）：`edit` 在 `cli/cmd_sync.py` 又造成整段縮排錯位，
> 把 `code = out(...)` 縮進 `if not result["errors"]:` 之下，導致「有錯誤時函式回傳 None、
> 退出碼永遠是 0」。測試沒抓到（沒有涵蓋「全部 peer 離線」的退出碼），是人工看輸出才發現。
> **教訓追加**：`edit` 之後除了 `ast.parse`，還要確認「該在函式最外層的語句沒有被縮進去」——
> 語法合法不代表語意正確。

### 錯誤：`str.replace(old, new, 1)` 命中了不該命中的位置

- **時間**：2026-11-29 14:50
- **來源專檔**：cis342 project / `tools/bridgekit/node.py`、`shared/bridge/README.md`
- **分類**：`過度簡化` / `工具誤用`
- **任務描述**：為 v4 節點加「v1 client 收 426」提示，以 Python 字串替換方式改 `node.py`；另在 README 將「從 v1 升級」改成子段。
- **錯誤描述**：
  - 第一個：想在 `/health` 的 payload 加 `min_client`，用 `replace('"proto": config.PROTO_VERSION,', ..., 1)`。
    但同一字串在 `manifest_of()` 裡更早出現 → 補下到 `manifest_of`，
    `/health` 完全沒改到。測試回 `KeyError: 'min_client'`。
  - 第二個：README 用 `replace('## 從 v1 升級\n', 新大段, 1)`。新大段自帶標題，
    結果舊標題被換掉、但舊內文變成一段沒有標題的孤兒段落。Markdown 不會報錯。
  - `ast.parse()` 兩次都過（語法合法），所以自動驗證沒擋下來。
- **根本原因**：假設「這個字串在檔案裡只有一個，或者第一個就是我要的那個」。
  但 `port`/`proto` 這類樣板 payload 字段會在多個函式裡重複出現。另外把「標題」當作可以安全單独換掉的東西。
- **修正方式**：
  - 改成用**多行完整區塊**當 `old`（含 `ident = self.runtime.identity or {}` 這行），保證唯一。
  - 修正前：`t.replace('"proto": config.PROTO_VERSION,', ..., 1)`
  - 修正後：`assert old_health in t` 先確認存在且唯一（`t.count(old) == 1`），再換。
  - README 改成：先定位「標題 + 它的紧接內文」一起當 `old`，不單独換標題。
- **防御措施**：
  1. 寫任何 `replace` 前先數次數：`assert t.count(old) == 1`。不是 1 就拓寬 `old`。
  2. 不要拿「一行字段定義」當 anchor；拿「函式簽名》或「前後幾行上下文」。
  3. 檔案結構（標題層級）的改動，改完要重新列出標題清單回驗（`Select-String '^#{2,3} '`）。
  4. 「語法通過」不等於「改對地方」。語法檢查只能擋 `SyntaxError`，擋不下字串命中錯誤。
- **經驗教訓**：字串替換的危險不在「找不到」（會報錯），而在「找到錯的那一個」（不會報錯）。

### 錯誤：報告數字寫入前未逐項以腳本回算，產生 12 處自相矛盾的數字

- **時間**：2026-12-13 13:20
- **來源專檔**：cis342
- **分類**：`邏輯缺陷` / `過度簡化`
- **任務描述**：`REPORT_zh.md` 定稿前的數字校對
- **錯誤描述**：整份報告有 12 處數字或措辭與實測不符，最有代表性的是 §4.6 把「28 張不輸出」寫成「27 張被門檻攔下 + 1 張走 `detect_cn` 不產生裁切圖」。實測 `detect_cn` 那張（`FV4026`）**有輸出**（`粤Z4026港`），真正的第 28 張是 `PY7567`：通過門檻、切出校正圖，但兩路 OCR 都吐空字串。另外 §4.4 把 67.7% 標成「顏色法上限」，實測顏色法只有 62/99 = 62.6%，67.7% 是加入深色產生器後的**聯集**上限。
- **根本原因**：多數數字是早期版本（不同常數、不同候選集）量測後沿用，後續改動只重跑了主結果，沒有回頭重算引用這些數字的段落。加上「91 − 27 − 1 = 63」這類算術先寫結論再湊分項，把「未輸出的 28 張」硬拆成兩個看起來合理的原因。
- **修正方式**：把所有表格數字重新以 pickle／腳本輸出對帳，逐項改寫：
  - 修正前：「27 張被門檻攔下、1 張走 `detect_cn` 不產生裁切圖」
  - 修正後：「27 張未達 0.50（路徑 `none`）+ 1 張 `PY7567` 通過門檻但 OCR 吐空」
  - 修正前：`| 產出裁切圖 | 71 | … |` 與 `| 改動前的裁切圖 | 72 | … |`（分母 71 vs 72 混用，得到假的 +10.7 pt）
  - 修正後：拆成「有輸出 71」「改動後校正圖 72」「改動前校正圖 72」三列，同口徑為 +9.7 pt（校正圖）與 +7.2 pt（有輸出）
  - 修正前：`| 基準（顏色遮罩） | 67.7%（67/99） | 顏色法的物理上限 |`
  - 修正後：`| 基準（僅顏色遮罩） | 62.6%（62/99） |`，另列聯集上限 67/99
- **預防措施**：① 每個要寫進報告的數字，寫的當下就從 pickle 印一次，不要憑上一輪的記憶；② 引用舊量測時，先確認該量測的常數與現行版本相同；③ 分項數字相加必須等於總數，若湊不出來就是分項假設錯了，要重查而不是改措辭；④ 同一份文件裡「分母不同的百分比」一律標明分母。
- **經驗教訓**：報告最容易出錯的不是算錯，而是**多個各自正確的數字被放進同一個比較**。只要兩個百分比的分母定義不同，相減就是無意義的；這種錯誤在文件裡讀起來完全通順，只有拿原始資料重算才會抓到。

### 錯誤：用 text node Range 量測程式碼行寬，得到「無溢出」的假結論

- **時間**：2026-12-16 16:05
- **來源專檔**：cis342
- **分類**：`工具誤用` / `過度簡化`
- **任務描述**：`REPORT_zh.md` / `REPORT_en.md` 交付前檢查，確認 code block 的長行在 A4 寬度下不被裁掉
- **錯誤描述**：用 `document.createRange()` 逐個 `textNode` 量行寬，回報「3 個程式碼區塊無水平溢出」，但實際 `pre.scrollWidth` 是 676 px 而 `clientWidth` 只有 556 px（英文版 Appendix A 有 3 行、中文版 1 行超出，PDF 會裁字）。前一次回報的 `maxLineW` 450/470 其實只量到片段。
- **根本原因**：Pandoc 的語法高亮把每行拆成多個 `<span id="cb2-N">` 與內層 span，一個 text node 只是一段片段；Range 量的是該片段的寬度，不是整行的寬度。單看「最大節點寬度」永遠比實際行窄。
- **修正方式**：
  - 改用 `pre.scrollWidth > pre.clientWidth`（真溢出判準），
  - 或逐行 `<span id="cbN-M">` 的 `getBoundingClientRect().width`（一行一個 span）。
  - 修正前：`（Range 逐 text node 量）maxLineW 450 → 無溢出`
  - 修正後：`scrollWidth 676 > clientWidth 556 → 溢出 3 行`；縮短/換行後 `556 == 556`
- **預防措施**：
  1. 判斷元素內容溢出，一律用 `element.scrollWidth > element.clientWidth`（或 `scrollHeight/clientHeight`），不要自己逐 text node 加總。
  2. 若元素有 `white-space: pre` 與 `overflow: visible`（腳本產生的 `.sourceCode` 會蓋掉 `pre{overflow-x:auto}`），滾動條不會出現，溢出只反映在 `scrollWidth`。
  3. 量測完要再用 `pdf.text` 抽字串核對「長行的行尾字」是否還在，確認不是被頁面裁掉。
- **經驗教訓**：量測方法錯的時候，會得到一個「通過」的結果而完全不自覺——比沒有檢查更危險。凡是自己寫的檢查，先用一個已知會失敗的樣本確認它真的會報錯。
