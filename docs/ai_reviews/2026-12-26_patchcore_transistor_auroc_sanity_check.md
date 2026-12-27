# PatchCore Transistor Image AUROC/AP = 1.0 Sanity Check 報告

- **日期**：2026-12-26
- **工具**：Antigravity
- **目的**：針對既有兩筆 `PatchCore`（`transistor`）實驗結果出現 `Image AUROC = 1.0`、`Image AP = 1.0` 進行唯讀異常排查（Data Leakage、標籤方向、分數分布、隨機性與定位指標核對）。
- **方式**：唯讀程式碼與資料檢查＋一次性唯讀診斷執行（未修改任何程式碼、`outputs/results/` 或 `outputs/visualizations/` 檔案）。

---

## 1. 結論

**未發現 Data Leakage、標籤反轉或指標計算錯誤。** `Image AUROC = 1.0` / `Image AP = 1.0` 符合 MVTec-AD `transistor` 類別上 PatchCore 的合理表現區間，但**不代表模型已達完美**，且受 `KCenterGreedy` 未固定隨機種子影響，實際分數在 `0.99875 ~ 1.0000` 之間微幅浮動。

---

## 2. 資料集與洩漏檢查（`D:\datasets\mvtec-ad`）

- `train` 樣本數：`213`（全為 `good`）
- `test` 樣本數：`100`（`good`: 60、`damaged_case`: 10、`misplaced`: 10、`bent_lead`: 10、`cut_lead`: 10）
  - 符合 MVTec-AD 官方 `transistor` 資料切分。
- Train / Test 檔案路徑重疊數：**`0`**
- Train / Test 影像內容 MD5 重疊數：**`0`**

---

## 3. 模型推論與指標邏輯檢查

- `memory_bank` shape：`(16699, 384)`（`resnet18`, `layers=['layer2', 'layer3']`, `img_size=(224, 224)`, `sampling_ratio=0.1`）
- 推論期間 `memory_bank` 是否被修改：**`False`**（無測試資料滲漏）
- 反轉標籤（`1 - y`）計算 Image AUROC：**`0.00125`**（標籤方向正確）
- 預測分數唯一值數量：**`100 / 100`**（非退化常數分數）

---

## 4. 實際診斷分數分布與三次結果對照

### 4.1 三次結果比較

| 紀錄 | Image AUROC | Image AP | Pixel AUROC | Pixel AP |
|---|---:|---:|---:|---:|
| CSV Run 1 (`2026-12-25 16:46:45`) | `1.00000` | `1.00000` | `0.97812` | `0.67319` |
| CSV Run 2 (`2026-12-25 17:52:30`) | `1.00000` | `1.00000` | `0.97879` | `0.67754` |
| 本次唯讀診斷（2026-12-26） | `0.99875` | `0.99818` | `0.97829` | `0.67511` |

*註：本次診斷未寫入 `outputs/results/`，原始 CSV / JSON 保持不變。*

### 4.2 本次診斷分數統計

- `good` (n=60)：min `9.0060` / median `10.4314` / max `12.2610` / mean `10.4363` / std `0.6804`
- 異常總體 (n=40)：min `11.8932` / median `13.7349` / max `22.3877` / mean `14.7440` / std `2.3757`
- 分離間距（`min_anomaly - max_normal`）：**`-0.3678`**（有 3 / 2,400 對正常與異常分數重疊交叉，`(2400 - 3) / 2400 = 0.99875`）
- Top 5 正常分數：`[11.4494, 11.8027, 11.8123, 11.9706, 12.2610]`
- Bottom 5 異常分數：`[11.8932, 12.0815, 12.2814, 12.5153, 12.6702]`

各瑕疵類別分數區間：

| 類別 | 樣本數 | 最小分數 | 最大分數 |
|---|---:|---:|---:|
| `good` | 60 | `9.0060` | `12.2610` |
| `damaged_case` | 10 | `11.8932` | `16.5721` |
| `misplaced` | 10 | `12.5153` | `22.3877` |
| `cut_lead` | 10 | `12.7791` | `16.6279` |
| `bent_lead` | 10 | `12.8345` | `18.1429` |

---

## 5. 關鍵解讀與面試重點

1. **文獻基準一致**：`transistor` 屬對齊良好、結構缺陷明顯的類別；原論文 PatchCore（CVPR 2022，Wide ResNet-50-2）在 `transistor` 的 Image AUROC 約 **99.9%**（部分設定可達 100%），Pixel AUROC 約 **96–98%**。
2. **隨機性來源**：`PatchCoreAdapter` 內呼叫的 `KCenterGreedy` 未固定隨機種子，造成每次 10% coreset sampling 有微幅差異；在邊界分數緊貼時，Image AUROC 會落於 `0.99875 ~ 1.0000`。
3. **「1.0 ≠ 完美」**：
   - `test` 僅 100 張（60 正常 × 40 異常 = 2,400 對），單次排名交換即影響 `1/2400 ≈ 0.00042`。
   - 邊界 margin 偏窄（尤其 `damaged_case` 與最高分 `good` 接近），對 domain shift 與未知缺陷未必穩健。
   - **Pixel-level 定位仍有明顯空間**：背景正常像素佔多數使 `Pixel AUROC ≈ 0.978`，但 `Pixel AP ≈ 0.675`。
   - 尚未測試較困難類別（如 `screw`、`cable`、`capsule`、`grid`）。

---

## 6. 後續建議

- 在 `PatchCoreAdapter` 或實驗入口提供固定隨機種子（reproducibility seed）。
- 擴充評估至較困難的 MVTec-AD 類別以檢視泛化與瓶頸。
- 視需求補充異常熱圖（anomaly heatmap）視覺化，檢視 `Pixel AP ≈ 0.675` 的具體誤報／漏報區域。

## Resolution Status

| Finding | Status | Current result |
|---|---|---|
| AUROC=1.0 的資料洩漏與指標錯誤疑慮 | Closed | Review 未發現 data leakage 或 label direction error |
| 固定 seed 與跨類別泛化 | Pending | 已加入 PaDiM seed，完整跨類別 benchmark 尚未完成 |
## Resolution Status — Current (2026-12-27)

| Finding | Status | Evidence |
|---|---|---|
| AUROC=1.0 leakage/label-direction concern | Done | Historical sanity-check conclusion remains closed; current suite passes 116 tests. |
| PatchCore reproducibility seed | Accepted limitation | PatchCore still does not expose/fix a seed; this is documented as a known limitation. |
