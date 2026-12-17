# 病理影像四類分割（ML Final Project）

標籤：`0=其他`、`1=侵襲性腫瘤`、`2=原位癌`、`3=正常腺體`、`255=忽略`。
Train 用來訓練，Validation 用來選模型和 checkpoint，Test 只在最後評估一次。

## 檔案

| 檔案 | 用途 |
|---|---|
| `train.py` | 訓練。每個 epoch 在 Validation 上算 mIoU，存 `best.pt`（最佳）和 `last.pt`（可接續訓練） |
| `predict.py` | 對 val／test 每張 patch 輸出同名的 512×512 單通道 PNG（有效區域為 0–3，無效區域為 255） |
| `evaluate.py` | 比對預測和標籤，輸出各類 IoU／Dice／Precision／Recall、mIoU、混淆矩陣 |
| `predict_sw.py` | 重疊滑動視窗推論：讀完整 ROI，用視窗滑動預測、高斯加權融合，再切回官方 patch 輸出（格式同 `predict.py`，預設存到 `<ckpt 資料夾>/sw/pred_<split>`） |
| `stitch.py` | 依 `patch_manifest.csv` 把 patch 預測拼回完整 ROI，產生「原圖／標籤／預測／錯誤」對照圖和每個 ROI 的分數（用來挑成功和失敗案例） |
| `seg/` | 資料讀取與增強、loss、評估指標、模型建立；`seg/roi.py` 是改動 4 用的 ROI 隨機裁切與滑動視窗驗證 |
| `kaggle_train.ipynb` | Kaggle 上的訓練範本 |

## 環境

本機（Windows，RTX 3050 Laptop 4GB）：

```powershell
python -m venv D:\ML_Final\venv
D:\ML_Final\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
D:\ML_Final\venv\Scripts\python.exe -m pip install -r requirements.txt
```

實際版本：Python 3.11、PyTorch 2.5.1+cu121、segmentation-models-pytorch 0.6.0。
Kaggle 和 Colab 已內建 PyTorch，只要 `pip install segmentation-models-pytorch`。

## 資料路徑

Dataset.zip 裡面還有兩個 zip（`TIGER_4class_patches512_student_v5.zip`、`TIGER_4class_fullROI_student_v5.zip`），兩個都解壓縮到同一個位置，會合併成 `TIGER_4class_student/`。`--data-root` 指向這個資料夾：

```
TIGER_4class_student/
  patches/{train,validation,test}/{images,masks,valid_masks}/<patch_id>.png
  rois/{train,validation,test}/{images,masks,valid_masks}/<roi_id>.png
  {train,validation,test}_patch_ids.txt   官方固定切分清單（程式用這份）
  patch_manifest.csv                      每張 patch 所屬 ROI、座標 x/y、裁切大小、各類像素數
  roi_manifest.csv                        每個 ROI 的大小、來源機構、各類像素數
```

## 資料分布（由 manifest 統計）

| 類別 | 像素占比 | 含該類的 patch | 含該類的 ROI（Train／Val／Test） |
|---|---|---|---|
| 0 其他 | 63% | 97% | 198／46／43 |
| 1 侵襲性腫瘤 | 33% | 66% | 156／35／33 |
| 2 原位癌 | 3.3% | 8% | 25／7／5 |
| 3 正常腺體 | 0.8% | 4% | 33／7／9 |

三個 split 的類別比例幾乎相同。原位癌和正常腺體在 Val／Test 只出現在 5～9 個 ROI，所以這兩類的分數波動很大。影像來自 TCGA（151）、RUMC（81）、JB（56）三個來源，染色有差異。

## 指令

以下 `$R` 代表資料根目錄，本機是 `D:/ML_Final/Dataset/TIGER_4class_student`。

```powershell
# Baseline：U-Net + ResNet34（ImageNet 預訓練），Cross-Entropy
python train.py --data-root $R --exp baseline

# 改動 1：loss → 加權 CE + Dice
python train.py --data-root $R --exp wce_dice --loss wce_dice

# 改動 2：取樣 + 增強 → 過採樣含原位癌／正常腺體的 patch，加 RGB 顏色增強（模擬 H&E 染色差異）
python train.py --data-root $R --exp rare_aug --loss wce_dice --sampler rare --color-jitter 0.1

# 改動 3：架構 → SegFormer-B1（其餘同改動 2）
python train.py --data-root $R --exp segformer_b1 --arch Segformer --encoder mit_b1 --loss wce_dice --sampler rare --color-jitter 0.1

# 改動 4（最終模型）：視野 → 從 Train 完整 ROI 隨機裁 1024×1024 訓練（模型、loss、顏色增強同改動 3；取樣、batch、Validation 方式不同，見下方註解）
#   --roi-rare-frac 0.33 取代 --sampler rare：1/3 的裁切放在原位癌／正常腺體附近
#   --batch-size 2：1024 裁切每批 2 張，像素量等於 512 patch 的 8 張
#   --val-mode sw：每個 epoch 用 1024 視窗（步長 512）滑動預測完整 Val ROI，再切回官方 patch 算 mIoU
python train.py --data-root $R --exp segformer_b1_roi1024 --arch Segformer --encoder mit_b1 --loss wce_dice --color-jitter 0.1 --roi-crop 1024 --roi-rare-frac 0.33 --batch-size 2 --val-mode sw --val-window 1024 --val-stride 512

# 中斷後接續（其他參數要和原本一樣）
python train.py --data-root $R --exp baseline --resume

# 推論、評估、拼回 ROI（--split 可用 val 或 test；test 只在全部設定定案後跑一次）
python predict.py  --data-root $R --ckpt D:/ML_Final/runs/baseline/best.pt --split val
python evaluate.py --data-root $R --split val --pred D:/ML_Final/runs/baseline/pred_val
python stitch.py   --data-root $R --split val --pred D:/ML_Final/runs/baseline/pred_val

# 滑動視窗推論（報告的主要結果）：Baseline、改動 1–3 用 512 視窗、步長 256
python predict_sw.py --data-root $R --ckpt D:/ML_Final/runs/segformer_b1/best.pt --split val --window 512 --stride 256
python evaluate.py   --data-root $R --split val --pred D:/ML_Final/runs/segformer_b1/sw/pred_val
python stitch.py     --data-root $R --split val --pred D:/ML_Final/runs/segformer_b1/sw/pred_val

# 改動 4 用和訓練裁切一樣大的 1024 視窗、步長 512（繳交的 test 預測就是這個 sw/pred_test）
python predict_sw.py --data-root $R --ckpt D:/ML_Final/runs/segformer_b1_roi1024/best.pt --split test --window 1024 --stride 512 --batch-size 4
python evaluate.py   --data-root $R --split test --pred D:/ML_Final/runs/segformer_b1_roi1024/sw/pred_test
python stitch.py     --data-root $R --split test --pred D:/ML_Final/runs/segformer_b1_roi1024/sw/pred_test
```

上面每組的參數都和實際跑的一致，可以對照各實驗資料夾裡的 `config.json`。

每次實驗的輸出（`runs/<exp>/`）：`best.pt`、`last.pt`、`config.json`、`log.csv`（每個 epoch 的 loss 和 Val 各類 IoU，可直接畫學習曲線）、`pred_<split>/`、`metrics_<split>.json`、`roi_<split>/`（拼好的 ROI、對照圖、`roi_metrics.csv`）。

輸出資料夾會自動判斷：Kaggle 是 `/kaggle/working/runs`，Colab（有掛載 Drive）是 `/content/drive/MyDrive/ML_Final/runs`，本機是 `D:/ML_Final/runs`。

## 評估指標

- 混淆矩陣累加整個 split 所有有效像素（標籤 255 或 valid mask 為 0 的像素不算），再算各類 IoU、Dice、Precision、Recall。
- **主要指標是 mIoU**（四類 IoU 平均）。這份資料類別非常不平衡，pixel accuracy 會被「其他」和「侵襲性腫瘤」主導，所以不能拿它當主指標。
- 某一類在標籤和預測裡都沒出現時記為 NaN，不列入平均。

## 預設訓練設定

AdamW（lr 3e-4，weight decay 1e-4），1 個 epoch 線性 warmup 後 cosine 衰減，batch 4，完整 512×512，AMP 混合精度，最多 40 個 epoch。Validation mIoU 連續 10 個 epoch 沒進步就提早停止。資料增強是隨機 90 度旋轉和翻轉；加 `--color-jitter` 才會開顏色增強：在 RGB 空間把各通道和對比隨機縮放 ±j、亮度平移 ±j/2（`--color-jitter 0.1` 即通道與對比 ±10%、亮度 ±5% 的 0–255 範圍），用來模擬不同醫院的 H&E 染色差異；不是在 H&E 染劑空間做的 stain augmentation。
例外是改動 4：改用 Train ROI 隨機裁切的 1024×1024 訓練（`--roi-crop 1024`），batch 2，每個 epoch 896 張裁切（像素量等於 3,583 個 patch），不用 `--sampler rare`，改由 `--roi-rare-frac 0.33` 讓 1/3 的裁切落在原位癌／正常腺體附近；每個 epoch 的 Validation 用 1024 視窗、步長 512 滑動預測完整 ROI 再切回官方 patch 計分。
本機（RTX 3050 Laptop）實測 U-Net-R34 一個 epoch（含 Validation）約 200 秒，40 個 epoch 約 2.2 小時。

## 資料來源與授權

資料為 TIGER challenge 的課程衍生資料（https://tiger.grand-challenge.org/Data/）。標註和 RUMC／JB 影像採用 CC BY-NC 4.0 授權，TCGA 影像沿用原始資料的權利。詳見資料包內的 `SOURCES_AND_LICENSE.txt`。

## 預訓練權重與工具來源

- encoder 用 ImageNet 預訓練權重，透過 [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 從 HuggingFace `smp-hub` 下載。
- 使用 PyTorch、NumPy、Pillow 和 tqdm。
