# گزارش اجرای پروژه LTFAD روی CPU

تاریخ اجرا: 2026-11-29

## ۱. محیط

| مورد | مقدار |
|---|---|
| سیستم‌عامل | Windows (VS Code) |
| مفسر | `venv\Scripts\python.exe` — Python 3.11.18 |
| PyTorch | `2.4.1+cpu` (نسخهٔ CPU) |
| `torch.cuda.is_available()` | `False` |
| وضعیت لاگ | `use_gpu: False` |
| Threads | 6 |

پیش‌نیازهای `requirements.txt` (numpy 1.26.4، pandas 2.2.2، scikit-learn 1.5.1، matplotlib 3.9.2،
statsmodels 0.14.2، tsfresh 0.20.3، hurst 0.0.5، arch 7.0.0) از قبل در `venv` نصب بودند.

> **نکته:** نسخهٔ `torch` در `requirements.txt` ذکر نشده و نسخهٔ نصب‌شده `2.4.1+cpu` است
> (مقاله `1.13.0` را پیشنهاد می‌کند، اما کد با نسخهٔ نصب‌شده بدون خطا اجرا شد).

## ۲. دیتاست‌ها

هر هفت دیتاست در `dataset/` موجود و کامل بودند (فایل‌های `_train.npy`، `_test.npy`، `_test_label.npy`):

| دیتاست | train | test | ابعاد |
|---|---|---|---|
| SVDB | 184319 | 46080 | تک‌متغیره |
| SKAB | 12450 | 5710 | ۸ کاناله |
| Genesis | 9732 | 6488 | ۱۸ کاناله |
| Dodgers / ECG / NAB / SensorScope | — | — | موجود |

## ۳. دستورهای اجرا

اجرای SVDB (مطابق `best_parameter.txt` و `run_svdb.bat`):

```powershell
venv\Scripts\python.exe main.py --dataset SVDB --data_path SVDB `
  --input_c 1 --output_c 1 --win_size 105 --local_size 20 --global_size 60 `
  --anormly_ratio 0.5 --r 0.3 --num_epochs 3 --batch_size 128
```

اجرای SKAB:

```powershell
venv\Scripts\python.exe main.py --dataset SKAB --data_path SKAB `
  --input_c 8 --output_c 8 --win_size 90 --local_size 5 --global_size 13 `
  --anormly_ratio 0.3 --r 0.1 --num_epochs 2 --batch_size 128
```

## ۴. نتایج ارزیابی (CPU)

### SVDB (تک‌متغیره، ۳ اپوک)

| معیار | مقدار |
|---|---|
| Accuracy | **0.9893** |
| Precision | **0.7036** |
| Recall | **0.7103** |
| F1-score | **0.7069** |
| MCC | 0.7015 |
| Affiliation Precision | 0.6857 |
| Affiliation Recall | 0.6950 |
| R-AUC-ROC | 0.7718 |
| R-AUC-PR | 0.6322 |
| VUS-ROC | 0.7516 |
| VUS-PR | 0.6124 |
| Threshold | 0.970983 |

زمان آموزش: 263.2s + 263.4s + 291.2s ≈ **818 ثانیه** (۳ اپوک).

### SKAB (چندمتغیره، ۸ کانال، ۲ اپوک)

| معیار | مقدار |
|---|---|
| Accuracy | **0.9261** |
| Precision | **0.9907** |
| Recall | **0.7980** |
| F1-score | **0.8840** |
| MCC | 0.8411 |
| Affiliation Precision | 0.5723 |
| Affiliation Recall | 0.8439 |
| R-AUC-ROC | 0.8682 |
| R-AUC-PR | 0.9171 |
| VUS-ROC | 0.8670 |
| VUS-PR | 0.9164 |
| Threshold | 0.989803 |

زمان آموزش: 140.7s + 126.0s ≈ **267 ثانیه** (۲ اپوک).

## ۵. فایل‌های خروجی

- `result/SVDB.log` و `result/SKAB.log` — لاگ کامل اجرا
- `result/SVDB.csv` و `result/SKAB.csv` — ردیف کامل معیارها
  (`index, accuracy, precision, recall, f1, mcc, aff_p, aff_r, auc_roc, auc_pr, vus_roc, vus_pr`)

## ۶. تغییر موضعی در کد

در `main.py` شاخهٔ `mode == 'train'` به‌جای فراخوانی `solver.train()` + `solver.test()`
از `solver.run()` استفاده می‌کند. نسخهٔ اصلی مخزن در این نقطه با `TypeError` متوقف می‌شود،
زیرا `Solver.train()` آرگومان اجباری `x_local, x_global` دارد. این اصلاح لازم است.
