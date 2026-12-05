# گزارش اجرای LTFAD روی CPU — دیتاست SVDB

تاریخ اجرا: 2026-11-29 — دستگاه: Intel Core i5-10400F (6C/12T)، 8 GB RAM، بدون GPU

## تنظیمات استفاده‌شده (از `best_parameter.txt`)

| پارامتر | مقدار |
|---|---|
| dataset / data_path | SVDB |
| win_size | 105 |
| local_size | [20] |
| global_size | [60] |
| d_model | 128 |
| batch_size | 128 |
| num_epochs | 3 |
| lr | 1e-4 |
| r | 0.3 |
| anormly_ratio | 0.5 |
| loss | MSE |

## نتیجه‌ی نهایی (پس از point-adjust، همان خروجی `solver.test()`)

| معیار | مقدار |
|---|---|
| Accuracy | 0.9893 |
| Precision | 0.7036 |
| Recall | 0.7103 |
| F1-score | 0.7069 |

معیارهای تکمیلی (`combine_all_evaluation_scores`):

| معیار | مقدار |
|---|---|
| pa_accuracy | 0.9893 |
| pa_precision | 0.7036 |
| pa_recall | 0.7103 |
| pa_f_score | 0.7069 |
| MCC_score | 0.7015 |
| Affiliation precision | 0.6857 |
| Affiliation recall | 0.6950 |
| R_AUC_ROC | 0.7718 |
| R_AUC_PR | 0.6322 |
| VUS_ROC | 0.7516 |
| VUS_PR | 0.6124 |

آستانه‌ی تشخیص (Threshold): **0.97098**

## زمان‌اجرا (CPU)

- epoch 1: 263.18s
- epoch 2: 263.38s
- epoch 3: 291.20s
- مجموع آموزش ≈ 13.6 دقیقه؛ کل اجرا (آموزش + سه پاس ارزیابی) ≈ 18 دقیقه

## تأیید اجرا روی CPU

- `torch 2.4.1+cpu` (wheel رسمی CPU از PyPI برای ویندوز)
- `torch.cuda.is_available() == False`
- در لاگ: `use_gpu: False`

## فایل‌های خروجی

- `result/SVDB.log` — لاگ کامل اجرا
- `result/SVDB.csv` — ردیف معیارها (ردیف دوم مربوط به همین اجرا است)
