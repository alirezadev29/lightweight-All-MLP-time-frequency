# نوآوری ۱ — Sparse Graph Correlation روی LTFAD

ماژول گراف سبک، بدون هیچ کتابخانهٔ خارجی (`torch_geometric` / `dgl`)، فقط با `einsum`.
هدف: افزودن روابط همبستگی بین سنسورها به مدل، با حفظ قید «CPU-only» و «سبک بودن».

## ۱. فایل‌ها

### `data_factory/graph_builder.py`

| تابع | کار |
|---|---|
| `build_graph(data, mode, threshold, ...)` | `mode='sensor'`: ماتریس همبستگی پیرسون بین سنسورها روی دادهٔ train؛ `mode='temporal'` یا تک‌سنسوره: ماتریس همانی |
| آستانه‌گذاری | `\|r\| < threshold` → صفر (تُنُک‌سازی) |
| self-loop | قطری = ۱ |
| نرمال‌سازی | جمع سطرها = ۱ (رفتار تصادفی روی یال‌ها) |
| `graph_summary(adj)` | گزارش shape / تعداد غیرصفر / چگالی برای لاگ |

خروجی: دیکشنری `{'0': A}` با `A` از جنس `numpy.float32` و ابعاد `[num_sensors, num_sensors]`.

### `model/graph_conv.py`

- `GraphFeatureFusion.prepare(...)` — اختلاط کانال‌ها:
  `out[b,l,i,n] = Σ_j A[i,j] · x[b,l,j,n]` با `einsum('ij,bljn->blin')`
  (همان عملیات برای شاخهٔ local و global، هم در دامنهٔ زمان و هم فرکانس).
- `GraphFeatureFusion.merge(...)` — ترکیب دروازه‌دار (gated residual):
  `out = σ(g) · new + (1-σ(g)) · ref`
  که `ref` برای شاخهٔ `series` برابر `in_num` (بُعد global) و برای شاخهٔ `prior`
  برابر `in_size` (بُعد local) است تا ابعاد هم‌خوان بمانند.
- **تنها پارامتر قابل‌آموزش این ماژول یک اسکالر `gate` است.** ماتریس مجاورت پارامتر نیست
  و آموزش نمی‌بیند.

### `solver.py`

- `Solver.build_graph()` در `__init__` (قبل از `build_model`) اجرا می‌شود و
  ماتریس مجاورت را از split آموزش می‌سازد.
- دادهٔ train از `train_loader.dataset.train` خوانده می‌شود (نه با unpack کردن batch)،
  بنابراین نه خطای `too many values to unpack` رخ می‌دهد و نه RNG شافل مصرف می‌شود.
- ماتریس در `checkpoints/<dataset>_adjacency_0.npy` ذخیره می‌شود.
- چاپ تعداد پارامترها: `Parameters: total=..., graph=..., base=...`.

### `main.py`

```text
--use_graph True|False   فعال/غیرفعال کردن شاخهٔ گراف (پیش‌فرض: True)
--graph_mode auto|sensor|temporal|off
--graph_threshold 0.5    آستانهٔ |r| برای تُنُک‌سازی
--graph_gate 1.0         مقدار اولیهٔ دروازه (پیش‌فرض sigmoid(1)=0.731)
--graph_abs / --graph_self_loops / --graph_norm  ۰ یا ۱
```

## ۲. تعداد پارامترهای اضافه‌شده

| دیتاست | سنسور | پارامتر پایه | پارامتر گراف | سهم |
|---|---|---|---|---|
| SVDB | 1 | 62,448 | **1** | 0.002% |
| SKAB | 8 | 14,646 | **1** | 0.007% |

> نسخهٔ اولیهٔ این ماژول چند کانولوشن گراف داشت (۳۲۰ پارامتر)؛ پیاده‌سازی نهایی
> به یک دروازهٔ اسکالر + ماتریس مجاورتِ ثابت کاهش یافت تا «سبک» بودن واقعاً حفظ شود.

## ۳. دستور اجرا

```powershell
# SKAB (چندمتغیره — آزمون واقعی نوآوری)
venv\Scripts\python.exe main.py --dataset SKAB --data_path SKAB --input_c 8 --output_c 8 `
  --win_size 90 --local_size 5 --global_size 13 --anormly_ratio 0.3 --r 0.1 `
  --num_epochs 2 --batch_size 128 --use_graph True --use_gpu False

# SVDB (تک‌متغیره)
venv\Scripts\python.exe main.py --dataset SVDB --data_path SVDB --input_c 1 --output_c 1 `
  --win_size 105 --local_size 20 --global_size 60 --anormly_ratio 0.5 --r 0.3 `
  --num_epochs 3 --batch_size 128 --use_graph True --use_gpu False

# بازتولید Baseline (بدون گراف): همان دستور با --use_graph False
```

> نکته: `--dataset` باید یکی از نام‌های شناخته‌شدهٔ `data_loader.py` باشد
> (`SVDB`, `SKAB`, ...). اگر نام ناشناخته بدهید، `get_loader_segment` صریحاً
> `ValueError` می‌دهد؛ قبلاً رشته به‌عنوان Dataset به `DataLoader` می‌رفت و
> خطاهای `too many values to unpack` و `'str' object has no attribute 'cpu'`
> ظاهر می‌شد.

## ۴. نکتهٔ مهم دربارهٔ SVDB

SVDB **تک‌سنسوری** است؛ حالت `auto` برای آن `temporal` انتخاب می‌کند، ماتریس
مجاورت `[[1.0]]` می‌شود و شاخهٔ گراف عملاً همان مسیر MLP را تکرار می‌کند
(`merge` با `ref` یکسان). بنابراین انتظار بهبود F1 در SVDB وجود ندارد و تنها
اثر آن، یک پارامتر اضافه است. سنجش واقعی نوآوری باید روی دیتاست چندمتغیره
(SKAB) انجام شود.
