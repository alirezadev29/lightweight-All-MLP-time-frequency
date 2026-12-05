# LTFAD — راهنمای اجرا روی ویندوز (CPU)

این فایل خلاصه‌ی کارهایی است که برای اجرای پروژه در همین پوشه انجام شده است.

## ۱) محیط پایتون

- نسخه‌ی پایتونِ نصب‌شده روی سیستم (3.15) با کتابخانه‌های پروژه سازگار نیست
  (`numpy==1.26.4` و `torch` برای آن wheel ندارند).
- بنابراین یک CPython 3.11.18 قابل‌حمل از مخزن
  `astral-sh/python-build-standalone` دانلود و در مسیر زیر استخراج شد:
  `C:\Users\Jaberi\AppData\Local\Programs\python`
  (سایت `python.org` و `download.pytorch.org` از این شبکه در دسترس نبودند.)
- محیط مجازی پروژه با همان مفسر ساخته شد:
  ```powershell
  C:\Users\Jaberi\AppData\Local\Programs\python\python.exe -m venv venv
  ```

## ۲) نصب پیش‌نیازها

آینه‌ی پیشنهادی `pypi.dw.shirazu.ac.ir` در این شبکه resolve نمی‌شد؛ در عوض از آینه‌ی
`mirror-pypi.runflare.com` استفاده شد:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt -i https://mirror-pypi.runflare.com/simple/
.\venv\Scripts\python.exe -m pip install torch==2.4.1 -i https://mirror-pypi.runflare.com/simple/
.\venv\Scripts\python.exe -m pip install "scipy==1.14.1" -i https://mirror-pypi.runflare.com/simple/
```

نکته‌ها:

- چرخ‌های `torch` روی PyPI برای ویندوز فقط CPU هستند؛ در نتیجه `torch.cuda.is_available()` برابر `False` است.
- `scipy` باید `1.14.x` باشد: نسخه‌های جدیدتر تابع `scipy.signal.cwt` را حذف کرده‌اند و
  `tsfresh==0.20.3` دیگر import نمی‌شود.
- `torchvision`/`torchaudio` در کد استفاده نمی‌شوند و نصب نشدند.

## ۳) اصلاح باگ مخزن

در `main.py` تابع `solver.train()` بدون آرگومان صدا زده می‌شد، در حالی که
`Solver.train(x_local, x_global)` است و حلقه‌ی آموزش در `Solver.run()` قرار دارد.
خط زیر اصلاح شد:

```python
if config.mode == 'train':
    solver.run()   # run() خودش در پایان test() را صدا می‌زند
```

همچنین پوشه‌های `result/` و `checkpoints/` باید وجود داشته باشند
(`main.py` لاگ را در `result/<data_path>.log` می‌نویسد).

## ۴) اجرا

دیتاست‌ها از قبل داخل `dataset/` هستند و نیازی به دانلود ندارند.
بهترین ابرپارامترها در `best_parameter.txt` آمده‌اند. برای SVDB:

```powershell
.\venv\Scripts\python.exe main.py --dataset SVDB --data_path SVDB --input_c 1 --output_c 1 `
  --win_size 105 --local_size 20 --global_size 60 --anormly_ratio 0.5 --r 0.3 `
  --num_epochs 3 --batch_size 128
```

یا به‌صورت ساده‌تر:

```powershell
.\run_svdb.bat
```

لاگ کامل در `result/SVDB.log` ذخیره می‌شود.
