@echo off
cd /d "C:\Users\Jaberi\Desktop\lightweight All-MLP time–frequency"
call .\venv\Scripts\activate
python main.py --use_graph True --dataset SVDB --data_path SVDB --use_gpu False