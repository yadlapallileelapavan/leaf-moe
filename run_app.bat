@echo off
cd /d "%~dp0"
python -m pip install -q -r requirements.txt
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 60;$i++){try{Invoke-WebRequest http://127.0.0.1:8000 -UseBasicParsing | Out-Null; Start-Process http://127.0.0.1:8000; break}catch{Start-Sleep 1}}"
python app\server.py
pause
