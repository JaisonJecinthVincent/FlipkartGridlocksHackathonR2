@echo off
set SUMO_HOME=C:\Users\GOD\AppData\Local\Programs\Python\Python311\Lib\site-packages\sumo
cd /d "%~dp0\sumo_nets"
start "" "C:\Users\GOD\AppData\Local\Programs\Python\Python311\Lib\site-packages\sumo\bin\sumo-gui.exe" -c local_1l_sig.sumocfg --start --window-size 1400,900
