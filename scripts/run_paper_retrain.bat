@echo off
cd /d %~dp0..
echo Paper protocol: see EXPERIMENT.md
echo Log: outputs\clean_final_retrain.log
python experiments\run_clean_final_retrain.py --resume --skip-archive
pause
