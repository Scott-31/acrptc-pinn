@echo off
cd /d "%~dp0"
D:\anaconda3-2024\python.exe build_manuscript.py
if errorlevel 1 exit /b 1
set JOB=ACRP_PINN_Numerical_Algorithms
pdflatex -jobname=%JOB% -interaction=nonstopmode main.tex
pdflatex -jobname=%JOB% -interaction=nonstopmode main.tex
pdflatex -jobname=%JOB% -interaction=nonstopmode main.tex
echo Done: %JOB%.pdf
