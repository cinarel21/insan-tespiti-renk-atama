@echo off
REM ============================================================
REM  Canli kamera demosu - cift tiklayarak calistir
REM
REM  Tuslar:
REM    q  cikis
REM    x  arka plan modelini sifirla (kadrajda kimse yokken bas)
REM    0  asama mozaigi (6 adim tek pencerede)
REM    1-6 tek tek asamalar
REM    b  siluetin yaninda kutu da ciz
REM    z  merkez bolgesi ac/kapa
REM ============================================================

cd /d "%~dp0"

echo.
echo   Canli kamera demosu baslatiliyor...
echo   Cikmak icin goruntu penceresine tiklayip q tusuna bas.
echo.

python main.py --mode yakin

if errorlevel 1 (
    echo.
    echo   HATA olustu. Olasi nedenler:
    echo     - Kamera baska bir uygulama tarafindan kullaniliyor olabilir
    echo     - Kutuphaneler eksik olabilir:
    echo         pip install "opencv-contrib-python^<5" numpy
    echo.
    pause
)
