@echo off
echo ========================================
echo Gradle Wrapper 초기화 스크립트
echo ========================================
echo.

echo Chocolatey를 사용하여 Gradle을 설치합니다...
echo (Chocolatey가 없다면 https://chocolatey.org/install 에서 설치하세요)
echo.

REM Gradle 설치 확인
where gradle >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo Gradle이 설치되지 않았습니다.
    echo.
    echo 설치 방법:
    echo 1. Chocolatey 사용: choco install gradle
    echo 2. Scoop 사용: scoop install gradle
    echo 3. 수동 설치: https://gradle.org/releases/
    echo.
    pause
    exit /b 1
)

echo Gradle이 설치되어 있습니다.
gradle --version
echo.

echo Gradle Wrapper를 생성합니다...
gradle wrapper --gradle-version 8.0

echo.
echo ========================================
echo 완료! 이제 VSCode에서 실행할 수 있습니다.
echo ========================================
pause
