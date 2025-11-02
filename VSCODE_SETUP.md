# VSCode에서 안드로이드 앱 실행하기

VSCode에서도 안드로이드 앱을 빌드하고 실행할 수 있습니다!

## 필수 요구사항

### 1. Java JDK 설치
- Java JDK 11 이상 설치 필요
- 다운로드: https://adoptium.net/
- 설치 후 JAVA_HOME 환경변수 설정

### 2. Android SDK 설치
Android Studio를 설치하지 않고 SDK만 설치하려면:
- Android Command Line Tools 다운로드: https://developer.android.com/studio#command-tools
- 또는 간편하게 Android Studio 설치 권장

### 3. 환경 변수 설정
```
JAVA_HOME=C:\Program Files\Eclipse Adoptium\jdk-17.0.x-hotspot
ANDROID_HOME=C:\Users\[사용자명]\AppData\Local\Android\Sdk
```

Path에 추가:
```
%JAVA_HOME%\bin
%ANDROID_HOME%\platform-tools
%ANDROID_HOME%\tools
```

### 4. VSCode 확장 프로그램 설치
다음 확장 프로그램들을 설치하세요:
- **Kotlin** (mathiasfrohlich.kotlin)
- **Extension Pack for Java** (vscjava.vscode-java-pack)
- **Gradle for Java** (vscjava.vscode-gradle)

## 빌드 및 실행 방법

### 방법 1: VSCode Tasks 사용 (권장)

1. `Ctrl + Shift + P` 키를 누릅니다
2. "Tasks: Run Task"를 선택합니다
3. 원하는 작업을 선택:
   - **Build Debug APK**: 디버그 APK 빌드
   - **Install Debug APK**: 앱을 연결된 기기에 설치
   - **Run App**: 빌드 후 설치
   - **Clean Build**: 빌드 캐시 정리

### 방법 2: 터미널에서 직접 실행

VSCode 터미널(`` Ctrl + ` ``)에서:

```bash
# Windows에서
.\gradlew.bat assembleDebug        # 디버그 APK 빌드
.\gradlew.bat installDebug         # 디바이스에 설치
.\gradlew.bat clean                # 클린 빌드

# Linux/Mac에서
./gradlew assembleDebug
./gradlew installDebug
./gradlew clean
```

### 방법 3: 빌드 단축키 사용

- `Ctrl + Shift + B`: 기본 빌드 작업 실행

## 안드로이드 기기 연결

### 실제 디바이스 사용
1. 안드로이드 기기에서 개발자 옵션 활성화
2. USB 디버깅 활성화
3. USB로 컴퓨터와 연결
4. 터미널에서 확인: `adb devices`

### 에뮬레이터 사용
1. Android Studio에서 AVD Manager 실행
2. 가상 디바이스 생성 및 실행
3. 또는 명령줄에서:
   ```bash
   emulator -avd [디바이스_이름]
   ```

## 빌드된 APK 위치

디버그 APK는 다음 위치에 생성됩니다:
```
app/build/outputs/apk/debug/app-debug.apk
```

이 APK를 안드로이드 기기에 직접 전송하여 설치할 수도 있습니다.

## 문제 해결

### Gradle wrapper를 찾을 수 없다는 오류
```bash
# Gradle wrapper jar 파일이 필요합니다
# Android Studio에서 한 번 열거나, 다음 명령어 실행:
gradle wrapper
```

### Permission denied (Linux/Mac)
```bash
chmod +x gradlew
```

### JAVA_HOME이 설정되지 않았다는 오류
1. JDK가 설치되어 있는지 확인
2. 시스템 환경 변수에 JAVA_HOME 설정
3. VSCode 재시작

## 추가 Gradle 명령어

```bash
# 모든 작업 목록 보기
.\gradlew.bat tasks

# 의존성 확인
.\gradlew.bat dependencies

# 프로젝트 구조 확인
.\gradlew.bat projects

# 릴리스 APK 빌드 (서명 필요)
.\gradlew.bat assembleRelease
```

## 참고

- Android Studio를 설치하는 것이 가장 간편합니다
- VSCode는 빌드와 편집에는 좋지만, 안드로이드 전용 도구들은 Android Studio가 더 풍부합니다
- 레이아웃 미리보기 등의 기능은 Android Studio에서만 사용 가능합니다
