# Android Counter Demo

간단한 안드로이드 카운터 앱 데모입니다.

## 기능

- 숫자 증가 (+)
- 숫자 감소 (-)
- 카운터 리셋 (Reset)
- 화면 회전 시 상태 유지

## 기술 스택

- **Language**: Kotlin
- **Min SDK**: 24 (Android 7.0)
- **Target SDK**: 34 (Android 14)
- **UI**: XML Layout with ConstraintLayout
- **Architecture**: Simple Activity-based

## 프로젝트 구조

```
AndroidDemo/
├── app/
│   ├── build.gradle
│   └── src/
│       └── main/
│           ├── AndroidManifest.xml
│           ├── java/com/example/demo/
│           │   └── MainActivity.kt
│           └── res/
│               ├── layout/
│               │   └── activity_main.xml
│               └── values/
│                   ├── colors.xml
│                   └── strings.xml
├── build.gradle
├── settings.gradle
└── gradle.properties
```

## 빌드 방법

### VSCode에서 빌드 (Windows)

VSCode에서도 실행 가능합니다! 자세한 내용은 [VSCODE_SETUP.md](VSCODE_SETUP.md) 참조

**빠른 시작:**
1. `Ctrl + Shift + B` - 빌드
2. `Ctrl + Shift + P` → "Tasks: Run Task" → "Run App" 선택

**터미널에서:**
```bash
.\gradlew.bat assembleDebug    # 빌드
.\gradlew.bat installDebug     # 설치 (기기 연결 필요)
```

### Android Studio에서 빌드

1. Android Studio를 실행합니다
2. "Open an Existing Project"를 선택합니다
3. 이 프로젝트 폴더를 선택합니다
4. Gradle 동기화가 완료될 때까지 기다립니다
5. Run 버튼을 클릭하거나 Shift+F10을 눌러 앱을 실행합니다

### 명령줄에서 빌드

```bash
# Windows
.\gradlew.bat assembleDebug        # 디버그 APK 빌드
.\gradlew.bat installDebug         # 앱 설치 (디바이스 연결 필요)

# Linux/Mac
./gradlew assembleDebug
./gradlew installDebug
```

## 사용 방법

1. 앱을 실행합니다
2. **+** 버튼을 눌러 숫자를 증가시킵니다
3. **-** 버튼을 눌러 숫자를 감소시킵니다
4. **Reset** 버튼을 눌러 카운터를 0으로 초기화합니다

## 특징

- Material Design 적용
- 깔끔하고 직관적인 UI
- 상태 보존 (화면 회전 시)
- 간단하고 이해하기 쉬운 코드 구조

## 라이선스

MIT License
