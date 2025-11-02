# 빠른 시작 가이드

## VSCode에서 실행하기

### 1단계: 필수 요구사항 확인

#### Java JDK 확인
```bash
java -version
```
Java 11 이상이 필요합니다. 없다면 https://adoptium.net/ 에서 다운로드

#### Android SDK 확인
`ANDROID_HOME` 환경 변수가 설정되어 있어야 합니다.

```bash
echo %ANDROID_HOME%
```

### 2단계: Gradle Wrapper 초기화

**방법 A: Android Studio 사용 (가장 간단)**
1. Android Studio 설치
2. 프로젝트 폴더를 엽니다
3. Gradle 동기화를 기다립니다
4. 완료 후 VSCode로 돌아옵니다

**방법 B: Gradle 직접 설치**
1. Chocolatey 설치 (관리자 권한 PowerShell):
   ```powershell
   Set-ExecutionPolicy Bypass -Scope Process -Force; [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor 3072; iex ((New-Object System.Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))
   ```

2. Gradle 설치:
   ```bash
   choco install gradle
   ```

3. Wrapper 생성:
   ```bash
   gradle wrapper --gradle-version 8.0
   ```

**방법 C: 스크립트 사용**
```bash
.\init-gradle.bat
```

### 3단계: VSCode에서 빌드

#### A. Tasks 사용
1. `Ctrl + Shift + P`
2. "Tasks: Run Build Task" 또는 `Ctrl + Shift + B`
3. 빌드 완료!

#### B. 터미널 사용
```bash
# 디버그 빌드
.\gradlew.bat assembleDebug

# 디바이스에 설치 (USB 연결 필요)
.\gradlew.bat installDebug
```

### 4단계: 기기 연결

#### 실제 디바이스
1. 설정 → 휴대전화 정보 → 빌드 번호 7번 탭
2. 개발자 옵션 → USB 디버깅 활성화
3. USB로 연결

#### 에뮬레이터
Android Studio에서 AVD Manager로 가상 디바이스 생성

### 5단계: 앱 실행

```bash
.\gradlew.bat installDebug
```

또는 VSCode Tasks에서 "Run App" 선택

---

## 문제 해결

### "gradle-wrapper.jar를 찾을 수 없습니다"
→ 2단계의 Gradle Wrapper 초기화를 다시 실행하세요

### "JAVA_HOME이 설정되지 않았습니다"
→ JDK 설치 후 시스템 환경 변수에 JAVA_HOME 추가

### "SDK location not found"
→ 프로젝트 루트에 `local.properties` 파일 생성:
```
sdk.dir=C:\\Users\\[사용자명]\\AppData\\Local\\Android\\Sdk
```

### "No connected devices"
→ `adb devices` 명령으로 기기 연결 확인

---

## 더 자세한 정보

- VSCode 설정: [VSCODE_SETUP.md](VSCODE_SETUP.md)
- 전체 README: [README.md](README.md)
