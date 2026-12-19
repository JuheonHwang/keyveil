# KeyVeil 수집 서버

저장소 루트에서 실행합니다.

```sh
python -m keyveil.serve --port 8766 --origin https://example.com:8766 --output local-data/inbox
```

서버는 `127.0.0.1`에서 수신합니다. Tailscale Serve 뒤에 둘 때는 브라우저에 표시되는 HTTPS origin을 `--origin`에 넣고 프록시가 원래 `Host`를 보존하도록 구성합니다. SSH 로컬 포워딩을 쓸 때는 브라우저에서 여는 주소를 지정합니다. 예를 들어 로컬 포트를 8766으로 열었다면 `--origin http://127.0.0.1:8766`을 사용합니다. 여러 주소를 허용하려면 `--origin`을 반복합니다. 이 서버에는 로그인 기능이 없으므로 접근 권한은 터널이나 Tailscale 정책으로 제한합니다.

`GET /`에서 여는 페이지는 마이크 녹음을 마칠 때 WAV와 입력 시점 배열을 같은 origin으로 자동 전송합니다. 다운로드도 가능합니다. **시점만 기록**은 로컬 다운로드로 제공됩니다. 마이크에는 주변 소리도 담기며, 페이지의 폐기 버튼으로 이미 전송된 서버 사본을 삭제할 수 없습니다.

`POST /api/captures`는 일치하는 `Origin`과 `Host`, `Content-Type: application/json`, `X-KeyVeil: 1`을 요구합니다. 본문에는 `wav_base64`와 `truth`가 들어갑니다. WAV는 recorder가 생성하는 44바이트 헤더의 mono PCM16 형식이며, 샘플레이트 8–192 kHz와 최대 30초를 허용합니다. `truth`는 버전 1, WAV와 일치하는 `duration_s`, 오름차순의 `events_s`로 구성됩니다. 이벤트는 0초 이상이고 녹음 길이 미만이어야 하며 같은 시점이 반복될 수 있습니다. 파일 한도는 WAV 11,520,044바이트, 타이밍 JSON 256 KiB와 이벤트 10,000개입니다. 요청 본문 한도는 최대 WAV의 base64 크기와 256 KiB를 합한 값입니다.

성공하면 `201`과 `{"id":"…"}`를 반환합니다. 각 ID의 디렉터리에는 `capture.wav`와 `capture.json`을 함께 저장합니다. 새 세션 디렉터리와 파일에는 각각 `0700`과 `0600` 모드를 사용합니다. HTTP에서 제공하는 리소스는 recorder 페이지와 허용된 정적 자산입니다. 캡처의 보존과 삭제는 서버 파일시스템에서 관리합니다.
