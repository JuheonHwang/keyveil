# KeyVeil 수집 서버

저장소 루트에서 실행합니다.

```sh
python -m keyveil.serve --port 8766 --origin https://example.com:8766 --output local-data/inbox
```

서버는 `127.0.0.1`에서 수신합니다. Tailscale Serve 뒤에 둘 때는 브라우저에 표시되는 HTTPS origin을 `--origin`에 넣고 프록시가 원래 `Host`를 보존하도록 구성합니다. SSH 로컬 포워딩을 쓸 때는 브라우저에서 여는 주소를 지정합니다. 예를 들어 로컬 포트를 8766으로 열었다면 `--origin http://127.0.0.1:8766`을 사용합니다. 여러 주소를 허용하려면 `--origin`을 반복합니다. 이 서버에는 로그인 기능이 없으므로 접근 권한은 터널이나 Tailscale 정책으로 제한합니다.

`GET /`에서 여는 페이지는 마이크 녹음을 마칠 때 WAV와 입력 시점 배열을 같은 origin으로 자동 전송합니다. 다운로드도 가능합니다. **시점만 기록**은 로컬 다운로드로 제공됩니다. 마이크에는 주변 소리도 담기며, 페이지의 폐기 버튼으로 이미 전송된 서버 사본을 삭제할 수 없습니다.

`POST /api/captures`는 일치하는 `Origin`과 `Host`, `Content-Type: application/json`, `X-KeyVeil: 1`을 요구합니다. 본문에는 `wav_base64`와 `truth`가 들어갑니다. WAV는 recorder가 생성하는 44바이트 헤더의 mono PCM16 형식이며, 샘플레이트 8–192 kHz와 최대 30초를 허용합니다.

`truth`의 공통 필드는 `version: 1`, WAV와 일치하는 `duration_s`, 익명 keydown 시점 배열 `events_s`입니다. 신규 세션은 익명 keyup 시점 배열 `releases_s`와 `scenario`를 함께 보냅니다. 시나리오는 `A` 느린 타이핑, `B` 평상시 타이핑, `C` 빠른 타이핑, `D` 말하면서 타이핑, `E` 말소리만, `F` 마우스나 책상 등 기타 소음입니다. 두 배열은 녹음 길이 미만의 0초 이상 시각을 오름차순으로 담으며, 빈 배열과 중복 시각을 허용합니다. 추가 필드, 키 식별 정보, 입력 문자열, keydown과 keyup의 연결 정보는 허용하지 않습니다. WAV는 최대 11,520,044바이트, 타이밍 JSON은 최대 256 KiB, 배열은 각각 최대 10,000개입니다. 요청 본문 한도는 최대 WAV의 base64 크기와 256 KiB를 합한 값입니다.

PCM 샘플이 전부 0인 녹음은 저장하지 않고 HTTP 422를 반환합니다. 신호가 약한 녹음은 통과할 수 있으므로 첫 녹음은 짧게 재생해 타건음이 들리는지 확인하세요.

모든 유효한 캡처는 ID별 디렉터리에 `capture.wav`와 `capture.json`을 저장합니다. 디렉터리와 파일에는 각각 `0700`과 `0600` 모드를 사용합니다. 기존 형식의 성공 응답은 `201 {"id":"…"}`입니다. 신규 세션은 저장을 완료한 뒤 요청 워커에서 자동 분석을 실행하며, 서버당 한 번에 한 건을 분석합니다. 성공하면 같은 디렉터리에 `analysis.json`을 저장하고 `201` 응답의 `analysis` 필드에 같은 결과를 담습니다. 분석이나 결과 저장에 실패하면 원본 캡처를 보존한 채 `201 {"id":"…","analysis":null}`을 반환합니다. 이 응답으로 캡처 저장이 완료됩니다.

분석 결과에는 `offset_ms`, `offset_reliable`, `detectors`가 들어갑니다. `detectors`의 `baseline`, `flux`, `adaptive`, `neural` 항목에는 `metrics`와 오디오 재생 기준 초 단위 배열 `fp_s`, `fn_s`, `release_s`가 들어갑니다. 지표는 익명 keydown을 ±30 ms 이내에서 매칭해 계산합니다. `metrics`의 키는 `precision`, `recall`, `f1`, `median_abs_error_ms`, `tp`, `fp`, `fn`이며 정의되지 않은 값은 `null`입니다. `release_s`는 keyup 근처에서 발생한 `fp_s`의 부분집합이며 해당 검출은 FP로 집계됩니다.

HTTP에서 제공하는 리소스는 recorder 페이지와 허용된 정적 자산입니다. 캡처와 분석 파일은 서버 파일시스템에서 관리합니다.

로컬 외부 타이밍 JSON에는 `source: "external"`이 필요합니다. `python -m keyveil.align`은 같은 오프셋을 keydown과 keyup에 적용하고 신규 필드 두 개를 결과에 보존합니다. `--first-ms`는 첫 keydown의 오디오 위치입니다. 신규 세션의 keydown 배열이 비어 있으면 외부 타이밍의 0초에 해당하는 오디오 위치를 지정합니다. 정렬된 `capture.json`은 업로드와 같은 필드 구성을 사용합니다.
