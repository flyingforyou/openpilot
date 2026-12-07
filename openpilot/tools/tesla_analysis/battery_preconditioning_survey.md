# 수동 배터리 프리컨디셔닝 가능성 조사 — 2016 Model X 90D (HW1, MCU2, 2026.44.3.2), 2026-12-07

조사만 했다. 차량에 아무것도 송신하지 않았다. 아래 데이터는 진단 포트 BT 동글의 수동 청취 기록
(`/data/btobd_logs/vlog/raw-*.gz`, 11/01~12/07)과 공개 자료에서 나왔다.

## 결론

- 2026.44.3.x의 수동 프리컨디셔닝("Charging > Precondition for Fast Charging")은 **레거시 S/X를 제외**하고 배포됐다
  (notateslaapp 정정 기사: "the legacy Model S/X are not receiving this feature with this update").
  차량 화면의 Controls > Charging에 버튼이 있는지 확인하면 바로 확정된다.
- `UI_requestActiveBatteryHeating`은 **Model 3/Y 신호**다(Model3CAN.dbc, 0x082 UI_tripPlanning bit 2).
  레거시 S/X의 공개 신호표(talas9 ModelS/ModelX)에는 이에 해당하는 요청 신호가 없다.
  배터리 가열 관련 항목은 THC의 *상태*(0x26A, 0x32A)와 BMS의 *판단*(0x212 bit7 `BMS_activeHeatingWorthwhile`)뿐이다.
- 이 차의 배터리 히터는 실제로 자주 돈다. 11/01~12/07 사이 약 40회였고, 모두 **급속충전으로 가는 주행 중**이거나
  **급속충전 시작 직후**였다. 예: 11/25 06:29 팩 5.5 °C → 주행 중 가열 → 07:09 급속충전 중 26.5 °C.
  내비게이션 기반 자동 프리컨디셔닝이 이 차에서도 작동한다는 증거다.
- 가열 시작 직전에 켜지는 "요청" 비트는 PT 버스 브로드캐스트(동글이 보는 345개 ID)에서 **찾지 못했다**.
  상위 후보는 전부 주행 상태와 함께 움직이는 DI/모터 신호였다. 요청은 MCU → 게이트웨이(이더넷) → THC 경로로
  전달되고 CAN 브로드캐스트로는 보이지 않는 것으로 판단한다.
- openpilot 하네스는 글러브박스 뒤 **AP1 컴퓨터(DAS) 커넥터**에 연결된다. panda bus 0 = 섀시 CAN(party),
  bus 1 = 레이더, bus 2 = DAS 쪽이다. BMS와 THC가 있는 파워트레인 CAN(CAN3)은 지나가지 않고, 게이트웨이가 섀시
  쪽으로 넘겨주는 것은 DI 토크·상태 정도다(2026-07-30 find_battery.py 전수 조사로 확정).
- 따라서 **openpilot 연결 위치에서는 가열 요청을 전달할 경로가 없다.** 설령 경로가 있더라도 배터리·열관리
  제어 송신은 이 프로젝트의 금지 사항이다.

## 근거

| 항목 | 내용 | 출처 |
|---|---|---|
| 2026.44 기능 | 충전 1시간 전 시작 권장, 목표 온도 도달 후 30분 유지, 앱 4.63.0+ | Tesla 릴리스 노트(Tesla Oracle 인용) |
| 레거시 제외 | "excludes the legacy Model S and Model X right now … available on 2021+ Model S and Model X" | notateslaapp 5089 |
| 3/Y 신호 | `UI_requestActiveBatteryHeating` 0x082 bit 2, 내비로 슈퍼차저 선택 시 1 | Model3CAN.dbc, teslaownersonline |
| 레거시 신호표 | ETH: THC_batteryHeaterStatus 0x26A, THC_status1 0x32A(batteryHeaterPct), BMS_status 0x219 / PT: BMS_status 0x212 | talas9/tesla_can_signals |
| BMS 판단 비트 | 0x212 byte0 bit7 `activeHeatingWorthwhile`, bit4 `hvacPowerRequest` | Battery-Emulator TESLA-LEGACY-BATTERY.cpp |
| 기존 구현 | Battery-Emulator는 팩만 단독으로 구동(0x408/0x21C/0x602 UDS)하며 가열 명령이 없다. OVMS Model S는 배터리·공조 쪽은 읽기 전용이다(쓰기는 TPMS UDS뿐). OVMS 버스 매핑: CAN3 = 파워트레인, CAN6 = 섀시, CAN4 = 바디 | 각 소스 |
| Fleet API | 수동 프리컨디셔닝 명령은 없다. `add_precondition_schedule`(출발 예약)만 있다 | developer.tesla.com |

`activeHeatingWorthwhile`은 팩 온도 40 °C에서도 1이라서 가열이 필요한지의 지표로는 쓸 수 없다.
전체 기간에서 1이었던 비율은 38%다.

## 하네스·버스 위치

```
MCU2 ──이더넷── Gateway ──┬─ CAN3 파워트레인: BMS, DI, THC(배터리 히터/펌프)…  ← 진단 포트 BT 동글이 봄
                          ├─ CAN6 섀시: DAS(AP1), EPAS, ESP, 레이더…            ← openpilot 하네스(DAS 커넥터)
                          └─ CAN2/CAN4 바디 등
```

## 대안 (송신 없이)

1. **기본 기능 사용:** 내비게이션 목적지를 슈퍼차저로 지정한다. 이 차에서 실제로 작동하는 것을 로그로 확인했다.
   출발 예약(Scheduled Departure)은 충전기를 꽂은 상태에서 팩을 데운다.
2. **모니터링 추가(구현 가능, 수신만):** 동글 데이터로 /live 또는 /daily에 다음을 표시한다.
   - 팩 온도(0x332 최소·최대)
   - 히터 상태와 출력(0x26A, 0x32A)
   - BMS 상태(0x212)
   이렇게 하면 프리컨디셔닝이 진행 중인지, 몇 도까지 올랐는지 볼 수 있다.
3. **송신이 필요한 방법(금지):** UDS나 THC 직접 명령, MCU 쪽 메시지 위조는 이 프로젝트에서 금지돼 있다.

재현: `scratchpad/precond/episodes.py`(히터 구간), `corr.py`(가열 전 비트 상관).
두 스크립트 모두 0x508/0x538/0x718 프레임은 읽지 않는다.
