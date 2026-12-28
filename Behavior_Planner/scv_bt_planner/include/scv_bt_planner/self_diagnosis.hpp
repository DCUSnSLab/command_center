// 차량 자가 진단 (SelfDiagnosis): 주변 환경이 아니라 차량 하드웨어 자체의 이상을 본다.
//
// 입력은 차체 드라이버가 내는 /hunter_status(hunter_msgs/HunterStatus) 한 가지다.
//   - error_code      : ugv_sdk agilex_message.h 의 SYSTEM_ERROR_* 비트
//   - battery_voltage : 차체 배터리 전압 [V]
//   - actuator_states[].driver_state : DRIVER_STATE_* 비트(모터 드라이버)
//   - 수신 끊김       : 한 번이라도 받은 뒤 timeout_s 넘게 안 오면 이상
// 한 번도 받지 못한 경우(시뮬레이터·bag 재생)는 require_status=false 면 정상으로 본다.
// 판정은 순수 함수라 ROS 없이 시험한다(test_self_diagnosis).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace scv_bt_planner {

class SelfDiagnosis {
public:
  // ugv_sdk/details/interface/agilex_message.h
  static constexpr uint16_t ERR_BATTERY_FAULT = 0x0001, ERR_BATTERY_WARNING = 0x0002, ERR_RC_SIGNAL_LOSS = 0x0004,
                            ERR_MOTOR1_COMM = 0x0008, ERR_MOTOR2_COMM = 0x0010, ERR_MOTOR3_COMM = 0x0020,
                            ERR_MOTOR4_COMM = 0x0040, ERR_STEER_ENCODER = 0x0080, ERR_MOTOR_DRIVER = 0x0100,
                            ERR_HL_COMM = 0x0200;
  static constexpr uint8_t DRV_INPUT_VOLTAGE_LOW = 0x01, DRV_MOTOR_OVERHEAT = 0x02, DRV_DRIVER_OVERLOAD = 0x04,
                           DRV_DRIVER_OVERHEAT = 0x08, DRV_SENSOR_FAULT = 0x10, DRV_DRIVER_FAULT = 0x20;

  struct Params {
    bool enable = true;
    bool require_status = false;   // true 면 상태를 한 번도 못 받은 것도 이상
    double timeout_s = 1.0;        // 수신 끊김 판정 [s]
    // 정지시킬 error_code 비트. 기본: 배터리 고장·모터 통신·조향 엔코더·모터 드라이버·상위 통신.
    // 배터리 경고(0x0002)와 RC 신호 없음(0x0004, 조종기를 꺼 두면 항상 선다)은 뺀다.
    int fault_mask = 0x03F9;
    // 정지시킬 driver_state 비트. 기본: 과열·과부하·센서 고장·드라이버 고장 (입력 전압 낮음 0x01 은 뺀다)
    int driver_fault_mask = 0x3E;
    double min_battery_v = 0.0;    // 이보다 낮으면 이상. 0 = 검사 안 함
  };
  struct Result {
    bool ok = true;
    std::string reason;   // ok 면 빈 문자열
    bool comm_only = false;   // 이상이 '상태를 못 받음'뿐이고 마지막으로 받은 상태는 정상이었다
  };

  void setParams(const Params& p) { p_ = p; }
  const Params& params() const { return p_; }

  // 차체 상태 한 건. drivers 는 actuator_states[].driver_state 를 OR 한 값.
  void onStatus(double now, uint16_t error_code, double battery_v, uint8_t drivers)
  {
    seen_ = true; last_t_ = now; error_code_ = error_code; battery_v_ = battery_v; drivers_ = drivers;
  }

  Result evaluate(double now) const
  {
    Result r;
    if (!p_.enable) return r;
    if (!seen_) {
      if (p_.require_status) { r.ok = false; r.reason = "no_vehicle_status"; r.comm_only = true; }
      return r;
    }
    r = lastStatus();
    if (now - last_t_ > p_.timeout_s) {
      r.comm_only = r.ok;   // 끊기기 직전에 고장이 보고됐으면 단순 끊김으로 보지 않는다
      r.ok = false; r.reason = "vehicle_status_stale";
    }
    return r;
  }

private:
  // 마지막으로 받은 상태의 판정(수신 시각은 보지 않는다)
  Result lastStatus() const
  {
    Result r;
    char buf[64];
    if (error_code_ & static_cast<uint16_t>(p_.fault_mask)) {
      std::snprintf(buf, sizeof(buf), "error_code_0x%04X", error_code_ & static_cast<uint16_t>(p_.fault_mask));
      r.ok = false; r.reason = buf;
    } else if (drivers_ & static_cast<uint8_t>(p_.driver_fault_mask)) {
      std::snprintf(buf, sizeof(buf), "motor_driver_0x%02X", drivers_ & static_cast<uint8_t>(p_.driver_fault_mask));
      r.ok = false; r.reason = buf;
    } else if (p_.min_battery_v > 0.0 && battery_v_ < p_.min_battery_v) {
      std::snprintf(buf, sizeof(buf), "battery_low_%.1fV", battery_v_);
      r.ok = false; r.reason = buf;
    }
    return r;
  }

  Params p_;
  bool seen_ = false;
  double last_t_ = 0.0, battery_v_ = 0.0;
  uint16_t error_code_ = 0;
  uint8_t drivers_ = 0;
};

}  // namespace scv_bt_planner
