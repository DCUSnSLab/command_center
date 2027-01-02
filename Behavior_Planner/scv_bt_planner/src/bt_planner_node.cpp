// scv_bt_planner ROS 노드.
//
// simple_behavior_planner_node.py 의 입출력 계약을 그대로 지키면서 판단만 BT 로 한다.
// 콜백은 원본 로직(순간이동 재정렬, RC 이동 재정렬, 자율 전환 재선택, pause 노드 7/8,
// goal_status 처리)을 이식했고, 틱 루프는 Context → 트리 → 출력 소비 순서다.
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <algorithm>
#include <functional>
#include <optional>
#include <string>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/loggers/bt_file_logger_v2.h>
#include <behaviortree_cpp/loggers/groot2_publisher.h>
#include <nlohmann/json.hpp>
#include <command_center_interfaces/msg/controller_goal_status.hpp>
#include <command_center_interfaces/msg/mppi_params.hpp>
#include <command_center_interfaces/msg/multiple_waypoints.hpp>
#include <command_center_interfaces/msg/pause_command.hpp>
#include <command_center_interfaces/msg/planned_path.hpp>
#include <command_center_interfaces/msg/target_waypoints.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <hunter_msgs/msg/hunter_status.hpp>
#include <map_interfaces/msg/semantic_layer.hpp>
#include <map_interfaces/msg/utm_layer.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/int32.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/utils.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tracking_msgs/msg/detected_object_array.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "scv_bt_planner/bt_nodes.hpp"

using namespace std::chrono_literals;
namespace cci = command_center_interfaces::msg;

namespace scv_bt_planner {

class BtPlannerNode : public rclcpp::Node {
public:
  BtPlannerNode() : rclcpp::Node("bt_planner")
  {
    declareParams();
    loadAssets();
    setupIo();
    buildTree();
    double hz = get_parameter("tick_hz").as_double();
    if (!(hz > 0.0) || !std::isfinite(hz)) {
      RCLCPP_ERROR(get_logger(), "tick_hz=%g 는 쓸 수 없다 — 20 Hz 로 대체", hz);
      hz = 20.0;
    }
    tick_period_ = 1.0 / hz;
    tick_stats_sec_ = get_parameter("tick_stats_sec").as_double();
    timer_ = create_wall_timer(std::chrono::duration<double>(tick_period_), [this] { onTick(); });
    RCLCPP_INFO(get_logger(), "[BT] mode=%s prefix='%s' tree=%s profiles=%zu+%zu",
                mode_.c_str(), prefix_.c_str(), tree_file_.c_str(),
                size_t{1}, profiles_.overlayCount());
  }

private:
  // ------------------------------------------------------------ 설정
  void declareParams()
  {
    declare_parameter("mode", "shadow");
    declare_parameter("tick_hz", 20.0);
    declare_parameter("tree_file", "");
    declare_parameter("profiles_file", "");
    declare_parameter("map_file_path", "");   // 쓰지 않는다(런치 호환용). 지도 구역은 읽지 않는다
    declare_parameter("current_position_topic", "/odometry/global");
    declare_parameter("planned_path_topic", "/planned_path_detailed");
    declare_parameter("goal_status_topic", "/goal_status");
    declare_parameter("subgoal_topic", "/sub_goal");
    declare_parameter("multiple_waypoints_topic", "/multiple_waypoints");
    declare_parameter("target_waypoints_topic", "/target_waypoints");
    declare_parameter("mppi_params_topic", "/mppi_update_params");   // smppi params_update_sub 와 동일
    declare_parameter("emergency_stop_topic", "/emergency_stop");
    declare_parameter("pause_command_topic", "/pause_command");
    declare_parameter("behavior_status_topic", "/behavior_status");
    declare_parameter("assist_request_topic", "/blocked_assist_request");
    declare_parameter("datum_topic", "/map_provider_node/utm");
    declare_parameter("hunter_status_topic", "/hunter_status");
    declare_parameter("join_costmap_topic", "/costmap");
    declare_parameter("localization_hint_topic", "/behavior/localization_hint");
    declare_parameter("waypoint_mode", "multiple");
    declare_parameter("goal_distance_via", 1.6);
    declare_parameter("goal_distance_final", 0.4);
    declare_parameter("join_nearest", false);
    declare_parameter("join_max_approach_m", 40.0);
    declare_parameter("join_check_approach", true);
    declare_parameter("join_clear_half_width_m", 0.45);
    declare_parameter("join_clear_lethal", 90);
    declare_parameter("join_pass_radius_m", 2.0);
    declare_parameter("realign_on_engage", true);
    declare_parameter("realign_manual_move_m", 2.0);
    declare_parameter("blocked.detect_sec", 4.0);
    declare_parameter("blocked.progress_eps", 0.15);
    declare_parameter("blocked.wait_timeout", 12.0);
    declare_parameter("blocked.creep_timeout", 10.0);
    declare_parameter("blocked.creep_speed", 0.3);
    declare_parameter("blocked.assist_repeat_sec", 15.0);
    declare_parameter("blocked.near_goal_hold_off", 0.8);
    declare_parameter("probe.enabled", false);
    declare_parameter("probe.max_dist_m", 2.0);
    // 차량 자가 진단 (SelfDiagnosis): /hunter_status 의 error_code·driver_state·배터리 전압·수신 끊김
    declare_parameter("self_diag.enable", true);
    declare_parameter("self_diag.require_status", false);
    declare_parameter("self_diag.timeout_s", 1.0);
    declare_parameter("self_diag.fault_mask", 0x03F9);
    declare_parameter("self_diag.driver_fault_mask", 0x3E);
    declare_parameter("self_diag.min_battery_v", 0.0);
    declare_parameter("groot2_port", 0);
    // 틱 비용 통계([TICK] 로그) 주기 [s]. 0 = 끔. 한 틱이 주기(1/tick_hz)를 넘기면 주기와 무관하게 경고.
    declare_parameter("tick_stats_sec", 60.0);
    // 틱 단위 노드 상태 전이 기록(BT.CPP FileLogger2, .btlog — Groot2 재생·btlog_to_csv.py 변환).
    // "" = 끔, "auto" = ~/.ros/btlog/bt_<시각>.btlog, 그 외 = 파일 경로(.btlog 접미 자동)
    declare_parameter("bt_log_file", std::string(""));
    declareSituationParams();
    declareCrosswalkParams();

    mode_ = get_parameter("mode").as_string();
    shadow_ = (mode_ != "active");
    prefix_ = shadow_ ? "/bt" : "";
    waypoint_mode_ = get_parameter("waypoint_mode").as_string();
    ctx_.near_goal_hold_off = get_parameter("blocked.near_goal_hold_off").as_double();
    {
      SelfDiagnosis::Params sp;
      sp.enable = get_parameter("self_diag.enable").as_bool();
      sp.require_status = get_parameter("self_diag.require_status").as_bool();
      sp.timeout_s = get_parameter("self_diag.timeout_s").as_double();
      sp.fault_mask = static_cast<int>(get_parameter("self_diag.fault_mask").as_int());
      sp.driver_fault_mask = static_cast<int>(get_parameter("self_diag.driver_fault_mask").as_int());
      sp.min_battery_v = get_parameter("self_diag.min_battery_v").as_double();
      ctx_.self_diag.setParams(sp);
    }
    BlockedWaitMonitor::Params bp;
    bp.blocked_detect_sec = get_parameter("blocked.detect_sec").as_double();
    bp.progress_eps = get_parameter("blocked.progress_eps").as_double();
    bp.wait_timeout = get_parameter("blocked.wait_timeout").as_double();
    bp.creep_timeout = get_parameter("blocked.creep_timeout").as_double();
    bp.creep_speed = get_parameter("blocked.creep_speed").as_double();
    bp.assist_repeat_sec = get_parameter("blocked.assist_repeat_sec").as_double();
    bp.probe_enabled = get_parameter("probe.enabled").as_bool();
    bp.probe_max_dist = get_parameter("probe.max_dist_m").as_double();
    ctx_.blocked = BlockedWaitMonitor(bp);
    if (bp.probe_enabled) {
      RCLCPP_WARN(get_logger(), "probe.enabled=true 이지만 far_wall 분류는 아직 미이식 — probe 는 발동하지 않는다");
    }
    goal_via_ = get_parameter("goal_distance_via").as_double();
    goal_final_ = get_parameter("goal_distance_final").as_double();
    join_nearest_ = get_parameter("join_nearest").as_bool();
    join_max_approach_ = get_parameter("join_max_approach_m").as_double();
    join_check_approach_ = get_parameter("join_check_approach").as_bool();
    join_clear_half_w_ = get_parameter("join_clear_half_width_m").as_double();
    join_clear_lethal_ = get_parameter("join_clear_lethal").as_int();
    join_pass_radius_ = get_parameter("join_pass_radius_m").as_double();
    realign_on_engage_ = get_parameter("realign_on_engage").as_bool();
    realign_move_m_ = get_parameter("realign_manual_move_m").as_double();
    loadSituationParams();
    loadCrosswalkParams();
  }

  // 상황 판단(환경·사람)과 인지 모듈 입력
  void declareSituationParams()
  {
    const EnvironmentMonitor::Params e;
    const PersonMonitor::Params p;
    // 인지 모듈 물체(tracking_msgs/DetectedObjectArray) — 횡단보도의 차량 확인과 사람 판단이 함께 쓴다
    declare_parameter("perception.topic", "/tracked_objects_3d");
    declare_parameter("perception.fixed_frame", "odom");   // 속도 이력 프레임(map 은 위치 보정으로 튄다)
    declare_parameter("perception.timeout_s", 1.0);        // stamp 나이. 이보다 오래되면 미상
    declare_parameter("perception.future_tol_s", 0.2);
    declare_parameter("env.enable", e.enable);
    declare_parameter("env.require_sensor", e.require_sensor);
    declare_parameter("env.sensor_topic", "/velodyne_points");
    declare_parameter("env.sensor_timeout_s", e.sensor_timeout_s);
    declare_parameter("env.gps_topic", "/ublox_gps_node/fix");
    declare_parameter("env.gps_timeout_s", e.gps_timeout_s);
    declare_parameter("env.gps_sigma_max_m", e.gps_sigma_max_m);
    declare_parameter("env.lidar_loc_topic", "/lio_sam_localization/state");
    declare_parameter("env.lidar_loc_ok", "Initialized");
    declare_parameter("env.lidar_loc_timeout_s", e.lidar_loc_timeout_s);
    declare_parameter("env.min_free_width_m", e.min_free_width_m);
    declare_parameter("env.width_from_m", 1.0);
    declare_parameter("env.width_to_m", 4.0);
    declare_parameter("env.width_scan_half_m", 1.5);
    declare_parameter("env.costmap_timeout_s", 1.0);
    declare_parameter("env.person_mask_m", 0.6);
    declare_parameter("env.slow_speed", e.slow_speed);
    declare_parameter("env.enter_hold_s", e.enter_hold_s);
    declare_parameter("env.exit_hold_s", e.exit_hold_s);
    declare_parameter("person.enable", p.enable);
    declare_parameter("person.corridor_half_m", p.corridor_half_m);
    declare_parameter("person.range_m", p.range_m);
    declare_parameter("person.front_m", p.front_m);
    declare_parameter("person.walk_speed", p.walk_speed);
    declare_parameter("person.confirm_s", p.confirm_s);
    declare_parameter("person.oncoming_range_m", p.oncoming_range_m);
    declare_parameter("person.oncoming_speed", p.oncoming_speed);
    declare_parameter("person.stop_gap_m", p.stop_gap_m);
    declare_parameter("person.resume_gap_m", p.resume_gap_m);
    declare_parameter("person.stand_wait_s", p.stand_wait_s);
    declare_parameter("person.unsure_stop_s", p.unsure_stop_s);
    declare_parameter("person.pass_clear_m", p.pass_clear_m);
    declare_parameter("person.lost_hold_s", p.lost_hold_s);
    declare_parameter("person.side_walk_speed", p.side_walk_speed);
    declare_parameter("person.side_half_m", p.side_half_m);
    declare_parameter("person.side_range_m", p.side_range_m);
    declare_parameter("person.side_stop_gap_m", p.side_stop_gap_m);
    declare_parameter("person.side_time_margin_s", p.side_time_margin_s);
    declare_parameter("person.side_release_s", p.side_release_s);
    declare_parameter("person.follow_range_m", p.follow_range_m);
    declare_parameter("person.follow_gap_m", p.follow_gap_m);
    declare_parameter("person.follow_gain", p.follow_gain);
    declare_parameter("person.follow_min_speed", p.follow_min_speed);
    declare_parameter("person.overtake.side_offset_m", 0.6);   // 경로 중심에서 이만큼 옆부터
    declare_parameter("person.overtake.side_width_m", 1.5);    // 이 폭이 비어 있어야 한다
    declare_parameter("situation_topic", "/bt/situation");     // 모드 무관
  }

  void loadSituationParams()
  {
    auto d = [this](const char* k) { return get_parameter(k).as_double(); };
    EnvironmentMonitor::Params e;
    e.enable = get_parameter("env.enable").as_bool();
    e.require_sensor = get_parameter("env.require_sensor").as_bool();
    e.sensor_timeout_s = d("env.sensor_timeout_s");
    e.gps_timeout_s = d("env.gps_timeout_s");
    e.lidar_loc_timeout_s = d("env.lidar_loc_timeout_s");
    e.gps_sigma_max_m = d("env.gps_sigma_max_m");
    e.min_free_width_m = d("env.min_free_width_m");
    e.slow_speed = d("env.slow_speed");
    e.enter_hold_s = d("env.enter_hold_s");
    e.exit_hold_s = d("env.exit_hold_s");
    ctx_.env.setParams(e);
    PersonMonitor::Params p;
    p.enable = get_parameter("person.enable").as_bool();
    p.corridor_half_m = d("person.corridor_half_m");
    p.range_m = d("person.range_m");
    p.front_m = d("person.front_m");
    p.walk_speed = d("person.walk_speed");
    p.confirm_s = d("person.confirm_s");
    p.oncoming_range_m = d("person.oncoming_range_m");
    p.oncoming_speed = d("person.oncoming_speed");
    p.stop_gap_m = d("person.stop_gap_m");
    p.resume_gap_m = d("person.resume_gap_m");
    p.stand_wait_s = d("person.stand_wait_s");
    person_mask_ = d("env.person_mask_m");
    p.unsure_stop_s = d("person.unsure_stop_s");
    p.pass_clear_m = d("person.pass_clear_m");
    p.lost_hold_s = d("person.lost_hold_s");
    p.side_walk_speed = d("person.side_walk_speed");
    p.side_half_m = d("person.side_half_m");
    p.side_range_m = d("person.side_range_m");
    p.side_stop_gap_m = d("person.side_stop_gap_m");
    p.side_time_margin_s = d("person.side_time_margin_s");
    p.side_release_s = d("person.side_release_s");
    p.follow_range_m = d("person.follow_range_m");
    p.follow_gap_m = d("person.follow_gap_m");
    p.follow_gain = d("person.follow_gain");
    p.follow_min_speed = d("person.follow_min_speed");
    ctx_.person.setParams(p);
    obj_fixed_ = get_parameter("perception.fixed_frame").as_string();
    obj_timeout_ = d("perception.timeout_s");
    obj_future_tol_ = d("perception.future_tol_s");
    lidar_loc_ok_ = get_parameter("env.lidar_loc_ok").as_string();
    width_from_ = d("env.width_from_m"); width_to_ = d("env.width_to_m"); width_half_ = d("env.width_scan_half_m");
    costmap_timeout_ = d("env.costmap_timeout_s");
    side_offset_ = d("person.overtake.side_offset_m"); side_width_ = d("person.overtake.side_width_m");
  }

  // 횡단보도(semantic crosswalk 폴리곤) — 공통 설계 계약 v1 3·4절. 폴리곤이 없으면 무동작.
  void declareCrosswalkParams()
  {
    declare_parameter("crosswalk.enable", true);
    declare_parameter("crosswalk.semantic_topic", "/map_provider_node/semantic");
    declare_parameter("crosswalk.class_name", "crosswalk");
    // 점유 소스: pointcloud(원시 라이다 + 국소 지면 높이 필터, 기본) | costmap(OccupancyGrid) | none(점유 판정 끔)
    declare_parameter("crosswalk.occupancy_source", "pointcloud");
    declare_parameter("crosswalk.occupancy_topic", "/velodyne_points");
    declare_parameter("crosswalk.occupancy_cost_min", 100);   // costmap 셀 값 >= 이 값을 장애물로 센다(팽창 셀 제외)
    declare_parameter("crosswalk.occupancy_timeout_s", 1.0);  // 이보다 오래된 점유 입력 = 미상 → '비어 있지 않음'
    declare_parameter("crosswalk.occupancy_min_coverage", 0.9);  // costmap 이 watch 영역을 이 비율 미만 덮으면 미상
    declare_parameter("crosswalk.cloud_max_range_m", 20.0);      // pointcloud: watch 최원점이 이 거리 밖이면 미상
    // pointcloud: 국소 지면(칸 cloud_ground_cell_m, 주변 3x3 최저점) 위 [min, max] 높이 점만 센다 — 연석·지면 잡음 제외
    declare_parameter("crosswalk.cloud_ground_cell_m", 0.5);
    declare_parameter("crosswalk.cloud_min_height_m", 0.3);      // <= 0 이면 높이 필터 끔(모든 점)
    declare_parameter("crosswalk.cloud_max_height_m", 2.2);
    declare_parameter("crosswalk.occupancy_margin_m", 0.5);
    declare_parameter("crosswalk.occupancy_min_points", 3);
    declare_parameter("crosswalk.self_radius_m", 0.8);
    declare_parameter("crosswalk.use_detections", true);
    declare_parameter("crosswalk.detection_topic", "/pcdet/detections");
    declare_parameter("crosswalk.detection_classes", std::vector<std::string>{"Pedestrian", "Cyclist"});
    declare_parameter("crosswalk.detection_timeout_s", 0.5);
    // 비전(카메라 YOLO + 라이다 거리, xw_vision_fusion.py) = 주 판정(11-28). 신선하면 카메라 시야 부채꼴 안의 라이다 점유는
    // 세지 않고 비전 검출에 맡긴다. 시야 밖·비전 끊김(timeout) 이면 라이다 점유가 그대로 백업한다.
    declare_parameter("crosswalk.vision.enable", true);
    declare_parameter("crosswalk.vision.topic", "/xw/vision/detections");
    declare_parameter("crosswalk.vision.timeout_s", 0.5);
    declare_parameter("crosswalk.vision.frame", "camera_link");   // x 전방·y 좌측 카메라 몸체 프레임
    declare_parameter("crosswalk.vision.fov_deg", 80.0);         // 부채꼴 전체각 — 카메라 HFOV(D455 ~90°)보다 여유 있게
    declare_parameter("crosswalk.vision.min_range_m", 0.5);
    declare_parameter("crosswalk.vision.max_range_m", 15.0);     // 이보다 멀면 라이다 백업(작은 bbox·투영점 부족)
    declare_parameter("crosswalk.vision.suppress_lidar_in_fov", true);   // false = 비전은 보강만(라이다 점유 전역 유지)
    declare_parameter("crosswalk.approach_margin_m", 2.0);
    // 출발 조건(12-08 개정): 차량은 인도 → 횡단보도 → 인도로 건넌다. 기다리는 대상 = 차도에서 접근하는 차량.
    declare_parameter("crosswalk.person_limit_on_road", false);  // true = 차도 위에서도 접근 차량이 없으면 사람 앞 감속·정지
    declare_parameter("crosswalk.person_stop_when_unsure", true);
    declare_parameter("crosswalk.lead_room_m", -1.0);            // 음수 = 끔
    declare_parameter("crosswalk.wait_pedestrians", false);       // true = 폴리곤 점유·보행자가 비어야 출발(종전)
    declare_parameter("crosswalk.vehicle.enable", true);
    // 차량 판정 소스: union = 인지 모듈 물체 + 계획기 자체 점군 군집(기본) | perception = 인지 모듈만 | cloud = 점군만
    declare_parameter("crosswalk.vehicle.source", "union");
    declare_parameter("crosswalk.vehicle.trk_track_timeout_s", 1.0);
    declare_parameter("crosswalk.vehicle.trk_gate_m", 2.5);
    declare_parameter("crosswalk.vehicle.trk_min_travel_m", 1.5);
    declare_parameter("crosswalk.vehicle.sight_hold_s", 3.0);
    declare_parameter("crosswalk.vehicle.escape_margin_s", 0.3);
    declare_parameter("crosswalk.vehicle.intrude_max_m", 0.5);
    declare_parameter("crosswalk.vehicle.trk_max_speed", 20.0);
    declare_parameter("crosswalk.vehicle.cloud_topic", "/velodyne_points");
    declare_parameter("crosswalk.vehicle.watch_range_m", 35.0);
    declare_parameter("crosswalk.vehicle.edge_margin_m", 0.3);
    declare_parameter("crosswalk.vehicle.min_speed", 1.5);
    declare_parameter("crosswalk.vehicle.cluster_cell_m", 0.5);
    declare_parameter("crosswalk.vehicle.cluster_min_points", 3);
    declare_parameter("crosswalk.vehicle.track_gate_m", 2.5);
    declare_parameter("crosswalk.vehicle.vel_window_s", 0.5);
    declare_parameter("crosswalk.vehicle.vel_min_window_s", 0.25);
    declare_parameter("crosswalk.vehicle.track_timeout_s", 0.5);
    declare_parameter("crosswalk.vehicle.confirmed_timeout_s", 1.0);   // 확정 차는 이만큼 안 보여도 유지·외삽(가림 대비)
    declare_parameter("crosswalk.vehicle.confirm_hits", 2);
    declare_parameter("crosswalk.vehicle.band_margin_m", 1.0);
    declare_parameter("crosswalk.vehicle.resume_hold_s", 1.5);
    declare_parameter("crosswalk.vehicle.cross_yield_predict", true);
    declare_parameter("crosswalk.vehicle.conflict_margin_m", 0.5);
    declare_parameter("crosswalk.vehicle.time_margin_s", 1.0);
    declare_parameter("crosswalk.vehicle.commit_margin_m", 0.2);
    declare_parameter("crosswalk.vehicle.assumed_width_m", 2.0);
    declare_parameter("crosswalk.vehicle.assumed_length_m", 4.5);
    declare_parameter("crosswalk.vehicle.ego_react_s", 0.5);
    declare_parameter("crosswalk.vehicle.ego_decel", 1.0);
    declare_parameter("crosswalk.lookahead_m", 15.0);
    declare_parameter("crosswalk.stop_offset_m", 1.0);
    declare_parameter("crosswalk.slow_dist_m", 6.0);
    declare_parameter("crosswalk.stop_tolerance_m", 0.3);
    declare_parameter("crosswalk.approach_speed", 0.5);
    declare_parameter("crosswalk.cross_speed", 1.0);
    declare_parameter("crosswalk.signal.enable", true);
    declare_parameter("crosswalk.signal.topic", "/tl/state_id");
    declare_parameter("crosswalk.signal.timeout_s", 2.5);
    declare_parameter("crosswalk.signal.wait_timeout_s", 120.0);
    // 영상 횡단보도 인식(scripts/xw_crosswalk_vision.py) 대조 — 기록만 하고 판정에는 쓰지 않는다(12-15)
    declare_parameter("crosswalk.vision_xw.enable", false);
    declare_parameter("crosswalk.vision_xw.topic", "/xw/vision/crosswalk");
    declare_parameter("crosswalk.vision_xw.timeout_s", 1.0);
    declare_parameter("crosswalk.vision_xw.report_range_m", 8.0);
    declare_parameter("crosswalk.min_stop_s", 2.0);
    // min_stop_s 는 |v| < stopped_speed_eps 가 된 시점부터. 속도: /hunter_status.linear_velocity(바퀴 실측) 우선,
    // 없으면 위치 토픽(Odometry) twist. speed_timeout_s 보다 오래되면 미상 → 정지 명령 시점부터(폴백).
    declare_parameter("crosswalk.stopped_speed_eps", 0.05);
    declare_parameter("crosswalk.speed_timeout_s", 0.5);
    declare_parameter("crosswalk.clear_hold_s", 1.5);
    declare_parameter("crosswalk.wait_timeout_s", 30.0);
    declare_parameter("crosswalk.assist_repeat_s", 15.0);
    declare_parameter("crosswalk.exit_margin_m", 1.0);
    declare_parameter("crosswalk.pause_sec", 0.6);
    declare_parameter("crosswalk.pause_refresh_s", 0.2);
    declare_parameter("crosswalk.state_topic", "/bt/crosswalk_state");   // 모드 무관(/bt/behavior 와 같은 규칙)
    declare_parameter("crosswalk.state_pub_hz", 10.0);
    declare_parameter("crosswalk.map_frame", "map");
    declare_parameter("crosswalk.base_frame", "base_link");
  }

  void loadCrosswalkParams()
  {
    CrosswalkMonitor::Params cp;
    cp.enable = get_parameter("crosswalk.enable").as_bool();
    cp.lookahead_m = get_parameter("crosswalk.lookahead_m").as_double();
    cp.stop_offset_m = get_parameter("crosswalk.stop_offset_m").as_double();
    cp.slow_dist_m = get_parameter("crosswalk.slow_dist_m").as_double();
    cp.stop_tolerance_m = get_parameter("crosswalk.stop_tolerance_m").as_double();
    cp.approach_speed = get_parameter("crosswalk.approach_speed").as_double();
    cp.cross_speed = get_parameter("crosswalk.cross_speed").as_double();
    cp.use_signal = get_parameter("crosswalk.signal.enable").as_bool();
    cp.signal_wait_timeout_s = get_parameter("crosswalk.signal.wait_timeout_s").as_double();
    xw_sig_timeout_ = get_parameter("crosswalk.signal.timeout_s").as_double();
    xw_vxw_enable_ = get_parameter("crosswalk.vision_xw.enable").as_bool();
    xw_vxw_timeout_ = get_parameter("crosswalk.vision_xw.timeout_s").as_double();
    xw_vxw_range_ = get_parameter("crosswalk.vision_xw.report_range_m").as_double();
    cp.min_stop_s = get_parameter("crosswalk.min_stop_s").as_double();
    cp.stopped_speed_eps = get_parameter("crosswalk.stopped_speed_eps").as_double();
    xw_speed_timeout_ = get_parameter("crosswalk.speed_timeout_s").as_double();
    cp.clear_hold_s = get_parameter("crosswalk.clear_hold_s").as_double();
    cp.wait_timeout_s = get_parameter("crosswalk.wait_timeout_s").as_double();
    cp.assist_repeat_s = get_parameter("crosswalk.assist_repeat_s").as_double();
    cp.occupancy_margin_m = get_parameter("crosswalk.occupancy_margin_m").as_double();
    cp.occupancy_min_points = static_cast<int>(get_parameter("crosswalk.occupancy_min_points").as_int());
    cp.approach_margin_m = get_parameter("crosswalk.approach_margin_m").as_double();
    cp.exit_margin_m = get_parameter("crosswalk.exit_margin_m").as_double();
    xw_use_pcdet_ = get_parameter("crosswalk.use_detections").as_bool();
    xw_vis_enable_ = get_parameter("crosswalk.vision.enable").as_bool();
    // 모니터는 이 값으로 검출 전체를 켠다 — pcdet/비전 선별은 호스트(fillCrosswalkInput)가 한다
    cp.use_detections = xw_use_pcdet_ || xw_vis_enable_;
    cp.self_radius_m = get_parameter("crosswalk.self_radius_m").as_double();
    cp.wait_pedestrians = get_parameter("crosswalk.wait_pedestrians").as_bool();
    cp.person_limit_on_road = get_parameter("crosswalk.person_limit_on_road").as_bool();
    cp.person_stop_when_unsure = get_parameter("crosswalk.person_stop_when_unsure").as_bool();
    cp.lead_room_m = get_parameter("crosswalk.lead_room_m").as_double();
    cp.watch_vehicles = get_parameter("crosswalk.vehicle.enable").as_bool();
    cp.car_watch_range_m = get_parameter("crosswalk.vehicle.watch_range_m").as_double();
    cp.car_edge_margin_m = get_parameter("crosswalk.vehicle.edge_margin_m").as_double();
    cp.car_min_speed = get_parameter("crosswalk.vehicle.min_speed").as_double();
    cp.car_cluster_cell_m = get_parameter("crosswalk.vehicle.cluster_cell_m").as_double();
    cp.car_cluster_min_points = static_cast<int>(get_parameter("crosswalk.vehicle.cluster_min_points").as_int());
    cp.car_track_gate_m = get_parameter("crosswalk.vehicle.track_gate_m").as_double();
    cp.car_vel_window_s = get_parameter("crosswalk.vehicle.vel_window_s").as_double();
    cp.car_vel_min_window_s = get_parameter("crosswalk.vehicle.vel_min_window_s").as_double();
    cp.car_track_timeout_s = get_parameter("crosswalk.vehicle.track_timeout_s").as_double();
    cp.car_confirmed_timeout_s = get_parameter("crosswalk.vehicle.confirmed_timeout_s").as_double();
    cp.car_confirm_hits = static_cast<int>(get_parameter("crosswalk.vehicle.confirm_hits").as_int());
    cp.car_band_margin_m = get_parameter("crosswalk.vehicle.band_margin_m").as_double();
    cp.car_resume_hold_s = get_parameter("crosswalk.vehicle.resume_hold_s").as_double();
    cp.cross_yield_predict = get_parameter("crosswalk.vehicle.cross_yield_predict").as_bool();
    cp.car_conflict_margin_m = get_parameter("crosswalk.vehicle.conflict_margin_m").as_double();
    cp.car_time_margin_s = get_parameter("crosswalk.vehicle.time_margin_s").as_double();
    cp.car_commit_margin_m = get_parameter("crosswalk.vehicle.commit_margin_m").as_double();
    cp.car_assumed_width_m = get_parameter("crosswalk.vehicle.assumed_width_m").as_double();
    cp.car_assumed_length_m = get_parameter("crosswalk.vehicle.assumed_length_m").as_double();
    cp.ego_react_s = get_parameter("crosswalk.vehicle.ego_react_s").as_double();
    cp.ego_decel = get_parameter("crosswalk.vehicle.ego_decel").as_double();
    cp.road_source = get_parameter("crosswalk.vehicle.source").as_string();
    if (cp.road_source != "perception" && cp.road_source != "cloud" && cp.road_source != "union") {
      RCLCPP_ERROR(get_logger(), "crosswalk.vehicle.source='%s' 모름 — union 으로 대체", cp.road_source.c_str());
      cp.road_source = "union";
    }
    cp.trk_track_timeout_s = get_parameter("crosswalk.vehicle.trk_track_timeout_s").as_double();
    cp.trk_gate_m = get_parameter("crosswalk.vehicle.trk_gate_m").as_double();
    cp.trk_min_travel_m = get_parameter("crosswalk.vehicle.trk_min_travel_m").as_double();
    cp.car_sight_hold_s = get_parameter("crosswalk.vehicle.sight_hold_s").as_double();
    cp.car_escape_margin_s = get_parameter("crosswalk.vehicle.escape_margin_s").as_double();
    cp.car_intrude_max_m = get_parameter("crosswalk.vehicle.intrude_max_m").as_double();
    cp.trk_max_speed = get_parameter("crosswalk.vehicle.trk_max_speed").as_double();
    ctx_.crosswalk.setParams(cp);
    ctx_.crosswalk_pause_sec = get_parameter("crosswalk.pause_sec").as_double();
    ctx_.crosswalk_pause_refresh = get_parameter("crosswalk.pause_refresh_s").as_double();
    if (!(ctx_.crosswalk_pause_refresh < ctx_.crosswalk_pause_sec)) {
      RCLCPP_WARN(get_logger(), "crosswalk.pause_refresh_s(%.2f) >= pause_sec(%.2f) — 정지가 끊긴다, refresh = pause_sec/3",
                  ctx_.crosswalk_pause_refresh, ctx_.crosswalk_pause_sec);
      ctx_.crosswalk_pause_refresh = ctx_.crosswalk_pause_sec / 3.0;
    }
    xw_class_ = get_parameter("crosswalk.class_name").as_string();
    xw_occ_source_ = get_parameter("crosswalk.occupancy_source").as_string();
    if (xw_occ_source_ != "costmap" && xw_occ_source_ != "pointcloud" && xw_occ_source_ != "none") {
      RCLCPP_ERROR(get_logger(), "crosswalk.occupancy_source='%s' 모름 — costmap 으로 대체", xw_occ_source_.c_str());
      xw_occ_source_ = "costmap";
    }
    xw_occ_cost_min_ = static_cast<int>(get_parameter("crosswalk.occupancy_cost_min").as_int());
    xw_occ_timeout_ = get_parameter("crosswalk.occupancy_timeout_s").as_double();
    xw_min_coverage_ = get_parameter("crosswalk.occupancy_min_coverage").as_double();
    xw_cloud_max_range_ = get_parameter("crosswalk.cloud_max_range_m").as_double();
    xw_ground_cell_ = get_parameter("crosswalk.cloud_ground_cell_m").as_double();
    xw_min_h_ = get_parameter("crosswalk.cloud_min_height_m").as_double();
    xw_max_h_ = get_parameter("crosswalk.cloud_max_height_m").as_double();
    xw_det_classes_ = get_parameter("crosswalk.detection_classes").as_string_array();
    xw_det_timeout_ = get_parameter("crosswalk.detection_timeout_s").as_double();
    xw_vis_timeout_ = get_parameter("crosswalk.vision.timeout_s").as_double();
    xw_vis_frame_ = get_parameter("crosswalk.vision.frame").as_string();
    xw_vis_half_fov_ = 0.5 * get_parameter("crosswalk.vision.fov_deg").as_double() * M_PI / 180.0;
    xw_vis_rmin_ = get_parameter("crosswalk.vision.min_range_m").as_double();
    xw_vis_rmax_ = get_parameter("crosswalk.vision.max_range_m").as_double();
    xw_vis_suppress_ = get_parameter("crosswalk.vision.suppress_lidar_in_fov").as_bool();
    xw_map_frame_ = get_parameter("crosswalk.map_frame").as_string();
    xw_base_frame_ = get_parameter("crosswalk.base_frame").as_string();
    const double hz = get_parameter("crosswalk.state_pub_hz").as_double();
    xw_state_period_ = hz > 0.0 ? 1.0 / hz : 0.0;
  }

  static std::string resolvePackageUri(const std::string& p)
  {
    const std::string pfx = "package://";
    if (p.rfind(pfx, 0) != 0) return p;
    const std::string rest = p.substr(pfx.size());
    const auto slash = rest.find('/');
    if (slash == std::string::npos) return p;
    try {
      return ament_index_cpp::get_package_share_directory(rest.substr(0, slash)) + "/" + rest.substr(slash + 1);
    } catch (...) {
      return p;
    }
  }

  void loadAssets()
  {
    const std::string share = ament_index_cpp::get_package_share_directory("scv_bt_planner");
    tree_file_ = get_parameter("tree_file").as_string();
    if (tree_file_.empty()) tree_file_ = share + "/behavior_trees/scv_behavior.xml";
    std::string profiles_file = get_parameter("profiles_file").as_string();
    if (profiles_file.empty()) profiles_file = share + "/config/behavior_profiles.yaml";
    std::string err;
    if (!profiles_.loadProfiles(profiles_file, &err)) {
      RCLCPP_ERROR(get_logger(), "profiles load failed: %s", err.c_str());
    }
    const std::string smppi = resolvePackageUri(profiles_.smppiConfigPath());
    if (!profiles_.loadBaseline(smppi, &err)) {
      RCLCPP_WARN(get_logger(), "smppi baseline load failed (%s) — default baseline 사용", err.c_str());
    } else {
      RCLCPP_INFO(get_logger(), "smppi baseline: %s", smppi.c_str());
    }
    // 횡단 속도가 기본 속도보다 높게 적혀 있으면 실제로는 기본 속도로 건넌다 — 충돌 예상도 같은 속도로 계산하게 맞춘다
    const double vmax = profiles_.compute("crosswalk")["max_linear_velocity"];
    auto cp = ctx_.crosswalk.params();
    if (vmax > 0.0 && cp.cross_speed > vmax) {
      RCLCPP_WARN(get_logger(), "crosswalk.cross_speed %.2f > 기본 최고 속도 %.2f — %.2f 로 맞춤", cp.cross_speed, vmax, vmax);
      cp.cross_speed = vmax;
      ctx_.crosswalk.setParams(cp);
    }
    ctx_.person_in.cruise_speed = profiles_.compute("")["max_linear_velocity"];
    ctx_.profiles = &profiles_;
  }

  // ------------------------------------------------------------ I/O
  template <typename T>
  typename rclcpp::Publisher<T>::SharedPtr pub(const std::string& param, int depth = 10)
  {
    return create_publisher<T>(prefix_ + get_parameter(param).as_string(), depth);
  }

  void setupIo()
  {
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    // 출력 (shadow 면 /bt 접두)
    subgoal_pub_ = pub<geometry_msgs::msg::PoseStamped>("subgoal_topic");
    multi_pub_ = pub<cci::MultipleWaypoints>("multiple_waypoints_topic");
    target_pub_ = create_publisher<cci::TargetWaypoints>(
      prefix_ + get_parameter("target_waypoints_topic").as_string(),
      rclcpp::QoS(1).transient_local());
    mppi_pub_ = pub<cci::MPPIParams>("mppi_params_topic");
    estop_pub_ = pub<std_msgs::msg::Bool>("emergency_stop_topic");
    pause_pub_ = pub<cci::PauseCommand>("pause_command_topic");
    status_pub_ = pub<std_msgs::msg::String>("behavior_status_topic");
    assist_pub_ = pub<std_msgs::msg::String>("assist_request_topic");
    hint_pub_ = pub<std_msgs::msg::String>("localization_hint_topic");
    // A/B 비교 전용 (모드 무관하게 /bt/behavior)
    behavior_pub_ = create_publisher<std_msgs::msg::String>("/bt/behavior", 10);

    // 입력
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      get_parameter("current_position_topic").as_string(), 10,
      [this](nav_msgs::msg::Odometry::ConstSharedPtr m) { onOdom(*m); });
    path_sub_ = create_subscription<cci::PlannedPath>(
      get_parameter("planned_path_topic").as_string(), 10,
      [this](cci::PlannedPath::ConstSharedPtr m) { onPath(*m); });
    goal_sub_ = create_subscription<cci::ControllerGoalStatus>(
      get_parameter("goal_status_topic").as_string(), 10,
      [this](cci::ControllerGoalStatus::ConstSharedPtr m) { onGoalStatus(*m); });
    datum_sub_ = create_subscription<map_interfaces::msg::UtmLayer>(
      get_parameter("datum_topic").as_string(), rclcpp::QoS(1).transient_local().reliable(),
      [this](map_interfaces::msg::UtmLayer::ConstSharedPtr m) {
        origin_e_ = m->origin_easting; origin_n_ = m->origin_northing;
        ctx_.map_origin_utm = std::make_pair(m->origin_easting, m->origin_northing);
      });
    hunter_sub_ = create_subscription<hunter_msgs::msg::HunterStatus>(
      get_parameter("hunter_status_topic").as_string(), 10,
      [this](hunter_msgs::msg::HunterStatus::ConstSharedPtr m) { onHunterStatus(*m); });
    // 합류 직선 검사 + 상황 판단(지나갈 폭·추월 폭)
    costmap_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      get_parameter("join_costmap_topic").as_string(), 1,
      [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr m) { costmap_ = m; costmap_rx_t_ = steadyNow(); });
    setupSituationIo();
    setupCrosswalkIo();
  }

  void setupSituationIo()
  {
    situation_pub_ = create_publisher<std_msgs::msg::String>(get_parameter("situation_topic").as_string(), 10);
    const std::string ot = get_parameter("perception.topic").as_string();
    obj_sub_ = create_subscription<tracking_msgs::msg::DetectedObjectArray>(
      ot, rclcpp::SensorDataQoS(), [this](tracking_msgs::msg::DetectedObjectArray::ConstSharedPtr m) { onObjects(*m); });
    // 점군은 크기가 커서 두 번 받지 않는다: 횡단보도 점유가 같은 토픽을 받으면 그 콜백이 수신 시각을 적는다
    const std::string st = get_parameter("env.sensor_topic").as_string();
    sensor_shared_ = ctx_.crosswalk.params().enable && xw_occ_source_ == "pointcloud" &&
                     get_parameter("crosswalk.occupancy_topic").as_string() == st;
    if (!sensor_shared_) {
      sensor_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        st, rclcpp::SensorDataQoS(), [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr) { sensor_rx_t_ = steadyNow(); });
    }
    gps_sub_ = create_subscription<sensor_msgs::msg::NavSatFix>(
      get_parameter("env.gps_topic").as_string(), rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::NavSatFix::ConstSharedPtr m) {
        auto& e = ctx_.env_in;
        e.gps_seen = true;
        gps_rx_t_ = steadyNow();
        e.gps_fix = m->status.status >= 0 && std::isfinite(m->latitude) && std::isfinite(m->longitude);
        const double v = std::max(m->position_covariance[0], m->position_covariance[4]);
        const bool known = m->position_covariance_type != sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_UNKNOWN;
        e.gps_sigma = known && std::isfinite(v) && v >= 0.0 ? std::sqrt(v) : -1.0;
      });
    lidar_loc_sub_ = create_subscription<std_msgs::msg::String>(
      get_parameter("env.lidar_loc_topic").as_string(), rclcpp::QoS(1).transient_local().reliable(),
      [this](std_msgs::msg::String::ConstSharedPtr m) {
        ctx_.env_in.lidar_loc_seen = true;
        lidar_loc_rx_t_ = steadyNow();
        ctx_.env_in.lidar_loc_ok = m->data == lidar_loc_ok_;
      });
    RCLCPP_INFO(get_logger(), "[SIT] perception=%s sensor=%s gps=%s lidar_loc=%s", ot.c_str(), st.c_str(),
                get_parameter("env.gps_topic").as_string().c_str(), get_parameter("env.lidar_loc_topic").as_string().c_str());
  }

  // 인지 모듈 물체 → xw::ObjFrame. 메시지에 '이번에 실제로 본 것인가'가 없어 전부 측정으로 본다.
  void onObjects(const tracking_msgs::msg::DetectedObjectArray& m)
  {
    obj_any_ = true;
    if (m.header.stamp.sec < 0) { obj_err_ = "bad stamp"; return; }
    try {
      const rclcpp::Time stamp(m.header.stamp, RCL_ROS_TIME);
      const double t = stamp.seconds();
      if (t == obj_last_t_) return;
      geometry_msgs::msg::TransformStamped fix;
      try {
        fix = tf_buffer_->lookupTransform(obj_fixed_, m.header.frame_id, stamp);
      } catch (const tf2::TransformException&) {   // 그 시각 TF 가 없으면 최신값
        fix = tf_buffer_->lookupTransform(obj_fixed_, m.header.frame_id, tf2::TimePointZero);
      }
      const auto mf = tf_buffer_->lookupTransform(xw_map_frame_, obj_fixed_, tf2::TimePointZero);
      xw::ObjFrame fr;
      fr.t = t;
      fr.fix_yaw = yawOf(mf.transform.rotation);
      for (const auto& o : m.objects) {
        xw::TrackedObj q;
        q.id = o.id;
        q.cls = xw::classOf(o.label);
        geometry_msgs::msg::Point c, pf, pm;
        c.x = o.pose[0]; c.y = o.pose[1]; c.z = 0.0;
        tf2::doTransform(c, pf, fix);
        tf2::doTransform(pf, pm, mf);
        q.cf = {pf.x, pf.y};
        q.c = {pm.x, pm.y};
        q.l = o.dimensions[0];
        q.w = o.dimensions[1];
        fr.objs.push_back(q);
      }
      obj_err_.clear();
      obj_last_t_ = t;
      obj_frames_.push_back(std::move(fr));
      if (obj_frames_.size() > 10) obj_frames_.pop_front();
    } catch (const std::exception& e) {   // 콜백 밖으로 내보내지 않는다(노드가 죽으면 정지 판단도 없어진다)
      obj_err_ = "tf";
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "[SIT] 인지 결과 변환 실패: %s", e.what());
    }
  }

  std::string objectState()
  {
    if (!obj_any_) return "never";
    const size_t pubs = obj_sub_->get_publisher_count();
    if (pubs > 1) return "publishers " + std::to_string(pubs);   // 인지 노드 두 개가 같은 토픽을 쓰면 id 가 섞인다
    if (!obj_err_.empty()) return obj_err_;
    const double age = get_clock()->now().seconds() - obj_last_t_;
    if (age < -obj_future_tol_) return "future stamp";
    if (age > obj_timeout_) { char b[32]; std::snprintf(b, sizeof(b), "stale %.1fs", age); return b; }
    return "";
  }

  // 이번 틱의 상황 판단 입력을 채우고 판단한다.
  void updateSituation()
  {
    const double now = ctx_.now;
    std::optional<xw::Pt> pose;
    try {
      const auto tr = tf_buffer_->lookupTransform(xw_map_frame_, xw_base_frame_, tf2::TimePointZero);
      pose = xw::Pt{tr.transform.translation.x, tr.transform.translation.y};
    } catch (...) {
      // TF 가 없으면 위치 토픽이 map 프레임일 때만 그것을 쓴다(/odom 은 odom 프레임이라 안 된다)
      if (ctx_.pose && odom_frame_ == xw_map_frame_) pose = xw::Pt{ctx_.pose->x, ctx_.pose->y};
    }
    ctx_.crosswalk_in.pose = pose;
    auto& p = ctx_.person_in;
    p.pose = pose;
    p.path = ctx_.mapPath(pose);
    p.state = objectState();
    p.frames.assign(obj_frames_.begin(), obj_frames_.end());
    obj_frames_.clear();
    ctx_.crosswalk_in.obj_state = p.state;
    ctx_.crosswalk_in.obj_frames = p.frames;

    auto& e = ctx_.env_in;
    if (sensor_rx_t_ >= 0.0) e.sensor_age = now - sensor_rx_t_;
    if (e.gps_seen) e.gps_age = now - gps_rx_t_;
    if (e.lidar_loc_seen) e.lidar_loc_age = now - lidar_loc_rx_t_;
    e.free_width.reset();
    p.side_free = false;
    const auto g = costmap_;
    if (g && pose && now - costmap_rx_t_ <= costmap_timeout_ && g->info.resolution > 0.0) {
      try {
        const auto tr = tf_buffer_->lookupTransform(g->header.frame_id, xw_map_frame_, tf2::TimePointZero);
        const double th = yawOf(tr.transform.rotation), c = std::cos(th), s = std::sin(th);
        const double tx = tr.transform.translation.x, ty = tr.transform.translation.y;
        const double res = g->info.resolution, ox = g->info.origin.position.x, oy = g->info.origin.position.y;
        const int W = static_cast<int>(g->info.width), H = static_cast<int>(g->info.height);
        // outside = 격자 밖·미지 칸을 막힌 것으로 볼지: 폭 감속에서는 아니오, 추월 여유에서는 예
        auto cell = [=](const xw::Pt& q, bool outside) {
          const int col = static_cast<int>(std::floor((c * q.x - s * q.y + tx - ox) / res));
          const int row = static_cast<int>(std::floor((s * q.x + c * q.y + ty - oy) / res));
          if (col < 0 || row < 0 || col >= W || row >= H) return outside;
          const int v = g->data[static_cast<size_t>(row) * W + col];
          return v < 0 ? outside : v >= join_clear_lethal_;
        };
        // 사람은 /costmap 에도 찍힌다. 빼지 않으면 앞사람이 '폭이 좁음'이 되어 사람 가지를 가린다(직전 틱 위치 사용)
        const auto& people = ctx_.person.output().around;
        e.free_width = freeWidthAhead(p.path, *pose, width_from_, width_to_, width_half_, [&](const xw::Pt& q) {
          return cell(q, false) && std::none_of(people.begin(), people.end(), [&](const xw::Pt& c) {
            return std::hypot(q.x - c.x, q.y - c.y) <= person_mask_;
          });
        });
        if (ctx_.person.output().ahead) {
          const double to = ctx_.person.output().ahead->gap + 3.0;
          for (int side : {1, -1}) {
            p.side_free = p.side_free || sideFree(p.path, *pose, 0.5, to, side, side_offset_, side_width_,
                                                  [&](const xw::Pt& q) { return cell(q, true); });
          }
        }
      } catch (...) {
      }
    }
    ctx_.assessSituation();
  }

  void publishSituation()
  {
    const auto& e = ctx_.env.output();
    const auto& p = ctx_.person.output();
    const std::string key = e.reason() + (e.gps_weak ? "|gps_weak" : "") + "|" + (p.oncoming ? "oncoming" : "") +
                            (p.stop ? "!" : "") + (p.follow_cap ? "|follow" : "") +
                            (p.ahead ? std::string("|overtake=") + (p.overtake_ok ? "ok" : "no") : "");
    const bool changed = key != sit_key_;
    if (!changed && ctx_.now - sit_pub_t_ < 0.2) return;
    auto r2 = [](double v) { return std::round(v * 100.0) / 100.0; };
    nlohmann::json j;
    j["env"] = {{"reason", e.reason()}, {"sensor_lost", e.sensor_lost}, {"gps_weak", e.gps_weak},
                {"loc_unreliable", e.loc_unreliable}, {"narrow", e.narrow}};
    j["env"]["gps_sigma"] = ctx_.env_in.gps_seen ? nlohmann::json(r2(ctx_.env_in.gps_sigma)) : nlohmann::json();
    j["env"]["lidar_loc_ok"] = ctx_.env_in.lidar_loc_seen ? nlohmann::json(ctx_.env_in.lidar_loc_ok) : nlohmann::json();
    j["env"]["free_width"] = ctx_.env_in.free_width ? nlohmann::json(r2(*ctx_.env_in.free_width)) : nlohmann::json();
    j["perception"] = p.state;
    auto person = [&](const PersonMonitor::Person& q) {
      return nlohmann::json{{"id", q.id}, {"gap", r2(q.gap)}, {"lat", r2(q.lateral)}, {"v", r2(q.v_along)}};
    };
    j["persons"] = nlohmann::json::array();
    for (const auto& q : p.persons) j["persons"].push_back(person(q));
    j["oncoming"] = p.oncoming ? person(*p.oncoming) : nlohmann::json();
    j["ahead"] = p.ahead ? person(*p.ahead) : nlohmann::json();
    j["person_stop"] = p.stop;
    j["side"] = p.side ? person(*p.side) : nlohmann::json();
    j["side_stop"] = p.side_stop;
    j["limit"] = ctx_.limit_reason;
    j["person_lost"] = p.lost;
    j["overtake"] = p.ahead ? nlohmann::json{{"ok", p.overtake_ok}, {"why", p.overtake_why}} : nlohmann::json();
    j["speed_cap"] = ctx_.speed_cap ? nlohmann::json(r2(*ctx_.speed_cap)) : nlohmann::json();
    std_msgs::msg::String m; m.data = j.dump();
    situation_pub_->publish(m);
    sit_pub_t_ = ctx_.now;
    if (changed) {
      RCLCPP_INFO(get_logger(), "[SIT] env='%s'%s perception=%s oncoming=%s ahead=%s%s", e.reason().c_str(),
                  e.gps_weak ? " gps_weak" : "", p.state.c_str(), p.oncoming ? j["oncoming"].dump().c_str() : "-",
                  p.ahead ? j["ahead"].dump().c_str() : "-",
                  p.ahead ? (std::string(" overtake(기록만)=") + (p.overtake_ok ? "ok" : "no: " + p.overtake_why)).c_str() : "");
      sit_key_ = key;
    }
  }

  void setupCrosswalkIo()
  {
    xw_state_pub_ = create_publisher<std_msgs::msg::String>(get_parameter("crosswalk.state_topic").as_string(), 10);
    if (!ctx_.crosswalk.params().enable) {
      RCLCPP_INFO(get_logger(), "[XW] crosswalk.enable=false — 횡단보도 동작 없음");
      return;
    }
    // map_provider 는 ~/semantic 을 latched(TRANSIENT_LOCAL, depth 1, reliable) 로 발행한다
    semantic_sub_ = create_subscription<map_interfaces::msg::SemanticLayer>(
      get_parameter("crosswalk.semantic_topic").as_string(), rclcpp::QoS(1).transient_local().reliable(),
      [this](map_interfaces::msg::SemanticLayer::ConstSharedPtr m) { onSemantic(*m); });
    const std::string occ_topic = get_parameter("crosswalk.occupancy_topic").as_string();
    if (xw_occ_source_ == "costmap") {
      xw_grid_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
        occ_topic, 1, [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr m) {
          xw_grid_ = m; xw_occ_rx_t_ = steadyNow(); xw_occ_dirty_ = true;
        });
    } else if (xw_occ_source_ == "pointcloud") {
      xw_cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        occ_topic, rclcpp::SensorDataQoS(), [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) {
          xw_cloud_ = m; xw_occ_rx_t_ = steadyNow(); xw_occ_dirty_ = true;
          if (sensor_shared_) sensor_rx_t_ = xw_occ_rx_t_;
        });
    }
    if (ctx_.crosswalk.params().use_signal) {
      // 신호등 인식(tl_roi_infer /tl/state_id: 0 미인식, 1 red, 2 yellow, 3 green, 4 left). keepalive 1 s — timeout 안의 것만 쓴다.
      const std::string st = get_parameter("crosswalk.signal.topic").as_string();
      xw_sig_sub_ = create_subscription<std_msgs::msg::Int32>(
        st, rclcpp::QoS(10).reliable(), [this](std_msgs::msg::Int32::ConstSharedPtr m) {
          xw_sig_ = m->data; xw_sig_rx_t_ = steadyNow();
        });
      RCLCPP_INFO(get_logger(), "[XW] signal: topic=%s timeout=%.1f s (red/yellow = wait, green = go, none = vehicle rule)",
                  st.c_str(), xw_sig_timeout_);
    }
    if (xw_vxw_enable_) {
      const std::string vt = get_parameter("crosswalk.vision_xw.topic").as_string();
      xw_vxw_sub_ = create_subscription<std_msgs::msg::String>(vt, 10, [this](std_msgs::msg::String::ConstSharedPtr m) {
        const auto j = nlohmann::json::parse(m->data, nullptr, false);
        if (j.is_discarded() || !j.is_object() || !j.contains("state") || !j["state"].is_string()) return;
        const std::string st = j["state"].get<std::string>();
        if (st != "none" && st != "seen" && st != "confirmed") return;
        std::optional<xw::Pt> near;
        if (j.contains("near") && j["near"].is_array() && j["near"].size() == 2 && j["near"][0].is_number() &&
            j["near"][1].is_number()) {
          near = xw::Pt{j["near"][0].get<double>(), j["near"][1].get<double>()};
        }
        if (st != "none" && !near) return;   // 위치 없는 '보임'은 쓸 수 없다
        xw_vxw_state_ = st; xw_vxw_near_ = near; xw_vxw_rx_t_ = steadyNow();
      });
      RCLCPP_INFO(get_logger(), "[XW] vision crosswalk: topic=%s timeout=%.1f s (기록·대조만, 판정에 안 씀)", vt.c_str(),
                  xw_vxw_timeout_);
    }
    if (ctx_.crosswalk.params().watch_vehicles) {
      RCLCPP_INFO(get_logger(), "[XW] vehicle source: %s", ctx_.crosswalk.params().road_source.c_str());
    }
    if (ctx_.crosswalk.params().watch_vehicles && ctx_.crosswalk.params().road_source != "perception") {
      const std::string rt = get_parameter("crosswalk.vehicle.cloud_topic").as_string();
      xw_road_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        rt, rclcpp::SensorDataQoS(), [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) {
          xw_road_cloud_ = m; xw_road_rx_t_ = steadyNow(); xw_road_dirty_ = true;
        });
      RCLCPP_INFO(get_logger(), "[XW] vehicle watch: cloud=%s range=%.0f m min_speed=%.1f m/s, wait_pedestrians=%s",
                  rt.c_str(), ctx_.crosswalk.params().car_watch_range_m, ctx_.crosswalk.params().car_min_speed,
                  ctx_.crosswalk.params().wait_pedestrians ? "true" : "false");
    }
    if (xw_use_pcdet_) {
      det_sub_ = create_subscription<visualization_msgs::msg::MarkerArray>(
        get_parameter("crosswalk.detection_topic").as_string(), 10,
        [this](visualization_msgs::msg::MarkerArray::ConstSharedPtr m) {
          if (parseDetections(*m, &xw_dets_)) xw_det_rx_t_ = steadyNow();
        });
    }
    if (xw_vis_enable_) {
      vis_sub_ = create_subscription<visualization_msgs::msg::MarkerArray>(
        get_parameter("crosswalk.vision.topic").as_string(), 10,
        [this](visualization_msgs::msg::MarkerArray::ConstSharedPtr m) {
          if (parseDetections(*m, &xw_vis_dets_)) xw_vis_rx_t_ = steadyNow();
        });
    }
    RCLCPP_INFO(get_logger(), "[XW] crosswalk: semantic=%s occupancy=%s(%s) detections=%s vision=%s",
                get_parameter("crosswalk.semantic_topic").as_string().c_str(), xw_occ_source_.c_str(),
                occ_topic.c_str(),
                xw_use_pcdet_ ? get_parameter("crosswalk.detection_topic").as_string().c_str() : "off",
                xw_vis_enable_ ? get_parameter("crosswalk.vision.topic").as_string().c_str() : "off");
  }

  void onSemantic(const map_interfaces::msg::SemanticLayer& m)
  {
    std::vector<CrosswalkMonitor::Polygon> polys;
    size_t holes = 0;
    for (const auto& p : m.polygons) {
      if (p.class_name != xw_class_) continue;
      CrosswalkMonitor::Polygon pg;
      pg.id = p.id.empty() ? ("crosswalk_" + std::to_string(polys.size())) : p.id;
      for (const auto& q : p.exterior.points) pg.ring.push_back({q.x, q.y});
      if (pg.ring.size() >= 2 && std::hypot(pg.ring.front().x - pg.ring.back().x,
                                            pg.ring.front().y - pg.ring.back().y) < 1e-6) {
        pg.ring.pop_back();   // 닫힌 외곽선이면 중복 끝점 제거
      }
      if (pg.ring.size() < 3) {
        RCLCPP_WARN(get_logger(), "[XW] semantic %s: 꼭짓점 %zu 개 — 무시", pg.id.c_str(), pg.ring.size());
        continue;
      }
      holes += p.holes.size();
      polys.push_back(std::move(pg));
    }
    RCLCPP_INFO(get_logger(), "[XW] semantic layer: polygons=%zu, %s=%zu%s", m.polygons.size(), xw_class_.c_str(),
                polys.size(), holes ? " (holes 무시 — 횡단보도 판정은 외곽선만)" : "");
    if (polys.empty() && ctx_.crosswalk.active()) {
      RCLCPP_INFO(get_logger(), "[XW] crosswalk 폴리곤 없음 — 횡단보도 동작 없음");
    }
    ctx_.crosswalk.setPolygons(std::move(polys));
  }

  // jay_tracker ros2_tracker.py: 박스(CUBE, ns tracked_obj) + TEXT(ns ids, "<ClassName> <track_id>"), frame = 라이다.
  // TEXT 위치(박스 중심 + z 오프셋)의 x,y 를 map 으로 변환해 쓴다. 비전(xw_vision_fusion.py)도 같은 형식으로 낸다.
  // 변환 실패 시 false(이번 메시지는 버린다 — 오래되면 '검출 없음'이 아니라 비전은 백업으로, pcdet 는 검출 없음으로).
  bool parseDetections(const visualization_msgs::msg::MarkerArray& m, std::vector<CrosswalkMonitor::Detection>* out)
  {
    std::vector<CrosswalkMonitor::Detection> dets;
    for (const auto& mk : m.markers) {
      if (mk.type != visualization_msgs::msg::Marker::TEXT_VIEW_FACING) continue;
      if (mk.action != visualization_msgs::msg::Marker::ADD) continue;
      std::string cls, id;
      if (!xw::parseDetectionText(mk.text, &cls, &id)) continue;
      if (!xw::classMatches(cls, xw_det_classes_)) continue;
      const std::string frame = mk.header.frame_id.empty() ? xw_map_frame_ : mk.header.frame_id;
      double c = 1.0, s = 0.0, tx = 0.0, ty = 0.0;
      if (frame != xw_map_frame_) {
        try {
          const auto tr = tf_buffer_->lookupTransform(xw_map_frame_, frame, tf2::TimePointZero);
          const double th = yawOf(tr.transform.rotation);
          c = std::cos(th); s = std::sin(th); tx = tr.transform.translation.x; ty = tr.transform.translation.y;
        } catch (const std::exception& e) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "[XW] detections TF %s<-%s 없음: %s",
                               xw_map_frame_.c_str(), frame.c_str(), e.what());
          return false;
        }
      }
      const double x = mk.pose.position.x, y = mk.pose.position.y;
      dets.push_back({cls + " " + id, xw::Pt{c * x - s * y + tx, s * x + c * y + ty}});
    }
    *out = std::move(dets);
    return true;
  }

  // 비전이 신선한가(주 판정 가능). 상태가 바뀌면 기록하고 점유를 다시 센다(부채꼴 제외가 켜지고 꺼지므로).
  bool visionFresh(double now)
  {
    const bool fresh = xw_vis_enable_ && now - xw_vis_rx_t_ <= xw_vis_timeout_;
    const char* st = !xw_vis_enable_ ? "off" : (fresh ? "ok" : "stale");
    if (xw_vis_state_ != st) {
      if (!xw_vis_state_.empty() || std::string(st) != "off") {
        RCLCPP_INFO(get_logger(), "[XW] vision %s%s", st,
                    fresh ? (xw_vis_suppress_ ? " — 카메라 시야 안은 비전이 판정(라이다 점유 제외)" : " — 보강")
                          : (xw_vis_enable_ ? " — 라이다 점유 백업" : ""));
      }
      xw_vis_state_ = st;
      xw_occ_dirty_ = true;
    }
    return fresh;
  }

  // 비전 부채꼴 판정기: map 점 → vision.frame. 비전이 주 판정이 아니거나 TF 가 없으면 nullopt(제외 없음 — 백업 유지).
  std::optional<std::function<bool(const xw::Pt&)>> visionMask()
  {
    if (!xw_vis_suppress_ || xw_vis_state_ != "ok") return std::nullopt;
    try {
      const auto tr = tf_buffer_->lookupTransform(xw_vis_frame_, xw_map_frame_, tf2::TimePointZero);
      const double th = yawOf(tr.transform.rotation);
      const double c = std::cos(th), s = std::sin(th), tx = tr.transform.translation.x, ty = tr.transform.translation.y;
      const double hf = xw_vis_half_fov_, r0 = xw_vis_rmin_, r1 = xw_vis_rmax_;
      return std::function<bool(const xw::Pt&)>([=](const xw::Pt& p) {
        return xw::inFov(xw::Pt{c * p.x - s * p.y + tx, s * p.x + c * p.y + ty}, hf, r0, r1);
      });
    } catch (const std::exception& e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "[XW] vision TF %s<-%s 없음: %s — 라이다 점유 전역",
                           xw_vis_frame_.c_str(), xw_map_frame_.c_str(), e.what());
      return std::nullopt;
    }
  }

  // 이번 틱 횡단보도 입력(자세·인지 물체는 updateSituation 이 채운다): 점유 수(watch 폴리곤 확장 영역), 신선한 검출.
  void fillCrosswalkInput()
  {
    auto& in = ctx_.crosswalk_in;
    // 점유: watch 폴리곤이 생기거나 바뀌었거나 새 입력이 오면 다시 센다
    const auto* w = ctx_.crosswalk.watchPolygon();
    const double now = ctx_.now;
    const bool vis = visionFresh(now);
    in.vision = xw_vis_state_;
    if (xw_occ_source_ == "none") {
      in.occ_points = 0;
      in.occ_unknown.clear();
    } else if (!w) {
      in.occ_points = -1;
      in.occ_unknown = "no watch polygon";
      xw_occ_for_.clear();
    } else if (now - xw_occ_rx_t_ > xw_occ_timeout_) {
      in.occ_points = -1;   // 오래됨/미수신 → 미상(비어 있지 않음)
      char buf[64];
      if (xw_occ_rx_t_ < 0.0) std::snprintf(buf, sizeof(buf), "no %s data", xw_occ_source_.c_str());
      else std::snprintf(buf, sizeof(buf), "stale %.1fs", now - xw_occ_rx_t_);
      in.occ_unknown = buf;
    } else if (xw_occ_dirty_ || xw_occ_for_ != w->id) {
      in.occ_unknown.clear();
      in.occ_points = (xw_occ_source_ == "costmap") ? countGrid(in.pose, &in.occ_unknown)
                                                    : countCloud(in.pose, &in.occ_unknown);
      xw_occ_dirty_ = false;
      xw_occ_for_ = w->id;
    }
    // 차량 속도: hunter_status(바퀴) → odom twist → 미상
    const char* src = "none";
    if (now - hunter_speed_t_ <= xw_speed_timeout_) { in.speed = hunter_speed_; src = "hunter_status"; }
    else if (now - odom_speed_t_ <= xw_speed_timeout_) { in.speed = odom_speed_; src = "odometry"; }
    else in.speed.reset();
    if (xw_speed_src_ != src) {
      RCLCPP_INFO(get_logger(), "[XW] vehicle speed source: %s%s", src,
                  in.speed ? "" : " — min_stop_s 는 정지 명령 시점부터(폴백)");
      xw_speed_src_ = src;
    }
    fillRoadPoints(now);
    in.signal = (now - xw_sig_rx_t_ <= xw_sig_timeout_ && xw_sig_ >= 1 && xw_sig_ <= 3) ? xw_sig_ : 0;
    in.detections.clear();
    if (xw_use_pcdet_ && now - xw_det_rx_t_ <= xw_det_timeout_) in.detections = xw_dets_;
    if (vis) in.detections.insert(in.detections.end(), xw_vis_dets_.begin(), xw_vis_dets_.end());
  }

  // 차도 감시 띠(roadWatch) 안의 지면 위 점(map)을 모아 상태기에 넘긴다 — 새 점군일 때만. 추적·속도는 상태기가 한다.
  void fillRoadPoints(double now)
  {
    auto& in = ctx_.crosswalk_in;
    if (!ctx_.crosswalk.params().watch_vehicles || ctx_.crosswalk.params().road_source == "perception") return;
    if (!ctx_.crosswalk.roadWatch()) {
      in.road_t = -1.0; in.road_unknown = "no road frame"; in.road_pts.clear();
      xw_road_dirty_ = true;   // 띠가 생기면 가진 점군으로 바로 센다
      return;
    }
    const auto pc = xw_road_cloud_;
    if (!pc || now - xw_road_rx_t_ > xw_occ_timeout_) {
      char buf[48];
      if (!pc) std::snprintf(buf, sizeof(buf), "no cloud");
      else std::snprintf(buf, sizeof(buf), "stale %.1fs", now - xw_road_rx_t_);
      in.road_t = -1.0; in.road_unknown = buf; in.road_pts.clear();
      return;
    }
    if (!xw_road_dirty_) return;
    xw_road_dirty_ = false;
    double tx, ty, tz;
    tf2::Matrix3x3 R;
    try {
      const auto tr = tf_buffer_->lookupTransform(xw_map_frame_, pc->header.frame_id, tf2::TimePointZero);
      tf2::Quaternion q;
      tf2::fromMsg(tr.transform.rotation, q);
      R.setRotation(q);
      tx = tr.transform.translation.x; ty = tr.transform.translation.y; tz = tr.transform.translation.z;
    } catch (...) {
      in.road_t = -1.0; in.road_unknown = "tf " + xw_map_frame_ + "<-" + pc->header.frame_id; in.road_pts.clear();
      return;
    }
    const double slack = std::max(0.0, xw_ground_cell_);   // 지면 추정에 주변 칸이 필요하다
    xw_road_pts3_.clear();
    try {
      sensor_msgs::PointCloud2ConstIterator<float> ix(*pc, "x"), iy(*pc, "y"), iz(*pc, "z");
      for (; ix != ix.end(); ++ix, ++iy, ++iz) {
        const double x = *ix, y = *iy, z = *iz;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        const tf2::Vector3 m = R * tf2::Vector3(x, y, z);
        const xw::Pt3 p{m.x() + tx, m.y() + ty, m.z() + tz};
        if (ctx_.crosswalk.inRoadWatch(xw::Pt{p.x, p.y}, slack)) xw_road_pts3_.push_back(p);
      }
    } catch (const std::exception& e) {
      in.road_t = -1.0; in.road_unknown = "cloud read"; in.road_pts.clear();
      return;
    }
    in.road_pts = xw::aboveLocalGround(xw_road_pts3_, xw_ground_cell_, xw_min_h_, xw_max_h_);
    in.road_t = rclcpp::Time(pc->header.stamp).seconds();
    in.road_unknown.clear();
  }

  // costmap 셀(값 >= occupancy_cost_min) 중 watch 확장 영역 안 셀 수. TF 없으면 -1.
  int countGrid(const std::optional<xw::Pt>& self, std::string* why)
  {
    const auto g = xw_grid_;
    const auto* w = ctx_.crosswalk.watchPolygon();
    if (!g || !w || g->info.resolution <= 0.0) { *why = "no grid"; return -1; }
    double c, s, tx, ty;   // grid ← map
    try {
      const auto tr = tf_buffer_->lookupTransform(g->header.frame_id, xw_map_frame_, tf2::TimePointZero);
      const double th = yawOf(tr.transform.rotation);
      c = std::cos(th); s = std::sin(th); tx = tr.transform.translation.x; ty = tr.transform.translation.y;
    } catch (...) {
      *why = "tf " + g->header.frame_id + "<-" + xw_map_frame_;
      return -1;
    }
    const double margin = ctx_.crosswalk.params().occupancy_margin_m;
    const xw::Box b = xw::bbox(w->ring, margin);
    // map bbox 네 모서리를 grid 로 보내 셀 범위를 잡는다
    double gx0 = 1e18, gy0 = 1e18, gx1 = -1e18, gy1 = -1e18;
    for (const auto& q : {xw::Pt{b.x0, b.y0}, xw::Pt{b.x1, b.y0}, xw::Pt{b.x0, b.y1}, xw::Pt{b.x1, b.y1}}) {
      const double gx = c * q.x - s * q.y + tx, gy = s * q.x + c * q.y + ty;
      gx0 = std::min(gx0, gx); gy0 = std::min(gy0, gy); gx1 = std::max(gx1, gx); gy1 = std::max(gy1, gy);
    }
    const auto& info = g->info;
    const int W = static_cast<int>(info.width), H = static_cast<int>(info.height);
    const double res = info.resolution, ox = info.origin.position.x, oy = info.origin.position.y;
    const double oyaw = yawOf(info.origin.orientation);
    if (std::fabs(oyaw) > 1e-6) { *why = "rotated grid origin"; return -1; }   // local_costmap 은 0
    // 커버리지: watch 영역 표본점 중 격자 안이고 관측된(>=0) 셀 비율. 격자 밖·미지 셀을 '비어 있음'으로 세지 않는다
    // (클램프로 조용히 버리면 긴 횡단보도·작은 격자에서 먼 쪽 보행자를 놓친다 — fail-open 방지).
    const double cov = ctx_.crosswalk.watchCoverage([&](const xw::Pt& p) {
      const double gx = c * p.x - s * p.y + tx, gy = s * p.x + c * p.y + ty;
      const int col = static_cast<int>(std::floor((gx - ox) / res)), row = static_cast<int>(std::floor((gy - oy) / res));
      if (col < 0 || row < 0 || col >= W || row >= H) return false;
      return g->data[static_cast<size_t>(row) * W + col] >= 0;
    }, std::max(res, 0.2));
    if (cov < xw_min_coverage_) {
      char buf[48];
      std::snprintf(buf, sizeof(buf), "coverage %.2f", cov);
      *why = buf;
      return -1;
    }
    const int c0 = std::max(0, static_cast<int>(std::floor((gx0 - ox) / res)));
    const int c1 = std::min(W - 1, static_cast<int>(std::floor((gx1 - ox) / res)));
    const int r0 = std::max(0, static_cast<int>(std::floor((gy0 - oy) / res)));
    const int r1 = std::min(H - 1, static_cast<int>(std::floor((gy1 - oy) / res)));
    const double r2 = ctx_.crosswalk.params().self_radius_m * ctx_.crosswalk.params().self_radius_m;
    const auto vmask = visionMask();
    int n = 0;
    for (int r = r0; r <= r1; ++r) {
      for (int col = c0; col <= c1; ++col) {
        const int v = g->data[static_cast<size_t>(r) * W + col];
        if (v < xw_occ_cost_min_) continue;
        // 셀 중심 grid → map (역변환)
        const double gx = ox + (col + 0.5) * res - tx, gy = oy + (r + 0.5) * res - ty;
        const xw::Pt p{c * gx + s * gy, -s * gx + c * gy};
        if (self) {
          const double dx = p.x - self->x, dy = p.y - self->y;
          if (dx * dx + dy * dy <= r2) continue;
        }
        if (vmask && (*vmask)(p)) continue;   // 카메라 시야 안 = 비전이 판정
        if (xw::inExpanded(p, w->ring, margin)) ++n;
      }
    }
    return n;
  }

  int countCloud(const std::optional<xw::Pt>& self, std::string* why)
  {
    const auto pc = xw_cloud_;
    if (!pc || !ctx_.crosswalk.watchPolygon()) { *why = "no cloud"; return -1; }
    double tx, ty, tz;     // map ← cloud (3D: 높이 필터는 map 의 z 로 판단 — 차체 기울기 포함)
    tf2::Matrix3x3 R;
    try {
      const auto tr = tf_buffer_->lookupTransform(xw_map_frame_, pc->header.frame_id, tf2::TimePointZero);
      tf2::Quaternion q;
      tf2::fromMsg(tr.transform.rotation, q);
      R.setRotation(q);
      tx = tr.transform.translation.x; ty = tr.transform.translation.y; tz = tr.transform.translation.z;
    } catch (...) {
      *why = "tf " + xw_map_frame_ + "<-" + pc->header.frame_id;
      return -1;
    }
    // 점군은 '없음'과 '안 보임'을 구분 못 한다 — watch 영역 최원점이 센서 사거리 밖이면 미상.
    // 센서 위치 = 점군 프레임 원점(map). 지면 제거 노드의 max_range(15~20 m)에 맞춰 cloud_max_range_m 을 둔다.
    const double far = ctx_.crosswalk.watchMaxRange(xw::Pt{tx, ty});
    if (far > xw_cloud_max_range_) {
      char buf[48];
      std::snprintf(buf, sizeof(buf), "range %.1f>%.1f", far, xw_cloud_max_range_);
      *why = buf;
      return -1;
    }
    // watch 확장 영역 bbox(+지면 칸 하나) 안 점만 모은다 — 지면 추정에 주변 칸이 필요하다
    const xw::Box b = xw::bbox(ctx_.crosswalk.watchPolygon()->ring,
                               ctx_.crosswalk.params().occupancy_margin_m + std::max(0.0, xw_ground_cell_));
    xw_pts3_.clear();
    try {
      sensor_msgs::PointCloud2ConstIterator<float> ix(*pc, "x"), iy(*pc, "y"), iz(*pc, "z");
      for (; ix != ix.end(); ++ix, ++iy, ++iz) {
        const double x = *ix, y = *iy, z = *iz;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        const tf2::Vector3 m = R * tf2::Vector3(x, y, z);
        const xw::Pt3 p{m.x() + tx, m.y() + ty, m.z() + tz};
        if (b.contains(xw::Pt{p.x, p.y})) xw_pts3_.push_back(p);
      }
    } catch (const std::exception& e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "[XW] point cloud 읽기 실패: %s", e.what());
      return -1;
    }
    xw_pts_ = xw::aboveLocalGround(xw_pts3_, xw_ground_cell_, xw_min_h_, xw_max_h_);
    if (const auto vmask = visionMask()) {   // 카메라 시야 안 = 비전이 판정, 밖만 라이다로 센다
      xw_pts_.erase(std::remove_if(xw_pts_.begin(), xw_pts_.end(), *vmask), xw_pts_.end());
    }
    return ctx_.crosswalk.countOccupancy(xw_pts_, self);
  }

  // 영상 횡단보도 인식 결과를 지도 폴리곤과 대조한다. 판정에는 쓰지 않는다 — 상태 JSON 의 "vxw" 와 로그로만 남긴다.
  //   st: "off" | "stale"(timeout 넘음·수신 없음) | "none" | "seen" | "confirmed"
  //   d: 차량에서 영상이 본 가까운 끝까지 [m], diff: d − (지도 폴리곤 진입점까지 = dist_to_stop + stop_offset_m)
  std::string visionCrosswalkNote()
  {
    if (!xw_vxw_enable_) return "";
    const bool fresh = steadyNow() - xw_vxw_rx_t_ <= xw_vxw_timeout_;
    const std::string st = fresh ? xw_vxw_state_ : "stale";
    const auto& o = ctx_.crosswalk.output();
    std::optional<double> d, diff;
    if (fresh && xw_vxw_near_) {
      try {
        const auto tr = tf_buffer_->lookupTransform(xw_map_frame_, xw_base_frame_, tf2::TimePointZero);
        d = std::hypot(xw_vxw_near_->x - tr.transform.translation.x, xw_vxw_near_->y - tr.transform.translation.y);
      } catch (...) {
      }
    }
    const bool approaching = o.state == CrosswalkMonitor::State::APPROACH;
    if (approaching && d && o.dist_to_stop) diff = *d - (*o.dist_to_stop + ctx_.crosswalk.params().stop_offset_m);
    if (approaching && st == "confirmed" && diff && xw_vxw_logged_ != o.poly_id) {
      xw_vxw_logged_ = o.poly_id;
      RCLCPP_INFO(get_logger(), "[XW] vision crosswalk confirmed: near edge %.1f m ahead, map polygon %s entry %.1f m, "
                                "diff %+.1f m", *d, o.poly_id.c_str(), *d - *diff, *diff);
    }
    if (o.state == CrosswalkMonitor::State::STOPPED && xw_vxw_logged_ != o.poly_id && xw_vxw_warned_ != o.poly_id) {
      xw_vxw_warned_ = o.poly_id;
      RCLCPP_WARN(get_logger(), "[XW] vision never confirmed a crosswalk while approaching %s (vxw=%s) — 지도 폴리곤만으로 정지",
                  o.poly_id.c_str(), st.c_str());
    }
    if (o.state == CrosswalkMonitor::State::NONE) {
      xw_vxw_logged_.clear(); xw_vxw_warned_.clear();
      if (st == "confirmed" && d && *d <= xw_vxw_range_) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                             "[XW] vision confirms a crosswalk %.1f m ahead but no map crosswalk polygon is tracked "
                             "(기록만 — 정지하지 않는다)", *d);
      }
    }
    char buf[96];
    std::string js = ",\"vxw\":{\"st\":\"" + st + "\"";
    if (d) { std::snprintf(buf, sizeof(buf), ",\"d\":%.2f", *d); js += buf; }
    if (diff) { std::snprintf(buf, sizeof(buf), ",\"diff\":%.2f", *diff); js += buf; }
    return js + "}";
  }

  void publishCrosswalk()
  {
    for (const auto& l : ctx_.crosswalk_log) RCLCPP_INFO(get_logger(), "[XW] %s", l.c_str());
    if (!ctx_.crosswalk_assist.empty()) {
      std_msgs::msg::String s; s.data = ctx_.crosswalk_assist;
      assist_pub_->publish(s);
      RCLCPP_ERROR(get_logger(), "[XW] assist requested: %s", s.data.c_str());
    }
    const std::string vxw = visionCrosswalkNote();   // 대조 로그는 폴리곤이 없을 때도 낸다
    if (!ctx_.crosswalk.active() && ctx_.crosswalk_log.empty()) return;
    if (ctx_.crosswalk_log.empty() && xw_state_period_ > 0.0 && ctx_.now - xw_state_pub_t_ < xw_state_period_) return;
    std_msgs::msg::String m; m.data = ctx_.crosswalk.toJson();
    if (!vxw.empty() && !m.data.empty() && m.data.back() == '}') m.data.insert(m.data.size() - 1, vxw);
    xw_state_pub_->publish(m);
    xw_state_pub_t_ = ctx_.now;
  }

  void buildTree()
  {
    registerScvNodes(factory_, ctx_);
    tree_ = factory_.createTreeFromFile(tree_file_);
    const int port = get_parameter("groot2_port").as_int();
    if (port > 0) {
      groot_ = std::make_unique<BT::Groot2Publisher>(tree_, static_cast<unsigned>(port));
      RCLCPP_INFO(get_logger(), "Groot2 publisher on port %d", port);
    }
    openFileLogger(get_parameter("bt_log_file").as_string());
  }

  // 전이 기록 파일: 상태가 바뀐 노드만 9바이트씩 쓰므로 20 Hz 에서도 작다. 쓰기는 별도 스레드.
  void openFileLogger(std::string path)
  {
    if (path.empty()) return;
    try {
      if (path == "auto") {
        const char* home = std::getenv("HOME");
        std::filesystem::path dir = std::filesystem::path(home ? home : "/tmp") / ".ros" / "btlog";
        std::filesystem::create_directories(dir);
        const auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        char buf[32];
        std::strftime(buf, sizeof(buf), "bt_%Y%m%d_%H%M%S.btlog", std::localtime(&t));
        path = (dir / buf).string();
      } else if (path.size() < 6 || path.substr(path.size() - 6) != ".btlog") {
        path += ".btlog";   // FileLogger2 는 .btlog 접미가 아니면 예외
      }
      std::filesystem::create_directories(std::filesystem::path(path).parent_path());
      file_logger_ = std::make_unique<BT::FileLogger2>(tree_, path);
      RCLCPP_INFO(get_logger(), "BT 전이 기록: %s", path.c_str());
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "bt_log_file '%s' 열기 실패: %s — 기록 없이 계속", path.c_str(), e.what());
    }
  }

  // ------------------------------------------------------------ 콜백 (원본 이식)
  static double yawOf(const geometry_msgs::msg::Quaternion& q) { return tf2::getYaw(q); }

  void onOdom(const nav_msgs::msg::Odometry& m)
  {
    Pose2D p{m.pose.pose.position.x, m.pose.pose.position.y, yawOf(m.pose.pose.orientation)};
    odom_frame_ = m.header.frame_id;
    odom_speed_ = std::hypot(m.twist.twist.linear.x, m.twist.twist.linear.y);
    odom_speed_t_ = steadyNow();
    const std::optional<Pose2D> prev = ctx_.pose;
    const double t = rclcpp::Time(m.header.stamp).seconds();
    ctx_.pose = p;

    if (ctx_.path.hasPath()) {
      // 통과 이력은 노드 좌표(절대 UTM)와 같은 프레임이어야 한다 → map 좌표를 UTM 으로 올린다
      if (origin_e_) ctx_.path.notePosition(p.x + *origin_e_, p.y + *origin_n_, join_pass_radius_);
    }
    if (prev && unpinned_route_) {
      const double dt = t - prev_pose_t_;
      const double jump = std::hypot(p.x - prev->x, p.y - prev->y);
      if (jump > std::max(2.0, 5.0 * std::max(dt, 0.0))) {
        RCLCPP_WARN(get_logger(), "pose teleport %.1f m (dt=%.2fs) — re-aligning start node", jump, dt);
        ctx_.pending_align = true;
      }
    }
    prev_pose_t_ = t;
    if (ctx_.control_mode == 3 && realign_on_engage_ && unpinned_route_) {
      if (!align_pose_ || std::hypot(p.x - align_pose_->x, p.y - align_pose_->y) > realign_move_m_) {
        ctx_.pending_align = true;
      }
    }
    if (ctx_.pending_align && alignStartToPose()) {
      ctx_.pending_align = false;
      align_pose_ = p;
      ctx_.waypoints_published = false;
    }
  }

  // shadow 전용: 제어기가 보고하는 goal_id 가 내 목표보다 경로상 앞이면 그 노드로 빨리감기한다.
  // shadow 에서는 목표를 내가 아니라 현행 플래너가 주므로, 전환 시점 재합류가 현행보다 0.5~1 s 늦으면
  // (10/01 Pod run2 shadow1: 현행 C02→C03 전진 뒤에 내가 C02 로 재합류) 내 목표 노드의 도달 보고가
  // 영영 오지 않아 C07 완주를 "C02 차단" 으로 오판해 BLOCKED_WAIT→CREEP→ASSIST 를 헛발동한다.
  // active 에서는 목표를 내가 내므로 이 경로가 생기지 않는다 — 결정 로직은 건드리지 않는다.
  void shadowResync(const std::string& goal_id)
  {
    const auto& nodes = ctx_.path.nodes();
    int j = -1;
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (nodes[i].id == goal_id) { j = static_cast<int>(i); break; }
    }
    const int cur = ctx_.path.currentIndex();
    if (j <= cur) return;
    while (ctx_.path.currentIndex() < j) {
      const PathNode* t = ctx_.target();
      if (t) ctx_.path.markGoalCompleted(t->id);
      if (!ctx_.path.advanceToNextNode()) break;
    }
    ctx_.waypoints_published = false;
    ctx_.goal_distance.reset();
    RCLCPP_WARN(get_logger(), "[shadow] target resync %s -> %s (현행 플래너 목표가 앞섬, %d 노드 건너뜀)",
                nodes[cur].id.c_str(), goal_id.c_str(), j - cur);
  }

  bool alignStartToPose()
  {
    if (!ctx_.pose || !ctx_.path.hasPath() || !origin_e_) return false;
    const double ux = ctx_.pose->x + *origin_e_, uy = ctx_.pose->y + *origin_n_;
    const double cap = join_nearest_ ? 0.0 : join_max_approach_;
    PathManager::ApproachClear clear;
    if (join_check_approach_) {
      clear = [this](double x0, double y0, double x1, double y1) { return approachClear(x0, y0, x1, y1); };
    }
    const int idx = ctx_.path.alignToPosition(ux, uy, cap, 1.5, 2, 0, clear, true, join_pass_radius_);
    const PathNode* n = ctx_.path.currentTarget();
    RCLCPP_INFO(get_logger(), "start node unspecified -> join idx %d (%s) by %s%s", idx,
                n ? n->id.c_str() : "?", join_nearest_ ? "nearest" : "min(approach+remaining)",
                clear ? "+approach_clear" : "");
    return true;
  }

  // (x0,y0)->(x1,y1) 절대 UTM 직선의 코스트맵 통행성. 정보 부족은 통행 가능(fail-open).
  bool approachClear(double x0, double y0, double x1, double y1)
  {
    auto grid = costmap_;
    if (!grid || !origin_e_) return true;
    geometry_msgs::msg::TransformStamped tr;
    try {
      tr = tf_buffer_->lookupTransform(grid->header.frame_id, "map", tf2::TimePointZero);
    } catch (...) {
      return true;
    }
    const double tx = tr.transform.translation.x, ty = tr.transform.translation.y;
    const double th = yawOf(tr.transform.rotation);
    const double c = std::cos(th), s = std::sin(th);
    // UTM → map
    x0 -= *origin_e_; x1 -= *origin_e_; y0 -= *origin_n_; y1 -= *origin_n_;
    const auto res = grid->info.resolution;
    const int W = grid->info.width, H = grid->info.height;
    const double d = std::hypot(x1 - x0, y1 - y0);
    if (d <= 1e-6) return true;
    const double nx = -(y1 - y0) / d, ny = (x1 - x0) / d;
    const int steps = std::max(2, static_cast<int>(d / std::max<double>(res, 0.05)));
    for (int k = 0; k <= steps; ++k) {
      const double t = static_cast<double>(k) / steps;
      const double bx = x0 + (x1 - x0) * t, by = y0 + (y1 - y0) * t;
      for (double off : {-join_clear_half_w_, 0.0, join_clear_half_w_}) {
        const double mx = bx + nx * off, my = by + ny * off;
        const double gx = c * mx - s * my + tx, gy = s * mx + c * my + ty;
        const int col = static_cast<int>((gx - grid->info.origin.position.x) / res);
        const int row = static_cast<int>((gy - grid->info.origin.position.y) / res);
        if (col < 0 || col >= W || row < 0 || row >= H) continue;
        if (grid->data[row * W + col] >= join_clear_lethal_) return false;
      }
    }
    return true;
  }

  void onPath(const cci::PlannedPath& m)
  {
    std::vector<PathNode> nodes;
    for (const auto& n : m.path_data.nodes) {
      nodes.push_back(PathNode{n.id, n.easting, n.northing, n.heading_deg});   // 위치만 쓴다(node_type·zone 은 읽지 않는다)
    }
    ctx_.path.setPath(std::move(nodes), m.path_id);
    // 횡단보도 상태기: 경로가 바뀌면 리셋(재트리거 금지 목록 포함). 같은 path_id 재발행(구독자 추가 시)은 유지 —
    // 정지 중 리셋되면 정지 타이머·wait_timeout 이 처음부터 다시 돈다. 횡단보도 밖(NONE)이면 같은 id 라도 리셋한다:
    // 순차 플래너는 목적지가 같으면 path_id 도 같아서, 두 번째 주행에서 이미 건넌 횡단보도를 정지 없이 지나가게 된다.
    if (m.path_id != xw_path_id_ || m.path_id.empty() || ctx_.crosswalk.state() == CrosswalkMonitor::State::NONE) {
      if (ctx_.crosswalk.state() != CrosswalkMonitor::State::NONE) {
        RCLCPP_INFO(get_logger(), "[XW] path changed (%s -> %s) — crosswalk state reset", xw_path_id_.c_str(),
                    m.path_id.c_str());
      }
      ctx_.crosswalk.resetPath();
      xw_path_id_ = m.path_id;
    }
    completed_logged_ = false;
    ctx_.waypoints_published = false;
    unpinned_route_ = m.start_node_id.empty();
    if (unpinned_route_) {
      if (!alignStartToPose()) ctx_.pending_align = true;
    }
    RCLCPP_INFO(get_logger(), "path %s: %zu nodes (unpinned=%d)", m.path_id.c_str(), ctx_.path.size(),
                unpinned_route_ ? 1 : 0);
  }

  void onGoalStatus(const cci::ControllerGoalStatus& m)
  {
    const PathNode* t = ctx_.target();
    if (t && m.goal_id != t->id && shadow_) shadowResync(m.goal_id);
    t = ctx_.target();
    if (!t || m.goal_id != t->id) {
      if (m.goal_reached && t) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "goal_status ignored: goal_id=%s != target=%s",
                             m.goal_id.c_str(), t->id.c_str());
      }
      return;
    }
    ctx_.goal_distance = m.distance_to_goal;
    if (m.goal_reached && m.status_code == 1) {
      ctx_.path.markGoalCompleted(m.goal_id);
        ctx_.waypoints_published = false;
      ctx_.goal_distance.reset();
      if (ctx_.path.advanceToNextNode()) {
        const PathNode* n = ctx_.target();
        RCLCPP_INFO(get_logger(), "advanced to %s (%d/%zu)", n ? n->id.c_str() : "?", ctx_.path.currentIndex() + 1,
                    ctx_.path.size());
      } else if (!completed_logged_) {
        // 제어기는 최종 목표 도달 후에도 goal_reached=true 를 계속 보낸다 — 한 번만 기록
        RCLCPP_INFO(get_logger(), "Path following completed!");
        completed_logged_ = true;
      }
    } else if (m.status_code == 2) {
      RCLCPP_WARN(get_logger(), "goal %s failed (d=%.2f)", m.goal_id.c_str(), m.distance_to_goal);
      ctx_.waypoints_published = false;
    } else if (m.status_code == 3) {
      RCLCPP_WARN(get_logger(), "goal %s aborted — emergency stop", m.goal_id.c_str());
      ctx_.emergency_stop = true;
    }
  }

  void onHunterStatus(const hunter_msgs::msg::HunterStatus& m)
  {
    hunter_speed_ = m.linear_velocity;
    hunter_speed_t_ = steadyNow();
    uint8_t drivers = 0;
    for (const auto& a : m.actuator_states) drivers |= a.driver_state;
    ctx_.self_diag.onStatus(hunter_speed_t_, m.error_code, m.battery_voltage, drivers);
    const int mode = m.control_mode;
    if (mode != ctx_.control_mode) {
      const char* name = mode == 0 ? "대기" : mode == 1 ? "CAN(자율)" : mode == 3 ? "RC(수동)" : "?";
      RCLCPP_INFO(get_logger(), "[MODE] hunter control_mode -> %d (%s)%s", mode, name,
                  mode == 1 ? "" : " — 차단 에스컬레이션 보류");
      const int prev = ctx_.control_mode;
      ctx_.control_mode = mode;
      if (prev != -1 && mode == 1 && realign_on_engage_ && unpinned_route_) {
        RCLCPP_INFO(get_logger(), "[MODE] 자율 전환 — 현재 위치로 합류 노드 재선택");
        ctx_.pending_align = true;
      }
    }
  }

  // ------------------------------------------------------------ 틱
  static double steadyNow()
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  void onTick()
  {
    const double t0 = steadyNow();
    tickBody();
    recordTickCost(steadyNow() - t0);
  }

  // 틱 비용 통계: 평균·최대·주기 초과 횟수. 차량(Jetson)에서 20 Hz 여유를 수치로 확인하기 위한 것.
  void recordTickCost(double dt)
  {
    ++tick_n_;
    tick_sum_ += dt;
    if (dt > tick_max_) tick_max_ = dt;
    if (dt > tick_period_) {
      ++tick_over_;
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "[TICK] %.1f ms 소요 — 주기 %.0f ms 초과", dt * 1e3,
                           tick_period_ * 1e3);
    }
    if (tick_stats_sec_ <= 0.0) return;
    const double now = steadyNow();
    if (tick_stats_t0_ <= 0.0) tick_stats_t0_ = now;
    if (now - tick_stats_t0_ < tick_stats_sec_) return;
    RCLCPP_INFO(get_logger(), "[TICK] %zu ticks / %.0f s: avg %.3f ms, max %.2f ms, >period %zu", tick_n_,
                now - tick_stats_t0_, tick_sum_ / tick_n_ * 1e3, tick_max_ * 1e3, tick_over_);
    tick_n_ = tick_over_ = 0;
    tick_sum_ = tick_max_ = 0.0;
    tick_stats_t0_ = now;
  }

  void tickBody()
  {
    ctx_.now = steadyNow();
    ctx_.resetTick();
    updateAnchorDelta();

    updateSituation();
    if (ctx_.crosswalk.active()) fillCrosswalkInput();
    tree_.tickOnce();
    publishCrosswalk();
    publishSituation();

    if (ctx_.request_stop) {
      std_msgs::msg::Bool b; b.data = true;
      estop_pub_->publish(b);
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Emergency stop published! (%s)", ctx_.stop_reason.c_str());
      publishBehaviorIfChanged();
      return;
    }
    if (!ctx_.path.isFollowing() || !ctx_.pose || !ctx_.path.hasPath()) return;

    if (ctx_.hold) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "[HOLD] %s — 정지 유지", ctx_.hold_reason.c_str());
    }
    if (!ctx_.hold_deferred.empty()) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "[HOLD] %s — 횡단 중이라 미룸, 건넌 뒤 정지",
                           ctx_.hold_deferred.c_str());
    }
    for (const auto& pr : ctx_.pause_requests) sendPause(pr.duration, pr.node_id, pr.reason, pr.quiet);

    // 행동 프로필 → MPPIParams (변경 시에만)
    applyBehavior();

    // 정체 에스컬레이션 액션
    for (const auto& a : ctx_.blocked_actions) handleBlockedAction(a);

    // 웨이포인트
    if (!ctx_.waypoints_published || ctx_.need_publish_waypoints) {
      if (ctx_.need_publish_waypoints) {
        RCLCPP_INFO(get_logger(), "map→odom anchor moved %.2f m / %+.1f deg — refreshing waypoints",
                    ctx_.anchor_moved_m, ctx_.anchor_moved_deg);
      }
      publishWaypoints();
    } else if (ctx_.now - last_target_republish_t_ >= 1.0) {
      publishTargetWaypoints();
      last_target_republish_t_ = ctx_.now;
    }

    if (ctx_.localization_hint && *ctx_.localization_hint != last_hint_) {
      std_msgs::msg::String s; s.data = *ctx_.localization_hint;
      hint_pub_->publish(s);
      last_hint_ = *ctx_.localization_hint;
    }
    publishBehaviorIfChanged();
  }

  void updateAnchorDelta()
  {
    try {
      const auto tr = tf_buffer_->lookupTransform("odom", "map", tf2::TimePointZero);
      const double x = tr.transform.translation.x, y = tr.transform.translation.y;
      const double yaw = yawOf(tr.transform.rotation);
      last_tf_ = Pose2D{x, y, yaw};
      if (tf_at_publish_) {
        ctx_.anchor_moved_m = std::hypot(x - tf_at_publish_->x, y - tf_at_publish_->y);
        ctx_.anchor_moved_deg = std::atan2(std::sin(yaw - tf_at_publish_->yaw), std::cos(yaw - tf_at_publish_->yaw)) * 180.0 / M_PI;
      } else {
        ctx_.anchor_moved_m = 0.0; ctx_.anchor_moved_deg = 0.0;
      }
    } catch (...) {
      ctx_.anchor_moved_m = 0.0; ctx_.anchor_moved_deg = 0.0;
    }
  }

  // ------------------------------------------------------------ 출력
  void applyBehavior()
  {
    // 행동을 고르지 않은 틱(정지 유지 등)에는 새 설정을 보내지 않는다 — 보내면 상한 없는 기본 속도가 나가서,
    // 정지 명령이 끊기는 순간 그 속도로 움직일 수 있다. 제어기는 마지막 주행 설정을 유지한다.
    if (!ctx_.behavior_selected) return;
    const bool is_final = ctx_.path.isFinalNode();
    // 앞사람 속도 맞춤은 상한이 매 틱 바뀐다 — 0.1 m/s 단위로 내려 발행 횟수를 줄인다. -1 = 상한 없음
    double cap = ctx_.speed_cap ? std::floor(*ctx_.speed_cap * 10.0 + 1e-6) / 10.0 : -1.0;
    // 올릴 때만 여유를 둔다(내리는 것은 바로) — 경계에서 0.1 씩 오르내리지 않게
    if (cap >= 0.0 && last_behavior_key_ && last_behavior_key_->overlay == ctx_.overlay && last_behavior_key_->speed_cap >= 0.0 &&
        cap > last_behavior_key_->speed_cap && *ctx_.speed_cap < last_behavior_key_->speed_cap + 0.17) cap = last_behavior_key_->speed_cap;
    const BehaviorKey key{is_final, ctx_.overlay, cap};
    if (creep_active_) return;   // creep 중에는 creep_off 에서 복원
    if (last_behavior_key_ && key == *last_behavior_key_) return;
    std::string desc; int code = 0;
    ParamMap p = profiles_.compute(ctx_.overlay, &desc, &code);
    p["goal_reached_threshold"] = is_final ? goal_final_ : goal_via_;
    // 횡단보도·환경·사람 감속
    if (cap >= 0.0) p["max_linear_velocity"] = std::min(p["max_linear_velocity"], cap);
    std::string why;
    if (!Profiles::validate(p, &why)) {
      RCLCPP_ERROR(get_logger(), "invalid behavior params (overlay='%s' final=%d): %s",
                   ctx_.overlay.c_str(), is_final ? 1 : 0, why.c_str());
      return;
    }
    sendMppiParams(p, code, desc);
    RCLCPP_INFO(get_logger(), "[BEHAVIOR] %s overlay='%s' final=%d max_v=%.2f reach=%.2f%s", desc.c_str(),
                ctx_.overlay.c_str(), is_final ? 1 : 0, p["max_linear_velocity"], p["goal_reached_threshold"],
                cap >= 0.0 ? (" (cap: " + (ctx_.limit_reason.empty() ? std::string("crosswalk") : ctx_.limit_reason) + ")").c_str() : "");
    last_behavior_key_ = key;
    last_params_ = p; last_code_ = code; last_desc_ = desc;
  }

  void sendMppiParams(const ParamMap& p, int code, const std::string& desc)
  {
    auto g = [&](const char* k, double d) { auto it = p.find(k); return it == p.end() ? d : it->second; };
    cci::MPPIParams m;
    m.header.stamp = now();
    m.header.frame_id = "behavior_" + std::to_string(code);
    m.update_vehicle = true;
    m.max_linear_velocity = g("max_linear_velocity", 0.0);
    m.min_linear_velocity = g("min_linear_velocity", 0.0);
    m.max_angular_velocity = g("max_angular_velocity", 1.16);
    m.min_angular_velocity = g("min_angular_velocity", -1.16);
    m.wheelbase = g("wheelbase", 0.65);
    m.max_steering_angle = g("max_steering_angle", 0.3665);
    m.radius = g("radius", 0.6);
    m.footprint_padding = g("footprint_padding", 0.15);
    m.update_costs = true;
    m.goal_weight = g("goal_weight", 30.0);
    m.obstacle_weight = g("obstacle_weight", 100.0);
    m.update_lookahead = true;
    m.lookahead_base_distance = g("lookahead_base_distance", 1.0);
    m.lookahead_velocity_factor = g("lookahead_velocity_factor", 0.4);
    m.lookahead_min_distance = g("lookahead_min_distance", 1.0);
    m.lookahead_max_distance = g("lookahead_max_distance", 6.0);
    m.update_goal_critic = true;
    m.respect_reverse_heading = g("respect_reverse_heading", 0.0) > 0.5;
    m.update_control = true;
    m.goal_reached_threshold = g("goal_reached_threshold", 2.0);
    m.control_frequency = g("control_frequency", 20.0);
    m.force_stop = false;
    m.current_behavior_type = code;
    m.current_behavior_desc = desc;
    mppi_pub_->publish(m);
  }

  void handleBlockedAction(const std::string& a)
  {
    if (a.rfind("announce:", 0) == 0) {
      const std::string state = a.substr(9);
      std_msgs::msg::String s; s.data = state;
      status_pub_->publish(s);
      if (state == "NORMAL") RCLCPP_INFO(get_logger(), "[BLOCKED] cleared -> NORMAL");
      else RCLCPP_WARN(get_logger(), "[BLOCKED] state -> %s", state.c_str());
    } else if (a == "creep_on") {
      ParamMap p = last_params_.empty() ? profiles_.compute(ctx_.overlay) : last_params_;
      p["max_linear_velocity"] = ctx_.blocked.params().creep_speed;
      p["min_linear_velocity"] = 0.0;
      sendMppiParams(p, last_code_, "BLOCKED creep (" + last_desc_ + ")");
      creep_active_ = true;
      RCLCPP_WARN(get_logger(), "[BLOCKED] creep mode ON: max_v=%.2f m/s", ctx_.blocked.params().creep_speed);
    } else if (a == "creep_off") {
      creep_active_ = false;
      last_behavior_key_.reset();   // 다음 applyBehavior 에서 복원 발행
      applyBehavior();
      RCLCPP_INFO(get_logger(), "[BLOCKED] behavior params restored");
    } else if (a == "assist") {
      std_msgs::msg::String s;
      const PathNode* t = ctx_.target();
      s.data = "blocked at node " + std::string(t ? t->id : "?") +
               ": no in-corridor avoidance path; operator attention requested";
      assist_pub_->publish(s);
      RCLCPP_ERROR(get_logger(), "[BLOCKED] assist requested: %s", s.data.c_str());
    } else if (a == "probe_on" || a == "probe_off") {
      RCLCPP_WARN(get_logger(), "[PROBE] %s (미이식 — 무시)", a.c_str());
    }
  }

  void sendPause(double duration, const std::string& node_id, const std::string& reason, bool quiet = false)
  {
    cci::PauseCommand m;
    m.header.stamp = now();
    m.header.frame_id = "bt_planner";
    m.pause_duration = duration;
    m.node_id = node_id;
    m.reason = reason;
    pause_pub_->publish(m);
    if (quiet) {
      RCLCPP_DEBUG(get_logger(), "pause %.1fs @%s: %s", duration, node_id.c_str(), reason.c_str());
    } else {
      RCLCPP_INFO(get_logger(), "pause %.1fs @%s: %s", duration, node_id.c_str(), reason.c_str());
    }
  }

  std::optional<geometry_msgs::msg::PoseStamped> makeOdomPose(const PathNode& n)
  {
    if (!origin_e_) return std::nullopt;
    geometry_msgs::msg::PoseStamped mp;
    mp.header.stamp = now();
    mp.header.frame_id = "map";
    mp.pose.position.x = n.x - *origin_e_;
    mp.pose.position.y = n.y - *origin_n_;
    mp.pose.position.z = 0.0;
    const double yaw = std::fmod(n.heading_deg, 360.0) * M_PI / 180.0;
    mp.pose.orientation.z = std::sin(yaw / 2.0);
    mp.pose.orientation.w = std::cos(yaw / 2.0);
    try {
      const auto tr = tf_buffer_->lookupTransform("odom", "map", tf2::TimePointZero);
      geometry_msgs::msg::PoseStamped op;
      tf2::doTransform(mp, op, tr);
      op.header.frame_id = n.id;   // 원본 규약: frame_id 에 노드 ID
      return op;
    } catch (const std::exception& e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "map->odom TF 미가용, waypoint 스킵: %s", e.what());
      return std::nullopt;
    }
  }

  void publishTargetWaypoints()
  {
    const PathNode* t = ctx_.target();
    if (!t) return;
    cci::TargetWaypoints m;
    m.header.stamp = now();
    m.path_id = ctx_.path.pathId();
    m.current_node_id = t->id;
    for (const auto& n : ctx_.path.nextNodes(3)) m.next_node_ids.push_back(n.id);
    m.current_waypoint_index = ctx_.path.currentIndex();
    m.total_waypoints = static_cast<int>(ctx_.path.size());
    m.is_final_waypoint = ctx_.path.isFinalNode();
    m.speed_limit = 0.0;
    m.goal_reached_threshold = 0.0;
    m.recalc_mode = "";
    target_pub_->publish(m);
  }

  void publishWaypoints()
  {
    const PathNode* t = ctx_.target();
    if (!t) return;
    publishTargetWaypoints();
    if (waypoint_mode_ != "external") {
      if (!origin_e_) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "datum(/map_provider_node/utm) 미수신 — waypoint 발행 대기");
        return;
      }
      auto cur = makeOdomPose(*t);
      if (!cur) return;
      if (waypoint_mode_ == "single" || waypoint_mode_ == "both") subgoal_pub_->publish(*cur);
      if (waypoint_mode_ != "single") {
        cci::MultipleWaypoints m;
        m.header.stamp = now();
        m.header.frame_id = "odom";
        m.current_goal = *cur;
        m.current_goal_node_type = 1;            // 노드 유형은 전달하지 않는다(항상 일반 전진)
        m.current_goal_reverse_heading = false;
        for (const auto& n : ctx_.path.nextNodes(3)) {
          auto wp = makeOdomPose(n);
          if (!wp) continue;
          m.next_waypoints.push_back(*wp);
          m.next_waypoints_node_types.push_back(1);
          m.next_waypoints_reverse_heading.push_back(false);
        }
        m.path_id = ctx_.path.pathId();
        m.current_waypoint_index = ctx_.path.currentIndex();
        m.total_waypoints = static_cast<int>(ctx_.path.size());
        m.is_final_waypoint = ctx_.path.isFinalNode();
        multi_pub_->publish(m);
      }
    }
    ctx_.waypoints_published = true;
    tf_at_publish_ = last_tf_;
    last_target_republish_t_ = ctx_.now;
  }

  // /bt/behavior: "행동|에스컬레이션|목표노드" — 구성 요소가 바뀐 틱에만 문자열을 만들어 발행한다.
  void publishBehaviorIfChanged()
  {
    const PathNode* t = ctx_.target();
    static const std::string kNoTarget = "-";
    const BehaviorPub cur{ctx_.behavior_name, ctx_.blocked.state(), t ? t->id : kNoTarget};
    if (last_behavior_pub_ && cur == *last_behavior_pub_) return;
    std_msgs::msg::String m;
    m.data = cur.behavior + "|" + cur.blocked + "|" + cur.target;
    behavior_pub_->publish(m);
    last_behavior_pub_ = cur;
  }

  // ------------------------------------------------------------ 멤버
  struct BehaviorKey {   // applyBehavior 가 마지막으로 발행한 MPPIParams 의 결정 요소
    bool is_final; std::string overlay; double speed_cap;
    bool operator==(const BehaviorKey& o) const
    {
      return is_final == o.is_final && overlay == o.overlay && speed_cap == o.speed_cap;
    }
  };
  struct BehaviorPub {   // /bt/behavior 마지막 발행 내용
    std::string behavior, blocked, target;
    bool operator==(const BehaviorPub& o) const
    {
      return behavior == o.behavior && blocked == o.blocked && target == o.target;
    }
  };
  Context ctx_;
  Profiles profiles_;
  BT::BehaviorTreeFactory factory_;
  BT::Tree tree_;
  std::unique_ptr<BT::Groot2Publisher> groot_;
  std::unique_ptr<BT::FileLogger2> file_logger_;   // tree_ 뒤에 선언 → 먼저 파괴(flush)
  std::string mode_, prefix_, waypoint_mode_, tree_file_;
  bool shadow_ = true;
  double tick_period_ = 0.05, tick_stats_sec_ = 60.0, tick_stats_t0_ = 0.0, tick_sum_ = 0.0, tick_max_ = 0.0;
  size_t tick_n_ = 0, tick_over_ = 0;
  double goal_via_ = 1.6, goal_final_ = 0.4;
  bool join_nearest_ = false, join_check_approach_ = true, realign_on_engage_ = true;
  double join_max_approach_ = 40.0, join_clear_half_w_ = 0.45, join_pass_radius_ = 2.0, realign_move_m_ = 2.0;
  int join_clear_lethal_ = 90;
  std::optional<double> origin_e_, origin_n_;
  bool unpinned_route_ = false, creep_active_ = false, completed_logged_ = false;
  std::optional<Pose2D> align_pose_, last_tf_, tf_at_publish_;
  double prev_pose_t_ = 0.0, last_target_republish_t_ = 0.0;
  std::optional<BehaviorKey> last_behavior_key_;
  std::optional<BehaviorPub> last_behavior_pub_;
  std::string last_hint_, last_desc_;
  ParamMap last_params_;
  int last_code_ = 1;
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr costmap_;
  // 상황 판단
  double costmap_rx_t_ = -1e9, costmap_timeout_ = 1.0, sensor_rx_t_ = -1.0, gps_rx_t_ = -1e9, lidar_loc_rx_t_ = -1e9;
  double width_from_ = 1.0, width_to_ = 4.0, width_half_ = 1.5, side_offset_ = 0.6, side_width_ = 1.5, person_mask_ = 0.6;
  bool sensor_shared_ = false, obj_any_ = false;
  double obj_timeout_ = 1.0, obj_future_tol_ = 0.2, obj_last_t_ = -1.0, sit_pub_t_ = -1e9;
  std::string obj_fixed_ = "odom", obj_err_, lidar_loc_ok_ = "Initialized", sit_key_ = "-";
  std::deque<xw::ObjFrame> obj_frames_;
  rclcpp::Subscription<tracking_msgs::msg::DetectedObjectArray>::SharedPtr obj_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sensor_sub_;
  rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr gps_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr lidar_loc_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr situation_pub_;
  // 횡단보도
  std::string xw_class_ = "crosswalk", xw_occ_source_ = "costmap", xw_map_frame_ = "map", xw_base_frame_ = "base_link";
  std::string odom_frame_, xw_path_id_, xw_occ_for_;
  int xw_occ_cost_min_ = 100;
  double xw_min_coverage_ = 0.9, xw_cloud_max_range_ = 20.0;
  double xw_ground_cell_ = 0.5, xw_min_h_ = 0.3, xw_max_h_ = 2.2;
  std::vector<xw::Pt3> xw_pts3_, xw_road_pts3_;
  sensor_msgs::msg::PointCloud2::ConstSharedPtr xw_road_cloud_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr xw_road_sub_;
  rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr xw_sig_sub_;
  int xw_sig_ = 0;
  double xw_sig_rx_t_ = -1e18;
  double xw_sig_timeout_ = 2.5;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr xw_vxw_sub_;
  bool xw_vxw_enable_ = false;
  double xw_vxw_timeout_ = 1.0, xw_vxw_range_ = 8.0, xw_vxw_rx_t_ = -1e18;
  std::string xw_vxw_state_ = "none", xw_vxw_logged_, xw_vxw_warned_;
  std::optional<xw::Pt> xw_vxw_near_;
  double xw_road_rx_t_ = -1e9;
  bool xw_road_dirty_ = false;
  double xw_speed_timeout_ = 0.5, hunter_speed_ = 0.0, hunter_speed_t_ = -1e9, odom_speed_ = 0.0, odom_speed_t_ = -1e9;
  std::string xw_speed_src_;
  double xw_occ_timeout_ = 1.0, xw_det_timeout_ = 0.5, xw_state_period_ = 0.1, xw_state_pub_t_ = -1e9;
  double xw_occ_rx_t_ = -1e9, xw_det_rx_t_ = -1e9;
  bool xw_occ_dirty_ = false;
  std::vector<std::string> xw_det_classes_;
  std::vector<CrosswalkMonitor::Detection> xw_dets_;
  bool xw_use_pcdet_ = true, xw_vis_enable_ = true, xw_vis_suppress_ = true;
  double xw_vis_timeout_ = 0.5, xw_vis_half_fov_ = 0.7, xw_vis_rmin_ = 0.5, xw_vis_rmax_ = 15.0, xw_vis_rx_t_ = -1e9;
  std::string xw_vis_frame_ = "camera_link", xw_vis_state_;
  std::vector<CrosswalkMonitor::Detection> xw_vis_dets_;
  rclcpp::Subscription<visualization_msgs::msg::MarkerArray>::SharedPtr vis_sub_;
  std::vector<xw::Pt> xw_pts_;
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr xw_grid_;
  sensor_msgs::msg::PointCloud2::ConstSharedPtr xw_cloud_;
  rclcpp::Subscription<map_interfaces::msg::SemanticLayer>::SharedPtr semantic_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr xw_grid_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr xw_cloud_sub_;
  rclcpp::Subscription<visualization_msgs::msg::MarkerArray>::SharedPtr det_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr xw_state_pub_;

  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr subgoal_pub_;
  rclcpp::Publisher<cci::MultipleWaypoints>::SharedPtr multi_pub_;
  rclcpp::Publisher<cci::TargetWaypoints>::SharedPtr target_pub_;
  rclcpp::Publisher<cci::MPPIParams>::SharedPtr mppi_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr estop_pub_;
  rclcpp::Publisher<cci::PauseCommand>::SharedPtr pause_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_, assist_pub_, hint_pub_, behavior_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<cci::PlannedPath>::SharedPtr path_sub_;
  rclcpp::Subscription<cci::ControllerGoalStatus>::SharedPtr goal_sub_;
  rclcpp::Subscription<map_interfaces::msg::UtmLayer>::SharedPtr datum_sub_;
  rclcpp::Subscription<hunter_msgs::msg::HunterStatus>::SharedPtr hunter_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_sub_;
};

}  // namespace scv_bt_planner

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  std::shared_ptr<scv_bt_planner::BtPlannerNode> node;
  try {
    node = std::make_shared<scv_bt_planner::BtPlannerNode>();
  } catch (const std::exception& e) {
    // 트리 XML 파싱 실패(미등록 노드·포트 오타)·파라미터 형 불일치 등 — 스택 덤프 대신 원인 한 줄
    RCLCPP_FATAL(rclcpp::get_logger("bt_planner"), "bt_planner 기동 실패: %s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
