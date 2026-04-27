#!/usr/bin/env python3

"""
======================================================================
1. [수신] 내 배의 GPS 좌표와 각도 (픽스호크 -> 이 노드)
   - 토픽 이름: /mavros/local_position/pose
   - 메시지 형태: geometry_msgs/msg/PoseStamped

2. [수신] 센서 퓨전 결과물 - 흰색 장애물 부표 리스트 (퓨전 노드 -> 이 노드)
   - 토픽 이름: /fused_buoys
   - 메시지 형태: geometry_msgs/msg/PoseArray
   - 좌표 기준: 배 기준 로컬 좌표 (앞=+x, 왼쪽=+y)
   - 주의: 피해야 할 흰 부표만 담아주세요. 빨강/초록 게이트 부표는 제외.

3. [수신] 최종 목적지 (미션 플래너 노드 -> 이 노드)
   - 토픽 이름: /mission/goal_point
   - 메시지 형태: geometry_msgs/msg/PoseStamped

4. [발신] APF 회피 경로 1스텝 명령 (이 노드 -> 픽스호크)
   - 토픽 이름: /mavros/setpoint_position/local
   - 메시지 형태: geometry_msgs/msg/PoseStamped
======================================================================
"""

import rclpy
from rclpy.node import Node
import numpy as np
import math
import threading
import time
import random

from geometry_msgs.msg import PoseStamped, PoseArray


class APFAvoidanceNode(Node):
    def __init__(self):
        super().__init__('apf_avoidance_node')
        self.get_logger().info("APF Avoidance Node Started.")

        # ----------------------------------------------------------------
        # APF 튜닝 파라미터 (여기만 건드리면 됩니다)
        # ----------------------------------------------------------------
        self.k_att            = 1.0    # 목적지 인력 계수
        self.k_rep            = 50.0   # 장애물 척력 계수
        self.influence_radius = 5.0    # 장애물 영향 반경 (미터)

        self.max_speed        = 1.0    # 배 최고 속도 (m/s)
        self.dt               = 0.1    # 타이머 주기 (초, 10Hz)
        self.alpha            = self.max_speed * self.dt  # 한 스텝 전진 거리 (0.1m)

        self.goal_radius      = 1.5    # 목적지 도달 판정 거리 (미터)

        # 로컬 미니멈 탈출 파라미터
        self.stuck_threshold  = 0.05   # 이 거리 이하로 움직이면 '멈춤' 판정 (미터)
        self.stuck_time_limit = 3.0    # 몇 초 이상 멈추면 탈출 시도 (초)
        self.kick_magnitude   = 3.0    # 탈출 킥 크기 (alpha 기준, 너무 크면 오버슈트)

        # ----------------------------------------------------------------
        # 상태 변수
        # ----------------------------------------------------------------
        self.is_pose_initialized = False
        self.current_pos         = np.array([0.0, 0.0])
        self.current_psi         = 0.0
        self.goal_pos            = None
        self.goal_reached        = False

        self._obstacles          = []           # 글로벌 좌표 장애물 리스트 (lock으로 보호)
        self._lock               = threading.Lock()

        self._last_pos           = np.array([0.0, 0.0])
        self._stuck_time_start   = None

        # ----------------------------------------------------------------
        # Subscriptions
        # ----------------------------------------------------------------
        self.pose_sub = self.create_subscription(
            PoseStamped,
            '/mavros/local_position/pose',
            self.pose_callback,
            10
        )
        self.buoy_sub = self.create_subscription(
            PoseArray,
            '/fused_buoys',
            self.fused_buoys_callback,
            10
        )
        self.goal_sub = self.create_subscription(
            PoseStamped,
            '/mission/goal_point',
            self.goal_callback,
            10
        )

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.target_pub = self.create_publisher(
            PoseStamped,
            '/mavros/setpoint_position/local',
            10
        )

        # ----------------------------------------------------------------
        # Timer (10Hz)
        # ----------------------------------------------------------------
        self.timer = self.create_timer(self.dt, self.apf_control_loop)
        self.get_logger().info("APF Planner Ready. Waiting for GPS & buoy data...")

    # ====================================================================
    # Callbacks
    # ====================================================================

    def pose_callback(self, msg: PoseStamped):
        """픽스호크로부터 현재 위치 및 헤딩 수신."""
        with self._lock:
            self.current_pos = np.array([
                msg.pose.position.x,
                msg.pose.position.y
            ])
            self.is_pose_initialized = True

            # 쿼터니언 → Yaw 변환 (외부 라이브러리 불필요)
            q = msg.pose.orientation
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y ** 2 + q.z ** 2)
            self.current_psi = math.atan2(siny_cosp, cosy_cosp)

    def goal_callback(self, msg: PoseStamped):
        """미션 플래너로부터 최종 목적지 수신."""
        with self._lock:
            new_goal = np.array([msg.pose.position.x, msg.pose.position.y])
            if self.goal_pos is None or not np.allclose(new_goal, self.goal_pos):
                self.goal_reached = False
                self.get_logger().info(
                    f"New goal received: ({new_goal[0]:.2f}, {new_goal[1]:.2f})"
                )
            self.goal_pos = new_goal

    def fused_buoys_callback(self, msg: PoseArray):
        """
        센서 퓨전 노드로부터 흰 부표 리스트(배 기준 로컬 좌표) 수신.
        로컬 (앞=+x, 왼쪽=+y) → 글로벌 좌표로 변환 후 저장.

        만약 센서 퓨전 노드가 이미 글로벌 좌표를 준다면,
        변환 계산 두 줄을 지우고 gx=local_x, gy=local_y 로 대체하세요.
        """
        with self._lock:
            if not self.is_pose_initialized:
                return

            cos_psi = math.cos(self.current_psi)
            sin_psi = math.sin(self.current_psi)
            px, py  = self.current_pos[0], self.current_pos[1]

            temp = []
            for pose in msg.poses:
                lx = pose.position.x
                ly = pose.position.y
                # 로컬 → 글로벌 좌표 변환
                gx = px + lx * cos_psi - ly * sin_psi
                gy = py + lx * sin_psi + ly * cos_psi
                temp.append(np.array([gx, gy]))

            self._obstacles = temp

    # ====================================================================
    # APF 힘 벡터 계산
    # ====================================================================

    def _attractive_force(self, pos: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """목적지를 향한 인력 벡터."""
        diff = goal - pos
        dist = np.linalg.norm(diff) + 1e-6
        return self.k_att * diff / dist

    def _repulsive_force(self, pos: np.ndarray, obstacles: list) -> np.ndarray:
        """
        모든 장애물로부터의 척력 벡터 합산.
        표준 APF 공식: F_rep = k_rep * (1/d - 1/ρ) / d²  * 방향벡터
        """
        f_rep = np.array([0.0, 0.0])
        for obs in obstacles:
            diff = pos - obs
            d    = np.linalg.norm(diff) + 1e-6
            if d < self.influence_radius:
                direction = diff / d
                magnitude = self.k_rep * (1.0 / d - 1.0 / self.influence_radius) / (d ** 2)
                f_rep += magnitude * direction
        return f_rep

    # ====================================================================
    # 메인 제어 루프 (10Hz)
    # ====================================================================

    def apf_control_loop(self):
        # --- lock 안에서 필요한 데이터만 복사 후 즉시 해제 ---
        # (lock을 잡은 채 무거운 연산 금지 → 데드락/지연 방지)
        with self._lock:
            if not self.is_pose_initialized or self.goal_pos is None:
                return
            if self.goal_reached:
                return
            pos       = self.current_pos.copy()
            goal      = self.goal_pos.copy()
            obstacles = list(self._obstacles)   # 스냅샷 복사

        # --- 목적지 도달 판정 ---
        dist_to_goal = np.linalg.norm(pos - goal)
        if dist_to_goal < self.goal_radius:
            self.goal_reached = True
            self.get_logger().info(f"Goal reached! Distance: {dist_to_goal:.2f}m")
            return

        # --- 정상 합력 계산 ---
        f_att   = self._attractive_force(pos, goal)
        f_rep   = self._repulsive_force(pos, obstacles)
        f_total = f_att + f_rep

        # --- 로컬 미니멈 감지 및 탈출 ---
        # last_pos는 항상 루프 끝에서 갱신 → 탈출 킥 직후 재진입 방지
        displacement = np.linalg.norm(pos - self._last_pos)

        if displacement < self.stuck_threshold:
            if self._stuck_time_start is None:
                self._stuck_time_start = time.time()
            elif time.time() - self._stuck_time_start > self.stuck_time_limit:
                self.get_logger().warning("Local minimum detected! Applying perturbation kick.")
                angle   = random.uniform(0, 2 * math.pi)
                f_total = np.array([math.cos(angle), math.sin(angle)]) * self.kick_magnitude
                self._stuck_time_start = None  # 타이머 리셋
        else:
            self._stuck_time_start = None

        self._last_pos = pos.copy()  # 항상 갱신 (정상/탈출 모두)

        # --- 다음 스텝 좌표 계산 ---
        norm      = np.linalg.norm(f_total) + 1e-6
        next_step = pos + self.alpha * (f_total / norm)

        # --- 픽스호크에 setpoint 발행 ---
        cmd = PoseStamped()
        cmd.header.stamp        = self.get_clock().now().to_msg()
        cmd.header.frame_id     = "map"
        cmd.pose.position.x     = float(next_step[0])
        cmd.pose.position.y     = float(next_step[1])
        cmd.pose.position.z     = 0.0
        cmd.pose.orientation.x  = 0.0
        cmd.pose.orientation.y  = 0.0
        cmd.pose.orientation.z  = 0.0
        cmd.pose.orientation.w  = 1.0   # 유효한 단위 쿼터니언 (MAVROS 오류 방지)

        self.target_pub.publish(cmd)


# ====================================================================
# Entry Point
# ====================================================================

def main(args=None):
    rclpy.init(args=args)
    node = APFAvoidanceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Node stopped by user.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()