import rclpy
from rclpy.node import Node

from nav_msgs.msg import Path
from geometry_msgs.msg import TwistStamped
import math
from costum_msg.msg import LidarData

class MoveRobotAutomatically(Node):
    def __init__(self):
        super().__init__('move_robot_automatically')
        self.path_sub = self.create_subscription(Path, "/planned_path", self.pathcallback, 10)
        self.moving_publisher = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.create_subscription(LidarData, 'lidar_processed', self.moverobotcallback, 10)
        
        self.path_x = []
        self.path_y = []
        self.goal_angle = 0.0
        self.moving = 0
        self.i = 0
        self.moving_forward = 0.0
        self.path_completed = False
        self.initial_rotation_done = False
        
    def float_map(self, value, in_min, in_max, out_min, out_max):
        return (value - in_min) * (out_max - out_min) / (in_max - in_min) + out_min

    def atan2_deg360(self, y, x):
        """
        atan2(y, x) ile hesaplanan açıyı derece cinsine çevirir
        ve 0-360° aralığına getirir.
        """
        rad = math.atan2(y, x)
        deg = math.degrees(rad)
        deg360 = deg % 360
        return deg360

    def pathcallback(self, msg: Path):
        # Yeni path geldiğinde
        if len(msg.poses) < 2:
            self.get_logger().warn("Path en az 2 pose içermelidir!")
            return
        
        # İlk elemanı atla, ikinci elemandan başla
        self.path_x = [pose.pose.position.x for pose in msg.poses[1:]]
        self.path_y = [pose.pose.position.y for pose in msg.poses[1:]]
        
        # Index'i sıfırla ve yeni path için hazırla
        self.i = 0
        self.path_completed = False
        self.initial_rotation_done = False
        
        self.get_logger().info(f"Yeni path alındı. {len(self.path_x)} waypoint (ilk nokta atlandı)")

    def calculate_distance(self, x1, y1, x2, y2):
        """İki nokta arasındaki mesafeyi hesaplar"""
        return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

    def normalize_angle_difference(self, diff):
        """Açı farkını -180 ile 180 derece arasına normalize eder"""
        while diff > 180:
            diff -= 360
        while diff < -180:
            diff += 360
        return diff

    def moverobotcallback(self, msg: LidarData):
        sensor_x = msg.sensor_x
        sensor_y = msg.sensor_y
        deg = math.degrees(msg.sensor_yaw)
        robot_angle = deg % 360 

        # Path yoksa veya tamamlandıysa dur
        if len(self.path_x) == 0:
            self.stop_robot()
            return
        
        if self.path_completed:
            self.stop_robot()
            return

        # Hedef waypoint'e ulaşma kontrolü
        distance_threshold = 0.15  # 15 cm tolerans
        current_distance = self.calculate_distance(
            sensor_x, sensor_y, 
            self.path_x[self.i], self.path_y[self.i]
        )
        
        # Hedefe ulaşıldı mı?
        if current_distance < distance_threshold:
            self.i += 1
            self.initial_rotation_done = False  # Yeni waypoint için rotasyonu sıfırla
            
            # Son waypoint'e ulaşıldı mı?
            if self.i >= len(self.path_x):
                self.get_logger().info("Path tamamlandı!")
                self.path_completed = True
                self.stop_robot()
                return
        
        # Hedef açıyı hesapla
        dx = self.path_x[self.i] - sensor_x
        dy = self.path_y[self.i] - sensor_y
        self.goal_angle = self.atan2_deg360(dy, dx)
        
        # Açı farkını hesapla
        angle_diff = self.normalize_angle_difference(self.goal_angle - robot_angle)
        angle_dead_zone = 2.0  # derece cinsinden tolerans
        
        # Dönme yönünü belirle
        if abs(angle_diff) > angle_dead_zone:
            self.moving = 1 if angle_diff > 0 else -1
        else:
            self.moving = 0
            if not self.initial_rotation_done and self.i == 0:
                self.initial_rotation_done = True
        
        # Hareket kontrolü
        cmd_msg = TwistStamped()
        cmd_msg.header.frame_id = 'base_link'
        cmd_msg.header.stamp = self.get_clock().now().to_msg()
        
        # İlk waypoint için: Önce dönüş yap
        if self.i == 0 and not self.initial_rotation_done:
            cmd_msg.twist.linear.x = 0.0
            cmd_msg.twist.angular.z = 0.5 * self.moving * self.float_map(
                abs(angle_diff), 0, 100, 0.3, 1.0
            )
        # Normal hareket: İleri git ve açıyı düzelt
        else:
            # Açı farkı çok büyükse yavaşla veya dur
            if abs(angle_diff) > 30:
                linear_speed = 0.0
            elif abs(angle_diff) > 15:
                linear_speed = 0.2*2
            else:
                linear_speed = 0.5*2
            
            cmd_msg.twist.linear.x = linear_speed
            cmd_msg.twist.angular.z = self.moving * self.float_map(
                abs(angle_diff), 0, 180, 0.2, 0.8
            )
        
        cmd_msg.twist.linear.y = 0.0
        cmd_msg.twist.linear.z = 0.0
        cmd_msg.twist.angular.x = 0.0
        cmd_msg.twist.angular.y = 0.0
        
        self.moving_publisher.publish(cmd_msg)

    def stop_robot(self):
        """Robotu durdur"""
        msg = TwistStamped()
        msg.header.frame_id = 'base_link'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = 0.0
        msg.twist.linear.y = 0.0
        msg.twist.linear.z = 0.0
        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = 0.0
        self.moving_publisher.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = MoveRobotAutomatically()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()