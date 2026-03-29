#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from sensor_msgs.msg import Imu ,JointState
import numpy as np
import math
from costum_msg.msg import LidarData 
from std_msgs.msg import Header
from builtin_interfaces.msg import Time


class LidarVisualizer(Node):
    def __init__(self):
        super().__init__('robot_haritalama')
        self.get_logger().info("Lidar visualizer node başladı.")

        # /scan topic'ine abone ol
        self.create_subscription(LaserScan, '/scan', self.lidar_callback, 1)
        self.create_subscription(JointState, '/joint_states', self.joint_callback, 1)
        self.lidar_and_robot_data=self.create_publisher(LidarData, 'lidar_processed',1)

        self.subscription = self.create_subscription(
            Imu,
            '/imu',
            self.imu_callback,
            1
        )
        # self.robot_pos_publisher=self.create_publisher(Float64MultiArray,"robot_pos",10)
           
        self.yaw=0.0
        self.daimeter=0.066
        self.x_formul=0.0
        self.y_formul=0.0
        self.system_pose=0.0
        self.update_pose=0.0
        self.new_x=0.0
        self.new_y=0.0
        self.pos_fark=0.0

        self.resolution = 0.05     # metre / hücre (5 cm)
        self.width_m = 20.0        # harita genişliği metre
        self.height_m = 20.0       # harita yüksekliği metre
        self.origin_x = -self.width_m/2.0   # dünya koordinatında sol alt köşe x
        self.origin_y = -self.height_m/2.0  # dünya koordinatında sol alt köşe y
        self.width = int(self.width_m / self.resolution)
        self.height = int(self.height_m / self.resolution)
   

    def world_to_map(self, x, y):
        mx = int((x - self.origin_x) / self.resolution)
        my = int((y - self.origin_y) / self.resolution)
        # map dizisi row=y, col=x -> bizim log_map[my, mx] olacak; dikkat sınırlar
        return mx, my

    def in_map(self, mx, my):
        return 0 <= mx < self.width and 0 <= my < self.height
    
   
    def joint_callback(self, msg):
        # İsimleri sırayla al
        if 'wheel_left_joint' in msg.name and 'wheel_right_joint' in msg.name:
            left_index = msg.name.index('wheel_left_joint')
            right_index = msg.name.index('wheel_right_joint')

            # İkisini bir listeye koy
            positions = [
                msg.position[left_index],
                msg.position[right_index]
            ]

            self.update_pose=(positions[0]+positions[1])/2




    def imu_callback(self, msg):
    # Quaternion bileşenlerini al
        x = msg.orientation.x
        y = msg.orientation.y
        z = msg.orientation.z
        w = msg.orientation.w

        # Quaternion → Yaw dönüşümü
        siny = 2.0 * (w * z + x * y)
        cosy = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny, cosy)

        # Radyanı dereceye çevir 
        yaw_deg = yaw * 180.0 / math.pi

        self.x_formul=(self.pos_fark*self.daimeter*math.cos(yaw))/2
        self.y_formul=(self.pos_fark*self.daimeter*math.sin(yaw))/2

        # self.get_logger().info(f" system_degree: {yaw_deg} ")
        self.pos_fark=self.update_pose-self.system_pose

        # if self.update_pose >self.system_pose :
            
        self.new_x=self.new_x+self.x_formul
        self.new_y=self.new_y+self.y_formul
        self.system_pose=self.update_pose

        # msg = Float64MultiArray()
        # msg.data = [self.new_x, self.new_y]
        # self.robot_pos_publisher.publish(msg)

        self.yaw = yaw  

    def lidar_callback(self, msg: LaserScan):
    
        angles = msg.angle_min + np.arange(len(msg.ranges)) * msg.angle_increment
        ranges = np.array(msg.ranges)
        mask = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        ranges = ranges[mask]
        angles = angles[mask] + self.yaw

        # Sensor pozisyonu
        sensor_x = float(self.new_x)
        sensor_y = float(self.new_y)
        mx0, my0 = self.world_to_map(sensor_x, sensor_y)

        lidar_msg = LidarData()
        # lidar_msg.header.stamp = self.get_clock().now().to_msg()
        lidar_msg.ranges = ranges.astype(np.float32).tolist()
        lidar_msg.angles = angles.astype(np.float32).tolist()
        lidar_msg.sensor_x = sensor_x
        lidar_msg.sensor_y = sensor_y
        lidar_msg.sensor_yaw = self.yaw

        self.lidar_and_robot_data.publish(lidar_msg)
        
        if not self.in_map(mx0, my0):
            self.get_logger().warn("Sensor position outside map bounds!")
            return


def main(args=None):
    rclpy.init(args=args)
    node = LidarVisualizer()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()



