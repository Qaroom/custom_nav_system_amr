#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
from costum_msg.msg import MapData
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from costum_msg.msg import LidarData


class PathVisualizer(Node):
    def __init__(self):
        super().__init__('path_visualizer')
        
        # Subscriptions
        self.create_subscription(MapData, "final_map", self.map_callback, 1)
        self.create_subscription(Path, "/planned_path", self.path_callback, 1)
        self.create_subscription(LidarData, 'lidar_processed', self.moverobotcallback, 10)
        
        # Publisher for goal
        self.goal_publisher = self.create_publisher(PoseStamped, "/goal_pose", 1)
        
        self.get_logger().info("Path Visualizer Node Started")
        self.get_logger().info("Click on the map to set goal position!")
        
        # Map parameters
        self.resolution = 0.05
        self.width_m = 20.0
        self.height_m = 20.0
        self.mapsize = self.width_m / 2
        self.origin_x = -self.width_m / 2.0
        self.origin_y = -self.height_m / 2.0
        self.width = int(self.width_m / self.resolution)
        self.height = int(self.height_m / self.resolution)
        
        # Data storage
        self.log_map = np.zeros((self.height, self.width), dtype=np.float16)
        self.safety_log_map = np.zeros((self.height, self.width), dtype=np.float16)
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_angle = 0.0  # Radyan cinsinden açı
        self.current_path = None
        
        # Thresholds
        self.lo_thresh = 0.0
        self.safety_thresh = 1.2
        
        # Matplotlib setup
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.set_title("Path Planner Visualizer (Click to set goal)")
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.set_aspect('equal')
        
        # Scatter plots
        self.scat_obs = self.ax.scatter([], [], s=3, c='red', label='Obstacles', alpha=0.9)
        self.scat_safety = self.ax.scatter([], [], s=1, c='orange', label='Safety Zone', alpha=0.3, marker='s')
        self.goal_plot, = self.ax.plot([], [], 'r*', markersize=15, label='Goal')
        self.path_line, = self.ax.plot([], [], 'b-', linewidth=2, label='Planned Path')
        
        # Robot triangle (üçgen robot)
        self.robot_triangle = Polygon(self.get_triangle_points(0, 0, 0), 
                                       closed=True, 
                                       color='green', 
                                       alpha=0.8,
                                       label='Robot')
        self.ax.add_patch(self.robot_triangle)
        
        # Robot safety circle
        self.robot_circle = Circle((0, 0), 0.15, color='green', fill=False, linestyle='--', alpha=0.5)
        self.ax.add_patch(self.robot_circle)
        
        self.ax.legend(loc='upper right')
        self.ax.set_xlim(self.mapsize, -self.mapsize)
        self.ax.set_ylim(-self.mapsize, self.mapsize)
        
        # Mouse click event
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        
        self._callback_count = 0
        self.goal_x = None
        self.goal_y = None

    def get_triangle_points(self, x, y, angle):
        """
        Üçgen robot için köşe noktalarını hesaplar
        x, y: robot pozisyonu
        angle: robot açısı (radyan)
        """
        size = 0.2  # Üçgen boyutu
        
        # Temel üçgen noktaları - robot başlangıçta baktığı yöne göre ayarlandı
        # Üçgen 90 derece sola döndürülmüş halde (ön uç Y ekseninde)
        points = np.array([
            [0, size],           # Ön uç (Y ekseni yönünde)
            [size/2, -size/2],   # Sol arka
            [-size/2, -size/2]   # Sağ arka
        ])
        
        # Rotasyon matrisi
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        rotation_matrix = np.array([
            [cos_a, -sin_a],
            [sin_a, cos_a]
        ])
        
        # Noktaları döndür ve robot pozisyonuna taşı
        rotated_points = points @ rotation_matrix.T
        rotated_points[:, 0] += y  # matplotlib x -> world y
        rotated_points[:, 1] += x  # matplotlib y -> world x
        
        return rotated_points

    def moverobotcallback(self, msg: LidarData):
        self.robot_angle = msg.sensor_yaw  # Radyan cinsinden
        
    def on_click(self, event):
        """Handle mouse click to set goal"""
        if event.inaxes != self.ax:
            return
        
        # Get click coordinates (note: matplotlib axes might be swapped)
        self.goal_y = event.xdata  # matplotlib x -> world y
        self.goal_x = event.ydata  # matplotlib y -> world x
        
        self.get_logger().info(f"Goal set to: ({self.goal_x:.2f}, {self.goal_y:.2f})")
        
        # Publish goal
        goal_msg = PoseStamped()
        goal_msg.header.stamp = self.get_clock().now().to_msg()
        goal_msg.header.frame_id = "map"
        goal_msg.pose.position.x = self.goal_x
        goal_msg.pose.position.y = self.goal_y
        goal_msg.pose.position.z = 0.0
        goal_msg.pose.orientation.w = 1.0
        
        self.goal_publisher.publish(goal_msg)
        
        # Update visualization
        self.goal_plot.set_data([self.goal_y], [self.goal_x])
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
    
    def map_callback(self, msg: MapData):
        """Update map visualization"""
        self.log_map = np.array(msg.log_map).reshape(self.height, self.width)
        self.safety_log_map = np.array(msg.safety_log_map).reshape(self.height, self.width)
        self.robot_x = msg.sensor_xn
        self.robot_y = msg.sensor_yn
        
        # Update every 5th callback to reduce CPU load
        if self._callback_count % 5 == 0:
            try:
                # Obstacle points
                obstacle_mask = self.log_map > self.lo_thresh
                obs_y, obs_x = np.nonzero(obstacle_mask)
                obs_world_x = obs_x * self.resolution + self.origin_x + self.resolution / 2.0
                obs_world_y = obs_y * self.resolution + self.origin_y + self.resolution / 2.0
                
                # Safety zone points
                safety_mask = (self.safety_log_map > self.safety_thresh) & (self.log_map <= self.lo_thresh)
                saf_y, saf_x = np.nonzero(safety_mask)
                saf_world_x = saf_x * self.resolution + self.origin_x + self.resolution / 2.0
                saf_world_y = saf_y * self.resolution + self.origin_y + self.resolution / 2.0
                
                # Update scatter plots
                self.scat_obs.set_offsets(np.c_[obs_world_y, obs_world_x])
                self.scat_safety.set_offsets(np.c_[saf_world_y, saf_world_x])
                
                # Update robot triangle with current angle
                triangle_points = self.get_triangle_points(self.robot_x, self.robot_y, -self.robot_angle)
                self.robot_triangle.set_xy(triangle_points)
                
                # Update robot circle
                self.robot_circle.center = (self.robot_y, self.robot_x)
                
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()
            except Exception as e:
                self.get_logger().error(f"Visualization error: {str(e)}")
        
        self._callback_count += 1
    
    def path_callback(self, msg: Path):
        """Update path visualization"""
        if len(msg.poses) == 0:
            return
        
        # Extract path coordinates
        path_x = [pose.pose.position.x for pose in msg.poses]
        path_y = [pose.pose.position.y for pose in msg.poses]
        
        # Update path line (swap x/y for matplotlib)
        self.path_line.set_data(path_y, path_x)
        
        self.get_logger().info(f"Path visualized with {len(path_x)} waypoints")
        
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def main(args=None):
    rclpy.init(args=args)
    node = PathVisualizer()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()