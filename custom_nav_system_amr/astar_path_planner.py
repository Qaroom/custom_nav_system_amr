#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
import numpy as np
from costum_msg.msg import MapData
from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import Path
import heapq
import math


class AStarPathPlanner(Node):
    def __init__(self):
        super().__init__('astar_path_planner')
        
        # Subscribe to map
        self.create_subscription(MapData, "final_map", self.map_callback, 1)
        
        # Subscribe to goal (simple topic-based interface)
        self.create_subscription(PoseStamped, "/goal_pose", self.goal_callback, 1)
        
        # Publish planned path
        self.path_publisher = self.create_publisher(Path, "/planned_path", 1)
        
        self.get_logger().info("A* Path Planner Node Started")
        
        # Map parameters (same as your system)
        self.resolution = 0.05
        self.width_m = 20.0
        self.height_m = 20.0
        self.origin_x = -self.width_m / 2.0
        self.origin_y = -self.height_m / 2.0
        self.width = int(self.width_m / self.resolution)
        self.height = int(self.height_m / self.resolution)
        
        # Map data
        self.log_map = None
        self.safety_log_map = None
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.map_ready = False
        
        # Thresholds
        self.obstacle_thresh = 0.0  # log-odds > 0 = obstacle
        self.safety_thresh = 1.2
        
        # ===== YENİ PARAMETRELER =====
        # Minimum geçiş genişliği (metre) - küçük boşluklardan geçmeyi engeller
        self.declare_parameter('min_passage_width', 0.6)  # Robot genişliği + güvenlik
        self.min_passage_width = self.get_parameter('min_passage_width').value
        
        # Duvarlardan minimum uzaklık (metre) - clearance/açıklık mesafesi
        self.declare_parameter('wall_clearance', 0.25)  # Duvardan 25cm uzak
        self.wall_clearance = self.get_parameter('wall_clearance').value
        
        # A* parameters
        self.declare_parameter('allow_diagonal', True)
        self.declare_parameter('safety_weight', 2.0)
        
        self.allow_diagonal = self.get_parameter('allow_diagonal').value
        self.safety_weight = self.get_parameter('safety_weight').value
        
        # Inflation map (duvarlardan uzaklık için)
        self.inflated_map = None
        
        self.get_logger().info(f"Parameters: min_passage_width={self.min_passage_width}m, "
                              f"wall_clearance={self.wall_clearance}m")
        
    def inflate_obstacles(self):
        """
        Engelleri şişirerek duvarlardan minimum uzaklığı garanti et.
        Morphological dilation kullanarak clearance sağlar.
        """
        from scipy.ndimage import binary_dilation
        
        # Obstacle binary map
        obstacle_binary = self.log_map > self.obstacle_thresh
        
        # Inflation radius (clearance distance in cells)
        inflation_cells = int(self.wall_clearance / self.resolution) # bu degisken amaci guvenli maskenini yarisepi bulmaktir ,robot yolu icin
        
        # Circular structuring element
        y, x = np.ogrid[-inflation_cells:inflation_cells+1, 
                        -inflation_cells:inflation_cells+1] 
        structure = x**2 + y**2 <= inflation_cells**2       #burada yol guvenli duvardan guvenli bolgesinin matrisi
        
        # Dilate obstacles
        self.inflated_map = binary_dilation(obstacle_binary, structure=structure) #burada structure matrisi engel matrisi ile hizalma yapildiktan sonra or islemi uygulamak 
        
        self.get_logger().debug(f"Obstacles inflated by {inflation_cells} cells ({self.wall_clearance}m)")
    
    def check_passage_width(self, mx, my):
        """
        Bir hücrenin etrafındaki geçiş genişliğini kontrol eder.
        Dar geçişleri engeller.
        
        Returns: True if passage is wide enough, False otherwise
        """
        min_cells = int(self.min_passage_width / self.resolution)
        
        # 4 yönde geçiş genişliğini kontrol et
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # sağ, aşağı, sol, yukarı
        
        for dx, dy in directions:
            # Bu yönde kaç serbest hücre var?
            free_count = 0
            for step in range(1, min_cells + 1):
                nx, ny = mx + dx * step, my + dy * step
                if not self.in_map(nx, ny):
                    break
                if self.inflated_map[ny, nx]:  # Obstacle or inflated area
                    break
                free_count += 1
            
            # Karşı yönde de kontrol et
            free_count_opposite = 0
            for step in range(1, min_cells + 1):
                nx, ny = mx - dx * step, my - dy * step
                if not self.in_map(nx, ny):
                    break
                if self.inflated_map[ny, nx]:
                    break
                free_count_opposite += 1
            
            # Toplam genişlik
            total_width = free_count + free_count_opposite + 1  # +1 for current cell
            
            # En az bir yönde yeterli genişlik olmalı
            if total_width >= min_cells:
                return True
        
        # Hiçbir yönde yeterli genişlik yok
        return False
    
    def world_to_map(self, x, y):
        """World coordinates to grid coordinates"""
        mx = int((x - self.origin_x) / self.resolution)
        my = int((y - self.origin_y) / self.resolution)
        return mx, my
    
    def map_to_world(self, mx, my):
        """Grid coordinates to world coordinates"""
        x = mx * self.resolution + self.origin_x + self.resolution / 2.0
        y = my * self.resolution + self.origin_y + self.resolution / 2.0
        return x, y
    
    def in_map(self, mx, my):
        """Check if grid coordinates are within map bounds"""
        return 0 <= mx < self.width and 0 <= my < self.height
    
    def is_free(self, mx, my):
        """
        Check if cell is free (not obstacle and not inflated).
        Also checks passage width.
        """
        if not self.in_map(mx, my):
            return False
        
        # Check inflated map (includes clearance)
        if self.inflated_map[my, mx]:
            return False
        
        # Check passage width (sadece start/goal için değil, yol boyunca)
        if not self.check_passage_width(mx, my):
            return False
        
        return True
    
    def get_cost(self, mx, my):
        """Get movement cost for a cell"""
        if not self.in_map(mx, my):
            return float('inf')
        
        # If inflated obstacle, infinite cost
        if self.inflated_map[my, mx]:
            return float('inf')
        
        # If passage too narrow, high cost (not infinite to allow pathfinding)
        if not self.check_passage_width(mx, my):
            return 10.0  # Yüksek cost ama infinite değil
        
        # Base cost
        cost = 1.0
        
        # Add safety zone penalty (optional, since we already have clearance)
        if self.safety_log_map is not None and self.safety_log_map[my, mx] > self.safety_thresh:
            cost *= self.safety_weight
        
        return cost
    
    def heuristic(self, x1, y1, x2, y2):
        """Euclidean distance heuristic"""
        return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    
    def get_neighbors(self, mx, my):
        """Get valid neighbors of a cell"""
        neighbors = []
        
        if self.allow_diagonal:
            # 8-connected
            directions = [
                (0, 1), (1, 0), (0, -1), (-1, 0),  # 4-way
                (1, 1), (1, -1), (-1, 1), (-1, -1)  # diagonals
            ]
            costs = [1.0, 1.0, 1.0, 1.0, 1.414, 1.414, 1.414, 1.414]
        else:
            # 4-connected
            directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
            costs = [1.0, 1.0, 1.0, 1.0]
        
        for (dx, dy), base_cost in zip(directions, costs):
            nx, ny = mx + dx, my + dy
            if self.is_free(nx, ny):
                cell_cost = self.get_cost(nx, ny)
                total_cost = base_cost * cell_cost
                neighbors.append((nx, ny, total_cost))
        
        return neighbors
    
    def astar(self, start_x, start_y, goal_x, goal_y):
        """
        A* pathfinding algorithm with clearance and passage width constraints
        Returns: list of (x, y) tuples in world coordinates, or None if no path
        """
        start_mx, start_my = self.world_to_map(start_x, start_y)
        goal_mx, goal_my = self.world_to_map(goal_x, goal_y)
        
        # Validate start and goal
        if not self.in_map(start_mx, start_my):
            self.get_logger().error("Start position outside map!")
            return None
        
        if not self.in_map(goal_mx, goal_my):
            self.get_logger().error("Goal position outside map!")
            return None
        
        # Check if start is in inflated obstacle
        if self.inflated_map[start_my, start_mx]:
            self.get_logger().warn("Start position too close to wall (within clearance)!")
            # Allow anyway since robot is already there
        
        if self.inflated_map[goal_my, goal_mx]:
            self.get_logger().error("Goal position too close to wall (within clearance)!")
            return None
        
        if not self.check_passage_width(goal_mx, goal_my):
            self.get_logger().error("Goal position in narrow passage!")
            return None
        
        # A* implementation
        open_set = []
        heapq.heappush(open_set, (0.0, start_mx, start_my))
        
        came_from = {}
        g_score = {(start_mx, start_my): 0.0}
        f_score = {(start_mx, start_my): self.heuristic(start_mx, start_my, goal_mx, goal_my)}
        
        closed_set = set()
        
        while open_set:
            _, current_x, current_y = heapq.heappop(open_set)
            
            # Check if reached goal
            if current_x == goal_mx and current_y == goal_my:
                # Reconstruct path
                path = []
                cx, cy = current_x, current_y
                while (cx, cy) in came_from:
                    wx, wy = self.map_to_world(cx, cy)
                    path.append((wx, wy))
                    cx, cy = came_from[(cx, cy)]
                
                # Add start position
                wx, wy = self.map_to_world(start_mx, start_my)
                path.append((wx, wy))
                path.reverse()
                
                self.get_logger().info(f"Path found with {len(path)} waypoints")
                return path
            
            if (current_x, current_y) in closed_set:
                continue
            
            closed_set.add((current_x, current_y))
            
            # Explore neighbors
            for nx, ny, edge_cost in self.get_neighbors(current_x, current_y):
                if (nx, ny) in closed_set:
                    continue
                
                tentative_g = g_score[(current_x, current_y)] + edge_cost
                
                if (nx, ny) not in g_score or tentative_g < g_score[(nx, ny)]:
                    came_from[(nx, ny)] = (current_x, current_y)
                    g_score[(nx, ny)] = tentative_g
                    f = tentative_g + self.heuristic(nx, ny, goal_mx, goal_my)
                    f_score[(nx, ny)] = f
                    heapq.heappush(open_set, (f, nx, ny))
        
        self.get_logger().error("No path found! Possible reasons:")
        self.get_logger().error("  - Passage too narrow (min width: {:.2f}m)".format(self.min_passage_width))
        self.get_logger().error("  - Wall clearance too large (clearance: {:.2f}m)".format(self.wall_clearance))
        self.get_logger().error("Try reducing these parameters.")
        return None
    
    def smooth_path(self, path, iterations=3):
        """Simple path smoothing"""
        if len(path) < 3:
            return path
        
        smoothed = path.copy()
        for _ in range(iterations):
            new_path = [smoothed[0]]
            for i in range(1, len(smoothed) - 1):
                x = (smoothed[i-1][0] + smoothed[i][0] + smoothed[i+1][0]) / 3.0
                y = (smoothed[i-1][1] + smoothed[i][1] + smoothed[i+1][1]) / 3.0
                new_path.append((x, y))
            new_path.append(smoothed[-1])
            smoothed = new_path
        
        return smoothed
    
    def map_callback(self, msg: MapData):
        """Update map data and inflate obstacles"""
        self.log_map = np.array(msg.log_map).reshape(self.height, self.width)
        self.safety_log_map = np.array(msg.safety_log_map).reshape(self.height, self.width)
        self.robot_x = msg.sensor_xn
        self.robot_y = msg.sensor_yn
        
        # Inflate obstacles for clearance
        self.inflate_obstacles()
        
        self.map_ready = True
    
    def goal_callback(self, msg: PoseStamped):
        """Handle goal pose and plan path"""
        if not self.map_ready:
            self.get_logger().warn("Map not ready yet!")
            return
        
        goal_x = msg.pose.position.x
        goal_y = msg.pose.position.y
        
        self.get_logger().info(f"Planning path from ({self.robot_x:.2f}, {self.robot_y:.2f}) "
                              f"to ({goal_x:.2f}, {goal_y:.2f})")
        self.get_logger().info(f"Using: clearance={self.wall_clearance}m, "
                              f"min_passage={self.min_passage_width}m")
        
        # Plan path
        path = self.astar(self.robot_x, self.robot_y, goal_x, goal_y)
        
        if path is None:
            self.get_logger().error("Path planning failed!")
            return
        
        # Smooth path
        smoothed_path = self.smooth_path(path)
        self.get_logger().info(f"planned path :{smoothed_path}")
        
        # Publish path as nav_msgs/Path
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = "map"
        
        for wx, wy in smoothed_path:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = wx
            pose.pose.position.y = wy
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        
        self.path_publisher.publish(path_msg)
        self.get_logger().info(f"Published path with {len(smoothed_path)} waypoints")


def main(args=None):
    rclpy.init(args=args)
    node = AStarPathPlanner()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()