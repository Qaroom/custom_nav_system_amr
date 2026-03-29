
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
import numpy as np
import cv2
import heapq
from std_msgs.msg import Float64MultiArray 
from costum_msg.msg import LidarData
from costum_msg.msg import MapData
import math


def bresenham2D_numpy(x0, y0, x1, y1):
    """
    Bresenham algoritmasını NumPy ile vektörleştirilmiş şekilde hesaplar.
    (x0, y0) -> (x1, y1) arası hücreleri döndürür.
    """
    x0 = int(round(x0))
    y0 = int(round(y0))
    x1 = int(round(x1))
    y1 = int(round(y1))

    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy

    x_list = []
    y_list = []

    while True:
        x_list.append(x0)
        y_list.append(y0)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy

    return np.array(x_list, dtype=int), np.array(y_list, dtype=int)




class SimplePlanner(Node):
    def __init__(self):
        super().__init__('target_path_robot')
        self.create_subscription(LidarData,'lidar_processed',self.lidarcallback,1)
        self.map_publisher=self.create_publisher(MapData,"final_map",1)
        self.get_logger().info("2D Breshnem Node has been started")
      
        self.resolution = 0.05     # metre / hücre (5 cm)
        self.width_m = 20.0        # harita genişliği metre
        self.height_m = 20.0       # harita yüksekliği metre
        self.origin_x = -self.width_m/2.0   # dünya koordinatında sol alt köşe x
        self.origin_y = -self.height_m/2.0  # dünya koordinatında sol alt köşe y
        self.width = int(self.width_m / self.resolution)
        self.height = int(self.height_m / self.resolution)

        # Log-odds parametreleri
        self.lo_occ = 1.5     # occupied update (tune)
        self.lo_free =0.5# free update (tune)
        self.lo_min = -5.0
        self.lo_max = 5.0


        # Harita (log-odds) başlangıç
        self.log_map = np.zeros((self.height, self.width), dtype=np.float32)

     
        self.safety_radius = 0.15 # metre - güvenlik bölgesi yarıçapı
        self.safety_cells = int(self.safety_radius / self.resolution)

        # Safety zone için ayrı LOG-ODDS map (kalıcı olması için)
        self.safety_log_map = np.zeros((self.height, self.width), dtype=np.float32)
        
        # Safety zone için KENAR maskesi oluştur (çizgi şeklinde)
        # Sadece dairenin dış halkası, içi dolu değil
        y, x = np.ogrid[-self.safety_cells:self.safety_cells+1, 
                        -self.safety_cells:self.safety_cells+1]
        
        # Dış daire ve iç daire arasındaki fark = kenar
        outer_circle = x**2 + y**2 <= self.safety_cells**2
        inner_circle = x**2 + y**2 <= (self.safety_cells - 1)**2  # 1 hücre içerde
        self.safety_mask = outer_circle & (~inner_circle)  # Sadece kenar
        self.safety_offsets = np.argwhere(self.safety_mask) - self.safety_cells
        
 


    def in_map(self, mx, my):
        return 0 <= mx < self.width and 0 <= my < self.height
    


    def world_to_map(self, x, y):
        mx = int((x - self.origin_x) / self.resolution)
        my = int((y - self.origin_y) / self.resolution)
        # map dizisi row=y, col=x -> bizim log_map[my, mx] olacak; dikkat sınırlar
        return mx, my



    def lidarcallback(self, msg :LidarData):

        ranges=np.array(msg.ranges)
        angles=np.array(msg.angles)
        sensor_x=msg.sensor_x
        sensor_y=msg.sensor_y

        mx0, my0 = self.world_to_map(sensor_x, sensor_y)

        free_updated = set()
        for r, a in zip(ranges, angles):
            gx = sensor_x + r * math.cos(a)
            gy = sensor_y + r * math.sin(a)
            mx1, my1 = self.world_to_map(gx, gy)
            if not self.in_map(mx1, my1):
                continue

            ray_x, ray_y = bresenham2D_numpy(mx0, my0, mx1, my1)
            if len(ray_x) == 0:
                continue

            # --- Free space update (son hücre hariç)
            free_mask = np.array([(cx, cy) not in free_updated for cx, cy in zip(ray_x[:-1], ray_y[:-1])])
            ray_x_free = ray_x[:-1][free_mask]
            ray_y_free = ray_y[:-1][free_mask]
            for cx, cy in zip(ray_x_free, ray_y_free):
                if not self.in_map(cx, cy):
                    continue
                free_updated.add((cx, cy))
                self.log_map[cy, cx] = np.clip(
                    self.log_map[cy, cx] - self.lo_free,
                    self.lo_min,
                    self.lo_max
                )
                # Safety map free update
                self.safety_log_map[cy, cx] = np.clip(
                    self.safety_log_map[cy, cx] - self.lo_free * 1.2,
                    self.lo_min,
                    self.lo_max
                )

            # --- Occupied update (son hücre)
            cx, cy = ray_x[-1], ray_y[-1]
            if self.in_map(cx, cy):
                self.log_map[cy, cx] = np.clip(
                    self.log_map[cy, cx] + self.lo_occ,
                    self.lo_min,
                    self.lo_max
                )

                # Safety zone update (kenar hücreleri)
                for dx, dy in self.safety_offsets:
                    nx, ny = cx + dx, cy + dy
                    if self.in_map(nx, ny):
                        self.safety_log_map[ny, nx] = np.clip(
                            self.safety_log_map[ny, nx] + self.lo_occ * 0.8,
                            self.lo_min,
                            self.lo_max
                        )

        data=MapData()
        data.log_map = self.log_map.flatten().tolist()
        data.safety_log_map = self.safety_log_map.flatten().tolist()
        data.sensor_xn=sensor_x
        data.sensor_yn=sensor_y
        self.map_publisher.publish(data)


def main(args=None):
    rclpy.init(args=args)
    node = SimplePlanner()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()