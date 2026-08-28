import cv2
import numpy as np

# ─── CONFIG ───────────────────────────────────────────────────────────────────
W, H = 1280, 720
MOTION_THRESHOLD = 50
MIN_MOTION_PIXELS = 150

# Zone names (maximum 4)
ZONE_NAMES = ['A', 'M', 'H', 'C']

# ─── COULEURS BGR ─────────────────────────────────────────────────────────────
GREEN       = (34, 197, 94)
RED         = (68, 68, 239)
DARK_GREEN  = (20, 83, 45)
DARK_RED    = (29, 29, 127)
WHITE       = (255, 255, 255)
BLACK       = (0, 0, 0)
YELLOW      = (0, 230, 230)


class MazeRobotTracker:
    def __init__(self, video_source=0):
        """Initialize the maze robot tracker with motion detection."""
        self.cap = cv2.VideoCapture(video_source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        
        self.zones = []  # List of zone rectangles (x, y, w, h)
        self.zone_status = []  # Track if zone is visited
        self.robot_pos = None
        self.all_visited = False
        self.mouse_events = []
        self.last_frame_gray = None
        self.zone_count = 0  # Track number of zones created
        
    def detect_robot_motion(self, frame):
        """
        Detect robot by motion (frame difference).
        Much more reliable than color detection!
        Returns: robot dict with x, y, w, h, cx, cy OR None
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        if self.last_frame_gray is None:
            self.last_frame_gray = gray
            return None
        
        # Frame difference
        diff = cv2.absdiff(gray, self.last_frame_gray)
        _, thresh = cv2.threshold(diff, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=3)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best = None
        best_area = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > best_area:
                best_area = area
                best = cnt
        
        self.last_frame_gray = gray
        
        # Filter by minimum motion area
        if best is not None and best_area > MIN_MOTION_PIXELS * 4:
            x, y, w, h = cv2.boundingRect(best)
            pad = 20
            x = max(0, x - pad)
            y = max(0, y - pad)
            w = min(W - x, w + pad * 2)
            h = min(H - y, h + pad * 2)
            cx = x + w // 2
            cy = y + h // 2
            return {'x': x, 'y': y, 'w': w, 'h': h, 'cx': cx, 'cy': cy}
        
        return None
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for zone creation."""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Prevent creating more than 4 zones
            if self.zone_count >= 4:
                print("⚠️  Maximum 4 zones reached (A, M, H, C)")
                return
            
            self.mouse_events.append((x, y))
            print(f"Point {len(self.mouse_events)}: ({x}, {y})")
            
            if len(self.mouse_events) == 2:
                x1, y1 = self.mouse_events[0]
                x2, y2 = self.mouse_events[1]
                
                x = min(x1, x2)
                y = min(y1, y2)
                w = abs(x2 - x1)
                h = abs(y2 - y1)
                
                if w > 0 and h > 0:
                    self.zones.append((x, y, w, h))
                    self.zone_status.append(False)
                    self.zone_count += 1
                    zone_name = ZONE_NAMES[self.zone_count - 1]
                    print(f"✓ Zone '{zone_name}' created: ({x}, {y}, {w}, {h})")
                
                self.mouse_events = []
    
    def setup_zones(self):
        """Interactive setup mode to define zones by clicking."""
        print("\n=== ZONE SETUP MODE ===")
        print("Instructions:")
        print("1. Click two points to define each zone (top-left and bottom-right)")
        print("2. Maximum 4 zones: A, M, H, C")
        print("3. Press ENTER when done")
        print("4. Press ESC to cancel\n")
        
        cv2.namedWindow('Maze Setup')
        cv2.setMouseCallback('Maze Setup', self.mouse_callback)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Error: Cannot read from camera")
                return False
            
            frame = cv2.flip(frame, 1)  # Horizontal flip
            display_frame = frame.copy()
            
            # Draw existing zones
            for i, (x, y, w, h) in enumerate(self.zones):
                zone_name = ZONE_NAMES[i]
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), RED, 2)
                cv2.putText(display_frame, zone_name, (x + 5, y + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2)
            
            # Draw current point
            if len(self.mouse_events) == 1:
                x, y = self.mouse_events[0]
                cv2.circle(display_frame, (x, y), 5, YELLOW, -1)
            
            # HUD
            cv2.rectangle(display_frame, (0, 0), (W, 36), (15, 23, 42), -1)
            zones_text = f"Zones: {self.zone_count}/4 | ENTER=Start  ESC=Cancel"
            cv2.putText(display_frame, zones_text, (12, 24),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.65, GREEN, 1)
            
            cv2.imshow('Maze Setup', display_frame)
            
            key = cv2.waitKey(30) & 0xFF
            if key == 13:  # ENTER
                if len(self.zones) > 0:
                    cv2.destroyWindow('Maze Setup')
                    return True
                else:
                    print("Please define at least one zone")
            elif key == 27:  # ESC
                cv2.destroyWindow('Maze Setup')
                return False
    
    def check_zone_collision(self, robot_pos):
        """Check if robot is inside any zone."""
        if robot_pos is None:
            return
        
        cx, cy = robot_pos['cx'], robot_pos['cy']
        
        for i, (zx, zy, zw, zh) in enumerate(self.zones):
            # Check if robot center is inside zone
            if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
                if not self.zone_status[i]:
                    self.zone_status[i] = True
                    zone_name = ZONE_NAMES[i]
                    print(f"✓✓✓ Zone '{zone_name}' visited! ✓✓✓")
    
    def update_all_visited(self):
        """Check if all zones have been visited."""
        if len(self.zones) > 0:
            self.all_visited = all(self.zone_status)
        return self.all_visited
    
    def draw_robot_contour(self, frame, robot):
        """Draw green corner brackets around robot."""
        x, y, w, h = robot['x'], robot['y'], robot['w'], robot['h']
        cx, cy = robot['cx'], robot['cy']
        c = 25  # corner length
        
        corners = [
            (x,     y,      1,  1),
            (x + w, y,     -1,  1),
            (x,     y + h,  1, -1),
            (x + w, y + h, -1, -1),
        ]
        for (px, py, sx, sy) in corners:
            cv2.line(frame, (px, py), (px + sx * c, py), GREEN, 3)
            cv2.line(frame, (px, py), (px, py + sy * c), GREEN, 3)
        
        # Center crosshair
        cv2.line(frame, (cx - 10, cy), (cx + 10, cy), GREEN, 1)
        cv2.line(frame, (cx, cy - 10), (cx, cy + 10), GREEN, 1)
    
    def draw_zones(self, frame):
        """Draw zones with appropriate colors and semi-transparent backgrounds."""
        for i, (x, y, w, h) in enumerate(self.zones):
            zone_name = ZONE_NAMES[i]
            
            if self.zone_status[i]:
                # Green for visited
                color = GREEN
                thickness = 3
                bg = DARK_GREEN
            else:
                # Red for unvisited
                color = RED
                thickness = 2
                bg = DARK_RED
            
            # Draw semi-transparent background circle
            overlay = frame.copy()
            cv2.circle(overlay, (x + w // 2, y + h // 2), 
                      max(w, h) // 2 + 10, bg, -1)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            
            # Draw rectangle border
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
            
            # Zone label with letter name
            (tw, th), _ = cv2.getTextSize(zone_name, cv2.FONT_HERSHEY_DUPLEX, 1.5, 2)
            cv2.putText(frame, zone_name, 
                       (x + w // 2 - tw // 2, y + h // 2 + th // 2),
                       cv2.FONT_HERSHEY_DUPLEX, 1.5, color, 3)
    
    def draw_hud(self, frame):
        """Draw HUD with score and status."""
        score = sum(self.zone_status)
        total = len(self.zones)
        
        # Top bar
        cv2.rectangle(frame, (0, 0), (W, 36), (15, 23, 42), -1)
        status_text = f'MAZE GAME   {score}/{total} zones'
        cv2.putText(frame, status_text, (12, 24),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.65, GREEN, 1, cv2.LINE_AA)
        
        # Zone badges top right with letter names
        for i in range(total):
            zone_name = ZONE_NAMES[i]
            color = GREEN if self.zone_status[i] else RED
            bx = W - 160 + i * 36
            cv2.putText(frame, zone_name, (bx, 26),
                       cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2, cv2.LINE_AA)
        
        # Success message
        if self.all_visited:
            text = 'MACH COMPLETED GO GO GO'
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.5, 3)
            tx = (W - tw) // 2
            ty = H // 2
            
            # Semi-transparent overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (tx - 30, ty - th - 20), 
                         (tx + tw + 30, ty + 20), (0, 200, 0), -1)
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
            
            cv2.putText(frame, text, (tx, ty),
                       cv2.FONT_HERSHEY_DUPLEX, 1.5, YELLOW, 3, cv2.LINE_AA)
        
        # Decorative corners
        c = 30
        pts = [(0, 0, 1, 1), (W, 0, -1, 1), (0, H, 1, -1), (W, H, -1, -1)]
        for (px, py, sx, sy) in pts:
            cv2.line(frame, (px, py), (px + sx * c, py), GREEN, 2)
            cv2.line(frame, (px, py), (px, py + sy * c), GREEN, 2)
    
    def run(self):
        """Main program loop."""
        if not self.cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        # Setup zones
        if not self.setup_zones():
            print("Setup cancelled")
            self.cap.release()
            cv2.destroyAllWindows()
            return
        
        print("\n=== TRACKING MODE ===")
        print("Press 'Q' to quit, 'R' to reset\n")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Error: Cannot read from camera")
                break
            
            frame = cv2.flip(frame, 1)  # Horizontal flip
            
            # Detect robot by motion
            self.robot_pos = self.detect_robot_motion(frame)
            
            # Check zone collisions
            self.check_zone_collision(self.robot_pos)
            
            # Update status
            self.update_all_visited()
            
            # Draw everything
            self.draw_zones(frame)
            if self.robot_pos:
                self.draw_robot_contour(frame, self.robot_pos)
            self.draw_hud(frame)
            
            cv2.imshow('Maze Robot Tracker', frame)
            
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q') or key == ord('Q'):
                print("Quitting...")
                break
            if key == ord('r') or key == ord('R'):
                self.zone_status = [False] * len(self.zones)
                self.all_visited = False
                print("🔄 Reset!")
        
        self.cap.release()
        cv2.destroyAllWindows()
        print("Program ended")


def main():
    """Main entry point."""
    tracker = MazeRobotTracker(video_source=0)
    tracker.run()


if __name__ == "__main__":
    main()