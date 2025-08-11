import gymnasium as gym
from gymnasium import spaces
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_coordinates_within_radius(center_coords, radius, include_center=False):
    """
    Get all coordinates within a specified radius around a center point.
    
    Args:
        center_coords (np.array): Center coordinates [r, c]
        radius (int): Radius around the center point
    
    Returns:
        np.array: Array of coordinates within the radius, including the center
    """
    r, c = center_coords
    
    # Create a grid of all possible coordinates within the radius
    coordinates = []
    
    # Iterate through all positions within the radius
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            # skip the center if include_center is False
            if not include_center and dx == 0 and dy == 0:
                continue
            new_row = r + dx
            new_col = c + dy
            
            # skip if out of bounds
            if new_row < 0 or new_row > 9 or new_col < 0 or new_col > 9:
                continue

            coordinates.append([new_row, new_col]) # [row, col]
    
    # Convert to numpy array and return
    return np.array(coordinates, dtype=np.int32)


class Grid2DEnv(gym.Env):
    def __init__(self):
        super(Grid2DEnv, self).__init__()

        # Define action and observation space
        self.action_space = spaces.Discrete(4)  # Actions: 0=Up, 1=Down, 2=Left, 3=Right
        print("----------------------------")
        print("ACTION SPACE")
        print("0 (up) 1 (down) 2 (left) 3 (right)")
        print("----------------------------")

        self.observation_space = spaces.Box(low=0, high=9, shape=(2,), dtype=np.int32)
        print("----------------------------")
        print("OBSERVATION SPACE (Indexes)")
        for i in range(10):
            print(" ".join(f"{i},{j}" for j in range(10)))
        print("----------------------------")

        # Set the goal position
        self.goal_position = np.array([8, 9], dtype=np.int32)

        self.watch_towers = np.array([[2, 3], [6, 7], [8, 5]], dtype=np.int32)  

        # Soldier is caught if spotted by two towers simultaneously within their danger zones
        self.danger_zones = np.concatenate([get_coordinates_within_radius(tower_coordinates, 1) for tower_coordinates in self.watch_towers])

        # Initialize state and step counter
        self.state = None
        self.step_counter = 0
        self.max_steps = 5000  # Maximum steps per episode

    def step(self, action):
        # Increment step counter
        self.step_counter += 1

        # Implement logic for taking a step in the environment
        row, col = self.state
        if action == 0 and row > 0:
            row -= 1
        elif action == 1 and row < 9:
            row += 1
        elif action == 2 and col > 0:
            col -= 1
        elif action == 3 and col < 9:
            col += 1

        self.state = np.array([row, col], dtype=np.int32)

        action_text = ["up", "down", "left", "right"][action]
        logger.info(f"Step: {self.step_counter} ---> Action: {action}={action_text}, State: {self.state}, Goal: {self.goal_position}")

        # Calculate reward
        spotted_by_towers = sum(np.array_equal(self.state, zone) for zone in self.danger_zones)
        if np.array_equal(self.state, self.goal_position):
            reward = 1.0
            terminated = True  # Natural terminal state - Goal reached
            truncated = False  # Not a timeout
            logger.info(f"✅ Goal reached in {self.step_counter} steps!")
        elif self.step_counter >= self.max_steps:  # ✅ End if max steps reached
            reward = -0.5  # Mild penalty for running out of time
            terminated = False  # Not a natural terminal state
            truncated = True  # Indicates timeout
            logger.info(f"❌ Max steps ({self.max_steps}) reached. Ending episode.")
        elif any(np.array_equal(self.state, zone) for zone in self.watch_towers):
            reward = -1.0
            terminated = True
            truncated = False
            logger.info(f"❌ Soldier caught by watch towers in {self.step_counter} steps!")
        elif spotted_by_towers >= 2:
            reward = -1.0
            terminated = True
            truncated = False
            logger.info(f"❌ Soldier caught by watch towers in {self.step_counter} steps [2 towers]!")
        elif spotted_by_towers == 1:
            reward = -0.15
            terminated = False
            truncated = False
            # print(f"🚨 Soldier might be spotted by watch tower in {self.step_counter} steps!")
        else:
            reward = -0.01  # Small penalty for each step
            terminated = False  # Not a natural terminal state
            truncated = False  # Not a timeout

        info = {}
        return self.state, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        # Reset the state of the environment to an initial state
        super().reset(seed=seed)  # Initialize the random number generator with the seed

        # Reset step counter
        self.step_counter = 0

        # Randomly initialize the agent's position, avoiding the goal position
        while True:
            state_row_idx = np.random.randint(0, 10)
            state_col_idx = np.random.randint(0, 3)
            self.state = np.array([state_row_idx, state_col_idx], dtype=np.int32)
            if not np.array_equal(self.state, self.goal_position) \
                and not any(np.array_equal(self.state, zone) for zone in self.danger_zones):
                break
        print("----------------------------")
        print("INITIAL STATE")
        self.render()
        print("----------------------------")

        info = {}
        return self.state, info

    def render(self, mode="human"):
        grid = [["-"] * 10 for _ in range(10)]
        for danger_zone in self.danger_zones:
            grid[danger_zone[0]][danger_zone[1]] = "D" # Danger zone
        for tower in self.watch_towers:
            grid[tower[0]][tower[1]] = "T" # Watch Tower
        row, col = self.state
        grid[row][col] = "S"  # Soldier's position
        gr, gc = self.goal_position
        grid[gr][gc] = "G"  # Goal position
        for r in grid:
            print(" ".join(r))
        print()

    def close(self):
        # Cleanup any resources used by the environment (optional)
        pass
