import gymnasium as gym
import random
import numpy as np
import time
from collections import deque
import pickle
from collections import defaultdict

# Hyperparameters
EPISODES = 30000
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.99
EPSILON = 1.0
EPSILON_DECAY = 0.999
MIN_EPSILON = 0.01

def default_Q_value():
    """Default Q-value for new state-action pairs."""
    return 0

if __name__ == "__main__":
    env_name = "CliffWalking-v0"
    env = gym.envs.make(env_name)
    env.reset(seed=1)

    # Initialize Q-table with default value of 0
    Q_table = defaultdict(default_Q_value)
    episode_reward_record = deque(maxlen=100)

    for i in range(EPISODES):
        episode_reward = 0
        done = False
        obs = env.reset()[0]

        ##########################################################
        # YOU DO NOT NEED TO CHANGE ANYTHING ABOVE THIS LINE
        # Q-Learning Implementation
        while not done:
            # ε-greedy policy for action selection
            if random.uniform(0, 1) < EPSILON:
                action = env.action_space.sample()  # Explore
            else:
                action = max(range(env.action_space.n), key=lambda a: Q_table[(obs, a)])  # Exploit

            # Take action and observe the result
            next_obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward  # Update episode reward

            # Update the Q-value using the given update rule
            if not terminated and not truncated:
                best_next_action = max(Q_table[(next_obs, a)] for a in range(env.action_space.n))
                Q_table[(obs, action)] += LEARNING_RATE * (reward + DISCOUNT_FACTOR * best_next_action - Q_table[(obs, action)])
            else:
                Q_table[(obs, action)] += LEARNING_RATE * (reward - Q_table[(obs, action)])

            # Move to the next state
            obs = next_obs
            done = terminated or truncated

        # Decay epsilon after each episode
        EPSILON = max(EPSILON * EPSILON_DECAY, MIN_EPSILON)

        # END of Q-Learning
        ##########################################################

        # Record the reward for this episode
        episode_reward_record.append(episode_reward)

        if i % 100 == 0 and i > 0:
            print(f"LAST 100 EPISODE AVERAGE REWARD: {sum(list(episode_reward_record)) / 100}")
            print(f"EPSILON: {EPSILON}")

    #### DO NOT MODIFY ######
    model_file = open(f'Q_TABLE_QLearning.pkl', 'wb')
    pickle.dump([Q_table, EPSILON], model_file)
    model_file.close()
    #########################