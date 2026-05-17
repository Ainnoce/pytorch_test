import gym
import numpy as np
import os
import time
import torch


from ppo_agent import PPOAgent

# get environment
scenario = "Pendulum-v1"
env = gym.make(id=scenario)

# path
current_path = os.path.dirname(os.path.realpath(__file__))
models_path = os.path.join(current_path, "models")
current_time = time.strftime("%Y%m%d_%H%M%S")


# hyperparameters
NUM_EPISODES = 3000
NUM_STEPS = 200
STATE_DIM = env.observation_space.shape[0]
ACTION_DIM = env.action_space.shape[0]
BATCH_SIZE = 25
UPDATE_INTERVAL = 50
GAMMA = 0.99
SAVE_REWARD_THRESHOLD = -100
ACTION_BOUND = [-2.0, 2.0]

# initialize agent
agent = PPOAgent(state_dim=STATE_DIM, action_dim=ACTION_DIM, action_bound=ACTION_BOUND)
reward_buffer = np.empty(shape=NUM_EPISODES)

for episode_i in range(NUM_EPISODES):
    state, _ = env.reset()
    episode_reward = 0
    best_reward = -200

    for step_i in range(NUM_STEPS):
        # step environment
        action, value = agent.get_action(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        agent.replay_buffer.push(state, action, reward, value, terminated)
        state = next_state

        if (step_i + 1) % UPDATE_INTERVAL == 0 or step_i == NUM_STEPS - 1:
            agent.update(BATCH_SIZE, GAMMA)

    # save episode policy
    if episode_reward >= SAVE_REWARD_THRESHOLD and episode_reward > best_reward:
        best_reward = episode_reward
        model_file_name = f"ppo_{current_time}_reward_{best_reward:.2f}.pth"
        model_file_path = os.path.join(models_path, model_file_name)
        torch.save(agent.actor.state_dict(), model_file_path)

    reward_buffer[episode_i] = episode_reward
    print(f"Episode: {episode_i}, Reward: {episode_reward:.2f}")


env.close()
