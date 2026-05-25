import gym
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.ndimage import gaussian_filter1d
import time
import torch

from sac_agent import SACAgent


scenario = "Pendulum-v1"
env = gym.make(id=scenario)

STATE_DIM = env.observation_space.shape[0]
ACTION_DIM = env.action_space.shape[0]
MEMORY_SIZE = 1000000

agent = SACAgent(
    state_dim=STATE_DIM,
    action_dim=ACTION_DIM,
    memory_size=MEMORY_SIZE,
    alpha=3e-4,
    beta=3e-4,
    gamma=0.99,
    tau=0.005,
    batch_size=64,
    layer1_dim=64,
    layer2_dim=256,
    max_action=env.action_space.high[0],
)

NUM_EPISODES = 100
NUM_STEP = 200
PLOT_REWARD = True

current_path = os.path.dirname(os.path.realpath(__file__))
model = os.path.join(current_path, "models")
if not os.path.exists(model):
    os.makedirs(model)
timestamp = time.strftime("%Y%m%d_%H%M%S")


REWARD_BUFFER = []
best_reward = env.reward_range[0]
for episode_i in range(NUM_EPISODES):
    state, _ = env.reset()
    episode_reward = 0

    for step_i in range(NUM_STEP):
        action = agent.get_action(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        state = next_state
        agent.update()
        if terminated:
            break

        REWARD_BUFFER.append(episode_reward)
        avg_reward = np.mean(REWARD_BUFFER)

    # save model
    if avg_reward >= best_reward:
        best_reward = avg_reward
        model_file_name = f"sac_{timestamp}_reward_{avg_reward:.2f}.pth"
        model_file_path = os.path.join(model, model_file_name)
        torch.save(agent.actor.state_dict(), model_file_path)

    print(
        f"Episode: {episode_i}, Reward: {episode_reward:.2f}, Avg Reward: {avg_reward:.2f}"
    )

env.close()

if PLOT_REWARD:
    plt.plot(
        np.arange(len(REWARD_BUFFER)),
        REWARD_BUFFER,
        color="purple",
        alpha=0.5,
        label="Reward",
    )
    plt.plot(
        np.arange(len(REWARD_BUFFER)),
        gaussian_filter1d(REWARD_BUFFER, sigma=5),
        color="red",
        line_width=2,
        label="Smoothed Reward",
    )
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Reward")
    plt.legend()
    plt.show()
