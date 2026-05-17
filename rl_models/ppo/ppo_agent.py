import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class PPOAgent:
    def __init__(
        self, state_dim, action_dim, action_bound, batch_size=64, hidden_dim=64
    ):
        self.LR_ACTOR = 1e-4
        self.LR_CRITIC = 1e-3
        self.GAMMA = 0.99
        self.LAMBDA = 0.95
        self.NUM_EPOCH = 10
        self.EPSILON_CLIP = 0.2

        self.actor = Actor(state_dim, action_dim, action_bound, hidden_dim).to(device)
        self.old_actor = Actor(state_dim, action_dim, action_bound, hidden_dim).to(
            device
        )
        self.critic = Critic(state_dim, hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.LR_ACTOR
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.LR_CRITIC
        )
        self.replay_buffer = ReplayMemory(batch_size)

    def get_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        action = self.old_actor.get_action(state)
        value = self.critic(state)
        return action.detach().cpu().numpy()[0], value.detach().cpu().item()

    def update(self):
        self.old_actor.load_state_dict(self.actor.state_dict())

        for epoch_i in range(self.NUM_EPOCH):
            # m_states: [T, state_dim]
            # m_actions: [T, action_dim] or [T]
            # m_rewards/m_values/m_dones: [T]
            # batches: list of [current_batch_size] index arrays
            m_states, m_actions, m_rewards, m_values, m_dones, batches = (
                self.replay_buffer.sample()
            )
            T = len(m_rewards)
            advantages = np.zeros(T, dtype=np.float32)

            # calculate GAE advantage
            for t in range(T):
                discount = 1
                advantage_t = 0
                for k in range(t, T - 1):
                    advantage_t += discount * (
                        m_rewards[k]
                        + self.GAMMA * m_values[k + 1] * (1 - m_dones[k])
                        - m_values[k]
                    )
                    discount *= self.GAMMA * self.LAMBDA
                advantages[t] = advantage_t

            # get tensors
            with torch.no_grad():
                # [T, 1], where T = len(m_rewards)
                m_advantages_tensor = (
                    torch.FloatTensor(advantages).unsqueeze(1).to(device)
                )
                m_values_tensor = torch.FloatTensor(m_values).unsqueeze(1).to(device)

            m_states_tensor = torch.FloatTensor(m_states).to(device)
            m_actions_tensor = torch.FloatTensor(np.vstack(m_actions)).to(device)

            # update actor and critic
            for batch_i in range(len(batches)):
                # batch_indices: [B]
                # batch_states: [B, state_dim]
                # batch_actions: [B, action_dim]
                # batch_advantages: [B, 1]
                # batch_values: [B, 1]
                # old_mu/old_sigma, mu/sigma: [B, action_dim]
                # batch_old_log_probs, batch_log_probs, ratio, surr1, surr2: [B, 1]
                # batch_q, batch_old_values: [B, 1]
                # B = current batch size = len(batches[batch_i])
                batch_indices = torch.as_tensor(
                    batches[batch_i], dtype=torch.long, device=device
                )
                batch_states = m_states_tensor[batch_indices]
                batch_actions = m_actions_tensor[batch_indices]
                batch_advantages = m_advantages_tensor[batch_indices]
                batch_values = m_values_tensor[batch_indices]

                # actor loss
                with torch.no_grad():
                    old_mu, old_sigma = self.old_actor(batch_states)
                    old_pi = Normal(old_mu, old_sigma)
                    batch_old_log_probs = old_pi.log_prob(batch_actions).sum(
                        dim=1, keepdim=True
                    )

                mu, sigma = self.actor(batch_states)
                pi = Normal(mu, sigma)
                batch_log_probs = pi.log_prob(batch_actions).sum(dim=1, keepdim=True)

                ratio = torch.exp(batch_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = (
                    torch.clamp(ratio, 1 - self.EPSILON_CLIP, 1 + self.EPSILON_CLIP)
                    * batch_advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean()

                # critic_loss
                batch_q = batch_advantages + batch_values
                batch_old_values = self.critic(batch_states)
                critic_loss = nn.MSELoss()(batch_old_values, batch_q)

                # backward
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()
        self.replay_buffer.clear()

    def save_policy(self, file_path):
        torch.save(self.actor.state_dict(), file_path)


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, action_bound=[-2, 2], hidden_dim=256):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, action_dim)
        self.fc_std = nn.Linear(hidden_dim, action_dim)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.softplus = nn.Softplus()
        self.action_bound = action_bound

    def forward(self, state):
        x = self.relu(self.fc1(state))
        x = self.relu(self.fc2(x))
        mean = (
            self.tanh(self.fc_mean(x)) * self.action_bound[1]
        )  # scale to action bound
        std = self.softplus(self.fc_std(x)) + 1e-5  # ensure std is positive
        return mean, std

    def get_action(self, state):
        with torch.no_grad():
            mu, sigma = self.forward(state)
            normal_dist = Normal(mu, sigma)
            action = normal_dist.sample().clip(
                self.action_bound[0], self.action_bound[1]
            )
        return action.cpu().numpy()


class Critic(nn.Module):
    def __init__(self, state_dim, hidden_dim=64):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        value = torch.relu(self.fc1(state))
        value = torch.relu(self.fc2(value))
        value = self.fc3(value)
        return value


class ReplayMemory:
    def __init__(self, batch_size):
        self.state_cap = []
        self.action_cap = []
        self.reward_cap = []
        self.value_cap = []
        self.done_cap = []
        self.batch_size = batch_size

    def push(self, state, action, reward, value, done):
        self.state_cap.append(state)
        self.action_cap.append(action)
        self.reward_cap.append(reward)
        self.value_cap.append(value)
        self.done_cap.append(done)

    def clear(self):
        self.state_cap.clear()
        self.action_cap.clear()
        self.reward_cap.clear()
        self.value_cap.clear()
        self.done_cap.clear()

    def sample(self):
        num_samples = len(self.state_cap)
        batch_start_points = np.arange(0, num_samples, self.batch_size)
        memory_indexes = np.arange(num_samples)
        np.random.shuffle(memory_indexes)
        batches = [
            [memory_indexes[i : i + self.batch_size] for i in batch_start_points]
        ][0]
        return (
            self.state_cap,  # [num_samples, state_dim]
            self.action_cap,  # [num_samples, action_dim] or [num_samples, 1]
            self.reward_cap,  # [num_samples]
            self.value_cap,  # [num_samples]
            self.done_cap,  # [num_samples]
            batches,
        )
