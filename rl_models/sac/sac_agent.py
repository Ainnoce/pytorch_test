import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.distributions.normal import Normal

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class ReplayMemory:
    def __init__(self, capacity, state_dim, action_dim):
        self.memo_size = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.state_memo = np.zeros((capacity, state_dim))
        self.next_state_memo = np.zeros((capacity, state_dim))
        self.action_memo = np.zeros((capacity, action_dim))
        self.reward_memo = np.zeros((capacity))
        self.done_memo = np.zeros((capacity))
        self.memo_counter = 0

    def add_memory(self, state, action, reward, next_state, done):
        index = self.memo_counter % self.memo_size
        self.state_memo[index] = state
        self.action_memo[index] = action
        self.reward_memo[index] = reward
        self.next_state_memo[index] = next_state
        self.done_memo[index] = done
        self.memo_counter += 1

    def sample(self, batch_size):
        current_size = min(self.memo_counter, self.memo_size)
        batch = np.random.choice(current_size, batch_size, replace=False)
        states = torch.FloatTensor(self.state_memo[batch]).to(device)
        actions = torch.FloatTensor(self.action_memo[batch]).to(device)
        rewards = torch.FloatTensor(self.reward_memo[batch]).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(self.next_state_memo[batch]).to(device)
        dones = torch.FloatTensor(self.done_memo[batch]).unsqueeze(1).to(device)
        return states, actions, rewards, next_states, dones


class Critic(nn.Module):
    def __init__(self, beta, state_dim, action_dim, fc1_dim=256, fc2_dim=256):
        super(Critic, self).__init__()
        self.beta = beta
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.fc1_dim = fc1_dim
        self.fc2_dim = fc2_dim

        self.fc1 = nn.Linear(state_dim + action_dim, fc1_dim)
        self.fc2 = nn.Linear(fc1_dim, fc2_dim)
        self.q = nn.Linear(fc2_dim, 1)

        self.optimizer = optim.Adam(self.parameters(), lr=beta)

    def forward(self, state, action):
        x = F.relu(self.fc1(torch.cat([state, action], dim=1)))
        x = F.relu(self.fc2(x))
        q = self.q(x)
        return q


class Value(nn.Module):
    def __init__(self, beta, state_dim, fc1_dim=256, fc2_dim=256):
        super(Value, self).__init__()
        self.beta = beta
        self.state_dim = state_dim
        self.fc1_dim = fc1_dim
        self.fc2_dim = fc2_dim

        self.fc1 = nn.Linear(state_dim, fc1_dim)
        self.fc2 = nn.Linear(fc1_dim, fc2_dim)
        self.v = nn.Linear(fc2_dim, 1)

        self.optimizer = optim.Adam(self.parameters(), lr=beta)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        v = self.v(x)
        return v


class Actor(nn.Module):
    def __init__(
        self, alpha, state_dim, action_dim, max_action, fc1_dim=256, fc2_dim=256
    ):
        super(Actor, self).__init__()
        self.alpha = alpha
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.fc1_dim = fc1_dim
        self.fc2_dim = fc2_dim

        self.fc1 = nn.Linear(state_dim, fc1_dim)
        self.fc2 = nn.Linear(fc1_dim, fc2_dim)
        self.mu = nn.Linear(fc2_dim, action_dim)
        self.sigma = nn.Linear(fc2_dim, action_dim)

        self.optimizer = optim.Adam(self.parameters(), lr=alpha)
        self.tiny_positive = 1e-6

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mu = torch.tanh(self.mu(x)) * self.max_action

        sigma = self.sigma(x)
        sigma = F.softplus(sigma) + self.tiny_positive
        sigma = torch.clamp(sigma, min=self.tiny_positive, max=1.0)
        return mu, sigma

    def sample_normal(self, state, reparameterize=True):
        mu, sigma = self.forward(state)
        probabilities = Normal(mu, sigma)
        if reparameterize:
            raw_actions = (
                probabilities.rsample()
            )  # a = mu + sigma * epsilon, epsilon ~ N(0, 1)
        else:
            raw_actions = probabilities.sample()

        tanh_actions = torch.tanh(raw_actions)
        scaled_action = tanh_actions * self.max_action

        # change-of-variables correction
        log_prob = probabilities.log_prob(raw_actions)  # log mu
        log_prob -= torch.log(1 - tanh_actions.pow(2) + self.tiny_positive)

        if log_prob.dim() == 1:
            log_prob = log_prob.unsqueeze(0)
        log_prob = log_prob.sum(1, keepdim=True)

        return scaled_action, log_prob


class SACAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        max_action,
        alpha,
        beta,
        gamma,
        tau,
        layer1_dim,
        layer2_dim,
        batch_size,
        memory_size=1000000,
    ):
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.batch_size = batch_size
        self.memory = ReplayMemory(memory_size, state_dim, action_dim)

        self.action_dim = action_dim
        self.actor = Actor(
            alpha=alpha,
            state_dim=state_dim,
            action_dim=action_dim,
            max_action=max_action,
            fc1_dim=layer1_dim,
            fc2_dim=layer2_dim,
        ).to(device)

        self.critic_1 = Critic(
            beta=beta,
            state_dim=state_dim,
            action_dim=action_dim,
            fc1_dim=layer1_dim,
            fc2_dim=layer2_dim,
        ).to(device)

        self.critic_2 = Critic(
            beta=beta,
            state_dim=state_dim,
            action_dim=action_dim,
            fc1_dim=layer1_dim,
            fc2_dim=layer2_dim,
        ).to(device)

        self.value = Value(
            beta=beta,
            state_dim=state_dim,
            fc1_dim=layer1_dim,
            fc2_dim=layer2_dim,
        ).to(device)

        self.target_value = Value(
            beta=beta,
            state_dim=state_dim,
            fc1_dim=layer1_dim,
            fc2_dim=layer2_dim,
        ).to(device)

    def get_action(self, state):
        state = torch.FloatTensor(state).to(device)
        action, _ = self.actor.sample_normal(state, reparameterize=False)
        return action.cpu().detach().numpy()

    def add_memory(self, state, action, reward, next_state, done):
        self.memory.add_memory(state, action, reward, next_state, done)

    def update(self):
        if self.memory.memo_counter < self.batch_size:
            return

        states, actions, reward, next_states, dones = self.memory.sample(
            self.batch_size
        )

        value = self.value(states).view(-1)

        with torch.no_grad():
            value_next = self.target_value(next_states).view(-1)
            value_next[dones] = 0.0

        # value network
        # sample actions from the current policy
        actions, log_probs = self.actor.sample_normal(states, reparameterize=False)
        log_probs = log_probs.view(-1)

        # compute min Q values for the sampled actions
        q1_new_policy = self.critic_1.forward(states, actions)
        q2_new_policy = self.critic_2.forward(states, actions)
        critic_value = torch.min(q1_new_policy, q2_new_policy).view(-1)

        # update value network
        value_target = critic_value - log_probs
        value_loss = 0.5 * F.mse_loss(value, value_target)
        self.value.optimizer.zero_grad()
        value_loss.backward()
        self.value.optimizer.step()

        # soft update target value network
        for target_param, param in zip(
            self.target_value.parameters(), self.value.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

        # actor network
        # need reparameterize to compute policy loss
        actions, log_probs = self.actor.sample_normal(states, reparameterize=True)
        log_probs = log_probs.view(-1)

        q1_new_policy = self.critic_1.forward(states, actions)
        q2_new_policy = self.critic_2.forward(states, actions)
        critic_value = torch.min(q1_new_policy, q2_new_policy).view(-1)

        actor_loss = log_probs - critic_value  # eq. 12
        actor_loss = actor_loss.mean()  # MC estimate of the expectation

        # update actor network
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        self.actor.optimizer.step()

        # critic network
        with torch.no_grad():
            q_hat = reward + self.gamma * value_next

        q1_old_policy = self.critic_1.forward(states, actions).view(-1)
        q2_old_policy = self.critic_2.forward(states, actions).view(-1)

        critic_1_loss = 0.5 * F.mse_loss(q1_old_policy, q_hat)
        critic_2_loss = 0.5 * F.mse_loss(q2_old_policy, q_hat)

        # update critic networks
        self.critic_1.optimizer.zero_grad()
        critic_1_loss.backward()
        self.critic_1.optimizer.step()

        self.critic_2.optimizer.zero_grad()
        critic_2_loss.backward()
        self.critic_2.optimizer.step()
