"""DQN network, replay buffer, and training."""

import math
import random
from collections import deque, namedtuple

import torch
from torch import nn

from .core import action_type, feature_names

class q_network(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_size, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, action_size))

    def forward(self, state):
        return self.layers(state)

class training_config:
    def __init__(self, episodes=3000, batch_size=32, replay_capacity=4000, gamma=0.95,
                 learning_rate=0.002, epsilon_start=0.9, epsilon_end=0.05,
                 target_update_interval=40, seed=7):
        self.episodes, self.seed = episodes, seed
        self.batch_size, self.replay_capacity = batch_size, replay_capacity
        self.gamma, self.learning_rate = gamma, learning_rate
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.target_update_interval = target_update_interval
        if min(episodes, batch_size, target_update_interval) < 1 or replay_capacity < batch_size:
            raise ValueError("invalid training or replay size")
        if not 0 <= gamma <= 1 or not 0 < learning_rate < math.inf:
            raise ValueError("invalid discount or learning rate")
        if not 0 <= epsilon_end <= epsilon_start <= 1:
            raise ValueError("invalid exploration range")

    def as_dict(self):
        return vars(self).copy()

transition_record = namedtuple("transition_record", "state action reward next_state next_mask done")

class replay_buffer(deque):
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        super().__init__(maxlen=capacity)

    def add(self, transition):
        self.append(transition)

    def sample(self, size, rng):
        if size < 1 or size > len(self):
            raise ValueError("sample size must be between 1 and the replay buffer length")
        return rng.sample(list(self), size)

class dqn_policy:
    def __init__(self, network=None):
        self.network = network or q_network(len(feature_names), len(action_type))

    def select_action(self, observation, available_actions, epsilon=0.0, rng=None):
        if not available_actions:
            raise ValueError("at least one available action is required")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")

        if epsilon > 0:
            rng = rng or random.Random()
            if rng.random() < epsilon:
                return rng.choice(available_actions)
        state = torch.tensor([observation.features], dtype=torch.float32)
        with torch.no_grad():
            values = self.network(state)[0]
        allowed = torch.tensor([a in available_actions for a in action_type])
        return action_type(values.masked_fill(~allowed, -math.inf).argmax().item())

def _optimize(online, target, optimizer, transitions, gamma):
    states = torch.tensor([item.state for item in transitions], dtype=torch.float32)
    actions = torch.tensor([item.action for item in transitions], dtype=torch.int64)
    rewards = torch.tensor([item.reward for item in transitions], dtype=torch.float32)
    next_states = torch.tensor([item.next_state for item in transitions], dtype=torch.float32)
    next_masks = torch.tensor([item.next_mask for item in transitions], dtype=torch.bool)
    dones = torch.tensor([item.done for item in transitions], dtype=torch.bool)
    if torch.any(~dones & ~next_masks.any(dim=1)):
        raise ValueError("a non-terminal transition needs an available next action")

    predictions = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_values = target(next_states)
        # mask unavailable actions before the max; terminal states never bootstrap.
        next_values = next_values.masked_fill(~next_masks, float("-inf"))
        next_values = next_values.max(dim=1).values
        next_values = torch.where(dones, torch.zeros_like(next_values), next_values)
        targets = rewards + gamma * next_values

    loss = nn.functional.smooth_l1_loss(predictions, targets)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), max_norm=5.0)
    optimizer.step()
    return float(loss.item())

def train_dqn(tasks, environment_factory, config=None):
    if not tasks:
        raise ValueError("training requires at least one task")
    config = config or training_config()

    previous_threads = torch.get_num_threads()
    try:
        # tiny cpu batches are faster on one thread; do not change the caller's settings.
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            return _train_dqn(tasks, environment_factory, config)
    finally:
        torch.set_num_threads(previous_threads)

def _train_dqn(tasks, environment_factory, config):
    rng = random.Random(config.seed)

    online = q_network(len(feature_names), len(action_type))
    target = q_network(len(feature_names), len(action_type))
    target.load_state_dict(online.state_dict())
    target.eval().requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=config.learning_rate)
    replay = replay_buffer(config.replay_capacity)
    policy = dqn_policy(online)

    for episode in range(config.episodes):
        env = environment_factory(rng.choice(tasks))
        state = env.observe()
        progress = episode / max(1, config.episodes - 1)
        epsilon = config.epsilon_start + progress * (config.epsilon_end - config.epsilon_start)

        while not env.done:
            action = policy.select_action(state, env.available_actions(), epsilon, rng)
            result = env.step(action)
            next_state = (0.0,) * len(feature_names) if result.done else result.observation.features
            allowed = env.available_actions()
            mask = tuple(a in allowed for a in action_type)
            replay.add(transition_record(state.features, int(action), result.reward,
                                         next_state, mask, result.done))
            if len(replay) >= config.batch_size:
                batch = replay.sample(config.batch_size, rng)
                _optimize(online, target, optimizer, batch, config.gamma)
            state = result.observation

        if (episode + 1) % config.target_update_interval == 0:
            target.load_state_dict(online.state_dict())
    return policy
