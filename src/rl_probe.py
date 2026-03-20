import random
import numpy as np

ACTIONS = ["run_static", "run_sandbox", "run_network_probe",
           "run_fs_probe", "run_process_probe"]

def discretise_state(static_score: float, network_seen: bool,
                     canary_hit: bool) -> tuple:
    score_bin = 0 if static_score < 4 else (1 if static_score < 8 else 2)
    return (score_bin, int(network_seen), int(canary_hit))

def epsilon_greedy(Q: dict, state: tuple, epsilon: float) -> int:
    if random.random() < epsilon or state not in Q:
        return random.randint(0, len(ACTIONS) - 1)
    return int(np.argmax(Q[state]))

def q_update(Q: dict, state: tuple, action: int, reward: float,
             next_state: tuple, alpha: float = 0.1, gamma: float = 0.9):
    if state not in Q:
        Q[state] = [0.0] * len(ACTIONS)
    if next_state not in Q:
        Q[next_state] = [0.0] * len(ACTIONS)
    best_next = max(Q[next_state])
    Q[state][action] += alpha * (reward + gamma * best_next - Q[state][action])

def train_rl_agent(episodes: int = 200, epsilon: float = 0.3) -> dict:
    """
    Simulated training — reward +10 for confident classification,
    -1 per probe fired (time cost).
    """
    Q = {}
    for ep in range(episodes):
        # Simulate a random starting state
        static_score = random.uniform(0, 20)
        network_seen = random.random() > 0.7
        canary_hit   = random.random() > 0.9
        state        = discretise_state(static_score, network_seen, canary_hit)
        total_reward = 0

        for step in range(len(ACTIONS)):
            action  = epsilon_greedy(Q, state, epsilon)
            # Simulate outcome: higher-index probes reveal more on risky states
            revealed = (action >= 2 and static_score > 8) or canary_hit
            reward   = 10.0 if revealed else -1.0
            # Transition: more probes shift state toward certainty
            network_seen = network_seen or (action == 2 and static_score > 4)
            next_state   = discretise_state(static_score, network_seen, canary_hit)
            q_update(Q, state, action, reward, next_state)
            state        = next_state
            total_reward += reward
            if revealed:
                break  # confident classification reached

        epsilon = max(0.05, epsilon * 0.995)  # decay

    return Q

def select_probe(Q: dict, static_score: float,
                 network_seen: bool, canary_hit: bool) -> str:
    state  = discretise_state(static_score, network_seen, canary_hit)
    action = epsilon_greedy(Q, state, epsilon=0.0)  # greedy at inference
    return ACTIONS[action]