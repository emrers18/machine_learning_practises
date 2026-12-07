import gymnasium as gym
import matplotlib.pyplot as plt 
import numpy as np 
from tqdm import tqdm

""""
environment = gym.make("FrozenLake-v1", is_slippery=False, render_mode="ansi") 
#is_slippery=false olması deterministik olmasıdır, kayganlık yok direkt stateler arası geçiş yapar.
environment.reset()

nb_states = environment.observation_space.n
nb_actions = environment.action_space.n
qtable = np.zeros((nb_states, nb_actions))

print("Q-Table:")
print(qtable)

action = environment.action_space.sample()

#sol:0 asagi:1 sag:2 yukari:3

#S1 -> (Action 1) -> S2
new_state, reward, done, info, _ = environment.step(action)
"""

environment = gym.make("FrozenLake-v1", is_slippery=False, render_mode="ansi") 
environment.reset()

nb_states = environment.observation_space.n
nb_actions = environment.action_space.n
qtable = np.zeros((nb_states, nb_actions))

print("Q-Table:")
print(qtable)

episodes = 1000 # episode
alpha = 0.5 # learning rate
gamma = 0.9 # discount rate

outcomes = []

#training
for _ in tqdm(range(episodes)):
    state, _ = environment.reset() # state ilk durum
    done = False #ajanın basari durumu
    outcomes.append("Failure")

    # ajan basarili olana kadar state icerisinde hareket et (action sec ve uygula)
    while not done:
        #action
        if np.max(qtable[state]) > 0:
            action = np.argmax(qtable[state])
        else:
            action = environment.action_space.sample()
        
        new_state, reward, done, info, _ = environment.step(action)

        #update q-table
        qtable[state, action] = qtable[state, action] + alpha * (reward + gamma * np.max(qtable[new_state]) - qtable[state, action])

        state = new_state

        if reward:
            outcomes[-1] = "Success"

print("Q-Table After Training: ")
print(qtable)

plt.figure(figsize=(12, 5))
plt.bar(range(episodes), [1 if o == "Success" else 0 for o in outcomes], width=1.0)
plt.xlabel("Episode")
plt.ylabel("Success (1) / Failure (0)")
plt.show()

#test
episodes = 100
nb_success = 0

for _ in tqdm(range(episodes)):
    state, _ = environment.reset()
    done = False 

    while not done:
        if np.max(qtable[state]) > 0:
            action = np.argmax(qtable[state])
        else:
            action = environment.action_space.sample()
        
        new_state, reward, done, info, _ =environment.step(action)
        state = new_state
        nb_success += reward

print("Success Rate: ", 100*nb_success/episodes)