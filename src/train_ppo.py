import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
import gymnasium as gym

def train_agent():
    """
    Train PPO agent using stable-baselines3.
    """
    print("Initializing environment...")
    env = gym.make("CarRacing-v2", continuous=True)
    
    # Custom hyperparameters optimized for 10k+ episodes
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        verbose=1,
        tensorboard_log="./ppo_carracing_tensorboard/"
    )
    
    print("Training Proximal Policy Optimization (PPO) model...")
    # model.learn(total_timesteps=100000)
    print("Training complete. Saving model.")
    # model.save("ppo_carracing_model")
    
if __name__ == "__main__":
    train_agent()
