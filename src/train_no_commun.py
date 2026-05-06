#!/usr/bin/env python3
"""
Training script for no-communication mode (only UE agents, no BS agent)
"""

import os
import sys
import torch
import numpy as np
import random
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from accelerate import Accelerator

# Add the src directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from env_core import UplinkEnvironment
from agent import Agent
from config import Config

def count_action_characters(action_text):
    """Count character occurrences in action text"""
    char_count = {}
    for char in action_text:
        if char in ['0', '1', ',']:
            char_count[char] = char_count.get(char, 0) + 1
    return char_count

def evaluate_agent(ue_agent, args, ue_counts, writer, episode):
    """Evaluate UE agent performance"""
    print(f"\n=== Evaluation at Episode {episode} ===")
    
    eval_env = UplinkEnvironment(
        min_ues=args.min_ues,
        max_ues=args.max_ues,
        M=args.m,
        T_steps=args.t_steps,
        TTI=args.tti,
        buffer_size=10e9,
        L_sdu=args.l_sdu,
        p_a=args.p_a,
        tbl_error_rate=args.tbl_error_rate,
        cbl_error_rate=args.cbl_error_rate,
        scheduling=args.scheduling_method,
        language=True
    )
    
    total_metrics = {'throughput': 0, 'fairness': 0, 'collisions': 0,'throughput2': 0,}
    num_eval_episodes = 3
    
    for eval_ep in range(num_eval_episodes):
        cur_state_text, _ = eval_env.reset(no_commun_mode=True)
        done = False
        ep_throughput, ep_fairness, ep_collisions = 0, 0, 0
        
        while not done:
            step_info = eval_env.step(None, None, ue_agent, no_commun_mode=True)
            
            # Accumulate metrics
            step_stats = step_info['statistics']
            ep_throughput += step_stats['avg_goodputs']
            ep_collisions += step_stats['collision_rate']
            
            done = step_info['done']
        s1 = np.sum([np.sum(bitlist) for bitlist in eval_env.bs.Recv.values()])
        # Average over episode steps
        total_metrics['throughput'] += ep_throughput / eval_env.T
        total_metrics['throughput2'] += (s1 / eval_env.T / eval_env.TTI / 1e6)
        total_metrics['fairness'] += step_info['statistics']['sum_fairness_index']
        total_metrics['collisions'] += ep_collisions / eval_env.T
    
    # Average over evaluation episodes
    for key in total_metrics:
        total_metrics[key] /= num_eval_episodes
        writer.add_scalar(f"eval/{key}", total_metrics[key], episode)
    
    print(f"Eval Results - Throughput: {total_metrics['throughput']:.3f}, "
          f"Throughput2: {total_metrics['throughput2']:.3f}, "
          f"Fairness: {total_metrics['fairness']:.3f}, "
          f"Collisions: {total_metrics['collisions']:.3f}")

def train(args):
    accelerator = Accelerator()
  
    log_dir = os.path.join(args.log_dir, f"U{args.min_ues}-{args.max_ues}-M{args.m}-{args.exp_name}")
    os.makedirs(log_dir, exist_ok=True)

    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=log_dir)

    env = UplinkEnvironment(
        min_ues=args.min_ues,
        max_ues=args.max_ues,
        M=args.m,
        T_steps=args.t_steps,
        TTI=args.tti,
        buffer_size=10e9,
        L_sdu=args.l_sdu,   
        p_a=args.p_a,
        tbl_error_rate=args.tbl_error_rate,
        cbl_error_rate=args.cbl_error_rate,
        scheduling=args.scheduling_method,
        language=True
    )

    # Initialize only UE agent (no BS agent needed)
    ue_agent = Agent(args, name="UE", accelerator=accelerator)

    if args.load_ue_path:
        print(f"Loading UE model from {args.load_ue_path}...")
        ue_agent.load_model(args.load_ue_path)
    else:
        print("Initializing new UE model with LoRA adapters...")
        ue_agent.init_lora_adapters()

    # Define evaluation parameters
    EVAL_INTERVAL = args.eval_interval  
    EVAL_UE_COUNTS = [args.max_ues]

    total_step_counts = 0

    # Training loop
    for episode in tqdm(range(args.num_episodes), desc="Training Episodes (No Communication)"):
        # Set episode count for UE agent
        ue_agent.episode_count = episode
        
        cur_state_text, _ = env.reset(no_commun_mode=True)
        done = False        
        episode_reward = {'ue': 0}

        # Per-episode metric accumulators
        ep_collirate, ep_fairness, ep_throughput = 0, 0, 0
        
        while not done: 
            # Only UE agent action selection (no BS agent)
            step_info = env.step(None, None, ue_agent, no_commun_mode=True)
            
            if accelerator.is_main_process:
                step_global_count = episode * env.T + env.episode_step
                
                # Record environment statistics
                step_stats = step_info['statistics']
                writer.add_scalar("step_env/avg_goodputs", step_stats['avg_goodputs'], step_global_count)
                writer.add_scalar("step_env/fairness_index", step_stats['fairness_index'], step_global_count)
                writer.add_scalar("step_env/sum_fairness_index", step_stats['sum_fairness_index'], step_global_count)
                writer.add_scalar("step_env/collisions", step_stats['collision_rate'], step_global_count)
                
                # Record UE rewards if available
                if 'ue_rewards' in step_info and step_info['ue_rewards']:
                    avg_ue_reward = np.mean(step_info['ue_rewards'])
                    writer.add_scalar("step_rewards/avg_ue_reward", avg_ue_reward, step_global_count)

            # Accumulate episode metrics
            ep_throughput += step_stats['avg_goodputs']
            ep_collirate += step_stats['collision_rate']
            done = step_info['done']
            
            ue_agent.store_experience_multiple(
                    states=step_info['cur_ue_obs'],
                    action_texts=step_info['ue_act_info']['action_text'],
                    action_sequences=step_info['ue_act_info']['action_sequence'],
                    log_probs=step_info['ue_act_info']['log_prob'],
                    rewards=step_info['ue_rewards'],
                    next_states=step_info['ue_obs'],
                    dones=done
                )
            ep_total_rbg_u = step_stats['total_rbg_u'] if done else None
            # Update current state
            total_step_counts += 1

        # Episode metrics
        ep_throughput /= (env.T-1)
        ep_fairness = step_info['statistics']['sum_fairness_index']
        ep_collirate /= (env.T-1)

        if accelerator.is_main_process:
            writer.add_scalar("episode/throughput", ep_throughput, episode)
            writer.add_scalar("episode/fairness", ep_fairness, episode)
            writer.add_scalar("episode/collision_rate", ep_collirate, episode)
            if ep_total_rbg_u is not None:
                for ue_id in range(env.U):
                    writer.add_scalar(f"episode/total_rbg_u/UE_{ue_id}", ep_total_rbg_u[ue_id], episode)
                writer.add_scalar("episode/sum_allocated_rbs", sum(ep_total_rbg_u), episode) #已经剔除了碰撞的RBs

        # Training updates
        if ue_agent.should_update(update_frequency=1, min_episodes_for_update=12):
            print(f"Episode {episode}: Updating UE agent...")
            ue_agent.train_ppo_from_buffer()
        if accelerator.is_main_process: #record learning rates
            writer.add_scalar("learning_rate/ue_actor_lr", ue_agent.actor_optimizer.param_groups[0]['lr'], episode)
            writer.add_scalar("learning_rate/ue_critic_lr", ue_agent.value_optimizer.param_groups[0]['lr'], episode)


        # Evaluation
        if accelerator.is_main_process and episode % EVAL_INTERVAL == 0 and episode > 0:
            evaluate_agent(ue_agent, args, EVAL_UE_COUNTS, writer, episode)

        # Save models
        if episode % args.save_interval == 0 and episode > 0:
            save_path = os.path.join(args.save_model_path, args.exp_name, f"ep_{episode}")
            ue_agent.save_model(save_path)
            print(f"Saved UE model at episode {episode}")

    # Final save
    if accelerator.is_main_process:
        final_save_path = os.path.join(log_dir, "final_ue_model")
        ue_agent.save_model(final_save_path)
        writer.close()
        print(f"Training completed. Final model saved to {final_save_path}")

if __name__ == "__main__":
    # Set random seeds for reproducibility
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    config = Config()
    args = config.parse_args()

    train(args)