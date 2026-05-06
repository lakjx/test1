"""
测试Non-LLM Baseline (随机初始化的Transformer) 在资源分配环境上的表现
目的: 验证是"LLM+自然语言"还是"Transformer架构本身"带来泛化能力
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import argparse
from typing import List, Dict, Tuple
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import re

# 添加src目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from model import NonLLMPolicyModule, NonLLMValueModule
from env_core import UplinkEnvironment

os.environ["CUDA_VISIBLE_DEVICES"] = "7"

parser = argparse.ArgumentParser()
parser.add_argument('--alpha_throughput', type=float, default=1.0, help='吞吐率权重 (0-1)')
parser.add_argument('--alpha_fairness', type=float, default=0.0, help='公平性权重 (0-1)')
parser.add_argument('--exp_name', type=str, default='debug', help='实验名称')
parser.add_argument('--eval_interval', type=int, default=50, help='评估间隔')
parser.add_argument('--save_interval', type=int, default=1000, help='模型保存间隔')
parser.add_argument('--train_episodes', type=int, default=2000, help='训练总episode数')
parser.add_argument('--min_ues', type=int, default=5, help='最小UE数量（动态环境）')
parser.add_argument('--max_ues', type=int, default=5, help='最大UE数量（动态环境）')
parser.add_argument('--num_rbs', type=int, default=5, help='RB数量')
parser.add_argument('--d_model', type=int, default=256, help='Transformer隐藏层维度')
parser.add_argument('--num_layers', type=int, default=6, help='Transformer层数')
args = parser.parse_args()


def extract_features_from_env(env) -> Tuple[np.ndarray, np.ndarray]:
    """
    Args:
        env: UplinkEnvironment对象
    
    Returns:
        ue_features: [num_ues, 5] (buffer, spec_eff, priority, allocated, exists)
        global_features: [2] (ue_count_norm, time_step_norm)
    """
    ue_features_list = []
    current_ue_count = len(env.ues)
    
    # 提取每个UE的特征
    for ue in env.ues:
        buffer_norm = max(ue.buffer / 256.0, 0.0)  # 确保非负
        
        # Spectral efficiency (已经在合理范围内，通常0.15-2.5)
        spec_eff_norm = ue.spec_eff / 2.0  # 归一化到约0-1范围
        
        # Priority 
        priority = ue.p_a
        
        # 累计分配的RB数量归一化
        allocated_norm = ue.ep_tot_rbgs / (env.M * env.T + 1e-6)
        
        # 存在标志
        exists = 1.0
        
        ue_features_list.append([buffer_norm, spec_eff_norm, priority, allocated_norm, exists])
    
    # 添加全局特征
    ue_count_norm = current_ue_count / (env.max_ues if hasattr(env, 'max_ues') else 20.0)
    time_step_norm = env.episode_step / (env.T + 1e-6)
    
    global_features = [ue_count_norm, time_step_norm]
    
    return np.array(ue_features_list, dtype=np.float32), np.array(global_features, dtype=np.float32)


def action_ids_to_text(action_ids: torch.Tensor, separator_id: int, bos_id: int) -> str:
    """
    将动作token ID序列转换为文本
    
    Args:
        action_ids: [seq_len] 的tensor，包含UE ID和分隔符
        separator_id: 分隔符的ID
    
    Returns:
        action_text: 例如 "0,1,2,0,1"
    """
    action_ids = action_ids.cpu().numpy()
    action_parts = []
    
    for token_id in action_ids:
        if token_id == bos_id:
            continue
        if token_id == separator_id:
            action_parts.append(',')
        else:
            # 假设token_id直接对应UE ID
            action_parts.append(str(int(token_id)))
    
    return ''.join(action_parts)


class NonLLMAgent:
    """Non-LLM Baseline Agent - 使用随机初始化的Transformer"""
    
    def __init__(self, num_rbs, max_ues, device='cuda'):
        self.device = device
        self.num_rbs = num_rbs
        self.max_ues = max_ues  # 最大UE数量
        
        # 特征维度
        self.ue_feature_dim = 5
        self.global_feature_dim = 2
        
        # 动作词汇表: UE IDs (0 to max_ues-1) + separator (max_ues) + BOS (max_ues+1)
        self.action_vocab_size = max_ues + 2
        self.separator_id = max_ues
        self.bos_id = max_ues + 1
        
        # Actor: NonLLM Transformer
        self.actor_model = NonLLMPolicyModule(
            ue_feature_dim=self.ue_feature_dim,
            global_feature_dim=self.global_feature_dim,
            action_vocab_size=self.action_vocab_size,
            d_model=args.d_model,
            nhead=8,
            num_layers=args.num_layers,
            dim_feedforward=args.d_model * 4,
            dropout=0.1,
            bos_token_id=self.bos_id
        ).to(device)
        
        # Value: NonLLM Value Network
        self.value_model = NonLLMValueModule(
            ue_feature_dim=self.ue_feature_dim,
            global_feature_dim=self.global_feature_dim,
            hidden_dims=[512, 512, 256]
        ).to(device)
        
        # PPO参数
        self.actor_lr = 1e-5
        self.value_lr = 3e-4
        self.clip_epsilon = 0.2
        self.entropy_coef = 0.01
        self.value_loss_coef = 0.5
        self.max_grad_norm = 0.5
        self.ppo_epochs = 3
        self.batch_size = 32
        self.gamma = 0.99
        self.lam = 0.95
        
        self.actor_optimizer = optim.Adam(self.actor_model.parameters(), lr=self.actor_lr)
        self.value_optimizer = optim.Adam(self.value_model.parameters(), lr=self.value_lr)
        
        # 学习率调度器
        self.max_training_steps = args.train_episodes
        self.actor_scheduler = CosineAnnealingLR(self.actor_optimizer, T_max=self.max_training_steps, eta_min=1e-5)
        self.value_scheduler = CosineAnnealingLR(self.value_optimizer, T_max=self.max_training_steps, eta_min=1e-5)
        
        self.episode_buffer = []
        
        print(f"NonLLM Agent initialized:")
        print(f"  UE Feature Dim: {self.ue_feature_dim}")
        print(f"  Global Feature Dim: {self.global_feature_dim}")
        print(f"  Action vocab size: {self.action_vocab_size}")
        print(f"  Model params: ~{sum(p.numel() for p in self.actor_model.parameters()) / 1e6:.1f}M")
    
    def select_action(self, env, is_eval=False):
        """选择动作"""
        # 提取结构化特征
        ue_features, global_features = extract_features_from_env(env)
        
        # 转换为tensor
        ue_tensor = torch.from_numpy(ue_features).unsqueeze(0).to(self.device)  # [1, N_ue, 5]
        global_tensor = torch.from_numpy(global_features).unsqueeze(0).to(self.device) # [1, 2]
        
        # 获取当前实际的UE数量
        current_ue_count = len(env.ues)
        
        # 生成动作序列
        max_new_tokens = self.num_rbs * 2 
        
        with torch.no_grad():
            generated_tokens, log_probs, entropies, token_log_probs = self.actor_model(
                ue_features=ue_tensor,
                global_features=global_tensor,
                temperature=0.7 if not is_eval else 0.5,
                compute_entropy=True,
                max_new_tokens=max_new_tokens,
                is_eval=is_eval
            )
        
        # 转换为动作文本
        action_ids = generated_tokens[0]  # [max_new_tokens]
        action_text = action_ids_to_text(action_ids, self.separator_id, self.bos_id)
        
        # 确保动作格式正确 (UE_ID,UE_ID,...)，限制在当前UE范围内
        action_text = self._fix_action_format(action_text, current_ue_count)
        
        return {
            'action_text': action_text,
            'action_ids': action_ids,
            'log_prob': log_probs[0],
            'entropy': entropies[0] if entropies is not None else torch.tensor(0.0),
            'ue_features': ue_features,       # 保存原始numpy
            'global_features': global_features # 保存原始numpy
        }
    
    def _fix_action_format(self, action_text: str, current_ue_count: int) -> str:
        """修正动作格式，确保是合法的UE ID序列"""
        action_text = re.sub(r'[^\d,]', '', action_text)
        parts = action_text.split(',')
        valid_parts = []
        
        for part in parts:
            if part.isdigit():
                ue_id = int(part)
                if ue_id < current_ue_count:
                    valid_parts.append(str(ue_id))
        
        if len(valid_parts) == 0:
            valid_parts = [str(np.random.randint(0, current_ue_count)) for _ in range(self.num_rbs)]
        
        while len(valid_parts) < self.num_rbs:
            valid_parts.append(str(np.random.randint(0, current_ue_count)))
        
        valid_parts = valid_parts[:self.num_rbs]
        return ','.join(valid_parts)
    
    def compute_value(self, ue_features_list, global_features_list):
        """计算状态价值"""
        # Grouping should have ensured same shape
        ue_tensor = torch.from_numpy(np.stack(ue_features_list)).to(self.device)
        global_tensor = torch.from_numpy(np.stack(global_features_list)).to(self.device)
        
        with torch.no_grad():
            values = self.value_model(ue_tensor, global_tensor).squeeze(-1)
        
        return values.cpu().numpy()
    
    def compute_log_probs_and_entropy(self, ue_features_list, global_features_list, action_ids_list):
        """计算动作的log概率和熵"""
        ue_tensor = torch.from_numpy(np.stack(ue_features_list)).to(self.device)
        global_tensor = torch.from_numpy(np.stack(global_features_list)).to(self.device)
        
        # Pad action sequences to same length
        max_len = max(len(aids) for aids in action_ids_list)
        padded_actions = []
        for aids in action_ids_list:
            if len(aids) < max_len:
                padding = torch.zeros(max_len - len(aids), dtype=torch.long, device=self.device)
                padded = torch.cat([aids.to(self.device), padding])
            else:
                padded = aids.to(self.device)
            padded_actions.append(padded)
        
        action_tensor = torch.stack(padded_actions)  # [batch, max_len]
        
        log_probs, entropies = self.actor_model.compute_log_probs_and_entropy(
            ue_tensor, global_tensor, action_tensor
        )
        
        return log_probs, entropies
    
    def store_experience(self, ue_features, global_features, action_text, action_ids, log_prob, reward, next_ue_features, next_global_features, done, current_ue_count):
        """存储经验"""
        exp = {
            'ue_features': ue_features,
            'global_features': global_features,
            'action_text': action_text,
            'action_ids': action_ids,
            'log_prob': log_prob.detach().cpu().item() if isinstance(log_prob, torch.Tensor) else log_prob,
            'reward': reward,
            'next_ue_features': next_ue_features,
            'next_global_features': next_global_features,
            'done': done,
            'current_ue_count': current_ue_count
        }
        self.episode_buffer.append(exp)
    
    def compute_advantages_and_returns(self, experiences):
        """计算优势函数和回报 (Gae)"""
        # Value Batch Inference by Group
        ue_count_groups = {}
        for i, exp in enumerate(experiences):
            ue_cnt = exp['current_ue_count']
            if ue_cnt not in ue_count_groups:
                ue_count_groups[ue_cnt] = []
            ue_count_groups[ue_cnt].append(i)
        
        values = np.zeros(len(experiences), dtype=np.float32)
        next_values = np.zeros(len(experiences), dtype=np.float32)
        
        for ue_cnt, indices in ue_count_groups.items():
            batch_ue_feats = [experiences[i]['ue_features'] for i in indices]
            batch_global_feats = [experiences[i]['global_features'] for i in indices]
            batch_next_ue_feats = [experiences[i]['next_ue_features'] for i in indices]
            batch_next_global_feats = [experiences[i]['next_global_features'] for i in indices]
            
            vs = self.compute_value(batch_ue_feats, batch_global_feats)
            next_vs = self.compute_value(batch_next_ue_feats, batch_next_global_feats)
            
            for j, original_idx in enumerate(indices):
                values[original_idx] = vs[j]
                next_values[original_idx] = next_vs[j]
        
        rewards = np.array([exp['reward'] for exp in experiences])
        dones = np.array([exp['done'] for exp in experiences])
        
        next_values = next_values * (1 - dones)
        
        advantages = np.zeros_like(rewards)
        gae = 0
        
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * next_values[t] - values[t]
            gae = delta + self.gamma * self.lam * gae * (1 - dones[t])
            advantages[t] = gae
        
        returns = advantages + values
        
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        for i, exp in enumerate(experiences):
            exp['advantage'] = advantages[i]
            exp['return'] = returns[i]
            exp['old_log_prob'] = exp['log_prob']
    
    def train_ppo(self):
        """PPO训练"""
        if len(self.episode_buffer) == 0:
            return None
        
        experiences = self.episode_buffer
        self.compute_advantages_and_returns(experiences)
        
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        
        for epoch in range(self.ppo_epochs):
            np.random.shuffle(experiences)
            
            for i in range(0, len(experiences), self.batch_size):
                batch = experiences[i:i + self.batch_size]
                
                policy_loss, entropy = self.update_policy_batch(batch)
                value_loss = self.update_value_batch(batch)
                
                total_policy_loss += policy_loss
                total_value_loss += value_loss
                total_entropy += entropy
                num_updates += 1
        
        self.episode_buffer = []
        
        return {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy': total_entropy / num_updates
        }
    
    def update_policy_batch(self, batch):
        """更新策略网络"""
        self.actor_model.train()
        
        ue_count_groups = {}
        for i, exp in enumerate(batch):
            ue_count = exp['current_ue_count']
            if ue_count not in ue_count_groups:
                ue_count_groups[ue_count] = []
            ue_count_groups[ue_count].append((i, exp))
        
        total_policy_loss = 0.0
        total_entropy = 0.0
        total_samples = 0
        
        for ue_count, group in ue_count_groups.items():
            indices, exps = zip(*group)
            
            ue_features = [exp['ue_features'] for exp in exps]
            global_features = [exp['global_features'] for exp in exps]
            action_ids_list = [exp['action_ids'] for exp in exps]
            
            old_log_probs = torch.tensor([exp['old_log_prob'] for exp in exps], device=self.device)
            advantages = torch.tensor([exp['advantage'] for exp in exps], dtype=torch.float32, device=self.device)
            
            # Pack batch lists
            cur_log_probs, entropies = self.compute_log_probs_and_entropy(ue_features, global_features, action_ids_list)
            
            ratio = torch.exp(cur_log_probs - old_log_probs)
            ratio = torch.clamp(ratio, 0.1, 10.0)
            
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
            
            group_policy_loss = -torch.min(surr1, surr2).sum()
            group_entropy = entropies.sum()
            
            total_policy_loss += group_policy_loss
            total_entropy += group_entropy
            total_samples += len(exps)
        
        policy_loss = total_policy_loss / total_samples
        entropy_loss = -total_entropy / total_samples * self.entropy_coef
        total_loss = policy_loss + entropy_loss
        
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            return 0.0, 0.0
        
        self.actor_optimizer.zero_grad()
        total_loss.backward()
        
        grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_model.parameters(), self.max_grad_norm)
        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
            return 0.0, 0.0
        
        self.actor_optimizer.step()
        
        return policy_loss.item(), total_entropy.item() / total_samples
    
    def update_value_batch(self, batch):
        """更新价值网络"""
        self.value_model.train()
        
        ue_count_groups = {}
        for i, exp in enumerate(batch):
            ue_count = exp['current_ue_count']
            if ue_count not in ue_count_groups:
                ue_count_groups[ue_count] = []
            ue_count_groups[ue_count].append(exp)
            
        total_loss = 0
        total_samples = 0
        
        for ue_count, exps in ue_count_groups.items():
            ue_features = [exp['ue_features'] for exp in exps]
            global_features = [exp['global_features'] for exp in exps]
            returns = torch.tensor([exp['return'] for exp in exps], dtype=torch.float32, device=self.device)
            
            ue_tensor = torch.from_numpy(np.stack(ue_features)).to(self.device)
            global_tensor = torch.from_numpy(np.stack(global_features)).to(self.device)
            
            predicted_values = self.value_model(ue_tensor, global_tensor).squeeze(-1)
            
            loss = nn.MSELoss(reduction='sum')(predicted_values, returns)
            total_loss += loss
            total_samples += len(exps)
        
        avg_loss = total_loss / total_samples
        value_loss = avg_loss * self.value_loss_coef
        
        if torch.isnan(value_loss) or torch.isinf(value_loss):
            return 0.0
        
        self.value_optimizer.zero_grad()
        value_loss.backward()
        
        grad_norm = torch.nn.utils.clip_grad_norm_(self.value_model.parameters(), self.max_grad_norm)
        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
            return 0.0
        
        self.value_optimizer.step()
        
        return value_loss.item()
    
    def update_lr(self):
        return 
        self.actor_scheduler.step()
        self.value_scheduler.step()
    
    def get_lr(self):
        return {
            'actor_lr': self.actor_optimizer.param_groups[0]['lr'],
            'value_lr': self.value_optimizer.param_groups[0]['lr']
        }
    
    def save_model(self, save_path):
        os.makedirs(save_path, exist_ok=True)
        torch.save({
            'actor_state_dict': self.actor_model.state_dict(),
            'value_state_dict': self.value_model.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'value_optimizer': self.value_optimizer.state_dict(),
        }, os.path.join(save_path, 'model.pt'))
        print(f"Model saved to {save_path}")
    
    def load_model(self, load_path):
        checkpoint = torch.load(os.path.join(load_path, 'model.pt'), map_location=self.device)
        self.actor_model.load_state_dict(checkpoint['actor_state_dict'])
        self.value_model.load_state_dict(checkpoint['value_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.value_optimizer.load_state_dict(checkpoint['value_optimizer'])
        print(f"Model loaded from {load_path}")


def evaluate_agent_on_fixed_ues(agent, min_ues, max_ues, num_rbs, num_eval_episodes=3, 
                                alpha_throughput=1.0, alpha_fairness=0.0):
    """在不同固定UE数量下评估agent性能
    
    Args:
        agent: NonLLMAgent实例
        min_ues: 最小UE数量
        max_ues: 最大UE数量
        num_rbs: RB数量
        num_eval_episodes: 每个固定UE数量下的评估episode数
        alpha_throughput: 吞吐率权重
        alpha_fairness: 公平性权重
    
    Returns:
        results_by_ue_count: 字典，key为UE数量，value为评估指标
    """
    print(f"\n{'='*70}")
    print(f"开始多UE数量评估 (贪婪策略) - UE范围: {min_ues}~{max_ues}")
    print(f"{'='*70}")
    
    results_by_ue_count = {}
    
    # 对每个UE数量分别评估
    for ue_count in range(min_ues, max_ues + 1):
        print(f"\n--- 评估 UE={ue_count} ---")
        
        # 创建固定UE数量的环境
        eval_env = UplinkEnvironment(
            min_ues=ue_count,
            max_ues=ue_count,  # 固定UE数量
            M=num_rbs,
            T_steps=24,
            TTI=5e-4,
            buffer_size=10e9,
            L_sdu=256,
            p_a=[0.63, 0.63, 0.63],
            tbl_error_rate=0,
            cbl_error_rate=0,
            scheduling="language",
            language=True,
            alpha_throughput=alpha_throughput,
            alpha_fairness=alpha_fairness
        )
        
        all_episode_throughputs = []
        all_episode_fairness = []
        all_episode_rewards = []
        
        for eval_ep in range(num_eval_episodes):
            state_dict, _ = eval_env.reset()
            for i, ue in enumerate(eval_env.ues):
                # ue.spec_eff = [0.45, 1.0, 0.85, 2.0, 0.15][i]
                ue.buffer = 10000  # 确保buffer足够大
            episode_reward = 0
            done = False
            step_count = 0
            
            while not done:
                # 直接传入env对象
                action_info = agent.select_action(eval_env, is_eval=True)
                action_text = action_info['action_text']
                
                step_info = eval_env.step(ue_actions=None, bs_actions=[[action_text]])
                
                reward = step_info['bs_rewards']
                episode_reward += reward
                
                done = step_info['done']
                step_count += 1
            
            # 计算最终指标
            total_bits = np.sum([np.sum(bitlist) for bitlist in eval_env.bs.Recv.values()])
            throughput_mbps = total_bits / eval_env.T / eval_env.TTI / 1e6
            fairness = step_info['statistics']['sum_fairness_index']
            
            all_episode_throughputs.append(throughput_mbps)
            all_episode_fairness.append(fairness)
            all_episode_rewards.append(episode_reward)
        
        # 计算该UE数量下的平均指标
        eval_metrics = {
            'ue_count': ue_count,
            'avg_throughput': np.mean(all_episode_throughputs),
            'std_throughput': np.std(all_episode_throughputs),
            'avg_fairness': np.mean(all_episode_fairness),
            'std_fairness': np.std(all_episode_fairness),
            'avg_reward': np.mean(all_episode_rewards),
        }
        
        results_by_ue_count[ue_count] = eval_metrics
        
        print(f"  UE={ue_count} 结果:")
        print(f"    吞吐率: {eval_metrics['avg_throughput']:.3f} ± {eval_metrics['std_throughput']:.3f} Mbps")
        print(f"    公平性: {eval_metrics['avg_fairness']:.3f} ± {eval_metrics['std_fairness']:.3f}")
        print(f"    奖励: {eval_metrics['avg_reward']:.2f}")
    
    print(f"\n{'='*70}")
    print("所有UE数量评估完成")
    print(f"{'='*70}\n")
    
    return results_by_ue_count


def test_non_llm_baseline():
    """测试Non-LLM Baseline"""
    print("\n" + "="*70)
    print("测试: Non-LLM Baseline (Random Init Transformer)")
    print("配置:")
    print(f"  - 动态UE环境: {args.min_ues}~{args.max_ues} UEs")
    print(f"  - {args.num_rbs} RBs, 24 timesteps")
    print(f"  - alpha_throughput = {args.alpha_throughput}, alpha_fairness = {args.alpha_fairness}")
    print(f"  - Model: d_model={args.d_model}, layers={args.num_layers}")
    print("="*70)
    
    # 创建动态UE环境
    env = UplinkEnvironment(
        min_ues=args.min_ues,
        max_ues=args.max_ues,
        M=args.num_rbs,
        T_steps=24,
        TTI=5e-4,
        buffer_size=10e9,
        L_sdu=256,
        p_a=[0.63, 0.63, 0.63],
        tbl_error_rate=0,
        cbl_error_rate=0,
        scheduling="language",
        language=True,
        alpha_throughput=args.alpha_throughput,
        alpha_fairness=args.alpha_fairness
    )
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 初始化Agent (不再需要state_dim)
    agent = NonLLMAgent(
        num_rbs=args.num_rbs,
        max_ues=args.max_ues,
        device=device
    )
    
    log_dir = f'logs_137_v3/{args.exp_name}'
    writer = SummaryWriter(log_dir=log_dir)
    
    num_episodes = args.train_episodes
    update_frequency = 30
    eval_frequency = args.eval_interval
    save_frequency = args.save_interval
    
    save_dir = f'checkpoints/{args.exp_name}'
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n开始训练 {num_episodes} episodes...")
    
    for episode in tqdm(range(num_episodes), desc="Training Non-LLM Agent"):
        state_dict, _ = env.reset()
        env.current_goal = None

        for i, ue in enumerate(env.ues):
            ue.buffer = 10000

        episode_reward = 0
        episode_steps = 0
        done = False
        
        while not done:
            # 选择动作
            action_info = agent.select_action(env, is_eval=False)
            action_text = action_info['action_text']
            
            # 获取当前UE数量
            current_ue_count = len(env.ues)
            
            # 环境step
            step_info = env.step(ue_actions=None, bs_actions=[[action_text]])
            
            reward = step_info['bs_rewards']
            done = step_info['done']
            
            # 获取下一个状态向量
            next_ue_features, next_global_features = extract_features_from_env(env)
            
            # 存储经验
            agent.store_experience(
                ue_features=action_info['ue_features'],
                global_features=action_info['global_features'],
                action_text=action_text,
                action_ids=action_info['action_ids'],
                log_prob=action_info['log_prob'],
                reward=reward,
                next_ue_features=next_ue_features,
                next_global_features=next_global_features,
                done=done,
                current_ue_count=current_ue_count
            )
            
            episode_reward += reward
            episode_steps += 1
        
        # PPO更新
        if (episode + 1) % update_frequency == 0:
            train_result = agent.train_ppo()
            
            if train_result is not None:
                writer.add_scalar('train/policy_loss', train_result['policy_loss'], episode)
                writer.add_scalar('train/value_loss', train_result['value_loss'], episode)
                writer.add_scalar('train/entropy', train_result['entropy'], episode)
            
            agent.update_lr()
        
        # 记录episode指标
        total_bits = np.sum([np.sum(bitlist) for bitlist in env.bs.Recv.values()])
        throughput_mbps = total_bits / env.T / env.TTI / 1e6
        fairness = step_info['statistics']['sum_fairness_index']
        
        writer.add_scalar('episode/reward', episode_reward, episode)
        writer.add_scalar('episode/throughput_mbps', throughput_mbps, episode)
        writer.add_scalar('episode/fairness', fairness, episode)
        writer.add_scalar('episode/steps', episode_steps, episode)
        
        lrs = agent.get_lr()
        writer.add_scalar('lr/actor', lrs['actor_lr'], episode)
        writer.add_scalar('lr/value', lrs['value_lr'], episode)
        
        # 定期评估
        if (episode + 1) % eval_frequency == 0:
            eval_results = evaluate_agent_on_fixed_ues(
                agent=agent,
                min_ues=args.min_ues,
                max_ues=args.max_ues,
                num_rbs=args.num_rbs,
                num_eval_episodes=3,
                alpha_throughput=args.alpha_throughput,
                alpha_fairness=args.alpha_fairness
            )
            
            for ue_count, metrics in eval_results.items():
                writer.add_scalar(f'eval_UE{ue_count}/throughput', metrics['avg_throughput'], episode)
                writer.add_scalar(f'eval_UE{ue_count}/fairness', metrics['avg_fairness'], episode)
                writer.add_scalar(f'eval_UE{ue_count}/reward', metrics['avg_reward'], episode)
        
        # 定期保存模型
        if (episode + 1) % save_frequency == 0:
            save_path = os.path.join(save_dir, f'episode_{episode + 1}')
            agent.save_model(save_path)
    
    # 最终评估
    print("\n" + "="*70)
    print("最终评估 (贪婪策略):")
    print("="*70)
    
    final_eval_results = evaluate_agent_on_fixed_ues(
        agent=agent,
        min_ues=args.min_ues,
        max_ues=args.max_ues,
        num_rbs=args.num_rbs,
        num_eval_episodes=3,
        alpha_throughput=args.alpha_throughput,
        alpha_fairness=args.alpha_fairness
    )
    
    final_model_path = os.path.join(save_dir, 'final_model')
    agent.save_model(final_model_path)
    print(f"\n最终模型已保存到: {final_model_path}")
    
    writer.close()
    
    return final_eval_results


if __name__ == "__main__":
    #训练
    test_non_llm_baseline()
    #加载模型测试
    # agent = NonLLMAgent(
    #     num_rbs=args.num_rbs,
    #     max_ues=args.max_ues,
    #     state_dim=args.max_ues * 5 + 2,
    #     device='cuda' if torch.cuda.is_available() else 'cpu'
    # )
    # load_path = '/home/zj-xz/data_trx/checkpoints/nonllm_fixedU5/episode_10000'
    # agent.load_model(load_path)
    # evaluate_agent_on_fixed_ues(
    #     agent=agent,
    #     min_ues=args.min_ues,
    #     max_ues=args.max_ues,
    #     num_rbs=args.num_rbs,
    #     num_eval_episodes=3,
    #     alpha_throughput=args.alpha_throughput,
    #     alpha_fairness=args.alpha_fairness
    # )
