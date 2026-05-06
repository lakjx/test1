import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gym
from typing import List, Dict
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

class SimpleResourceAllocationEnv:
    """简化的资源分配环境 - 用于测试"""
    def __init__(self, num_ues=5, num_rbs=5):
        self.num_ues = num_ues
        self.num_rbs = num_rbs
        
        # UE的spectral efficiency (就像你的环境)
        self.spec_effs = np.array([1.2, 1.0, 0.85, 0.45, 0.15])
        
        # 状态: 简单拼接所有spec_eff
        self.state_dim = num_ues
        # 动作: 每个RB选择一个UE
        self.action_dim = num_ues
    
    def reset(self):
        """重置环境"""
        return self.spec_effs.copy()
    
    def step(self, actions: List[int]):
        """
        actions: 长度为num_rbs的列表，每个元素是选择的UE id
        """
        # 统计每个UE分配到的RB数量
        rb_allocation = np.zeros(self.num_ues)
        for ue_id in actions:
            if 0 <= ue_id < self.num_ues:
                rb_allocation[ue_id] += 1
        
        # 计算吞吐量 (简化版: 分配的RB数 * spec_eff)
        throughputs = rb_allocation * self.spec_effs
        total_throughput = throughputs.sum()
        
        # 奖励: 就是总吞吐量
        # 如果策略学习正确，应该学会全部分配给UE0 (spec_eff=1.2)
        # 最优奖励 = 5 * 1.2 = 6.0
        reward = total_throughput
        
        # 归一化奖励到0-1范围 (除以最大可能值6.0)
        reward = reward / 6.0
        
        done = True
        
        info = {
            'rb_allocation': rb_allocation,
            'throughputs': throughputs,
            'total_throughput': total_throughput
        }
        
        return self.spec_effs.copy(), reward, done, info


class DiscreteActionAgent:
    """将MLP agent改造成可以输出离散动作序列的版本"""
    def __init__(self, state_dim, num_actions_per_step, num_ues, device='cpu'):
        self.device = device
        self.num_actions_per_step = num_actions_per_step
        self.num_ues = num_ues
        
        # 为每个RB创建独立的policy head
        self.policies = nn.ModuleList([
            MLPPolicy(state_dim, num_ues, hidden_dim=64)
            for _ in range(num_actions_per_step)
        ]).to(device)
        
        self.value_model = MLPValue(state_dim).to(device)
        
        # PPO参数
        self.actor_lr = 1e-4
        self.value_lr = 1e-4
        self.clip_epsilon = 0.2
        self.entropy_coef = 0.15
        self.value_loss_coef = 0.5
        self.max_grad_norm = 0.5
        self.ppo_epochs = 3
        self.batch_size = 32
        self.gamma = 0.99
        self.lam = 0.95
        
        self.actor_optimizer = optim.Adam(self.policies.parameters(), lr=self.actor_lr)
        self.value_optimizer = optim.Adam(self.value_model.parameters(), lr=self.value_lr)
        
        self.episode_buffer = []
    
    def select_action(self, state, is_eval=False):
        """为每个RB选择一个UE"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        actions = []
        log_probs = []
        entropies = []
        
        for policy in self.policies:
            logits = policy(state_tensor)
            dist = torch.distributions.Categorical(logits=logits)
            
            if is_eval:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()
            
            actions.append(action.item())
            
            if not is_eval:
                # 关键修复：squeeze确保每个log_prob是标量
                log_probs.append(dist.log_prob(action).squeeze())
                entropies.append(dist.entropy().squeeze())
        
        if is_eval:
            return actions, None, None
        else:
            return actions, torch.stack(log_probs), torch.stack(entropies)
    
    def store_experience(self, state, actions, log_probs, reward, next_state, done):
        self.episode_buffer.append({
            'state': state,
            'actions': actions,
            'log_probs': log_probs.detach() if log_probs is not None else None,
            'reward': reward,
            'next_state': next_state,
            'done': done
        })
    
    def compute_advantages_and_returns(self, experiences):
        """计算GAE"""
        states = [exp['state'] for exp in experiences]
        next_states = [exp['next_state'] for exp in experiences]
        rewards = [exp['reward'] for exp in experiences]
        dones = [exp['done'] for exp in experiences]
        
        states_tensor = torch.FloatTensor(np.array(states)).to(self.device)
        next_states_tensor = torch.FloatTensor(np.array(next_states)).to(self.device)
        
        with torch.no_grad():
            values = self.value_model(states_tensor).cpu().numpy()
            next_values = self.value_model(next_states_tensor).cpu().numpy()
        
        advantages = []
        returns = []
        gae = 0
        
        for t in reversed(range(len(experiences))):
            if dones[t]:
                next_value = 0
                gae = 0  # 重置GAE
            else:
                next_value = next_values[t]
            
            delta = rewards[t] + self.gamma * next_value - values[t]
            gae = delta + self.gamma * self.lam * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
        
        advantages = np.array(advantages)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        returns = np.array(returns)
        
        for i, exp in enumerate(experiences):
            exp['advantage'] = advantages[i]
            exp['return'] = returns[i]
    
    def train_ppo(self):
        if len(self.episode_buffer) == 0:
            return None
        
        self.compute_advantages_and_returns(self.episode_buffer)
        
        # 收集所有数据
        all_experiences = self.episode_buffer.copy()
        
        # 转换为tensor，确保维度正确
        states = torch.FloatTensor(np.array([exp['state'] for exp in all_experiences])).to(self.device)
        actions = [exp['actions'] for exp in all_experiences]  # list of lists
        old_log_probs = torch.stack([exp['log_probs'] for exp in all_experiences]).to(self.device)  # [N, num_rbs]
        advantages = torch.FloatTensor([exp['advantage'] for exp in all_experiences]).to(self.device)
        returns = torch.FloatTensor([exp['return'] for exp in all_experiences]).to(self.device)
        
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        
        for epoch in range(self.ppo_epochs):
            indices = np.random.permutation(len(all_experiences))
            
            for start_idx in range(0, len(all_experiences), self.batch_size):
                batch_indices = indices[start_idx:start_idx + self.batch_size]
                
                batch_states = states[batch_indices]
                batch_actions = [actions[i] for i in batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # 计算policy loss
                policy_loss, entropy_loss = self.update_policy_batch(
                    batch_states, batch_actions, batch_old_log_probs, batch_advantages
                )
                total_policy_loss += policy_loss
                total_entropy += -entropy_loss
                
                # 计算value loss
                value_loss = self.update_value_batch(batch_states, batch_returns)
                total_value_loss += value_loss
                
                num_updates += 1
        
        self.episode_buffer = []
        
        return {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy': total_entropy / num_updates
        }
    
    def update_policy_batch(self, states, actions, old_log_probs, advantages):
        """批量更新策略网络"""
        for policy in self.policies:
            policy.train()
        
        # 计算当前log_probs
        cur_log_probs = []
        entropies = []
        
        for rb_idx, policy in enumerate(self.policies):
            logits = policy(states)
            dist = torch.distributions.Categorical(logits=logits)
            
            actions_rb = torch.LongTensor([a[rb_idx] for a in actions]).to(self.device)
            cur_log_probs.append(dist.log_prob(actions_rb))
            entropies.append(dist.entropy())
        
        cur_log_probs = torch.stack(cur_log_probs, dim=1)  # [batch, num_rbs]
        entropies = torch.stack(entropies, dim=1)  # [batch, num_rbs]
        
        # 对所有RB的log_probs求和
        cur_log_probs_sum = cur_log_probs.sum(dim=1)
        old_log_probs_sum = old_log_probs.sum(dim=1)
        
        # PPO clip
        ratio = torch.exp(cur_log_probs_sum - old_log_probs_sum)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        
        policy_loss = -torch.min(surr1, surr2).mean()
        entropy_loss = -entropies.mean() * self.entropy_coef
        total_loss = policy_loss + entropy_loss
        
        self.actor_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policies.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()
        
        return policy_loss.item(), entropy_loss.item()
    
    def update_value_batch(self, states, returns):
        """批量更新价值网络"""
        self.value_model.train()
        
        predicted_values = self.value_model(states).squeeze()
        value_loss = nn.MSELoss()(predicted_values, returns) * self.value_loss_coef
        
        self.value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_model.parameters(), self.max_grad_norm)
        self.value_optimizer.step()
        
        return value_loss.item()


def test_resource_allocation():
    """测试2: 简化的资源分配环境"""
    print("\n" + "="*50)
    print("测试2: 简化资源分配环境 (5 UEs, 5 RBs)")
    print("UE spectral efficiency: [1.2, 1.0, 0.85, 0.45, 0.15]")
    print("期望: agent应该学会将所有RB分配给UE0 (最高spec_eff)")
    print("="*50)
    
    env = SimpleResourceAllocationEnv(num_ues=5, num_rbs=5)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    agent = DiscreteActionAgent(
        state_dim=env.state_dim,
        num_actions_per_step=env.num_rbs,
        num_ues=env.num_ues,
        device=device
    )
    
    writer = SummaryWriter(log_dir='logs_137/test_mlp_resource_alloc')
    
    num_episodes = 5000
    update_frequency = 40
    
    for episode in tqdm(range(num_episodes), desc="Training Resource Allocation"):
        state = env.reset()
        
        actions, log_probs, entropies = agent.select_action(state)
        next_state, reward, done, info = env.step(actions)
        
        agent.store_experience(state, actions, log_probs, reward, next_state, done)
        
        # 更新
        if (episode + 1) % update_frequency == 0:
            train_result = agent.train_ppo()
            if train_result:
                writer.add_scalar("train/policy_loss", train_result['policy_loss'], episode)
                writer.add_scalar("train/value_loss", train_result['value_loss'], episode)
                writer.add_scalar("train/entropy", train_result['entropy'], episode)
        
        # 记录详细信息
        writer.add_scalar("episode/reward", reward, episode)
        writer.add_scalar("episode/total_throughput", info['total_throughput'], episode)
        
        # 记录每个UE的RB分配
        for ue_id in range(env.num_ues):
            writer.add_scalar(f"episode/rb_allocation/UE_{ue_id}", info['rb_allocation'][ue_id], episode)
        
        if (episode + 1) % 50 == 0:
            print(f"\nEpisode {episode + 1}:")
            print(f"  Reward: {reward:.3f}, Total Throughput: {info['total_throughput']:.3f}")
            print(f"  RB allocation: {info['rb_allocation']}")
            print(f"  Actions: {actions}")
            
            # 检查是否学会了最优策略
            if info['rb_allocation'][0] >= 4:  # UE0至少分到4个RB
                print(f"  ✅ 已学会优先分配给UE0!")
    
    # 最终评估
    print("\n最终评估 (贪婪策略):")
    state = env.reset()
    actions, _, _ = agent.select_action(state, is_eval=True)
    _, reward, _, info = env.step(actions)
    
    print(f"  Final Reward: {reward:.3f}")
    print(f"  Final RB allocation: {info['rb_allocation']}")
    print(f"  Final Actions: {actions}")
    
    if info['rb_allocation'][0] >= 4:
        print("\n✅ 资源分配环境测试成功！Agent学会了最优策略。")
        return True
    else:
        print("\n❌ 资源分配环境测试失败！Agent没有学会最优策略。")
        return False


if __name__ == "__main__":
    print("\n" + "="*70)
    print("PPO训练逻辑验证测试")
    print("目的: 确定问题是否出在PPO代码本身，还是LLM策略网络")
    print("="*70)
    
    # 测试 简化资源分配
    resource_alloc_success = test_resource_allocation()
    
    # 总结
    print("\n" + "="*70)
    print("测试总结:")
    print("="*70)
    print(f"2. 简化资源分配: {'✅ 通过' if resource_alloc_success else '❌ 失败'}")
    
