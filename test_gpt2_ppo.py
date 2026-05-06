"""
测试GPT2-based PPO在简化资源分配环境上的表现
目的: 验证语言模型 + PPO 的可行性
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from typing import List
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import sys
import os

# 添加src目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from model import AlternatingLogitsProcessor, ValueHeadModuleFn
from env_core import UplinkEnvironment
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--mode', type=str, default='tradeoff', choices=['eval', 'tradeoff'],
                    help='测试模式: simple(简化环境), real(真实环境), both(都测试), tradeoff(吞吐率-公平性权衡)')
parser.add_argument('--alpha_throughput', type=float, default=1.0, help='吞吐率权重 (0-1)')
parser.add_argument('--alpha_fairness', type=float, default=0.4, help='公平性权重 (0-1)')
parser.add_argument('--exp_name', type=str, default='tradeoff_alpha_debug',help='实验名称，用于日志和模型保存')
parser.add_argument('--llm_modelpath', type=str, default='./Llama-3.2-1B', help='LLM模型路径')
parser.add_argument('--eval_interval', type=int, default=50, help='评估间隔 (episode数)')
parser.add_argument('--save_interval', type=int, default=500, help='模型保存间隔 (episode数)')
parser.add_argument('--train_episodes', type=int, default=4000, help='训练总episode数')
parser.add_argument('--packet_arrival', type=float, nargs='+', default=[0.0, 0.0, 0.0], help='包到达概率列表')
parser.add_argument('--num_ues', type=int, default=5, help='用户数量')
parser.add_argument('--num_rbs', type=int, default=5, help='资源块数量')
parser.add_argument('--L_sdu', type=int, default=256, help='SDU长度')
parser.add_argument('--load_bs_path', type=str, default=None, help='加载预训练BS模型路径')
args = parser.parse_args()


class GPT2DiscreteActionAgent:
    """基于GPT2的离散动作Agent - 用于简化环境测试"""
    def __init__(self, num_rbs, num_ues, device='cuda'):
        self.device = device
        self.num_rbs = num_rbs
        self.num_ues = num_ues
        
        # 加载GPT2模型和tokenizer
        model_path = args.llm_modelpath
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Actor: GPT2 + LoRA
        self.actor_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16
            # torch_dtype=torch.float32
        )
        
        # 添加LoRA
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.actor_model = get_peft_model(self.actor_model, lora_config)
        self.actor_model.to(device)
        self.actor_model.print_trainable_parameters()
        
        # Value: GPT2 + Value Head
        self.value_model = ValueHeadModuleFn(
            model_name_or_path=model_path,
            model_type="causal",
            use_bf16=True,
        )
        # 添加LoRA到value model
        self.value_model.backbone = get_peft_model(self.value_model.backbone, lora_config)
        self.value_model.to(device)
        
        # 缓存number_token_ids，每次使用时创建新的logits_processor
        self.number_token_ids = self.tokenizer.convert_tokens_to_ids([str(i) for i in range(num_ues)])
        
        # PPO参数 - 与agent.py保持一致
        self.actor_lr = 1e-4
        self.value_lr = 5e-5
        self.clip_epsilon = 0.2
        self.entropy_coef = 0.15
        self.value_loss_coef = 0.5
        self.max_grad_norm = 0.5
        self.ppo_epochs = 3
        self.batch_size = 32
        self.gamma = 0.99
        self.lam = 0.95
        
        self.actor_optimizer = optim.Adam(self.actor_model.parameters(), lr=self.actor_lr)
        self.value_optimizer = optim.Adam(self.value_model.parameters(), lr=self.value_lr)
        
        # Cosine学习率调度器 (无预热)
        self.max_training_steps = args.train_episodes  # 默认训练步数，可在训练时更新
        self.actor_scheduler = CosineAnnealingLR(self.actor_optimizer, T_max=self.max_training_steps, eta_min=1e-6)
        self.value_scheduler = CosineAnnealingLR(self.value_optimizer, T_max=self.max_training_steps, eta_min=1e-6)
        
        self.episode_buffer = []
    
    def select_action(self, state_text, is_eval=False):
        """选择动作 - 使用AlternatingLogitsProcessor"""
        inputs = self.tokenizer(state_text, return_tensors='pt', padding=True)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        prompt_len = input_ids.shape[1]
        
        # 每次都创建新的logits_processor，避免状态累积
        logits_processor = AlternatingLogitsProcessor(
            tokenizer=self.tokenizer,
            number_token_ids=self.number_token_ids
        )
        
        # 生成动作序列 (格式: 0,1,2,0,1)
        with torch.no_grad():
            generated = self.actor_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=2 * self.num_rbs - 1,  # num_rbs个数字 + (num_rbs-1)个逗号
                do_sample=not is_eval,
                temperature=1.0 if not is_eval else 0.01,
                logits_processor=[logits_processor],
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        # 提取action部分
        action_tokens = generated[:, prompt_len:]
        action_text = self.tokenizer.decode(action_tokens[0], skip_special_tokens=True)
        
        # 解析为动作列表
        try:
            actions = [int(x.strip()) for x in action_text.split(',')]
            # 确保长度正确
            if len(actions) != self.num_rbs:
                actions = actions[:self.num_rbs] + [0] * (self.num_rbs - len(actions))
        except:
            actions = [0] * self.num_rbs  # 解析失败，默认全部分配给UE0
        
        if is_eval:
            return actions, action_text, None, None
        else:
            # 计算log_prob和entropy
            with torch.no_grad():
                log_prob, entropy = self.compute_log_probs_and_entropy(
                    input_ids, attention_mask, action_tokens
                )
            
            return actions, action_text, action_tokens, log_prob.squeeze()
    
    def compute_log_probs_and_entropy(self, input_ids, attention_mask, target_sequences):
        """计算log_prob和entropy - 复用model.py的逻辑"""
        prompt_len = input_ids.shape[1]
        batch_size = input_ids.shape[0]
        
        # 拼接input和target
        full_sequences = torch.cat([input_ids, target_sequences], dim=1)
        full_attention_mask = torch.cat([
            attention_mask,
            torch.ones(batch_size, target_sequences.shape[1], device=self.device)
        ], dim=1)
        
        # Forward pass
        outputs = self.actor_model(
            input_ids=full_sequences,
            attention_mask=full_attention_mask,
        )
        
        # 提取target部分的logits
        target_len = target_sequences.shape[1]
        target_logits = outputs.logits[:, prompt_len-1:prompt_len+target_len-1, :]
        
        # 计算log_probs
        log_probs_all = torch.nn.functional.log_softmax(target_logits, dim=-1)
        
        # 收集target token的log_prob
        target_log_probs = torch.gather(
            log_probs_all,
            dim=2,
            index=target_sequences.unsqueeze(-1)
        ).squeeze(-1)
        
        # 处理padding
        target_mask = (target_sequences != self.tokenizer.pad_token_id).float()
        target_log_probs = target_log_probs * target_mask
        
        # Sum log probs
        sentence_log_prob = target_log_probs.sum(dim=1)
        
        # Entropy
        probs = torch.nn.functional.softmax(target_logits, dim=-1)
        entropy = -(probs * log_probs_all).sum(dim=-1)
        entropy = (entropy * target_mask).sum(dim=1) / target_mask.sum(dim=1).clamp(min=1)
        
        return sentence_log_prob, entropy
    
    def compute_value(self, state_texts):
        """计算state value"""
        inputs = self.tokenizer(state_texts, return_tensors='pt', padding=True)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        with torch.no_grad():
            values = self.value_model(input_ids, attention_mask).squeeze()
        
        if values.dim() == 0:
            values = values.unsqueeze(0)
        
        return values.cpu().numpy()
    
    def store_experience(self, state_text, actions, action_text, action_tokens, log_prob, reward, next_state_text, done):
        """存储经验"""
        self.episode_buffer.append({
            'state': state_text,
            'actions': actions,
            'action_text': action_text,
            'action_tokens': action_tokens.detach().cpu() if action_tokens is not None else None,
            'log_prob': log_prob.detach() if log_prob is not None else None,
            'reward': reward,
            'next_state': next_state_text,
            'done': done
        })
    
    def compute_advantages_and_returns(self, experiences):
        """计算GAE - 与agent.py完全一致"""
        states = [exp['state'] for exp in experiences]
        next_states = [exp['next_state'] for exp in experiences]
        rewards = [exp['reward'] for exp in experiences]
        dones = [exp['done'] for exp in experiences]
        
        with torch.no_grad():
            values = self.compute_value(states)
            next_values = self.compute_value(next_states)
        
        advantages = []
        returns = []
        gae = 0
        
        for t in reversed(range(len(experiences))):
            if dones[t]:
                next_value = 0
                gae = 0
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
        """PPO训练 - 与agent.py逻辑一致"""
        if len(self.episode_buffer) == 0:
            return None
        
        self.compute_advantages_and_returns(self.episode_buffer)
        
        all_experiences = self.episode_buffer.copy()
        
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        
        for epoch in range(self.ppo_epochs):
            indices = np.random.permutation(len(all_experiences))
            
            for start_idx in range(0, len(all_experiences), self.batch_size):
                batch_indices = indices[start_idx:start_idx + self.batch_size]
                batch = [all_experiences[i] for i in batch_indices]
                
                policy_loss, entropy_loss = self.update_policy_batch(batch)
                value_loss = self.update_value_batch(batch)
                
                total_policy_loss += policy_loss
                total_value_loss += value_loss
                total_entropy += -entropy_loss
                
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
        
        states = [exp['state'] for exp in batch]
        old_log_probs = torch.stack([exp['log_prob'] for exp in batch]).to(self.device)
        advantages = torch.tensor([exp['advantage'] for exp in batch], dtype=torch.float32, device=self.device)
        
        # 准备action_tokens
        action_tokens_list = [exp['action_tokens'] for exp in batch]
        
        # Normalize action_tokens维度
        normalized_sequences = []
        for seq in action_tokens_list:
            if seq.dim() == 0:
                seq = seq.unsqueeze(0)
            elif seq.dim() == 2:
                seq = seq.squeeze(0)
            normalized_sequences.append(seq)
        
        max_action_len = max(seq.shape[0] for seq in normalized_sequences)
        
        padded_action_sequences = []
        for seq in normalized_sequences:
            pad_len = max_action_len - seq.shape[0]
            if pad_len > 0:
                padded = torch.cat([seq, torch.full((pad_len,), self.tokenizer.pad_token_id, dtype=torch.long)])
            else:
                padded = seq
            padded_action_sequences.append(padded)
        
        action_tokens_tensor = torch.stack(padded_action_sequences).to(self.device)
        
        # Tokenize states
        inputs = self.tokenizer(states, return_tensors='pt', padding=True)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        # 计算当前log_probs
        cur_log_probs, entropies = self.compute_log_probs_and_entropy(
            input_ids, attention_mask, action_tokens_tensor
        )
        
        # PPO clip
        ratio = torch.exp(cur_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        
        policy_loss = -torch.min(surr1, surr2).mean()
        entropy_loss = -entropies.mean() * self.entropy_coef
        total_loss = policy_loss
        
        self.actor_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_model.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()
        
        return policy_loss.item(), entropy_loss.item()
    
    def update_value_batch(self, batch):
        """更新价值网络"""
        self.value_model.train()
        
        states = [exp['state'] for exp in batch]
        returns = torch.tensor([exp['return'] for exp in batch], dtype=torch.float32, device=self.device)
        
        inputs = self.tokenizer(states, return_tensors='pt', padding=True)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        predicted_values = self.value_model(input_ids, attention_mask).squeeze()
        
        if predicted_values.dim() == 0:
            predicted_values = predicted_values.unsqueeze(0)
        
        value_loss = nn.MSELoss()(predicted_values, returns) * self.value_loss_coef
        
        self.value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_model.parameters(), self.max_grad_norm)
        self.value_optimizer.step()
        
        return value_loss.item()
    
    def update_lr(self):
        """更新学习率"""
        self.actor_scheduler.step()
        self.value_scheduler.step()
    
    def get_lr(self):
        """获取当前学习率"""
        return {
            'actor_lr': self.actor_optimizer.param_groups[0]['lr'],
            'value_lr': self.value_optimizer.param_groups[0]['lr']
        }
    
    def save_model(self, save_path):
        """保存LoRA adapter权重和优化器状态"""
        os.makedirs(save_path, exist_ok=True)
        
        # 保存actor model的LoRA权重
        actor_path = os.path.join(save_path, 'actor_adapters')
        self.actor_model.save_pretrained(actor_path)
        
        # # 保存value model
        # value_path = os.path.join(save_path, 'value_model.pt')
        # torch.save({
        #     'value_model_state_dict': self.value_model.state_dict(),
        #     'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
        #     'value_optimizer_state_dict': self.value_optimizer.state_dict(),
        # }, value_path)
        
        print(f"Model saved to {save_path}")
    
    def load_model(self, load_path):
        """加载LoRA adapter权重和优化器状态"""
        # 加载actor model的LoRA权重
        actor_path = os.path.join(load_path, 'actor_adapters')
        from peft import PeftModel
        self.actor_model = PeftModel.from_pretrained(
            self.actor_model.base_model.model,
            actor_path,
            is_trainable=True
        )
        self.actor_model.to(self.device)
        
    #     # 加载value model和优化器
    #     value_path = os.path.join(load_path, 'value_model.pt')
    #     checkpoint = torch.load(value_path, map_location=self.device)
    #     self.value_model.load_state_dict(checkpoint['value_model_state_dict'])
    #     self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
    #     self.value_optimizer.load_state_dict(checkpoint['value_optimizer_state_dict'])
        
    #     print(f"Model loaded from {load_path}")


def evaluate_agent(agent, env, num_eval_episodes=3, alpha_throughput=1.0, alpha_fairness=0.0):
    """
    评估agent的性能
    
    Args:
        agent: GPT2DiscreteActionAgent实例
        env: UplinkEnvironment实例
        num_eval_episodes: 评估episode数量
        alpha_throughput: 吞吐率权重
        alpha_fairness: 公平性权重
    
    Returns:
        eval_metrics: 包含平均吞吐率、公平性、RB分配占比等指标的字典
    """
    print(f"\n{'='*70}")
    print(f"开始评估 (贪婪策略) - alpha_th={alpha_throughput}, alpha_fair={alpha_fairness}")
    print(f"{'='*70}")
    
    all_episode_throughputs = []
    all_episode_fairness = []
    all_episode_rb_allocations = []
    
    for eval_ep in range(num_eval_episodes):
        state_dict, _ = env.reset()
        
        # 固定参数以保证可比性
        for i, ue in enumerate(env.ues):
            ue.spec_eff = [0.45, 1.0, 0.85, 2.0, 0.15][i]
            ue.buffer = 30000
        
        episode_rb_alloc = np.zeros(5)
        episode_throughputs = []
        episode_fairness_scores = []
        
        for step in range(env.T):
            state_text = state_dict['bs_obs']
            actions, action_text, _, _ = agent.select_action(state_text, is_eval=True)
            bs_actions = [[action_text]]
            step_info = env.step(ue_actions=None, bs_actions=bs_actions)
            
            # 统计分配
            for ue_id in actions:
                if 0 <= ue_id < 5:
                    episode_rb_alloc[ue_id] += 1
            
            # # 记录吞吐率和公平性 (如果step_info中有)
            # if 'throughput' in step_info:
            #     episode_throughputs.append(step_info['throughput'])
            # if 'fairness' in step_info:
            #     episode_fairness_scores.append(step_info['fairness'])
            
            state_dict = {'bs_obs': step_info['bs_obs']}
            
            if step_info['done']:
                break
        total_bits = sum([np.sum(bitlist) for bitlist in env.bs.Recv.values()])
        avg_throughput = total_bits / (env.T * env.TTI * 1e6)  # Mbps
        rbg_per_ue = np.array([ue.ep_tot_rbgs for ue in env.ues])
        jfi = (np.sum(rbg_per_ue) ** 2) / (len(rbg_per_ue) * np.sum(rbg_per_ue ** 2) + 1e-8)
        episode_throughputs.append(avg_throughput)
        episode_fairness_scores.append(jfi)
        # 计算本episode的统计
        total_rbs = episode_rb_alloc.sum()
        if total_rbs > 0:
            rb_allocation_ratio = episode_rb_alloc / total_rbs
        else:
            rb_allocation_ratio = np.zeros(5)
        
        all_episode_rb_allocations.append(rb_allocation_ratio)
        
        # 如果有throughput和fairness记录，保存平均值
        if episode_throughputs:
            all_episode_throughputs.append(np.mean(episode_throughputs))
        if episode_fairness_scores:
            all_episode_fairness.append(np.mean(episode_fairness_scores))
        
        print(f"  Eval {eval_ep+1}: RB分配={episode_rb_alloc}, 占比={rb_allocation_ratio}")
    
    # 计算所有episode的平均指标
    avg_rb_allocation = np.mean(all_episode_rb_allocations, axis=0)
    std_rb_allocation = np.std(all_episode_rb_allocations, axis=0)
    
    eval_metrics = {
        'avg_rb_allocation': avg_rb_allocation,
        'std_rb_allocation': std_rb_allocation,
    }
    
    if all_episode_throughputs:
        eval_metrics['avg_throughput'] = np.mean(all_episode_throughputs)
        eval_metrics['std_throughput'] = np.std(all_episode_throughputs)
    
    if all_episode_fairness:
        eval_metrics['avg_fairness'] = np.mean(all_episode_fairness)
        eval_metrics['std_fairness'] = np.std(all_episode_fairness)
    
    # 打印评估结果
    print(f"\n{'='*70}")
    print("评估结果:")
    print(f"{'='*70}")
    print(f"平均RB分配占比:")
    for ue_id in range(5):
        print(f"  UE{ue_id}: {avg_rb_allocation[ue_id]*100:.2f}% (±{std_rb_allocation[ue_id]*100:.2f}%)")
    
    if 'avg_throughput' in eval_metrics:
        print(f"\n平均吞吐率: {eval_metrics['avg_throughput']:.3f} Mbps (±{eval_metrics['std_throughput']:.3f})")
    
    if 'avg_fairness' in eval_metrics:
        print(f"平均公平性指数: {eval_metrics['avg_fairness']:.4f} (±{eval_metrics['std_fairness']:.4f})")
    
    return eval_metrics



def test_gpt2_real_env(alpha_throughput=1.0, alpha_fairness=0.0):
    """测试GPT2在真实环境（固定参数）上的表现"""
    print("\n" + "="*70)
    print("测试: GPT2-based PPO on 真实UplinkEnvironment（固定参数）")
    print("配置:")
    print("  - 5 UEs, 5 RBs, 24 timesteps")
    print("  - 固定 spec_eff = [0.45, 1.0, 0.85, 2.0, 0.15]")
    print("  - Buffer初始值 = 30000 (模拟无穷大)")
    print("  - p_a = [0, 0, 0] (无新包到达)")
    print(f"  - alpha_throughput = {alpha_throughput}, alpha_fairness = {alpha_fairness}")
    print("期望: 学会将所有RB分配给UE0 (最高spec_eff)")
    print("="*70)
    
    # 创建真实环境（固定参数）
    env = UplinkEnvironment(
        min_ues=5,
        max_ues=5,  # 固定5个UE
        M=5,
        T_steps=24,
        TTI=5e-4,
        buffer_size=10e9,
        L_sdu=125,
        p_a=[0.0, 0.0, 0.0],  # 无新包到达
        tbl_error_rate=0,
        cbl_error_rate=0,
        scheduling="language",
        language=True,
        alpha_throughput=alpha_throughput,
        alpha_fairness=alpha_fairness
    )
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    agent = GPT2DiscreteActionAgent(
        num_rbs=5,
        num_ues=5,
        device=device
    )
    
    writer = SummaryWriter(log_dir=f'logs_137_v2/{args.exp_name}')
    
    num_episodes = args.train_episodes
    update_frequency = 20
    eval_frequency = args.eval_interval  # 每50个episode评估一次
    save_frequency = args.save_interval  # 每200个episode保存一次模型
    
    # 更新学习率调度器的总步数
    agent.max_training_steps = num_episodes
    agent.actor_scheduler = CosineAnnealingLR(agent.actor_optimizer, T_max=num_episodes, eta_min=1e-6)
    agent.value_scheduler = CosineAnnealingLR(agent.value_optimizer, T_max=num_episodes, eta_min=1e-6)
    
    # 创建保存目录
    save_dir = f'checkpoints/tradeoff_alpha_th{alpha_throughput}_fair{alpha_fairness}'
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n开始训练 {num_episodes} episodes...")
    print(f"更新频率: 每 {update_frequency} episodes")
    print(f"评估频率: 每 {eval_frequency} episodes")
    print(f"保存频率: 每 {save_frequency} episodes")
    print(f"模型保存路径: {save_dir}")
    
    for episode in tqdm(range(num_episodes), desc="Training LLaMA on Real Env"):
        # Reset环境
        state_dict, _ = env.reset()
        env.current_goal = "Balance Throughput and Fairness"
        # 修改UE的spec_eff为固定值
        for i, ue in enumerate(env.ues):
            ue.spec_eff = [0.45, 1.0, 0.85, 2.0, 0.15][i]
            ue.buffer = 30000  # 确保buffer足够大
        
        episode_experiences = []
        episode_total_rb_alloc = np.zeros(5)
        
        for step in range(env.T):
            # 获取当前状态文本
            state_text = state_dict['bs_obs']
            
            # 选择动作
            actions, action_text, action_tokens, log_prob = agent.select_action(state_text)
            
            # 执行动作
            bs_actions = [[action_text]]
            step_info = env.step(ue_actions=None, bs_actions=bs_actions)
            
            # 记录分配情况
            for ue_id in actions:
                if 0 <= ue_id < 5:
                    episode_total_rb_alloc[ue_id] += 1
            
            # 存储经验
            next_state_text = step_info['bs_obs']
            reward = step_info['bs_rewards']
            done = step_info['done']
            
            episode_experiences.append({
                'state': state_text,
                'actions': actions,
                'action_text': action_text,
                'action_tokens': action_tokens.detach().cpu() if action_tokens is not None else None,
                'log_prob': log_prob.detach() if log_prob is not None else None,
                'reward': reward,
                'next_state': next_state_text,
                'done': done
            })
            
            state_dict = {'bs_obs': next_state_text}
            
            if done:
                break
        
        # 将整个episode的经验加入buffer
        agent.episode_buffer.extend(episode_experiences)
        
        # 更新
        if (episode + 1) % update_frequency == 0:
            train_result = agent.train_ppo()
            if train_result:
                writer.add_scalar("train/policy_loss", train_result['policy_loss'], episode)
                writer.add_scalar("train/value_loss", train_result['value_loss'], episode)
                writer.add_scalar("train/entropy", train_result['entropy'], episode)
        
        # 更新学习率
        agent.update_lr()
        current_lr = agent.get_lr()
        writer.add_scalar("train/actor_lr", current_lr['actor_lr'], episode)
        writer.add_scalar("train/value_lr", current_lr['value_lr'], episode)
        
        # 计算episode总奖励和统计
        episode_reward = sum(exp['reward'] for exp in episode_experiences)
        
        # 记录
        writer.add_scalar("episode/reward", episode_reward, episode)
        writer.add_scalar("episode/total_steps", len(episode_experiences), episode)
        
        for ue_id in range(5):
            writer.add_scalar(f"episode/rb_allocation/UE_{ue_id}", episode_total_rb_alloc[ue_id], episode)
        
        # 定期评估
        if (episode + 1) % eval_frequency == 0:
            eval_metrics = evaluate_agent(agent, env, num_eval_episodes=3, 
                                         alpha_throughput=alpha_throughput, 
                                         alpha_fairness=alpha_fairness)
            
            # 记录评估指标到tensorboard
            writer.add_scalar("eval/avg_throughput", eval_metrics.get('avg_throughput', 0), episode)
            writer.add_scalar("eval/avg_fairness", eval_metrics.get('avg_fairness', 0), episode)
            for ue_id in range(5):
                writer.add_scalar(f"eval/avg_rb_allocation/UE_{ue_id}", 
                                 eval_metrics['avg_rb_allocation'][ue_id], episode)
        
        # 定期保存模型
        if (episode + 1) % save_frequency == 0:
            model_save_path = os.path.join(save_dir, f'episode_{episode+1}')
            agent.save_model(model_save_path)
            print(f"模型已保存到: {model_save_path}")
        
        if (episode + 1) % 50 == 0:
            print(f"\nEpisode {episode + 1}:")
            print(f"  Total Reward: {episode_reward:.3f}")
            print(f"  Total RB allocation: {episode_total_rb_alloc}")
            print(f"  UE0 比例: {episode_total_rb_alloc[0] / episode_total_rb_alloc.sum() * 100:.1f}%")
            
            if episode_total_rb_alloc[3] >= episode_total_rb_alloc.sum() * 0.8:
                print(f"  ✅ 已学会优先分配给UE0!")
    
    # 最终评估
    print("\n" + "="*70)
    print("最终评估 (贪婪策略):")
    print("="*70)
    
    final_eval_metrics = evaluate_agent(agent, env, num_eval_episodes=3, 
                                       alpha_throughput=alpha_throughput,
                                       alpha_fairness=alpha_fairness)
    
    # 保存最终模型
    final_model_path = os.path.join(save_dir, 'final_model')
    agent.save_model(final_model_path)
    print(f"\n最终模型已保存到: {final_model_path}")
    return final_eval_metrics


if __name__ == "__main__":
    # if args.mode in ['simple', 'both']:
    #     print("\n" + "="*70)
    #     print("阶段1: 简化环境测试")
    #     print("="*70)
    #     success_simple = test_gpt2_resource_allocation()
    # else:
    #     success_simple = True
    
    if args.mode in ['real', 'both']:
        print("\n" + "="*70)
        print("阶段2: 真实环境测试（固定参数）")
        print("="*70)
        success_real = test_gpt2_real_env()
    elif args.mode == 'tradeoff':
        print("\n" + "="*70)
        print("吞吐率-公平性权衡实验")
        print("="*70)
        success_real = test_gpt2_real_env(
            alpha_throughput=args.alpha_throughput,
            alpha_fairness=args.alpha_fairness
        )
    elif args.mode == 'eval':
        env = UplinkEnvironment(
            min_ues=args.num_ues,
            max_ues=args.num_ues,
            M=args.num_rbs,
            T_steps=24,
            TTI=5e-4,
            buffer_size=10e9,
            L_sdu=args.L_sdu,
            p_a=args.packet_arrival,
            tbl_error_rate=0,
            cbl_error_rate=0,
            scheduling="language",
            language=True,
            alpha_throughput=args.alpha_throughput,
            alpha_fairness=args.alpha_fairness
        )
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        agent = GPT2DiscreteActionAgent(
            num_rbs=args.num_rbs,
            num_ues=args.num_ues,
            device=device
        )
        agent.load_model(args.load_bs_path)

        evaluate_agent(agent, env, num_eval_episodes=3, 
                       alpha_throughput=args.alpha_throughput,
                       alpha_fairness=args.alpha_fairness)
