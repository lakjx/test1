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
from peft import PeftModel
import sys
import os

# 添加src目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from model import AlternatingLogitsProcessor, ValueHeadModuleFn
from env_core import UplinkEnvironment
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--mode', type=str, default='tradeoff', choices=['simple', 'real', 'both', 'tradeoff'],
                    help='测试模式: simple(简化环境), real(真实环境), both(都测试), tradeoff(吞吐率-公平性权衡)')
parser.add_argument('--alpha_throughput', type=float, default=1.0, help='吞吐率权重 (0-1)')
parser.add_argument('--alpha_fairness', type=float, default=0.4, help='公平性权重 (0-1)')
parser.add_argument('--exp_name', type=str, default='llm_dynamicU3-5',help='实验名称，用于日志和模型保存')
parser.add_argument('--llm_modelpath', type=str, default='/home/zj-xz/data_trx/Llama-3.2-1B', help='LLM模型路径')
parser.add_argument('--eval_interval', type=int, default=50, help='评估间隔 (episode数)')
parser.add_argument('--save_interval', type=int, default=500, help='模型保存间隔 (episode数)')
parser.add_argument('--update_frequency', type=int, default=40, help='PPO更新频率 (episode数)')
parser.add_argument('--train_episodes', type=int, default=4000, help='训练总episode数')
parser.add_argument('--min_ues', type=int, default=3, help='最小UE数量（动态环境）')
parser.add_argument('--max_ues', type=int, default=5, help='最大UE数量（动态环境）')
args = parser.parse_args()


class GPT2DiscreteActionAgent:
    """基于GPT2的离散动作Agent - 支持动态UE环境"""
    def __init__(self, num_rbs, max_ues, device='cuda'):
        self.device = device
        self.num_rbs = num_rbs
        self.max_ues = max_ues  # 最大UE数量，用于token vocab
        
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
            # use_bf16=False,
        )
        # 添加LoRA到value model
        self.value_model.backbone = get_peft_model(self.value_model.backbone, lora_config)
        self.value_model.to(device)
        
        # 缓存number_token_ids，每次使用时创建新的logits_processor
        self.number_token_ids = self.tokenizer.convert_tokens_to_ids([str(i) for i in range(max_ues)])
        
        # PPO参数 - 与agent.py保持一致
        self.actor_lr = 1e-5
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
    
    def select_action(self, state_text, current_ue_count, is_eval=False):
        """选择动作 - 使用AlternatingLogitsProcessor
        
        Args:
            state_text: 状态文本
            current_ue_count: 当前episode的实际UE数量
            is_eval: 是否为评估模式
        """
        inputs = self.tokenizer(state_text, return_tensors='pt', padding=True)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        prompt_len = input_ids.shape[1]
        
        # 根据当前实际UE数量动态创建number_token_ids，只允许生成有效的UE ID
        current_number_token_ids = self.tokenizer.convert_tokens_to_ids(
            [str(i) for i in range(current_ue_count)]
        )
        
        # 每次都创建新的logits_processor，避免状态累积
        logits_processor = AlternatingLogitsProcessor(
            tokenizer=self.tokenizer,
            number_token_ids=current_number_token_ids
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
            # 过滤掉超出当前UE范围的ID
            actions = [a if 0 <= a < current_ue_count else 0 for a in actions]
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
                    input_ids, attention_mask, action_tokens, valid_ue_count=current_ue_count
                )
            
            return actions, action_text, action_tokens, log_prob.squeeze()
    
    def compute_log_probs_and_entropy(self, input_ids, attention_mask, target_sequences, valid_ue_count=None):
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
        
        # --- 关键修复：应用 Mask 屏蔽非法 UE 的 Logits ---
        if valid_ue_count is not None:
            # 获取所有数字 token ID
            all_num_ids = self.tokenizer.convert_tokens_to_ids([str(i) for i in range(self.max_ues)])
            # 找出当前非法的 token ID (>= valid_ue_count)
            invalid_ue_ids = all_num_ids[valid_ue_count:]
            
            if len(invalid_ue_ids) > 0:
                target_logits[:, :, invalid_ue_ids] = float('-inf')
        # -----------------------------------------------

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
        
        # 修复：0 * -inf = nan。当 target_logits 包含 -inf 时（被 mask），
        # log_probs_all 也会是 -inf，probs 是 0。probs * log_probs 导致 nan。
        # 即使使用 nan_to_num，backward gradient 也可能为 NaN。
        # 解决方案：构造 safe_log_probs，将 -inf 替换为 0 (因为对应 probs=0)
        
        is_neg_inf = torch.isinf(log_probs_all) & (log_probs_all < 0)
        log_probs_safe = log_probs_all.clone()
        log_probs_safe[is_neg_inf] = 0.0
        
        p_log_p = probs * log_probs_safe
        # p_log_p = torch.nan_to_num(p_log_p, nan=0.0) #此行不再需要
        
        entropy = -p_log_p.sum(dim=-1)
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
        
        # Check for NaNs in values immediately
        if torch.isnan(values).any() or torch.isinf(values).any():
             print("Warning: NaNs/Infs detected in computed values!")
             values = torch.nan_to_num(values, nan=0.0, posinf=1.0, neginf=-1.0) # Emergency fix

        return values.cpu().numpy()
    
    def store_experience(self, state_text, actions, action_text, action_tokens, log_prob, reward, next_state_text, done, current_ue_count):
        """存储经验"""
        self.episode_buffer.append({
            'state': state_text,
            'actions': actions,
            'action_text': action_text,
            'action_tokens': action_tokens.detach().cpu() if action_tokens is not None else None,
            'log_prob': log_prob.detach() if log_prob is not None else None,
            'reward': reward,
            'next_state': next_state_text,
            'done': done,
            'current_ue_count': current_ue_count  # 保存当时的UE数量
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
    
    def check_grads(self, model):
        """检查梯度是否包含NaN/Inf"""
        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    print(f"Gradient NaN/Inf detected in {name}")
                    return True
        return False

    def update_policy_batch(self, batch):
        """更新策略网络 - 按UE数量分组处理以确保动作空间一致"""
        self.actor_model.train()
        
        # 按current_ue_count分组
        ue_count_groups = {}
        for i, exp in enumerate(batch):
            ue_count = exp['current_ue_count']
            if ue_count not in ue_count_groups:
                ue_count_groups[ue_count] = []
            ue_count_groups[ue_count].append((i, exp))
        
        total_policy_loss = 0.0
        total_entropy = 0.0
        total_samples = 0
        
        # 对每个UE数量组分别处理
        for ue_count, group in ue_count_groups.items():
            indices, exps = zip(*group)
            
            states = [exp['state'] for exp in exps]
            old_log_probs = torch.stack([exp['log_prob'] for exp in exps]).to(self.device)
            advantages = torch.tensor([exp['advantage'] for exp in exps], dtype=torch.float32, device=self.device)
            
            # 准备action_tokens
            action_tokens_list = [exp['action_tokens'] for exp in exps]
            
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
            
            # 计算当前log_probs（注意：这里仍然不使用logits_processor，因为action已经是固定的）
            # 修复：传入 valid_ue_count 以确保 logits 与 inference 时一致
            cur_log_probs, entropies = self.compute_log_probs_and_entropy(
                input_ids, attention_mask, action_tokens_tensor, valid_ue_count=ue_count
            )
            
            log_ratio = cur_log_probs - old_log_probs
            
            # Check for NaNs in log_probs
            if torch.isnan(log_ratio).any():
                print("Warning: NaNs in log_ratio! Skipping batch.")
                return 0.0, 0.0

            log_ratio = torch.clamp(log_ratio, min=-10, max=10) # 限制比率在 exp(-20) ~ exp(20) 之间
            ratio = torch.exp(log_ratio)
            
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
            
            # Use mean instead of sum, and check for NaNs
            loss_v = -torch.min(surr1, surr2)
            if torch.isnan(loss_v).any():
                 print("Warning: NaNs in PPO loss terms! Skipping.")
                 return 0.0, 0.0
            
            group_policy_loss = id(loss_v.sum()) # Just to use it? No
            group_policy_loss = loss_v.sum()
            
            group_entropy = entropies.sum()
            
            total_policy_loss += group_policy_loss
            total_entropy += group_entropy
            total_samples += len(exps)
        
        if total_samples == 0:
            return 0.0, 0.0

        # 平均损失
        policy_loss = total_policy_loss / total_samples
        entropy_loss = -total_entropy / total_samples * self.entropy_coef
        
        # 修复：将entropy_loss加入total_loss，并添加NaN检查
        total_loss = policy_loss
        
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"Warning: Policy Loss is {policy_loss.item()}, Entropy Loss is {entropy_loss.item()}. Total Loss is NaN/Inf. Skipping update.")
            self.actor_optimizer.zero_grad() # Clear grads just in case
            return policy_loss.item(), entropy_loss.item()
        
        self.actor_optimizer.zero_grad()
        total_loss.backward()
        
        if self.check_grads(self.actor_model):
            print("Skipping actor update due to NaN/Inf gradients.")
            self.actor_optimizer.zero_grad()
            return policy_loss.item(), entropy_loss.item()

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
        
        if torch.isnan(value_loss) or torch.isinf(value_loss):
            print(f"Warning: Value Loss is {value_loss.item()}. Skipping update.")
            self.value_optimizer.zero_grad()
            return value_loss.item()

        self.value_optimizer.zero_grad()
        value_loss.backward()

        if self.check_grads(self.value_model):
            print("Skipping value update due to NaN/Inf gradients.")
            self.value_optimizer.zero_grad()
            return value_loss.item()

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


def evaluate_agent_on_fixed_ues_llm(agent, min_ues, max_ues, num_rbs, num_eval_episodes=3, 
                                    alpha_throughput=1.0, alpha_fairness=0.0):
    """
    在不同固定UE数量下评估LLM agent性能（与Non-LLM评估函数一致）
    
    Args:
        agent: GPT2DiscreteActionAgent实例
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
            
            # 逐步执行episode
            for step in range(24):  # 固定24步
                state_text = state_dict['bs_obs']
                # 获取当前实际UE数量
                current_ue_count = len(eval_env.ues)
                actions, action_text, _, _ = agent.select_action(state_text, current_ue_count, is_eval=True)
                bs_actions = [[action_text]]
                step_info = eval_env.step(ue_actions=None, bs_actions=bs_actions)
                
                reward = step_info['bs_rewards']
                episode_reward += reward
                
                done = step_info['done']
                state_dict = {'bs_obs': step_info['bs_obs']}
                step_count += 1
                
                if done:
                    break
            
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
    
    # 创建真实环境（与Non-LLM baseline一致）- 动态UE
    env = UplinkEnvironment(
        min_ues=args.min_ues,
        max_ues=args.max_ues,  # 动态UE范围
        M=5,
        T_steps=24,
        TTI=5e-4,
        buffer_size=10e9,
        L_sdu=256,
        p_a=[0.63, 0.63, 0.63],  # 相同的包到达率（与Non-LLM一致）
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
        max_ues=args.max_ues,  # 使用max_ues以支持动态环境
        device=device
    )
    
    writer = SummaryWriter(log_dir=f'logs_137_v3/{args.exp_name}')
    
    num_episodes = args.train_episodes
    update_frequency = args.update_frequency
    eval_frequency = args.eval_interval  # 每50个episode评估一次
    save_frequency = args.save_interval  # 每200个episode保存一次模型
    
    # 更新学习率调度器的总步数
    agent.max_training_steps = num_episodes
    agent.actor_scheduler = CosineAnnealingLR(agent.actor_optimizer, T_max=num_episodes, eta_min=1e-6)
    agent.value_scheduler = CosineAnnealingLR(agent.value_optimizer, T_max=num_episodes, eta_min=1e-6)
    
    # 创建保存目录
    save_dir = f'checkpoints/{args.exp_name}'
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n开始训练 {num_episodes} episodes...")
    print(f"更新频率: 每 {update_frequency} episodes")
    print(f"评估频率: 每 {eval_frequency} episodes")
    print(f"保存频率: 每 {save_frequency} episodes")
    print(f"模型保存路径: {save_dir}")
    
    for episode in tqdm(range(num_episodes), desc="Training LLaMA on Real Env"):
        # Reset环境
        state_dict, _ = env.reset()
        env.current_goal = None  # 与Non-LLM baseline一致
        for i, ue in enumerate(env.ues):
            # ue.spec_eff = [0.45, 1.0, 0.85, 2.0, 0.15][i]
            ue.buffer = 10000  
        
        episode_experiences = []
        episode_total_rb_alloc = np.zeros(5)
        
        for step in range(env.T):
            # 获取当前状态文本
            state_text = state_dict['bs_obs']
            
            # 获取当前实际UE数量
            current_ue_count = len(env.ues)
            
            # 选择动作
            actions, action_text, action_tokens, log_prob = agent.select_action(state_text, current_ue_count)
            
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
                'done': done,
                'current_ue_count': current_ue_count  # 保存UE数量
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
        
        # 定期评估（在多个固定UE数量下评估）
        if (episode + 1) % eval_frequency == 0:
            eval_results = evaluate_agent_on_fixed_ues_llm(
                agent=agent,
                min_ues=args.min_ues,
                max_ues=args.max_ues,
                num_rbs=5,
                num_eval_episodes=3,
                alpha_throughput=alpha_throughput,
                alpha_fairness=alpha_fairness
            )
            
            # 记录每个UE数量下的指标
            for ue_count, metrics in eval_results.items():
                writer.add_scalar(f'eval_UE{ue_count}/throughput', metrics['avg_throughput'], episode)
                writer.add_scalar(f'eval_UE{ue_count}/fairness', metrics['avg_fairness'], episode)
                writer.add_scalar(f'eval_UE{ue_count}/reward', metrics['avg_reward'], episode)
        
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
            
            if episode_total_rb_alloc[0] >= episode_total_rb_alloc.sum() * 0.8:
                print(f"  ✅ 已学会优先分配给UE0!")
    
    # 最终评估（在多个固定UE数量下评估）
    print("\n" + "="*70)
    print("最终评估 (贪婪策略):")
    print("="*70)
    
    final_eval_results = evaluate_agent_on_fixed_ues_llm(
        agent=agent,
        min_ues=args.min_ues,
        max_ues=args.max_ues,
        num_rbs=5,
        num_eval_episodes=10,
        alpha_throughput=alpha_throughput,
        alpha_fairness=alpha_fairness
    )
    
    # 保存最终模型
    final_model_path = os.path.join(save_dir, 'final_model')
    agent.save_model(final_model_path)
    print(f"\n最终模型已保存到: {final_model_path}")
    
    writer.close()
    
    return final_eval_results


if __name__ == "__main__":
    #训练
    success_real = test_gpt2_real_env(
            alpha_throughput=args.alpha_throughput,
            alpha_fairness=args.alpha_fairness
        )
    #加载模型测试
    # os.environ["CUDA_VISIBLE_DEVICES"] = "7"
    # agent = GPT2DiscreteActionAgent(
    #     num_rbs=5,
    #     max_ues=args.max_ues,  # 使用max_ues以支持动态环境
    #     device='cuda' if torch.cuda.is_available() else 'cpu'
    # )
    # model_load_path = f'/home/zj-xz/data_trx/checkpoints/llm_dynamicU3-5/episode_600'
    # agent.load_model(model_load_path)
    # eval_results = evaluate_agent_on_fixed_ues_llm(
    #     agent=agent,
    #     min_ues=5,
    #     max_ues=5,
    #     num_rbs=5,
    #     num_eval_episodes=3,
    #     alpha_throughput=args.alpha_throughput,
    #     alpha_fairness=args.alpha_fairness
    # )
