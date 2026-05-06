"""
知识蒸馏实验: 将训练好的LLM模型蒸馏到Non-LLM模型
目的: 降低时延和计算开销，同时保持较好的性能
原理: 使用Teacher (LLM) 生成的动作序列作为Ground Truth (Hard Labels), 对Student (Transformer) 进行Supervised Fine-Tuning.
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import argparse
from typing import List, Dict, Tuple
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# 添加src目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from model import NonLLMPolicyModule, NonLLMValueModule
from env_core import UplinkEnvironment

# 导入teacher和student的agent类
from test_gpt2_ppocopy import GPT2DiscreteActionAgent, evaluate_agent_on_fixed_ues_llm
from test_non_llm_baseline import NonLLMAgent, evaluate_agent_on_fixed_ues, extract_features_from_env

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

parser = argparse.ArgumentParser()
parser.add_argument('--teacher_path', type=str, 
                    default='/home/zj-xz/data_trx/checkpoints/llm_dynamicU3-5_initbuff/episode_2100',
                    help='Teacher模型路径')
parser.add_argument('--llm_modelpath', type=str, 
                    default='/home/zj-xz/data_trx/Llama-3.2-1B',
                    help='LLM基础模型路径')
parser.add_argument('--exp_name', type=str, default='distilled_nonllm_U3-5_fixed', help='实验名称')
parser.add_argument('--num_distill_episodes', type=int, default=1000, help='蒸馏训练的episode数')
parser.add_argument('--alpha_policy', type=float, default=1.0, help='Policy蒸馏损失权重')
parser.add_argument('--alpha_value', type=float, default=0.5, help='Value蒸馏损失权重')
parser.add_argument('--batch_size', type=int, default=128, help='蒸馏batch size')
parser.add_argument('--learning_rate', type=float, default=3e-4, help='Student学习率')
parser.add_argument('--eval_interval', type=int, default=50, help='评估间隔')
parser.add_argument('--save_interval', type=int, default=500, help='保存间隔')
parser.add_argument('--min_ues', type=int, default=3, help='最小UE数量')
parser.add_argument('--max_ues', type=int, default=5, help='最大UE数量')
parser.add_argument('--num_rbs', type=int, default=5, help='RB数量')
parser.add_argument('--d_model', type=int, default=256, help='Student模型维度')
parser.add_argument('--num_layers', type=int, default=6, help='Student模型层数')
parser.add_argument('--eval_only', action='store_true', help='是否仅进行评估对比')
parser.add_argument('--checkpoint_path', type=str, default='checkpoints/distilled_nonllm_U3-5_fixed/ckpt_ep1000', help='仅评估时加载的学生模型路径')
args = parser.parse_args()


class DistillationDataset:
    """蒸馏数据集 - 从环境中采样state，收集teacher的输出"""
    def __init__(self, max_size=20000):
        self.states_vector_ue = []  # Non-LLM student用的UE特征
        self.states_vector_global = [] # Non-LLM student用的Global特征
        self.teacher_actions = []  # Teacher生成的动作序列(List[int])
        self.teacher_values = []  # Teacher的value输出
        self.current_ue_counts = []  # 每个state对应的UE数量
        self.max_size = max_size
    
    def add_sample(self, ue_features, global_features, action_ids, value, current_ue_count):
        """添加一个样本"""
        if len(self.states_vector_ue) >= self.max_size:
            self.states_vector_ue.pop(0)
            self.states_vector_global.pop(0)
            self.teacher_actions.pop(0)
            self.teacher_values.pop(0)
            self.current_ue_counts.pop(0)
        
        self.states_vector_ue.append(ue_features)
        self.states_vector_global.append(global_features)
        self.teacher_actions.append(action_ids)
        self.teacher_values.append(value)
        self.current_ue_counts.append(current_ue_count)
    
    def get_batch(self, batch_size):
        """随机采样一个batch"""
        if len(self.states_vector_ue) < batch_size:
            return None
        
        indices = np.random.choice(len(self.states_vector_ue), batch_size, replace=False)
        
        # 将features堆叠成numpy array (注意：因为dim固定，可以stack)
        # 但是UE数量不同，state matrix大小不同，不能直接stack成一个tensor
        # 需要按UE数量分组处理, 或者在这里只是返回list
        
        batch_ue_features = [self.states_vector_ue[i] for i in indices]
        batch_global_features = [self.states_vector_global[i] for i in indices]
        batch_actions = [self.teacher_actions[i] for i in indices]
        batch_values = np.array([self.teacher_values[i] for i in indices])
        batch_ue_counts = [self.current_ue_counts[i] for i in indices]
        
        return {
            'ue_features': batch_ue_features,
            'global_features': batch_global_features,
            'teacher_actions': batch_actions,
            'teacher_values': batch_values,
            'ue_counts': batch_ue_counts
        }
    
    def __len__(self):
        return len(self.states_vector_ue)


def collect_teacher_data(teacher_agent, env, num_episodes, dataset, max_ues):
    """从环境中采样，收集teacher的输出 (Offline Data Collection)"""
    print(f"\n收集Teacher数据 - {num_episodes} episodes...")
    teacher_agent.actor_model.eval()
    teacher_agent.value_model.eval()
    
    total_samples = 0
    
    for episode in tqdm(range(num_episodes), desc="Collecting Teacher Data"):
        state_dict, _ = env.reset()
        env.current_goal = None
        for ue in env.ues:
            ue.buffer = 10000
            
        done = False
        step_count = 0
        
        while not done and step_count < 24:
            # 1. 获取LLM Teacher需要的文本观测
            state_text = state_dict['bs_obs']
            
            # 2. 获取Non-LLM Student需要的向量观测
            ue_features, global_features = extract_features_from_env(env)
            current_ue_count = len(env.ues)
            
            # 3. Teacher Inference
            with torch.no_grad():
                # Value
                teacher_value = teacher_agent.compute_value([state_text])[0]
                
                # Policy (Select Action)
                # LLM outputs text e.g. "0,1,0..."
                actions, action_text, _, _ = teacher_agent.select_action(state_text, current_ue_count, is_eval=False)
                # 解析动作文本为ID列表
                # Teacher might output invalid text, we filter it
                parts = action_text.split(',')
                action_ids_list = []
                for p in parts:
                    p = p.strip()
                    if p.isdigit():
                        uid = int(p)
                        if uid < current_ue_count:
                             action_ids_list.append(uid)
                
                if len(action_ids_list) != env.M:
                    raise ValueError(f"Teacher输出的动作数量不正确: {action_text}")
            # 4. 存入Dataset
            dataset.add_sample(
                ue_features=ue_features,
                global_features=global_features,
                action_ids=action_ids_list,
                value=teacher_value,
                current_ue_count=current_ue_count
            )
            total_samples += 1
            
            # 5. Step Environment
            bs_actions = [[action_text]]
            step_info = env.step(ue_actions=None, bs_actions=bs_actions)
            done = step_info['done']
            state_dict = {'bs_obs': step_info['bs_obs']}
            step_count += 1
            
    print(f"数据收集完成! 总样本数: {len(dataset)}")


def distill_value_loss(student_outputs, teacher_targets):
    """MSE Loss for Value"""
    # student_outputs: [batch]
    # teacher_targets: [batch]
    return F.mse_loss(student_outputs, teacher_targets)

def train_distillation(student_agent, dataset, num_epochs, writer, save_dir):
    """训练循环"""
    print(f"\n开始蒸馏训练 - {num_epochs} epochs...")
    global_step = 0
    
    # 优化器
    actor_optimizer = student_agent.actor_optimizer
    value_optimizer = student_agent.value_optimizer
    
    for epoch in tqdm(range(num_epochs), desc="Distillation Training"):
        # 每个epoch随机采若干个batch进行训练
        # 假设每个epoch迭代次数根据dataset大小定，或者固定
        iters_per_epoch = max(len(dataset) // args.batch_size, 10)
        
        epoch_policy_loss = 0
        epoch_value_loss = 0
        
        for _ in range(iters_per_epoch):
            batch = dataset.get_batch(args.batch_size)
            if batch is None: continue
            
            # 按UE数量分组，因为Transformer处理变长输入需要padding或masking，
            # 这里为了简单和高效，不仅按Batch处理，也可以按UE Count Grouping处理
            ue_count_groups = {}
            for i, cnt in enumerate(batch['ue_counts']):
                if cnt not in ue_count_groups: ue_count_groups[cnt] = []
                ue_count_groups[cnt].append(i)
            
            total_loss_step = 0
            
            student_agent.actor_model.train()
            student_agent.value_model.train()
            
            # 对每组相同UE数量的数据进行Batch训练
            for cnt, indices in ue_count_groups.items():
                # 准备数据
                group_ue_feats = [batch['ue_features'][i] for i in indices]
                group_global_feats = [batch['global_features'][i] for i in indices]
                group_actions = [batch['teacher_actions'][i] for i in indices]
                group_values = [batch['teacher_values'][i] for i in indices]
                
                # 转Tensor (Batch stacking)
                # ue_features: [B, NumUE, Dim]
                ue_tensor = torch.from_numpy(np.stack(group_ue_feats)).to(student_agent.device)
                global_tensor = torch.from_numpy(np.stack(group_global_feats)).to(student_agent.device)
                value_targets = torch.tensor(group_values, dtype=torch.float32).to(student_agent.device)
                
                # --- 1. Value Network Update ---
                pred_values = student_agent.value_model(ue_tensor, global_tensor).squeeze(-1)
                value_loss = distill_value_loss(pred_values, value_targets)
                
                # --- 2. Policy Network Update (Sequence Generation SFT) ---
                # 目标序列构造: [BOS, UE1, SEP, UE2, SEP, ...]
                # 注意：Student Training期望 action_sequence 包含 BOS
                # 这样 input = seq[:-1], target = seq[1:]
                
                seq_batch = []
                for action_list in group_actions:
                    # 构造: BOS -> UE -> SEP -> UE -> SEP ...
                    full_seq = [student_agent.bos_id]
                    for idx, ue_id in enumerate(action_list):
                        full_seq.append(ue_id)
                        # 如果不是最后一个动作，加分隔符
                        # 实际上，通常我们生成固定长度序列：Action1, Sep, Action2, Sep...
                        # 环境做动作只需要 M 个UE ID
                        # 为了对应 max_new_tokens = 2*M (approx)
                        if idx < len(action_list) - 1:
                            full_seq.append(student_agent.separator_id)
                            
                    seq_batch.append(full_seq)
                
                # Pad sequences within this group (should be same length actually if M is fixed)
                # But double check length
                max_len = max(len(s) for s in seq_batch)
                padded_seqs = []
                for s in seq_batch:
                    padded_seqs.append(s + [student_agent.bos_id] * (max_len - len(s))) # Pad with anything, masked later?
                    # 其实 model.py 里的 compute_log_probs 并没有 mask padding
                    # 如果 M 固定， num_rbs 固定， 序列长度应该是固定的
                    # Length = 1(BOS) + M + (M-1) = 2M
                
                action_sequence_tensor = torch.tensor(seq_batch, dtype=torch.long, device=student_agent.device)
                
                # 计算NLL Loss
                # compute_log_probs_and_entropy 会内部切分 input/target
                log_probs, _ = student_agent.actor_model.compute_log_probs_and_entropy(
                    ue_tensor, global_tensor, action_sequence_tensor
                )
                
                # log_probs shape: [Batch] (Sum of log probs)
                # We want to maximize log_prob -> minimize -log_prob
                policy_loss = -log_probs.mean()
                
                # Combined Backward
                loss = args.alpha_policy * policy_loss + args.alpha_value * value_loss
                
                actor_optimizer.zero_grad()
                value_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(student_agent.actor_model.parameters(), 1.0)
                nn.utils.clip_grad_norm_(student_agent.value_model.parameters(), 1.0)
                actor_optimizer.step()
                value_optimizer.step()
                
                epoch_policy_loss += policy_loss.item() * len(indices)
                epoch_value_loss += value_loss.item() * len(indices)
                total_loss_step += loss.item() * len(indices)
                
            global_step += 1
            if global_step % 10 == 0:
                 writer.add_scalar('distill/policy_loss', epoch_policy_loss / args.batch_size, global_step) # Approximate
                 
        # End of Epoch
        avg_p_loss = epoch_policy_loss / (iters_per_epoch * args.batch_size)
        avg_v_loss = epoch_value_loss / (iters_per_epoch * args.batch_size)
        writer.add_scalar('distill_epoch/policy_loss', avg_p_loss, epoch)
        writer.add_scalar('distill_epoch/value_loss', avg_v_loss, epoch)
        
        # Eval & Save
        if (epoch + 1) % args.eval_interval == 0:
            print(f"\nDistill Epoch {epoch+1}: P-Loss={avg_p_loss:.4f}, V-Loss={avg_v_loss:.4f}")
            evaluate_student(student_agent, epoch, writer)
            
        if (epoch + 1) % args.save_interval == 0:
            student_agent.save_model(os.path.join(save_dir, f'ckpt_ep{epoch+1}'))
            
    writer.close()

def evaluate_student(agent, epoch, writer):
    results = evaluate_agent_on_fixed_ues(
        agent=agent,
        min_ues=args.min_ues,
        max_ues=args.max_ues,
        num_rbs=args.num_rbs,
        num_eval_episodes=5,
        alpha_throughput=1.0 # 评估时关注吞吐
    )
    for ue_cnt, res in results.items():
        writer.add_scalar(f'eval_UE{ue_cnt}/throughput', res['avg_throughput'], epoch)
        writer.add_scalar(f'eval_UE{ue_cnt}/reward', res['avg_reward'], epoch)


def main():
    print("="*60)
    print("Distillation Experiment Starts")
    print(f"Teacher: {args.teacher_path}")
    print(f"Student: NonLLM Transformer (d_model={args.d_model})")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. Load Teacher
    print("Loading Teacher...")
    teacher_agent = GPT2DiscreteActionAgent(num_rbs=args.num_rbs, max_ues=args.max_ues, device=device)
    teacher_agent.load_model(args.teacher_path)
    
    # 2. Init Student
    print("Initializing Student...")
    student_agent = NonLLMAgent(num_rbs=args.num_rbs, max_ues=args.max_ues, device=device)
    # Re-init optimizer for student with specific LR
    student_agent.actor_optimizer = optim.Adam(student_agent.actor_model.parameters(), lr=args.learning_rate)
    student_agent.value_optimizer = optim.Adam(student_agent.value_model.parameters(), lr=args.learning_rate)
    
    # === Evaluate Baselines BEFORE Training ===
    print("\n[Baseline Evaluation] Evaluating Teacher Model...")
    teacher_results = evaluate_agent_on_fixed_ues_llm(
        agent=teacher_agent,
        min_ues=args.min_ues,
        max_ues=args.max_ues,
        num_rbs=args.num_rbs,
        num_eval_episodes=3, 
        alpha_throughput=1.0,
        alpha_fairness=0.0
    )

    print("\n[Baseline Evaluation] Evaluating Undistilled Student...")
    baseline_results = evaluate_agent_on_fixed_ues(
        agent=student_agent,
        min_ues=args.min_ues,
        max_ues=args.max_ues,
        num_rbs=args.num_rbs,
        num_eval_episodes=3,
        alpha_throughput=1.0,
        alpha_fairness=0.0
    )

    if args.eval_only:
        if args.checkpoint_path:
            print(f"\n[Loading Checkpoint] Loading trained student from {args.checkpoint_path}...")
            # We need to create a new agent or reuse student_agent to load the distilled weights
            # To be safe, let's load it into 'student_agent' which currently holds random weights
            try:
                # Load logic similar to NonLLMAgent.load_model but handles potentially different saving structure
                # The save_model method in NonLLMAgent expects a directory with model.pt
                if os.path.isdir(args.checkpoint_path):
                    student_agent.load_model(args.checkpoint_path)
                elif os.path.isfile(args.checkpoint_path):
                    # Direct file load
                    checkpoint = torch.load(args.checkpoint_path, map_location=device)
                    student_agent.actor_model.load_state_dict(checkpoint['actor_state_dict'])
                    student_agent.value_model.load_state_dict(checkpoint['value_state_dict'])
                    print(f"Model loaded from file {args.checkpoint_path}")
                else:
                    print(f"Warning: Checkpoint path {args.checkpoint_path} not found.")
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
        else:
            print("Warning: --eval_only set but no --checkpoint_path provided. Evaluating Undistilled Student again as 'Distilled'.")

        distilled_results = evaluate_agent_on_fixed_ues(
            agent=student_agent,
            min_ues=args.min_ues,
            max_ues=args.max_ues,
            num_rbs=args.num_rbs,
            num_eval_episodes=3,
            alpha_throughput=1.0,
            alpha_fairness=0.0
        )
    else:
        # 3. Data Collection
        env = UplinkEnvironment(
            min_ues=args.min_ues, 
            max_ues=args.max_ues, 
            M=args.num_rbs,
            T_steps=24, 
            TTI=5e-4, # Ensure TTI matches for accurate throughput calc
            buffer_size=10e9,
            L_sdu=256,
            p_a=[0.63, 0.63, 0.63],
            tbl_error_rate=0,
            cbl_error_rate=0,
            scheduling="language",
            language=True,
            alpha_throughput=1,
            alpha_fairness=0
        ) 
        
        dataset = DistillationDataset()
        # Collect enough data
        collect_teacher_data(teacher_agent, env, num_episodes=50, dataset=dataset, max_ues=args.max_ues)
        
        # 4. Training
        log_dir = f'logs_distill/{args.exp_name}'
        save_dir = f'checkpoints/{args.exp_name}'
        writer = SummaryWriter(log_dir)
        
        train_distillation(student_agent, dataset, args.num_distill_episodes, writer, save_dir)
        
        # === Final Evaluation & Comparison ===
        print("\n[Final Evaluation] Evaluating Distilled Student...")
        distilled_results = evaluate_agent_on_fixed_ues(
            agent=student_agent,
            min_ues=args.min_ues,
            max_ues=args.max_ues,
            num_rbs=args.num_rbs,
            num_eval_episodes=3,
            alpha_throughput=1.0,
            alpha_fairness=0.0
        )

    print("\n" + "="*80)
    print("## Performance Comparison Summary")
    print(f"**Experiment**: {args.exp_name}")
    print(f"**Mode**: {'Evaluation Only' if args.eval_only else 'Training & Evaluation'}")

    print(f"**Distillation Episodes**: {args.num_distill_episodes} (Trained)")
    print("\n| Metric | UE Count | Teacher (LLM) | Undistilled Student | Distilled Student (Transformer) | Retention (%) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    
    for ue_count in range(args.min_ues, args.max_ues + 1):
        # Teacher
        t_thru = teacher_results[ue_count]['avg_throughput']
        t_fair = teacher_results[ue_count]['avg_fairness']
        t_rew = teacher_results[ue_count]['avg_reward']
        
        # Baseline Student
        b_thru = baseline_results[ue_count]['avg_throughput']
        b_fair = baseline_results[ue_count]['avg_fairness']
        b_rew = baseline_results[ue_count]['avg_reward']
        
        # Distilled Student
        d_thru = distilled_results[ue_count]['avg_throughput']
        d_fair = distilled_results[ue_count]['avg_fairness']
        d_rew = distilled_results[ue_count]['avg_reward']
        
        # Retention (Throughput)
        retention = (d_thru / t_thru * 100) if t_thru > 1e-6 else 0
        
        print(f"| **Throughput** (Mbps) | {ue_count} | {t_thru:.3f} | {b_thru:.3f} | **{d_thru:.3f}** | {retention:.1f}% |")
        print(f"| Fairness (Index) | {ue_count} | {t_fair:.3f} | {b_fair:.3f} | {d_fair:.3f} | - |")
        print(f"| Mean Reward | {ue_count} | {t_rew:.2f} | {b_rew:.2f} | {d_rew:.2f} | - |")
        print("|---|---|---|---|---|---|")

    print("\n" + "="*80)

if __name__ == "__main__":
    main()