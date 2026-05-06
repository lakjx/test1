import os
import torch
import numpy as np
import setproctitle
from env_core import UplinkEnvironment
from curriculum_manager import CurriculumManager
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from agent import Agent
from config import Config
from accelerate import Accelerator
from accelerate.utils import set_seed as accelerate_set_seed # Alias to avoid conflict

def evaluate_agent(bs_agent,ue_agent,args, eval_ue_counts, writer, global_episode):
    """
    在固定的环境下评估智能体的性能。

    :param agent: 要评估的 Agent 对象。
    :param args: 配置参数。
    :param eval_ue_counts: 一个列表，包含要在哪些固定的UE数量下进行评估，例如 [3, 5, 10]。
    :param writer: TensorBoard writer 对象，用于记录日志。
    :param global_episode: 当前的训练回合数，用作日志记录的x轴。
    """
    print(f"\n--- Running Evaluation at Episode {global_episode} ---")

    # 初始化BS和UE智能体  切换到评估模式
    bs_agent.actor_model.eval()  
    bs_agent.value_model.eval()
    ue_agent.actor_model.eval() if ue_agent else None
    ue_agent.value_model.eval() if ue_agent else None

    eval_goals = ["Balance Throughput and Fairness", "Maximize Fairness"]

    eval_results = {}

    with torch.no_grad():
        for u_count in eval_ue_counts:
            print(f"  Evaluating with U = {u_count}...")

            # 为当前评估创建一个固定的环境
            eval_env = UplinkEnvironment(
                min_ues=u_count, 
                max_ues=u_count,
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

            total_throughput = 0
            total_fairness = 0
            total_collisions = 0
            num_eval_episodes = 5 # 每个固定的U下跑5个回合取平均

            for _ in range(num_eval_episodes):
                cur_state_text, _ = eval_env.reset()
                done = False
                while not done:
                    # if ue_agent:
                    #     ue_action_info = ue_agent.select_action(
                    #         cur_state_text['ue_obs'],
                    #         constraint_type="ue_bitmap",
                    #         M=eval_env.M,
                    #         is_eval=True
                    #     )
                    #     ue_action_texts = ue_action_info['action_text']
                    # else:
                    #     ue_action_texts = None

                    bs_action_info  = bs_agent.select_action(
                        [cur_state_text['bs_obs']],
                        constraint_type="bs_ids",
                        M=eval_env.M,
                        max_ue_id=eval_env.U,
                        is_eval=True # 使用评估模式
                    )
                    bs_action_text = bs_action_info['action_text']
                    step_info = eval_env.step(ue_actions=None, bs_actions=[bs_action_text], ue_agent=ue_agent if ue_agent else None)
                    cur_state_text = {'ue_obs': step_info['ue_obs'], 'bs_obs': step_info['bs_obs']}
                    done = step_info['done']
                    total_collisions += step_info['statistics']['collision_rate']
                # 记录该回合的最终吞吐量和公平性
                s1 = np.sum([np.sum(bitlist) for bitlist in eval_env.bs.Recv.values()])
                final_throughput_mbps = s1 / eval_env.T / eval_env.TTI / 1e6
                total_throughput += final_throughput_mbps
                total_fairness += step_info['statistics']['sum_fairness_index']

            # 计算平均性能
            avg_throughput = total_throughput / num_eval_episodes
            avg_fairness = total_fairness / num_eval_episodes
            avg_collisions = total_collisions / num_eval_episodes /eval_env.T
            eval_results[u_count] = {'throughput': avg_throughput, 'fairness': avg_fairness, 'collisions': avg_collisions}

            if writer:
                writer.add_scalar(f"eval_U={u_count}/throughput_mbps", avg_throughput, global_episode)
                writer.add_scalar(f"eval_U={u_count}/fairness_index", avg_fairness, global_episode)
                writer.add_scalar(f"eval_U={u_count}/collision_rate", avg_collisions, global_episode)

            print(f"  Result for U = {u_count}: Avg Throughput = {avg_throughput:.3f} Mbps, Avg Fairness = {avg_fairness:.3f}, Avg Collisions = {avg_collisions:.3f}")

    # 切换回训练模式
    bs_agent.actor_model.train()
    bs_agent.value_model.train()
    ue_agent.actor_model.train() if ue_agent else None
    ue_agent.value_model.train() if ue_agent else None
    print("--- Evaluation Finished --- \n")
    return eval_results

def train(args):
    accelerator = Accelerator()
  
    log_dir =  os.path.join(args.log_dir, f"U{args.min_ues}-{args.max_ues}-M{args.m}-{args.exp_name}")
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

    # 初始化课程学习管理器
    # curriculum = CurriculumManager(args.num_episodes)
    
    # Initialize agent
    bs_agent = Agent(args,name="BS",accelerator=accelerator)
    ue_agent = Agent(args,name="UE",accelerator=accelerator)

    if args.load_bs_path:
        print(f"Loading BS model from {args.load_bs_path}...")
        bs_agent.load_model(args.load_bs_path)
    else:
        print("Initializing new BS model with LoRA adapters...")
        bs_agent.init_lora_adapters()
        if args.use_imitation_learning:
            bs_demonstrations = bs_agent.create_demonstration_data(env, num_demos=args.num_demos)
    
            # 等待所有进程完成demonstration生成
            accelerator.wait_for_everyone()
            
            bs_il_results = bs_agent.train_imitation_learning(
                bs_demonstrations, 
                num_epochs=args.il_epochs_bs,
                writer=writer,
                accelerator=accelerator
            )
            
            # 训练BS的价值函数
            bs_value_loss = bs_agent.train_value_function_on_demonstrations(
                bs_demonstrations,
                num_epochs=args.il_value_epochs_bs,
                writer=writer,
                accelerator=accelerator
            )

            ####Method2 添加demonstration数据########
            # print("Creating demonstration data...")
            # demonstrations = bs_agent.create_demonstration_data(env, num_demos=200)
            # bs_agent.add_demonstration_episodes(demonstrations)
            # print(f"Added {len(demonstrations)} demonstration episodes")
            
            # # 同步所有进程，确保demonstration数据添加完成
            # accelerator.wait_for_everyone()

    if args.load_ue_path:
        print(f"Loading UE model from {args.load_ue_path}...")
        ue_agent.load_model(args.load_ue_path)
    else:
        print("Initializing new UE model with LoRA adapters...")
        ue_agent.init_lora_adapters()

    # 定义评估参数
    EVAL_INTERVAL = args.eval_interval  
    EVAL_UE_COUNTS = [args.max_ues]

    total_step_counts = 0
    # if accelerator.is_main_process:
    #     evaluate_agent(bs_agent,None,args, EVAL_UE_COUNTS, writer, 1)
    # Training loop
    for episode in tqdm(range(args.num_episodes), desc="Training Episodes"):
        # 获取当前课程学习阶段
        # stage_name, stage_config = curriculum.get_current_stage(episode)
        
        # # 调整环境复杂度
        # curriculum.adjust_environment_complexity(env, stage_config)
        
        # # 获取阶段特定参数
        # stage_params = curriculum.get_stage_specific_params(stage_config)
        
        # 判断当前是否在预训练阶段（由课程学习决定）
        # is_pretrain_phase = curriculum.get_is_pretrain_phase(stage_config)
        is_pretrain_phase = True
        # Set episode count for all agents
        bs_agent.episode_count = episode
        ue_agent.episode_count = episode
        
        
        cur_state_text, _ = env.reset()
        done = False        
        episode_reward = {'ue': 0, 'bs': 0}

        #Per-episode metric accumulators
        ep_collirate, ep_fairness, ep_throughput = 0, 0, 0
        while not done: 
            # BS总是进行动作选择
            bs_action_info = bs_agent.select_action(
                [cur_state_text['bs_obs']], 
                constraint_type="bs_ids",
                M=env.M,
                max_ue_id=env.U
            )
            bs_action_text = bs_action_info['action_text']
            
            # 根据训练阶段决定UE的行为
            if is_pretrain_phase:
                ue_action_info = {
                    'action_text': [],
                    'action_sequence': [],
                    'log_prob': []
                }
                step_info = env.step(None, [bs_action_text])
            else:
                step_info = env.step(None, [bs_action_text],ue_agent)
                ue_action_info = step_info['ue_act_info']

            #Environment step
            # step_info = env.step(ue_action_texts, [bs_action_text])
            
            if accelerator.is_main_process:
                bs_action_char_counts = count_action_characters(bs_action_text[0])
                step_global_count = episode * env.T + env.episode_step
                
                # 记录BS动作字符分布
                for char, count in bs_action_char_counts.items():
                    writer.add_scalar(f"step_bs_action/count_{char}", count, step_global_count)
                
                # 记录环境统计信息
                step_stats = step_info['statistics']
                writer.add_scalar("step_env/avg_goodputs", step_stats['avg_goodputs'], step_global_count)
                writer.add_scalar("step_env/fairness_index", step_stats['fairness_index'], step_global_count)
                writer.add_scalar("step_env/sum_fairness_index", step_stats['sum_fairness_index'], step_global_count)
                writer.add_scalar("step_env/collisions", step_stats['collision_rate'], step_global_count)
                
                writer.add_scalar("step_rewards/bs_reward", step_info['bs_rewards'], step_global_count)
                writer.add_scalar("step_rewards/bs_priority_reward", step_stats['bs_priority_reward'], step_global_count)
                writer.add_scalar("step_rewards/bs_throughput_reward", step_stats['bs_throughput_reward'], step_global_count)
                writer.add_scalar("step_rewards/bs_jfi_reward", step_stats['bs_jfi_reward'], step_global_count)
                writer.add_scalar("step_rewards/ue_bonus_reward", step_stats['ue_bonus_reward'], step_global_count)
                if not is_pretrain_phase and step_info['ue_rewards']:
                    writer.add_scalar("step_rewards/ue_reward_sum", np.sum(step_info['ue_rewards']), step_global_count)
                    writer.add_scalar("step_rewards/ue_reward_avg", np.mean(step_info['ue_rewards']), step_global_count)

                token_log_probs = bs_action_info.get('token_log_probs', None)
                if token_log_probs.dim() > 1:
                        token_log_probs = token_log_probs.flatten()
                        token_log_probs = token_log_probs.tolist()
                if token_log_probs is not None: #记录每个位置token对应的text和log_prob
                    token_txt = list(map(lambda x: x.replace(" ", ""), bs_action_text[0]))
                    for i, token_log_prob in enumerate(token_log_probs):
                        writer.add_scalar(f"token_stats/logprob_location_{i}", token_log_prob, step_global_count)
                        token_text = token_txt[i]
                        if token_text != ",":
                            writer.add_scalar(f"token_stats/token_location_{i}", int(token_txt[i]), step_global_count)

            next_state_text = step_info['ue_obs'], step_info['bs_obs']
            bs_reward = step_info['bs_rewards']
            ue_rewards = step_info['ue_rewards']
            done = step_info['done']

            # BS总是存储经验（无论是否在预训练阶段）
            bs_agent.store_experience(
                state=cur_state_text['bs_obs'],
                action_text=bs_action_info['action_text'],
                action_sequence=bs_action_info['action_sequence'],
                log_prob=bs_action_info['log_prob'],
                reward=bs_reward,
                next_state=next_state_text[1],
                done=done
            )
            
            # UE只在正常训练阶段存储经验
            if not is_pretrain_phase:
                ue_agent.store_experience_multiple(
                    states=step_info['cur_ue_obs'],
                    action_texts=ue_action_info['action_text'],
                    action_sequences=ue_action_info['action_sequence'],
                    log_probs=ue_action_info['log_prob'],
                    rewards=ue_rewards,
                    next_states=step_info['ue_obs'],
                    dones=done
                )

            step_stat = step_info['statistics']
            
            ep_fairness += step_stat['fairness_index']
            ep_throughput += step_stat['avg_goodputs']
            ep_collirate += step_stat['collision_rate']
            ep_total_rbg_u = step_stat['total_rbg_u'] if done else None
            
            total_step_counts += 1
            cur_state_text = {'ue_obs': next_state_text[0], 'bs_obs': next_state_text[1]}
            # UE奖励：只在正常训练阶段累计，预训练阶段设为0
            if not is_pretrain_phase:
                episode_reward['ue'] += np.sum(ue_rewards)
            else:
                episode_reward['ue'] = 0  # 预训练阶段UE不参与训练，奖励设为0
            episode_reward['bs'] += bs_reward
        
        # Update agents based on training phase
        # Synchronize update decisions across all processes
        bs_should_update = False
        ue_should_update = False
        
        # BS总是进行更新（无论是否在预训练阶段）
        if is_pretrain_phase:
            bs_should_update = bs_agent.should_update(update_frequency=1, min_episodes_for_update=args.min_episodes_for_update)
        else:
            bs_should_update = bs_agent.should_update(
                update_frequency=args.update_frequency_bs,
                min_episodes_for_update=args.min_episodes_for_update
            )
            # UE只在正常训练阶段检查是否需要更新
            ue_should_update = ue_agent.should_update(
                update_frequency=args.update_frequency_ue,
                min_episodes_for_update=args.min_episodes_for_update
            )
        
        training_progress = min(1.0, episode / args.num_episodes)
        demo_ratio = max(0.1, 0.6 * (1.0 - training_progress))*0  # 从60%逐渐减少到10%

        # Perform updates if needed
        if bs_should_update:
            bsTrainResult = bs_agent.train_ppo_from_buffer(demo_ratio=demo_ratio)
            if accelerator.is_main_process and bsTrainResult:
                writer.add_scalar("train/bs_policy_loss", bsTrainResult['policy_loss'], episode)
                writer.add_scalar("train/bs_value_loss", bsTrainResult['value_loss'], episode)
                writer.add_scalar("train/bs_entropy_loss", bsTrainResult['entropy_loss'], episode)
        
        if not is_pretrain_phase and ue_should_update:
            ueTrainResult = ue_agent.train_ppo_from_buffer()
            if accelerator.is_main_process and ueTrainResult:
                writer.add_scalar("train/ue_policy_loss", ueTrainResult['policy_loss'], episode)
                writer.add_scalar("train/ue_value_loss", ueTrainResult['value_loss'], episode)
                writer.add_scalar("train/ue_entropy_loss", ueTrainResult['entropy_loss'], episode)

        # Synchronize all processes after training updates
        accelerator.wait_for_everyone()

        #-- LOGGING: End of episode summary --#
        s1 = np.sum([np.sum(bitlist) for bitlist in env.bs.Recv.values()])
        final_throughput_mbps = s1 / env.T / env.TTI / 1e6
        if  accelerator.is_main_process and (episode + 1) % args.log_interval == 0:
            writer.add_scalar("episode/reward_ue", episode_reward['ue'], episode)
            writer.add_scalar("episode/reward_bs", episode_reward['bs'], episode)
            writer.add_scalar("episode/avg_fairness_index", ep_fairness / env.T, episode)
            writer.add_scalar("episode/final_throughput_mbps", final_throughput_mbps, episode)
            writer.add_scalar("episode/collision_rate", ep_collirate / env.T, episode)
            if ep_total_rbg_u is not None:
                for ue_id in range(env.U):
                    writer.add_scalar(f"episode/total_rbg_u/UE_{ue_id}", ep_total_rbg_u[ue_id], episode)
                writer.add_scalar("episode/sum_allocated_rbs", sum(ep_total_rbg_u), episode)
        if accelerator.is_main_process:
            phase_indicator = "[PRETRAIN]" if is_pretrain_phase else "[NORMAL]"
            print(f"\n{phase_indicator} Episode {episode + 1} Summary | "
                f"Throughput: {final_throughput_mbps:.3f} Mbps | "
                f"Fairness: {ep_fairness/env.T:.3f} | "
                f"BS Reward: {episode_reward['bs']:.2f} | "
                f"UE Reward: {episode_reward['ue']:.2f} | ")
            goodput_by_ue = np.array([np.sum(bitlist) for bitlist in env.bs.Recv.values()]) / env.T / env.TTI / 1e6
            print(f"Goodput by UE: {[f'{gp:.3f}' for gp in goodput_by_ue]} Mbps")

            if hasattr(bs_agent, 'actor_optimizer') and bs_agent.actor_optimizer:
                current_bs_actor_lr = bs_agent.actor_optimizer.param_groups[0]['lr']
                writer.add_scalar("learning_rate/bs_actor_lr", current_bs_actor_lr, episode)
            
            if hasattr(bs_agent, 'critic_optimizer') and bs_agent.critic_optimizer:
                current_bs_critic_lr = bs_agent.critic_optimizer.param_groups[0]['lr']
                writer.add_scalar("learning_rate/bs_critic_lr", current_bs_critic_lr, episode)
            
            # 记录UE agent的学习率（如果不在预训练阶段）
            if not is_pretrain_phase:
                if hasattr(ue_agent, 'actor_optimizer') and ue_agent.actor_optimizer:
                    current_ue_actor_lr = ue_agent.actor_optimizer.param_groups[0]['lr']
                    writer.add_scalar("learning_rate/ue_actor_lr", current_ue_actor_lr, episode)
                
                if hasattr(ue_agent, 'critic_optimizer') and ue_agent.critic_optimizer:
                    current_ue_critic_lr = ue_agent.critic_optimizer.param_groups[0]['lr']
                    writer.add_scalar("learning_rate/ue_critic_lr", current_ue_critic_lr, episode)
        
        if accelerator.is_main_process and (episode + 1) % EVAL_INTERVAL == 0:
            if not is_pretrain_phase:
                evaluate_agent(bs_agent,ue_agent,args, EVAL_UE_COUNTS, writer, episode + 1)
            else:
                evaluate_agent(bs_agent,None,args, EVAL_UE_COUNTS, writer, episode + 1)
        
        # Synchronize before model saving
        accelerator.wait_for_everyone()

        # 保存模型
        if (episode + 1) % args.save_interval == 0:
            save_path = os.path.join(args.save_model_path, args.exp_name, f"episode_{episode + 1}")
            bs_agent.save_model(os.path.join(save_path, "bs_agent"))
            # 只在正常训练阶段才保存UE模型
            if not is_pretrain_phase:
                ue_agent.save_model(os.path.join(save_path, "ue_agent"))

    writer.close() if accelerator.is_main_process else None

def count_action_characters(action_text):
    """
    统计BS动作文本中每个字符的出现次数
    
    Args:
        action_text: BS的动作文本，例如 "0,1,2,0,1"
    
    Returns:
        dict: 字符计数字典，例如 {'0': 2, '1': 2, '2': 1, ',': 4}
    """
    if not action_text:
        return {}
    
    ue_id_counts = {}
    if ',' in action_text:
        # 假设格式为 "0,1,2,0,1"
        ue_ids = action_text.split(',')
        for ue_id in ue_ids:
            ue_id = ue_id.strip()
            if ue_id.isdigit():
                ue_id_counts[f"ue_{ue_id}"] = ue_id_counts.get(f"ue_{ue_id}", 0) + 1
    
    # 合并字符计数和UE ID计数
    result = { **ue_id_counts }

    return result
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

if __name__ == "__main__":
    # set_seed(1113) 
    accelerate_set_seed(1113)  # Use accelerate's set_seed for compatibility

    args = Config().parse_args()
    setproctitle.setproctitle(f"llm4mac-{args.exp_name}")
    train(args)