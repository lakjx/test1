import os
import torch
import numpy as np
import random
import json
import time
from datetime import datetime
from env_core import UplinkEnvironment
from agent import Agent
from config import Config
from accelerate import Accelerator

def set_random_seeds(seed):
    """固定所有随机种子以确保实验可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seeds set to {seed}")


def test_baseline_method(method, args, scenario, num_trials=3):
    """测试基线方法"""
    print(f"\n--- Testing {method.upper()} ---")
    
    method_results = []
    eval_env = UplinkEnvironment(
                min_ues=scenario['min_ues'],
                max_ues=scenario['max_ues'],
                M=scenario['M'],
                T_steps=args.t_steps,
                TTI=args.tti,
                buffer_size=10e9,
                L_sdu=scenario['sdu_size'],
                p_a=scenario['pa'],
                tbl_error_rate=0.001,
                cbl_error_rate=args.cbl_error_rate,
                scheduling=method,
                language=False
            )

    for trial in range(num_trials):        
        trial_collisions = 0
        eval_env.reset()
        for step in range(eval_env.T):
            ue_actions = [eval_env.ues[i].action_space.sample() for i in range(eval_env.U)]
            bs_actions = eval_env.bs.action_space.sample()
            step_info = eval_env.step(ue_actions, bs_actions)
            trial_collisions += step_info['statistics']['collision_rate']
            
            if step_info['done']:
                break
        
        # 计算最终吞吐量
        s1 = np.sum([np.sum(bitlist) for bitlist in eval_env.bs.Recv.values()])
        final_throughput_mbps = s1 / eval_env.T / eval_env.TTI / 1e6
        
        trial_result = {
            'throughput': final_throughput_mbps,
            'fairness': step_info['statistics']['sum_fairness_index'],
            'collision_rate': trial_collisions / args.t_steps,
            'trial': trial + 1,
        }
        
        method_results.append(trial_result)
        print(f"  Throughput: {final_throughput_mbps:.3f} Mbps, "
              f"Fairness: {step_info['statistics']['sum_fairness_index']:.3f}")
    
    # 计算统计结果
    throughputs = [r['throughput'] for r in method_results]
    fairness_scores = [r['fairness'] for r in method_results]
    collision_rates = [r['collision_rate'] for r in method_results]
    
    return {
        'avg_throughput': np.mean(throughputs),
        'std_throughput': np.std(throughputs),
        'avg_fairness': np.mean(fairness_scores),
        'std_fairness': np.std(fairness_scores),
        'avg_collision_rate': np.mean(collision_rates),
        'std_collision_rate': np.std(collision_rates),
        'raw_results': method_results
    }


def test_llm_agent(bs_agent, ue_agent, eval_env, num_trials=5):
    """测试LLM智能体方法"""
    print(f"\n--- Testing LLM Agent Method ---")
    print(f"Number of trials: {num_trials}")
    print(f"Environment: U={eval_env.U}, M={eval_env.M}, T={eval_env.T}")
        
    # 设置为评估模式
    bs_agent.actor_model.eval()
    bs_agent.value_model.eval()
    ue_agent.actor_model.eval() if ue_agent else None
    ue_agent.value_model.eval() if ue_agent else None

    
    results = {
        'throughput': [],
        'fairness': [],
        'collision_rate': [],
        'avg_goodput': []
    }
    
    with torch.no_grad():
        for trial in range(num_trials):
            print(f"  Trial {trial + 1}/{num_trials}")
            
            # 重置环境但不重新设置随机种子
            cur_state_text, _ = eval_env.reset()
            
            trial_fairness = 0
            trial_collisions = 0
            trial_goodput = 0
            total_steps = 0
            
            done = False
            while not done:
                if ue_agent:
                    ue_action_info = ue_agent.select_action(
                        cur_state_text['ue_obs'],
                        constraint_type="ue_bitmap",
                        M=eval_env.M,
                        is_eval=True
                    )
                    ue_action_texts = ue_action_info['action_text']
                else:
                    ue_action_texts = None
                
                # BS智能体选择动作
                bs_action_info = bs_agent.select_action(
                    [cur_state_text['bs_obs']],
                    constraint_type="bs_ids",
                    M=eval_env.M,
                    max_ue_id=eval_env.U,
                    is_eval=True # 使用评估模式
                )
                bs_action_text = bs_action_info['action_text']
                step_info = eval_env.step(ue_actions=ue_action_texts, bs_actions=[bs_action_text])
                cur_state_text = {'ue_obs': step_info['ue_obs'], 'bs_obs': step_info['bs_obs']}
                done = step_info['done']
                
                # 累计统计 - 使用与训练中evaluate_agent完全一致的指标
                trial_goodput += step_info['statistics']['avg_goodputs']
                trial_fairness += step_info['statistics']['sum_fairness_index']  # 与evaluate_agent保持一致
                trial_collisions += step_info['statistics']['collision_rate']
                total_steps += 1
            
            # 计算最终吞吐量 - 与训练中evaluate_agent保持一致
            s1 = np.sum([np.sum(bitlist) for bitlist in eval_env.bs.Recv.values()])
            final_throughput_mbps = s1 / eval_env.T / eval_env.TTI / 1e6
            
            # 记录试验结果
            results['throughput'].append(final_throughput_mbps)
            results['fairness'].append(trial_fairness / total_steps)
            results['collision_rate'].append(trial_collisions / total_steps)
            results['avg_goodput'].append(trial_goodput / total_steps)
            
            print(f"    Throughput: {final_throughput_mbps:.3f} Mbps, "
                  f"Fairness: {trial_fairness / total_steps:.3f}, "
                  f"Collision Rate: {trial_collisions / total_steps:.3f}")
    
    # 计算统计结果
    avg_results = {}
    std_results = {}
    for key in results:
        avg_results[key] = np.mean(results[key])
        std_results[key] = np.std(results[key])
    
    print(f"--- LLM Test Summary ---")
    print(f"Average Throughput: {avg_results['throughput']:.3f} ± {std_results['throughput']:.3f} Mbps")
    print(f"Average Fairness: {avg_results['fairness']:.3f} ± {std_results['fairness']:.3f}")
    print(f"Average Collision Rate: {avg_results['collision_rate']:.3f} ± {std_results['collision_rate']:.3f}")
    
    return avg_results, std_results, results


def test_llm_error_rates(bs_agent, ue_agent, args, num_trials=3):
    """测试LLM agent在不同tbl_error_rate下的性能"""
    print(f"\n{'='*80}")
    print("Testing LLM Agent Performance under Different TBL Error Rates")
    print(f"{'='*80}")
    
    # 测试不同的error rates
    error_rates = [0,0.001, 0.01, 0.05, 0.1, 0.15]
    fixed_scenario = {
        'pa': [0.1, 0.3, 0.8],
        'sdu_size': args.l_sdu,
        'min_ues': 5,  # 固定用户数
        'max_ues': 5
    }
    
    all_error_results = {}
    
    for error_rate in error_rates:
        print(f"\n{'-'*60}")
        print(f"Testing Error Rate: {error_rate}")
        print(f"{'-'*60}")
        
        # 创建环境
        eval_env = UplinkEnvironment(
            min_ues=fixed_scenario['min_ues'],
            max_ues=fixed_scenario['max_ues'],
            M=args.m,
            T_steps=args.t_steps,
            TTI=args.tti,
            buffer_size=10e9,
            L_sdu=fixed_scenario['sdu_size'],
            p_a=fixed_scenario['pa'],
            tbl_error_rate=error_rate,  # 使用不同的error rate
            cbl_error_rate=args.cbl_error_rate,
            scheduling="ai",
            language=True
        )
        
        # 测试LLM性能
        avg_results, std_results, raw_results = test_llm_agent(
            bs_agent, ue_agent, eval_env, num_trials=num_trials
        )
        
        # 保存结果
        all_error_results[f"error_{error_rate}"] = {
            'avg_throughput': avg_results['throughput'],
            'std_throughput': std_results['throughput'],
            'avg_fairness': avg_results['fairness'],
            'std_fairness': std_results['fairness'],
            'avg_collision_rate': avg_results['collision_rate'],
            'std_collision_rate': std_results['collision_rate'],
            'error_rate': error_rate
        }
    
    # 打印汇总结果
    print(f"\n{'='*80}")
    print("LLM Agent Error Rate Test Summary")
    print(f"{'='*80}")
    print(f"{'Error Rate':<12} {'Throughput (Mbps)':<20} {'Fairness':<15} {'Collision Rate':<15}")
    print("-" * 62)
    
    for scenario_name, results in all_error_results.items():
        error_rate = results['error_rate']
        throughput_str = f"{results['avg_throughput']:.3f} ± {results['std_throughput']:.3f}"
        fairness_str = f"{results['avg_fairness']:.3f} ± {results['std_fairness']:.3f}"
        collision_str = f"{results['avg_collision_rate']:.3f} ± {results['std_collision_rate']:.3f}"
        
        print(f"{error_rate:<12} {throughput_str:<20} {fairness_str:<15} {collision_str:<15}")
    
    print(f"{'='*80}")
    return all_error_results


def run_comparison_experiments(test_llm=False):
    
    # 初始化配置
    config = Config()
    args = config.parse_args()
    
    # 初始化Accelerator
    accelerator = Accelerator()
    test_u = [2,3,4,5,6,7,8,10]
    # 实验参数 - 使用与训练一致的参数
    test_scenarios = [
        # {'pa': [0.05,0.1,0.1], 'sdu_size': args.l_sdu, 'min_ues': test_u, 'max_ues': test_u, 'name': 'U0.05'},
        # {'pa': [0.15,0.15,0.15], 'sdu_size': args.l_sdu, 'min_ues': test_u, 'max_ues': test_u, 'name': 'U0.15'},
        # {'pa': [0.25,0.25,0.25], 'sdu_size': args.l_sdu, 'min_ues': test_u, 'max_ues': test_u, 'name': 'U0.25'},
        # {'pa': [0.35,0.35,0.35], 'sdu_size': args.l_sdu, 'min_ues': test_u, 'max_ues': test_u, 'name': 'U0.4'},
        # {'pa': [0.65,0.65,0.65], 'sdu_size': args.l_sdu, 'min_ues': test_u, 'max_ues': test_u, 'name': 'U0.75'},
        # {'pa': [0.1,0.3,0.8], 'sdu_size': args.l_sdu, 'min_ues': u, 'max_ues': u, 'name': f'{u}UEs'} for u in test_u
        {'pa': [0.1,0.3,0.8],'M':3,'sdu_size': args.l_sdu,'min_ues': 5, 'max_ues': 5,'name':'M3'},
        {'pa': [0.1,0.3,0.8],'M':5,'sdu_size': args.l_sdu,'min_ues': 5, 'max_ues': 5,'name':'M5'},
        {'pa': [0.1,0.3,0.8],'M':8,'sdu_size': args.l_sdu,'min_ues': 5, 'max_ues': 5,'name':'M8'},
    ]
    
    baseline_methods = ['saloha']
    num_trials = 5
    
    # 存储所有结果
    all_results = {}
    
    print("=" * 80)
    print("LLM AI vs Baseline Methods Comparison")
    print("=" * 80)
    print(f"Number of trials per method: {num_trials}")
    print(f"Test scenarios: {[s['name'] for s in test_scenarios]}")
    print(f"Baseline methods: {baseline_methods}")
    
    # 加载LLM智能体（如果可用）
    bs_agent = None
    ue_agent = None
    llm_available = False
    
    if args.load_bs_path and os.path.exists(args.load_bs_path):
        print(f"\nLoading BS agent from: {args.load_bs_path}")
        bs_agent = Agent(args, "BS", accelerator)
        bs_agent.load_model(args.load_bs_path)
        
        if args.load_ue_path and os.path.exists(args.load_ue_path):
            print(f"Loading UE agent from: {args.load_ue_path}")
            ue_agent = Agent(args, "UE", accelerator)
            ue_agent.load_model(args.load_ue_path)
        
        llm_available = True
        print("LLM agents loaded successfully!")
        
    
    # 对每个测试场景进行实验
    for scenario in test_scenarios:
        scenario_name = scenario['name']
        print(f"\n{'='*60}")
        print(f"Testing Scenario: {scenario_name}")
        print(f"{'='*60}")
        
        all_results[scenario_name] = {}
        
        for method in baseline_methods:           
            # 使用 test_baseline_method 函数进行测试
            all_results[scenario_name][method] = test_baseline_method(
                method, args, scenario, num_trials=num_trials
            )
        
        # 测试LLM方法
        if llm_available:
            print(f"\n--- Testing LLM AI ---")
            eval_env = UplinkEnvironment(
                min_ues=scenario['min_ues'],
                max_ues=scenario['max_ues'],
                M=scenario['M'],
                T_steps=args.t_steps,
                TTI=args.tti,
                buffer_size=10e9,
                L_sdu=scenario['sdu_size'],
                p_a=scenario['pa'],
                tbl_error_rate=0.000,
                cbl_error_rate=args.cbl_error_rate,
                scheduling="ai",
                language=True
            )
            # 使用 test_llm_agent 函数进行测试
            avg_results, std_results, raw_results = test_llm_agent(
                bs_agent, ue_agent, eval_env, num_trials=num_trials
            )
            
            # 将结果转换为与其他方法一致的格式
            llm_results = []
            for i in range(num_trials):
                trial_result = {
                    'throughput': raw_results['throughput'][i],
                    'fairness': raw_results['fairness'][i],
                    'collision_rate': raw_results['collision_rate'][i],
                    'trial': i + 1,
                }
                llm_results.append(trial_result)
            
            # 保存LLM统计结果
            all_results[scenario_name]['llm'] = {
                'avg_throughput': avg_results['throughput'],
                'std_throughput': std_results['throughput'],
                'avg_fairness': avg_results['fairness'],
                'std_fairness': std_results['fairness'],
                'avg_collision_rate': avg_results['collision_rate'],
                'std_collision_rate': std_results['collision_rate'],
                'raw_results': llm_results
            }
    
    # 打印最终结果
    print_final_results(all_results)
    
    # 保存结果到文件
    # save_results_to_file(all_results, args)

    return all_results


def print_final_results(all_results):
    """打印最终比较结果"""
    print("\n" + "="*100)
    print("FINAL COMPARISON RESULTS")
    print("="*100)
    
    for scenario_name, scenario_results in all_results.items():
        print(f"\n--- {scenario_name} ---")
        print(f"{'Method':<12} {'Throughput (Mbps)':<20} {'Fairness Index':<18} {'Collision Rate':<15}")
        print("-" * 65)
        
        # 排序方法以便比较
        methods = ['pf', 'rr', 'saloha']
        if 'llm' in scenario_results:
            methods.append('llm')
        
        for method in methods:
            if method in scenario_results:
                results = scenario_results[method]
                throughput_str = f"{results['avg_throughput']:.3f} ± {results['std_throughput']:.3f}"
                fairness_str = f"{results['avg_fairness']:.3f} ± {results['std_fairness']:.3f}"
                collision_str = f"{results['avg_collision_rate']:.3f} ± {results['std_collision_rate']:.3f}"
                
                print(f"{method.upper():<12} {throughput_str:<20} {fairness_str:<18} {collision_str:<15}")
    
    print("\n" + "="*100)


def save_results_to_file(all_results, args):
    """保存结果到JSON文件"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"comparison_results_{timestamp}.json"
    
    # 准备保存的数据
    save_data = {
        'experiment_info': {
            'timestamp': timestamp,
            'config': {
                'M': args.m,
                'T_steps': args.t_steps,
                'TTI': args.tti,
                'p_a': args.p_a,
                'tbl_error_rate': args.tbl_error_rate,
                'cbl_error_rate': args.cbl_error_rate,
            },
            'num_trials': 5,
            },
        'results': all_results
    }
    
    # 保存到文件
    output_dir = './test_results'
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w') as f:
        json.dump(save_data, f, indent=2)
    
    print(f"\nResults saved to: {filepath}")


if __name__ == "__main__":
    base_seed = 42 
    set_random_seeds(base_seed) 
    
    # 选择测试模式
    test_mode = "full"  # 可选: "full", "llm", "error_rates"
    
    if test_mode == "error_rates":
        print("Running LLM Error Rate Test...")
        
        # 初始化配置和agent
        config = Config()
        args = config.parse_args()
        accelerator = Accelerator()
        
        # 加载LLM智能体
        bs_agent = None
        ue_agent = None
        
        if args.load_bs_path and os.path.exists(args.load_bs_path):
            print(f"Loading BS agent from: {args.load_bs_path}")
            bs_agent = Agent(args, "BS", accelerator)
            bs_agent.load_model(args.load_bs_path)
            
            if args.load_ue_path and os.path.exists(args.load_ue_path):
                print(f"Loading UE agent from: {args.load_ue_path}")
                ue_agent = Agent(args, "UE", accelerator)
                ue_agent.load_model(args.load_ue_path)
            
            # 运行error rate测试
            test_llm_error_rates(bs_agent, ue_agent, args, num_trials=3)
        else:
            print("No LLM agents found! Please check the model paths.")
            
    elif test_mode == "llm":
        print("Running LLM-only test mode...")
        run_comparison_experiments(test_llm=True)
    else:
        print("Running full comparison experiments...")
        run_comparison_experiments(test_llm=False)
