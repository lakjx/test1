import torch
import argparse
import json

class Config:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description='LLM RL Training Configuration')
        self._setup_arguments()
        self.args = None
    def _setup_arguments(self):
        # Hyperparameters
        self.parser.add_argument('--learning_rate', type=float, default=1e-5,
                               help='Learning rate for training')
        self.parser.add_argument('--gamma', type=float, default=0.99,
                               help='Discount factor')
        self.parser.add_argument('--epsilon_start', type=float, default=1.0,
                               help='Starting epsilon value')
        self.parser.add_argument('--epsilon_end', type=float, default=0.01,
                               help='Ending epsilon value')
        self.parser.add_argument('--epsilon_decay', type=int, default=1000,
                               help='Decay duration for epsilon')
        self.parser.add_argument('--num_episodes', type=int, default=3000,
                               help='Total number of episodes for training')

        
        # Model configuration
        self.parser.add_argument('--llm_model_path', type=str,
                            #    default="./Qwen3-0.6B",
                               default="./Llama-3.2-1B",
                            #    default="./gpt2",
                               help='Path to the LLM model')
        self.parser.add_argument('--tokenizer_path', type=str,
                            #    default="./Qwen3-0.6B",
                               default="./Llama-3.2-1B",
                            #    default="./gpt2",
                               help='Path to the tokenizer')
        self.parser.add_argument('--use_bf16', action='store_true', default=True,
                               help='Use bfloat16 for model weights')
        self.parser.add_argument('--lora_r', type=int, default=8,
                               help='Rank for LoRA adapters')
        self.parser.add_argument('--lora_alpha', type=int, default=16,
                               help='Alpha for LoRA adapters')
        self.parser.add_argument('--lora_dropout', type=float, default=0.1,
                               help='Dropout for LoRA adapters')
        self.parser.add_argument('--use_lora', action='store_true', default=True,
                               help='Whether to use LoRA adapters')
        
        # PPO specific parameters
        self.parser.add_argument('--clip_epsilon', type=float, default=0.2,
                               help='PPO clipping epsilon')
        self.parser.add_argument('--entropy_coef', type=float, default=0.15,
                               help='Entropy coefficient')
        self.parser.add_argument('--value_loss_coef', type=float, default=0.8,
                               help='Value loss coefficient')
        self.parser.add_argument('--ppo_epochs', type=int, default=3,
                               help='Number of PPO epochs')
        self.parser.add_argument('--max_grad_norm', type=float, default=0.5,
                               help='Maximum gradient norm for clipping')
        
        # self.parser.add_argument('--episodes_per_update', type=int, default=10,
        #                        help='Number of episodes per update')
        self.parser.add_argument('--min_episodes_for_update', type=int, default=20,
                                 help='Minimum episodes before performing an update')
        
        # self.parser.add_argument('--buffer_size', type=int, default=100,
        #                        help='Size of the replay buffer')
        self.parser.add_argument('--batch_size', type=int, default=64,
                                   help='Batch size for PPO training')
        
        self.parser.add_argument('--update_frequency_bs', type=int, default=2000,
                               help='Frequency of updates in PPO')
        self.parser.add_argument('--update_frequency_ue', type=int, default=3,
                                   help='Frequency of updates in PPO')
        # Learning rates
        self.parser.add_argument('--actor_lr', type=float, default=5e-5,
                               help='Actor learning rate')
        self.parser.add_argument('--value_lr', type=float, default=5e-5,
                               help='Value learning rate')

        
        # Environment settings
        # self.parser.add_argument('--u', type=int, default=10,
        #                        help='Number of User Equipments')
        self.parser.add_argument('--min_ues', type=int, default=5,
                               help='Minimum number of UEs in a dynamic environment')
        self.parser.add_argument('--max_ues', type=int, default=5,
                               help='Maximum number of UEs in a dynamic environment')

        self.parser.add_argument('--m', type=int, default=5,
                               help='Number of Resource Blocks')
        self.parser.add_argument('--t_steps', type=int, default=24,
                               help='Number of time steps')
        self.parser.add_argument('--tti', type=float, default=5e-4,
                               help='Transmission Time Interval')
        self.parser.add_argument('--l_sdu', type=json.loads, default=[256],
                               help='Length of Service Data Unit')
        self.parser.add_argument(
            '--p_a', 
            nargs='+', 
            type=float,    
            default=[0.5,0.5,0.5],
            help='Arrival probability'
        )
        self.parser.add_argument('--tbl_error_rate', type=float, default=0.0,
                               help='Target Block Error Rate')
        self.parser.add_argument('--cbl_error_rate', type=float, default=0,
                               help='Channel Block Error Rate')
        self.parser.add_argument('--scheduling_method', type=str, default="ai",
                               choices=['ai', 'round_robin', 'max_weight'],
                               help='Scheduling method to use')

        self.parser.add_argument('--use_imitation_learning', action='store_true', default=False,
                    help='Use imitation learning for pretraining')
        self.parser.add_argument('--num_demos', type=int, default=500,
                            help='Number of expert demonstrations to generate')
        self.parser.add_argument('--il_epochs_bs', type=int, default=10,
                            help='Number of imitation learning epochs for BS agent')
        self.parser.add_argument('--il_value_epochs_bs', type=int, default=10,
                            help='Number of value function training epochs for BS agent')
        self.parser.add_argument('--il_actor_lr', type=float, default=1e-4,
                       help='Actor learning rate for imitation learning')
        self.parser.add_argument('--il_value_lr', type=float, default=1e-4,
                            help='Value learning rate for imitation learning')
        #Logging
        self.parser.add_argument('--log_interval', type=int, default=2,
                               help='Interval for logging training progress')
        self.parser.add_argument('--log_dir', type=str, default='./logs_137_v2',
                               help='Directory to save logs')
        
        self.parser.add_argument('--bs_pretrain_episodes', type=int, default=1000,
                               help='Number of episodes to pre-train BS with obedient UEs')
        self.parser.add_argument('--use_pretrained_weights', default=True, action='store_false',
                          help='Use randomly initialized weights instead of pretrained weights')

        #eval
        self.parser.add_argument('--eval_interval', type=int, default=20, help='Interval for evaluation')
        #Save and load model
        self.parser.add_argument('--save_model_path', type=str, default='./models', help='Path to save models')
        self.parser.add_argument('--load_bs_path', type=str, default=None, help='Path to load BS model from')
        self.parser.add_argument('--load_ue_path', type=str, default=None, help='Path to load UE model from')        
        self.parser.add_argument('--save_interval', type=int, default=100, help='Save models every N episodes')

        self.parser.add_argument('--seed', type=int, default=1113, help='Random seed for reproducibility')
        self.parser.add_argument('--exp_name', type=str, default='U5_gpt2-tradeoff', help='Name of the experiment')

    def display_config(self):
        """显示当前配置"""
        if self.args is None:
            self.parse_args()
        
        print("=" * 50)
        print("Configuration Settings")
        print("=" * 50)
        for key, value in vars(self.args).items():
            print(f"{key:25}: {value}")
        print("=" * 50)

    def parse_args(self):
        """解析命令行参数"""
        self.args = self.parser.parse_args()
        return self.args