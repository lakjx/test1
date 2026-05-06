#!/bin/bash


python test_gpt2_ppo.py --mode tradeoff --alpha_throughput 1 --alpha_fairness 0.3 --exp_name tradeoff_alpha_th1.0_fair0.3V2

python test_gpt2_ppo.py --mode tradeoff --alpha_throughput 1 --alpha_fairness 0.4 --exp_name tradeoff_alpha_th1.0_fair0.4V2
python test_gpt2_ppo.py --mode tradeoff --alpha_throughput 1 --alpha_fairness 0.5 --exp_name tradeoff_alpha_th1.0_fair0.5V2

python test_gpt2_ppo.py --mode tradeoff --alpha_throughput 1 --alpha_fairness 0.6 --exp_name tradeoff_alpha_th1.0_fair0.6V2
python test_gpt2_ppo.py --mode tradeoff --alpha_throughput 1 --alpha_fairness 0.7 --exp_name tradeoff_alpha_th1.0_fair0.7V2

# python test_gpt2_ppo.py --mode tradeoff --alpha_throughput 1 --alpha_fairness 0.8 --exp_name tradeoff_alpha_th1.0_fair0.8V2

# python test_gpt2_ppo.py --mode tradeoff --alpha_throughput 1 --alpha_fairness 1 --exp_name tradeoff_alpha_th1.0_fair1.0

# echo "==================================================================="
# python test_gpt2_ppo.py --mode tradeoff --alpha_throughput 1 --alpha_fairness 1.5 --exp_name tradeoff_alpha_th1.0_fair1.5
# python test_gpt2_ppo.py --mode tradeoff --alpha_throughput 1 --alpha_fairness 1.8 --exp_name tradeoff_alpha_th1.0_fair1.8

# echo "==================================================================="
# python test_gpt2_ppo.py --mode tradeoff --alpha_throughput 1 --alpha_fairness 2 --exp_name tradeoff_alpha_th1.0_fair2.0


