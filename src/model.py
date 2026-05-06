from transformers import AutoModelForCausalLM,AutoTokenizer,AutoConfig,LogitsProcessor
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import math

class AlternatingLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, number_token_ids,separator_token: str = ","):
        # 转换为tensor并存储,避免CUDA索引错误
        self.number_token_ids = number_token_ids
        self.number_token_ids_tensor = None  # 延迟初始化,在第一次调用时根据设备创建
        
        self.separator_token_id = tokenizer.encode(separator_token, add_special_tokens=False)[0]
        self.prompt_length = -1

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.prompt_length == -1:
            self.prompt_length = input_ids.shape[-1]
        
        # 延迟初始化tensor,确保在正确的设备上
        if self.number_token_ids_tensor is None:
            self.number_token_ids_tensor = torch.tensor(
                self.number_token_ids, 
                dtype=torch.long, 
                device=scores.device
            )

        batch_size = input_ids.shape[0]
        vocab_size = scores.shape[-1]
        
        # 添加边界检查
        valid_number_ids = self.number_token_ids_tensor[self.number_token_ids_tensor < vocab_size]
        if len(valid_number_ids) == 0:
            raise ValueError(f"No valid token IDs found in number_token_ids")

        generated_ids = input_ids[:, self.prompt_length:]

        mask = torch.full_like(scores, float('-inf'))

        for i in range(batch_size):
            # 获取当前序列的最后一个生成的token
            last_token_id = None
            if generated_ids.shape[-1] > 0:
                last_token_id = generated_ids[i, -1].item()

            # 如果是刚开始生成，或者上一个token是分隔符，那么下一个必须是数字
            if last_token_id is None or last_token_id == self.separator_token_id:
                # 使用tensor索引,避免CUDA错误
                mask[i].index_fill_(0, valid_number_ids, 0)
            # 如果上一个token是数字，那么下一个必须是分隔符
            elif last_token_id in self.number_token_ids:
                if self.separator_token_id < vocab_size:
                    mask[i, self.separator_token_id] = 0
            else:
                # 出现意外的token（理论上不应发生），允许生成分隔符以尝试恢复
                if self.separator_token_id < vocab_size:
                    mask[i, self.separator_token_id] = 0

        return scores + mask

class ValueHeadModuleFn(nn.Module):
    def __init__(self, model_name_or_path: str, model_type: str = "causal",use_bf16: bool = False, quantization_bits: int = None):
        super().__init__()
        self._model_type = model_type
        self._model_name_or_path = model_name_or_path
        self._use_bf16 = use_bf16
        self._quantization_bits = quantization_bits

        self.initialize()
    def initialize(self):    
        config = AutoConfig.from_pretrained(self._model_name_or_path)   
        if hasattr(config,"hidden_size"):
            self._hidden_size = config.hidden_size
        elif hasattr(config,"n_embd"):
            self._hidden_size = config.n_embd
        else:
            raise AttributeError(f"无法从模型配置中获取hiddent_size大小")
       
        load_kwargs = {
            "low_cpu_mem_usage": True,
            "use_cache": False,
        }
        
        if self._quantization_bits == 8:
            from transformers import BitsAndBytesConfig
            load_kwargs.update({
                "device_map": "auto",
                "quantization_config": BitsAndBytesConfig(
                    load_in_8bit=True,
                    load_in_8bit_fp32_cpu_offload=False,
                    bnb_8bit_quant_type="nf4",
                    bnb_8bit_use_double_quant=True,
                    bnb_8bit_compute_dtype=torch.bfloat16 if self._use_bf16 else torch.float16, 
                )
            })
        elif self._quantization_bits == 4:
            from transformers import BitsAndBytesConfig
            load_kwargs.update({
                "device_map": "auto",
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16 if self._use_bf16 else torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
            })
        else:
            model_dtype = torch.float32
            if self._use_bf16:
                if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                    model_dtype = torch.bfloat16
                    print(f"为 {self._model_name_or_path} 启用 bfloat16。")
                else:
                    print(f"警告: 请求为 {self._model_name_or_path} 使用 bfloat16,但当前设备不支持。将使用 float32。")
            load_kwargs["torch_dtype"] = model_dtype

        self.backbone = AutoModelForCausalLM.from_pretrained(
            self._model_name_or_path,
            **load_kwargs
        )
        
        self.value_head_op = torch.nn.Sequential(
            torch.nn.Linear(self._hidden_size, 1024),
            torch.nn.ReLU(), 
            torch.nn.Linear(1024, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 1)
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        #从主干网络获取输出
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask,output_hidden_states=True)
        #获取最后一层的隐层表示 shape: batch_size , seq_len , hidden_size
        last_hidden_state = outputs.hidden_states[-1]
        #获取最后一个token的隐层表示 shape: batch_size , hidden_size
        if self._model_type == "causal":
            model_head = last_hidden_state[:, -1, :]
        else:
            model_head = last_hidden_state[:, 0, :]
        #获取value
        value = self.value_head_op(model_head.to(torch.float32))
        return value

class PolicyModuleFn(nn.Module):
    def __init__(self, model_name_or_path: str, tokenizer: AutoTokenizer,use_bf16: bool = False, quantization_bits: int = None):
        super().__init__()
        self.tokenizer = tokenizer
        load_kwargs = {
            "low_cpu_mem_usage": True,
            "use_cache": False,
        }
        if quantization_bits == 8:
            from transformers import BitsAndBytesConfig
            load_kwargs.update({
                "device_map": "auto",
                "quantization_config": BitsAndBytesConfig(
                    load_in_8bit=True,
                    load_in_8bit_fp32_cpu_offload=False,
                    bnb_8bit_quant_type="nf4",
                    bnb_8bit_use_double_quant=True,
                    bnb_8bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16, 
                )
            })
        elif quantization_bits == 4:
            # 4-bit 量化
            from transformers import BitsAndBytesConfig
            load_kwargs.update({
                "device_map": "auto",
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
            })
        else:
            # 不使用量化
            load_kwargs["torch_dtype"] = torch.float32 if not use_bf16 else torch.bfloat16
            load_kwargs["device_map"] = "auto"  # 确保模型加载到GPU
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            **load_kwargs
        )
    def forward(self, 
            input_ids: torch.Tensor, 
            attention_mask: torch.Tensor,
            temperature: float = 1.0,
            compute_entropy: bool = False,
            constraint_type: str = None,
            M: int = None,
            max_ue_id: int = None,
            is_eval: bool = False
        ):
        measure_latency = True
        if measure_latency:
            avg_latency, _ = self.measure_inference_latency(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            print(f"Current batch inference latency: {avg_latency:.2f}ms")

        # batch_size = input_ids.shape[0]
        input_length = input_ids.shape[1]

        logits_processor_list = []
        
        # 根据约束类型，动态创建并添加LogitsProcessor
        if constraint_type == "ue_bitmap":
            # UE的动作是0和1组成的比特串
            allowed_tokens = ["0", "1"]
            allowed_token_ids = self.tokenizer.convert_tokens_to_ids(allowed_tokens)
            processor = AlternatingLogitsProcessor(self.tokenizer, number_token_ids=allowed_token_ids)
            logits_processor_list.append(processor)
            # 动作长度应等于M+M-1 (M个数字+M-1个分隔符)
            # max_new_tokens = M + M - 1
            max_new_tokens = 1
        
        elif constraint_type == "bs_ids":
            # BS的动作是UE ID（数字）
            # 假设UE ID不超过max_ue_id+1
            allowed_tokens = [''+ str(i) for i in range(max_ue_id)]
            allowed_token_ids = self.tokenizer.convert_tokens_to_ids(allowed_tokens)
            processor = AlternatingLogitsProcessor(self.tokenizer, number_token_ids=allowed_token_ids)
            logits_processor_list.append(processor)
            max_new_tokens = M + M-1
        t0 = time.time()
        # 生成序列
        outputs = self.base_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=1.0,
            top_k=1 if is_eval else 10,
            output_scores=True,
            return_dict_in_generate=True,
            logits_processor=logits_processor_list if logits_processor_list else None,          
            pad_token_id=self.tokenizer.pad_token_id, # 确保pad_token_id已设置以避免警告
        )
        print(f"Generation time: {time.time() - t0} seconds")
        generated_tokens = outputs.sequences[:, input_length:]
        scores = outputs.scores 
        
        if len(scores) == 0:
            raise ValueError("没有生成有效的token")
        
        # 变为: (batch_size, generated_seq_len, vocab_size)
        scores_tensor = torch.stack(scores, dim=0).permute(1, 0, 2)       
        log_probs_dist = torch.nn.functional.log_softmax(scores_tensor, dim=-1)    
        token_log_probs = torch.gather(log_probs_dist, 2, generated_tokens.unsqueeze(-1)).squeeze(-1)
        sentence_log_probs = token_log_probs.sum(dim=1)

        sentence_entropies = None
        if compute_entropy:
            probs_dist = torch.nn.functional.softmax(scores_tensor, dim=-1)
            entropies = -(log_probs_dist * probs_dist).sum(dim=-1)
            sentence_entropies = entropies.mean(dim=1)
            
        return generated_tokens, sentence_log_probs, sentence_entropies,token_log_probs
    def measure_inference_latency(self, input_ids, attention_mask, num_warmup=3, num_iterations=10):
        """
        精确测量模型推理时延
        """
        self.base_model.eval()
        
        # 预热
        with torch.no_grad():
            for _ in range(num_warmup):
                _ = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        
        # 正式测量
        latencies = []
        with torch.no_grad():
            for _ in range(num_iterations):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                start_time = time.perf_counter()
                _ = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    
                end_time = time.perf_counter()
                latencies.append((end_time - start_time) * 1000)  # 转换为毫秒
        
        avg_latency = sum(latencies) / len(latencies)
        print(f"Average inference latency: {avg_latency:.2f}ms")
        print(f"Min latency: {min(latencies):.2f}ms")
        print(f"Max latency: {max(latencies):.2f}ms")
        
        return avg_latency, latencies   
    def compute_log_probs_and_entropy(
            self, input_ids: torch.Tensor, 
            attention_mask: torch.Tensor, 
            target_sequences: torch.Tensor,
            pad_token_id
        ):
        """
        改进版：更robust地计算log_probs，正确处理left padding
        """
        full_sequences = torch.cat([input_ids, target_sequences], dim=1)

        target_attention_mask = (target_sequences != pad_token_id).long()
        full_attention_mask = torch.cat([attention_mask, target_attention_mask], dim=1)

        outputs = self.base_model(
            input_ids=full_sequences,
            attention_mask=full_attention_mask,
            return_dict=True
        )

        # 关键修复：正确切分logits
        # outputs.logits shape: [batch_size, full_seq_len, vocab_size]
        # 我们需要预测target_sequences的logits
        # 对于每个target token，使用它前一个位置的logit来预测
        prompt_len = input_ids.shape[1]
        target_len = target_sequences.shape[1]
        
        # target_logits: [batch_size, target_len, vocab_size]
        # 取从prompt最后一个位置到target倒数第二个位置的logits
        target_logits = outputs.logits[:, prompt_len-1:prompt_len+target_len-1, :]
        
        log_probs = torch.log_softmax(target_logits, dim=-1)
        probs = torch.softmax(target_logits, dim=-1)
        
        # [batch_size, target_len]
        token_log_probs = torch.gather(log_probs, 2, target_sequences.unsqueeze(-1)).squeeze(-1)

        # [batch_size, target_len]
        entropies = -(probs * log_probs).sum(dim=-1)

        # 创建mask，只计算非padding部分
        loss_mask = (target_sequences != pad_token_id).float()
        
        # 应用mask
        token_log_probs = token_log_probs * loss_mask
        entropies = entropies * loss_mask
        
        # 求和时考虑mask
        sentence_log_probs = token_log_probs.sum(dim=1)  # [batch_size]
        sentence_entropies = entropies.sum(dim=1) / loss_mask.sum(dim=1).clamp(min=1)  # [batch_size]

        return sentence_log_probs, sentence_entropies


# ============================================================================
# Non-LLM Baseline: Transformer with Random Initialization
# ============================================================================

class PositionalEncoding(nn.Module):
    """标准的位置编码"""
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
        """
        x = x + self.pe[:x.size(1)].transpose(0, 1)
        return self.dropout(x)


class NonLLMTransformerDecoder(nn.Module):
    """
    Non-LLM baseline: A Transformer decoder-only model with variable-length state input
    """
    def __init__(self, 
                 ue_feature_dim: int,  # dim of each UE
                 global_feature_dim: int, # dim of global features
                 action_vocab_size: int,
                 d_model: int = 256,
                 nhead: int = 8,
                 num_layers: int = 6,
                 dim_feedforward: int = 1024,
                 dropout: float = 0.1,
                 max_seq_len: int = 512,
                 bos_token_id: int = 0):
        super().__init__()
        
        self.d_model = d_model
        self.action_vocab_size = action_vocab_size
        self.bos_token_id = bos_token_id
        
        # Encoders
        self.ue_encoder = nn.Sequential(
            nn.Linear(ue_feature_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )
        
        self.global_encoder = nn.Sequential(
            nn.Linear(global_feature_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )
        
        # Action embedding
        self.action_embedding = nn.Embedding(action_vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_len)
        
        # Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        self.output_projection = nn.Linear(d_model, action_vocab_size)
        
        self._init_weights()
    
    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=0.5)
            elif p.dim() == 1:
                if "norm" in name and "weight" in name:
                    nn.init.ones_(p)
                else:
                    nn.init.zeros_(p)
    
    def forward(self, 
                ue_features: torch.Tensor,     # [batch, num_ues, ue_dim]
                global_features: torch.Tensor, # [batch, global_dim]
                action_sequence: torch.Tensor = None, 
                max_length: int = None):
        
        # Encode inputs to memory
        # [batch, num_ues, d_model]
        ue_emb = self.ue_encoder(ue_features)
        
        # [batch, 1, d_model]
        global_emb = self.global_encoder(global_features).unsqueeze(1)
        
        # Memory: [batch, 1+num_ues, d_model] (Global is 0-th token)
        memory = torch.cat([global_emb, ue_emb], dim=1)
        
        if action_sequence is not None:
            return self._forward_train(memory, action_sequence)
        else:
            return self._generate(memory, max_length)
    
    def _forward_train(self, memory: torch.Tensor, action_sequence: torch.Tensor):
        # Embed actions
        action_emb = self.action_embedding(action_sequence) * math.sqrt(self.d_model)
        action_emb = self.pos_encoder(action_emb)
        
        tgt_len = action_sequence.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(action_sequence.device)
        
        output = self.transformer_decoder(
            tgt=action_emb,
            memory=memory,
            tgt_mask=causal_mask
        )
        return self.output_projection(output)
    
    def _generate(self, memory: torch.Tensor, max_length: int, temperature: float = 1.0, top_k: int = 10):
        batch_size = memory.size(0)
        device = memory.device
        
        # Determine strict vocab constraints
        current_num_ues = memory.size(1) - 1
        
        separator_id = self.action_vocab_size - 2
        
        generated = torch.full((batch_size, 1), self.bos_token_id, dtype=torch.long, device=device)
        
        for _ in range(max_length - 1):
            action_emb = self.action_embedding(generated) * math.sqrt(self.d_model)
            action_emb = self.pos_encoder(action_emb)
            
            tgt_len = generated.size(1)
            causal_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(device)
            
            output = self.transformer_decoder(
                tgt=action_emb,
                memory=memory,
                tgt_mask=causal_mask
            )
            
            logits = self.output_projection(output[:, -1, :]) / temperature
            
            # --- Strict Constraints ---
            current_len = generated.size(1)
            mask = torch.full_like(logits, float('-inf'))
            
            if current_len % 2 == 1:
                # Expecting UE ID (odd position: 1, 3, 5...)
                valid_range = min(current_num_ues, logits.size(-1))
                mask[:, :valid_range] = 0
            else:
                # Expecting Separator (even position: 2, 4...)
                if separator_id < logits.size(-1):
                    mask[:, separator_id] = 0
            
            logits = logits + mask
            # --------------------------

            if top_k > 0:
                v, i = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = torch.full_like(logits, -1e10).scatter_(1, i, v)
            
            logits = torch.clamp(logits, min=-20, max=20)
            probs = F.softmax(logits, dim=-1)
            
            if torch.isnan(probs).any() or torch.isinf(probs).any():
                probs = torch.ones_like(probs) / probs.size(-1)
            
            next_token = torch.multinomial(probs.clamp(min=1e-8), 1).clamp(0, self.action_vocab_size-1)
            generated = torch.cat([generated, next_token], dim=1)
        
        return generated

    def compute_log_probs_and_entropy(self, 
                                      ue_features: torch.Tensor,
                                      global_features: torch.Tensor,
                                      action_sequence: torch.Tensor):
        input_seq = action_sequence[:, :-1]
        target_seq = action_sequence[:, 1:]
        
        logits = self.forward(ue_features, global_features, input_seq)
        logits = torch.clamp(logits, min=-20, max=20)
        
        log_probs = F.log_softmax(logits, dim=-1)
        probs = F.softmax(logits, dim=-1)
        
        token_log_probs = torch.gather(log_probs, 2, target_seq.unsqueeze(-1)).squeeze(-1)
        entropies = -(probs * log_probs).sum(dim=-1)
        
        return token_log_probs.sum(dim=1), entropies.mean(dim=1)



class NonLLMValueHead(nn.Module):
    """
    Non-LLM baseline的价值函数网络
    使用Transformer Encoder处理变长状态
    """
    def __init__(self, 
                 ue_feature_dim: int,
                 global_feature_dim: int,
                 d_model: int = 256,
                 nhead: int = 8,
                 num_layers: int = 4,
                 dim_feedforward: int = 1024,
                 dropout: float = 0.1):
        super().__init__()
        
        self.d_model = d_model
        
        # Encoders
        self.ue_encoder = nn.Sequential(
            nn.Linear(ue_feature_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )
        
        self.global_encoder = nn.Sequential(
            nn.Linear(global_feature_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Value prediction head (based on pool of embeddings)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=0.5)
            elif p.dim() == 1:
                if "norm" in name and "weight" in name:
                    nn.init.ones_(p)
                else:
                    nn.init.zeros_(p)
    
    def forward(self, ue_features: torch.Tensor, global_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ue_features: [batch, num_ues, ue_dim]
            global_features: [batch, global_dim]
        
        Returns:
            value: [batch, 1]
        """
        ue_emb = self.ue_encoder(ue_features) # [batch, num_ues, d_model]
        global_emb = self.global_encoder(global_features).unsqueeze(1) # [batch, 1, d_model]
        
        # Concat: [B, 1+N, D]
        x = torch.cat([global_emb, ue_emb], dim=1)
        
        # Transformer encode
        x = self.transformer_encoder(x)
        
        # Use the first token (global context enhanced by UEs) for value prediction
        global_repr = x[:, 0, :]
        
        return self.value_head(global_repr)


class NonLLMPolicyModule(nn.Module):
    """
    Non-LLM Policy Module的包装类
    提供与PolicyModuleFn类似的接口
    """
    def __init__(self, 
                 ue_feature_dim: int,
                 global_feature_dim: int,
                 action_vocab_size: int,
                 d_model: int = 256,
                 nhead: int = 8,
                 num_layers: int = 6,
                 dim_feedforward: int = 1024,
                 dropout: float = 0.1,
                 bos_token_id: int = 0):
        super().__init__()
        
        self.base_model = NonLLMTransformerDecoder(
            ue_feature_dim=ue_feature_dim,
            global_feature_dim=global_feature_dim,
            action_vocab_size=action_vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            bos_token_id=bos_token_id
        )
        
        self.ue_feature_dim = ue_feature_dim
        self.global_feature_dim = global_feature_dim
        self.action_vocab_size = action_vocab_size
        self.bos_token_id = bos_token_id
    
    def forward(self, 
                ue_features: torch.Tensor,
                global_features: torch.Tensor,
                temperature: float = 1.0,
                compute_entropy: bool = False,
                max_new_tokens: int = 10,
                is_eval: bool = False):
        """
        生成动作序列
        """
        batch_size = ue_features.size(0)
        
        # Generate sequences
        top_k = 1 if is_eval else 10
        generated_sequences = self.base_model._generate(
            torch.cat([
                self.base_model.global_encoder(global_features).unsqueeze(1),
                self.base_model.ue_encoder(ue_features)
            ], dim=1),
            max_length=max_new_tokens,
            temperature=temperature,
            top_k=top_k
        )
        
        # Compute log probs and entropy
        log_probs, entropies = self.base_model.compute_log_probs_and_entropy(
            ue_features, global_features, generated_sequences
        )
        
        # Compute token-level log probs
        logits = self.base_model.forward(ue_features, global_features, generated_sequences)
        log_probs_dist = F.log_softmax(logits, dim=-1)
        token_log_probs = torch.gather(
            log_probs_dist,
            2,
            generated_sequences.unsqueeze(-1)
        ).squeeze(-1)
        
        sentence_entropies = entropies if compute_entropy else None
        
        return generated_sequences, log_probs, sentence_entropies, token_log_probs
    
    def compute_log_probs_and_entropy(self, 
                                      ue_features: torch.Tensor,
                                      global_features: torch.Tensor,
                                      target_sequences: torch.Tensor):
        return self.base_model.compute_log_probs_and_entropy(ue_features, global_features, target_sequences)


class NonLLMValueModule(nn.Module):
    """
    Non-LLM Value Module的包装类
    """
    def __init__(self, 
                 ue_feature_dim: int,
                 global_feature_dim: int,
                 hidden_dims: list = [512, 512, 256]):
        super().__init__()
        
        # In this new architecture, hidden_dims is only relevant for the head if we wanted to change MLP size
        # But we use fixed d_model.
        
        self.value_head = NonLLMValueHead(
            ue_feature_dim=ue_feature_dim,
            global_feature_dim=global_feature_dim
        )
        
        self.ue_feature_dim = ue_feature_dim
    
    def forward(self, ue_features: torch.Tensor, global_features: torch.Tensor) -> torch.Tensor:
        return self.value_head(ue_features, global_features)
        
    