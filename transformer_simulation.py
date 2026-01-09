import numpy as np
import json

class TransformerSimulation:
    def __init__(self, vocab_size=10000, embedding_dim=512, max_seq_length=50, num_heads=8, d_ff=2048):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_seq_length = max_seq_length
        self.num_heads = num_heads
        self.d_ff = d_ff
        
        # 初始化模型参数
        self.word_embedding = np.random.randn(vocab_size, embedding_dim)
        self.W_q = np.random.randn(embedding_dim, embedding_dim)
        self.W_k = np.random.randn(embedding_dim, embedding_dim)
        self.W_v = np.random.randn(embedding_dim, embedding_dim)
        self.W_o = np.random.randn(embedding_dim, embedding_dim)
        self.W_1 = np.random.randn(embedding_dim, d_ff)
        self.W_2 = np.random.randn(d_ff, embedding_dim)
        self.W_out = np.random.randn(embedding_dim, vocab_size)
        self.b_1 = np.zeros(d_ff)
        self.b_2 = np.zeros(embedding_dim)
        self.b_out = np.zeros(vocab_size)
        
        # 加载示例词汇表
        try:
            with open('vocab_example.json', 'r', encoding='utf-8') as f:
                self.vocab = json.load(f)
        except FileNotFoundError:
            # 如果词汇表文件不存在，使用默认简单词汇表
            self.vocab = {
                '<pad>': 0,
                '<unk>': 1,
                '<start>': 2,
                '<end>': 3,
                'hello': 4,
                'world': 5,
                'this': 6,
                'is': 7,
                'a': 8,
                'transformer': 9,
                'example': 10
            }
        self.vocab_inv = {v: k for k, v in self.vocab.items()}
    
    def save_to_file(self, step, name, data):
        """将每个阶段的产物保存到按顺序编号的文件中"""
        filename = f"{step:02d}_{name}.json"
        
        # 处理numpy数组
        if isinstance(data, np.ndarray):
            if data.ndim == 1:
                data_list = data.tolist()
            else:
                data_list = data.tolist()
        elif isinstance(data, list):
            data_list = data
        else:
            data_list = data
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                'step': step,
                'name': name,
                'data': data_list,
                'shape': data.shape if isinstance(data, np.ndarray) else None
            }, f, ensure_ascii=False, indent=2)
        print(f"Saved {filename}")
    
    def tokenize(self, text):
        """分词功能"""
        # 简单分词示例
        tokens = text.lower().split()
        # 添加特殊标记
        tokens = ['<start>'] + tokens + ['<end>']
        return tokens
    
    def token_to_id(self, tokens):
        """将分词结果转换为词ID"""
        token_ids = []
        for token in tokens:
            if token in self.vocab:
                token_ids.append(self.vocab[token])
            else:
                token_ids.append(self.vocab['<unk>'])
        
        # 填充到最大序列长度
        if len(token_ids) < self.max_seq_length:
            token_ids += [self.vocab['<pad>']] * (self.max_seq_length - len(token_ids))
        else:
            token_ids = token_ids[:self.max_seq_length]
        
        return token_ids
    
    def embedding(self, token_ids):
        """词嵌入功能"""
        token_ids_np = np.array(token_ids)
        embedded = self.word_embedding[token_ids_np]
        return embedded
    
    def positional_encoding(self, embedded):
        """位置编码功能"""
        seq_length = embedded.shape[0]
        position = np.arange(seq_length)[:, np.newaxis]
        div_term = np.exp(np.arange(0, self.embedding_dim, 2) * (-np.log(10000.0) / self.embedding_dim))
        
        pos_encoding = np.zeros((seq_length, self.embedding_dim))
        pos_encoding[:, 0::2] = np.sin(position * div_term)
        pos_encoding[:, 1::2] = np.cos(position * div_term)
        
        return embedded + pos_encoding
    
    def layer_normalization(self, x):
        """层归一化功能"""
        mean = np.mean(x, axis=-1, keepdims=True)
        std = np.std(x, axis=-1, keepdims=True) + 1e-6
        return (x - mean) / std
    
    def softmax(self, x, axis=-1):
        """实现softmax函数"""
        e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e_x / e_x.sum(axis=axis, keepdims=True)
    
    def scaled_dot_product_attention(self, Q, K, V):
        """缩放点积注意力机制"""
        matmul_qk = np.dot(Q, K.T) / np.sqrt(self.embedding_dim)
        attention_weights = self.softmax(matmul_qk, axis=-1)
        output = np.dot(attention_weights, V)
        return output, attention_weights
    
    def multi_head_attention(self, x):
        """多头注意力机制"""
        # 线性变换得到Q, K, V
        Q = np.dot(x, self.W_q)
        K = np.dot(x, self.W_k)
        V = np.dot(x, self.W_v)
        
        # 分割为多个头
        d_k = self.embedding_dim // self.num_heads
        Q = Q.reshape(-1, self.num_heads, d_k).transpose(1, 0, 2)
        K = K.reshape(-1, self.num_heads, d_k).transpose(1, 0, 2)
        V = V.reshape(-1, self.num_heads, d_k).transpose(1, 0, 2)
        
        # 计算每个头的注意力
        heads = []
        attention_weights_list = []
        for i in range(self.num_heads):
            head, attn_weights = self.scaled_dot_product_attention(Q[i], K[i], V[i])
            heads.append(head)
            attention_weights_list.append(attn_weights)
        
        # 拼接所有头
        heads_concat = np.concatenate(heads, axis=-1)
        
        # 输出线性变换
        multi_head_output = np.dot(heads_concat, self.W_o)
        
        return multi_head_output, attention_weights_list
    
    def feed_forward(self, x):
        """前馈神经网络"""
        ff1 = np.maximum(0, np.dot(x, self.W_1) + self.b_1)  # ReLU激活
        ff2 = np.dot(ff1, self.W_2) + self.b_2
        return ff2
    
    def output_layer(self, x):
        """输出层"""
        logits = np.dot(x, self.W_out) + self.b_out
        probabilities = self.softmax(logits, axis=-1)
        predictions = np.argmax(probabilities, axis=-1)
        return logits, probabilities, predictions
    
    def id_to_token(self, token_ids):
        """将词ID转换为分词结果"""
        tokens = []
        for idx in token_ids:
            if idx in self.vocab_inv:
                tokens.append(self.vocab_inv[idx])
            else:
                tokens.append('<unk>')
        return tokens
    
    def run_simulation(self, input_text):
        """运行完整的transformer模拟流程"""
        print(f"Input text: {input_text}")
        
        # 阶段1: 分词
        step = 1
        tokens = self.tokenize(input_text)
        self.save_to_file(step, "tokenization", tokens)
        print(f"Step {step} - Tokenization: {tokens}")
        
        # 阶段2: 词ID转换
        step = 2
        token_ids = self.token_to_id(tokens)
        self.save_to_file(step, "token_ids", token_ids)
        print(f"Step {step} - Token IDs: {token_ids}")
        
        # 阶段3: 词嵌入
        step = 3
        embedded = self.embedding(token_ids)
        self.save_to_file(step, "word_embedding", embedded)
        print(f"Step {step} - Word Embedding shape: {embedded.shape}")
        
        # 阶段4: 位置编码
        step = 4
        pos_encoded = self.positional_encoding(embedded)
        self.save_to_file(step, "positional_encoding", pos_encoded)
        print(f"Step {step} - Positional Encoding shape: {pos_encoded.shape}")
        
        # 阶段5: 多头注意力
        step = 5
        attention_output, attention_weights = self.multi_head_attention(pos_encoded)
        self.save_to_file(step, "attention_output", attention_output)
        self.save_to_file(step, "attention_weights_head_0", attention_weights[0])
        print(f"Step {step} - Attention Output shape: {attention_output.shape}")
        
        # 阶段6: 注意力残差连接和层归一化
        step = 6
        attention_residual = pos_encoded + attention_output
        attention_norm = self.layer_normalization(attention_residual)
        self.save_to_file(step, "attention_norm", attention_norm)
        print(f"Step {step} - Attention Layer Norm shape: {attention_norm.shape}")
        
        # 阶段7: 前馈神经网络
        step = 7
        ff_output = self.feed_forward(attention_norm)
        self.save_to_file(step, "feed_forward_output", ff_output)
        print(f"Step {step} - Feed Forward Output shape: {ff_output.shape}")
        
        # 阶段8: 前馈残差连接和层归一化
        step = 8
        ff_residual = attention_norm + ff_output
        ff_norm = self.layer_normalization(ff_residual)
        self.save_to_file(step, "ff_norm", ff_norm)
        print(f"Step {step} - Feed Forward Layer Norm shape: {ff_norm.shape}")
        
        # 阶段9: 输出层
        step = 9
        logits, probabilities, predictions = self.output_layer(ff_norm)
        self.save_to_file(step, "logits", logits)
        self.save_to_file(step, "probabilities", probabilities)
        self.save_to_file(step, "predictions", predictions.tolist())
        print(f"Step {step} - Predictions shape: {predictions.shape}")
        
        # 阶段10: 预测结果转换为文本
        step = 10
        predicted_tokens = self.id_to_token(predictions)
        self.save_to_file(step, "predicted_tokens", predicted_tokens)
        print(f"Step {step} - Predicted Tokens: {predicted_tokens}")
        
        # 生成最终输出
        final_output = ' '.join([token for token in predicted_tokens if token not in ['<pad>', '<start>', '<end>']])
        self.save_to_file(11, "final_output", final_output)
        print(f"Final Output: {final_output}")
        
        return final_output

# 运行模拟
if __name__ == "__main__":
    transformer = TransformerSimulation()
    input_text = "Hello world this is a transformer example"
    transformer.run_simulation(input_text)
