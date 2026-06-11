import torch
import torch.nn as nn
import math


# 定义自注意力
class SelfAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout) #对10%的神经元做一个随机失活，防止过拟合
        self.softmax = nn.Softmax(dim=-1) #将得分转换为概率分布，在最后一个维度进行

    def forward(self, Q, K, V, mask=None):
        # X ：batch,seq_len,d_model
        # batch:一次送到模型的句子个数 ；seq_len: 一个句子中的token数量；d_model:embedding向量的维度
        # Q,query向量 维度：batch,heads,seq_len_q,d_k
        # K,key向量 维度：batch,heads,seq_len_k,d_k
        # V,value向量 维度：batch,heads,seq_len_v,d_v
        # mask的目的是告诉模型哪些位置需要看，哪些位置需要忽略
        d_k = Q.size(-1) #Q的最后一维是对每个query向量的维度，代表我们对每个query进行缩放
        # batch，heads,seq_len_q,d_k， batch，heads,d_k,seq_len_k -> batch，heads,seq_len_q,seq_len_k
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k) # 进行缩放,让模型训练的梯度更稳定
        # 如果提供了mask，则通过mask==0来找到需要屏蔽的位置，masker_fill会将这些位置的得分设置为负无穷，
        # 然后经过softmax之后值会变成0（被忽略）
        # 设置mask==0表示被屏蔽，mask==1则表示当前位置可见
        if mask is not None:
            scores = scores.masked_fill(mask==0,float('-inf'))
        # batch，heads,seq_len_q,seq_len_k 对最后一维进行softmax，即对key进行，得到注意力权重矩阵，对每个query的key权重之和为1
        attn = self.softmax(scores) #对得分进行softmax，得到注意力权重
        attn = self.dropout(attn) #对注意力权重进行dropout，防止过拟合
        # attn: batch，heads,seq_len_q,seq_len_k ; V: batch，heads,seq_len_v,d_v -> attn*V: batch，heads,seq_len_q,d_v
        out = torch.matmul(attn, V) 
        return out, attn

# 定义多头注意力
class MultiHeadAttention(nn.Module):
    def __init__(self,d_model,n_heads,dropout=0.1):
        super().__init__()
        # d_model embdedding的维数512
        # n_heads为多头注意力的头数 8
        # d_model 需要被n_heads 整除 结果为64 
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads # 每个头的维度
        self.n_heads = n_heads

        # 将输入映射到Q K V 三个向量,通过线性映射让模型具有学习能力
        # nn.Linear会随机生成权重矩阵和偏置向量， 因此一开始是完全没有意义的,需要通过训练来学习这些参数，使得模型能够更好地捕捉输入数据的特征和关系
        self.W_q = nn.Linear(d_model, d_model) # query的线性映射,维度不需要改变,方便后续的多头拆分
        self.W_k = nn.Linear(d_model, d_model) # key的线性映射
        self.W_v = nn.Linear(d_model, d_model) # value的线性映射
        self.fc = nn.Linear(d_model, d_model) # 多头拼接后再映射回原来的d_model,让模型融合不同头的信息

        self.attention = SelfAttention(dropout) # 使用我们定义好的自注意力模块
        self.dropout = nn.Dropout(dropout)# 防止过拟合
        self.norm = nn.LayerNorm(d_model) # 用于残差后的归一化

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0) # 获取batch_size的大小
        # q的维度 batch,seq_len,d_model -> batch,seq_len,n_heads,self.d_k -> batch,n_heads,seq_len,d_k -> batch,n_heads,seq_len,self.d_k
        # 交换维度是为了让每个注意力头独立处理整个序列,方便后续计算注意力权重
        # 举例:token向量:[1,2,3,4,5,6,7,8],拆成两个head[1,2,3,4][5,6,7,8]
        # 维度变化: (2,5,8)->(2,5,2,4)->(2,2,5,4)
        Q = self.W_q(q).view(batch_size,-1,self.n_heads,self.d_k).transpose(1,2) # .view 多头拆分; .transpose交换维度  
        K = self.W_k(k).view(batch_size,-1,self.n_heads,self.d_k).transpose(1,2)
        V = self.W_v(v).view(batch_size,-1,self.n_heads,self.d_k).transpose(1,2)

        # 计算注意力
        out, attn = self.attention(Q, K, V, mask) # attn为注意力权重,out为注意力加权后的值

        # out.transpose(1,2):batch,heads,seq_len,d_v ->batch,seq_len_q,heads,d_v -> batch,seq_len,d_model
        # contiguous目的是让tensor在内存中连续存储,避免view的时候产生报错
        # 多头拼接
        out = out.transpose(1,2).contiguous().view(batch_size,-1,self.n_heads*self.d_k) # 将多头的输出拼接起来,得到batch,seq_len,d_model
        out = self.fc(out) # 让输入和输出一致,方便残差连接
        out = self.dropout(out) # 在训练阶段随即丢弃一部分神经元,防止过拟合
        # 残差连接+layernorm
        return self.norm(out + q), attn # 返回输出和注意力权重


# 前馈神经网络FNN,它用来对attention后的每个token,做深层的特征提取
class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff,dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model,d_ff) # 输入维度为d_model,输出为d_ff,512->2048
        self.fc2 = nn.Linear(d_ff,d_model) # 保证第二个线性层输出维度等于第一个线性层的输入维度,为了后续做残差连接
        self.dropout = nn.Dropout(dropout) # 做随机丢弃,防止过拟合
        self.norm = nn.LayerNorm(d_model) # layernorm对最后一维进行归一化

    def forward(self,x):
        # X 形状为batch,seq_len,d_model
        out = self.fc2(self.dropout(torch.relu(self.fc1(x)))) # 先通过第一个线性层,再经过relu激活函数,再经过dropout,最后通过第二个线性层
        return self.norm(out + x)  # 残差目的是为了保留输入的低阶信息,避免训练时信息丢失
        #先经过残差连接,再经过层归一化(为了让模型训练更稳定 能够加快模型收敛)

class EncoderLayer(nn.Module):
    def __init__(self,d_model,n_heads,d_ff,dropout=0.1):
        super().__init__()
        # 多头注意力机制 输入scr实现序列内部信息交互,每个token都可以看到序列中的其他token,从而可以学习到上下文依赖
        self.self_attn = MultiHeadAttention(d_model,n_heads,dropout) # 定义多头自注意力
        # 对每个位置向量独立进行非线性变换,可以提升模型表达能力
        self.ffn = FeedForward(d_model,d_ff,dropout) # 定义前馈神经网络
    # 例： src = [I,love,transformer] -> src = K ; src = Q ; src = V
    def forward(self,src,src_mask=None):
        # src 输入序列张量 形状为batch,seq_len,d_model
        # src_mask pingbipadding的位置,避免模型关注无效token(encoder)  在decoder中 mask用来防止看到未来的词
        # Q K V = src,对输入序列本身进行自注意力计算
        out,_ = self.self_attn(src,src,src,src_mask) 
        # 经过前馈神经网路,每个位置的token都会单独通过两层线性层映射和激活函数,提升模型的表达能力
        out = self.ffn(out)
        # 返回编码后的结果
        return out
    
class DecoderLayer(nn.Module):
    def __init__(self,d_model,n_heads,d_ff,dropout=0.1):
        super().__init__()
        # Mask多头注意力机制
        # 输入tgt(目标序列) 在翻译任务中 已经生成的前几个单词
        # 计算目标序列内部的自注意力,通过mask遮挡住未来的token
        self.self_attn = MultiHeadAttention(d_model,n_heads,dropout) # 定义多头自注意力
        # 交叉注意力,和encoder做交互
        # 输入 Q= 当前解码器的输出,K= V= 来自编码器的memory(原序列上下文信息)
        # 为了将目标序列与原序列进行对齐
        self.cross_attn = MultiHeadAttention(d_model,n_heads,dropout) 
        self.ffn = FeedForward(d_model,d_ff,dropout) # 为了提升模型的表达能力

    def forward(self,tgt, memory, tgt_mask=None, memory_mask=None):
        # tgt 目标序列 ; memory 编码器输出(原序列的表示)
        # tgt_mask: 用来屏蔽未来的token;memory_mask:PAD做掩码

        # 计算目标序列内部的自注意力,未来位置被mask
        out,_ = self.self_attn(tgt,tgt,tgt,tgt_mask) 
        # 将目标序列 和原序列进行交互，Q解码器当前的输出out，K=V=memory（编码器的输出）
        out,_ = self.cross_attn(out,memory,memory,memory_mask) 
        out = self.ffn(out)
        return out
# 定义位置编码，给模型提供位置信息，让模型知道token在序列中的位置 
class PositionalEncoding(nn.Module):
    def __init__(self, d_model,max_len=5000):
        super().__init__()
        # d_model 每个词向量的维度 ；max_len：句子的最大长度
        # 初始化位置编码矩阵 形状为max_len,d_model
        pe = torch.zeros(max_len,d_model)

        # 定义记录每个token位置的索引，0-max_len-1
        # [max_len,1]  方便后续与缩放因子进行相乘
        position = torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
        # div_term 每个维度得到缩放因子 ，torch.arange(0,d_model,2) 生成偶数索引的序列 [0,2,4,...,d_model-2] 对应公式就是2i
        # torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model) = (2i/d_model)*-ln(10000.0)
        div_term = torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
        # 每个token的位置索引 * 每个维度的缩放因子（div_term）再套上sin得到的偶数维度的位置编码值
        pe[:,0::2] = torch.sin(position*div_term) # 偶数维度使用sin函数
        # 每个token的位置索引 * 每个维度的缩放因子（div_term）再套上cos得到的奇数维度的位置编码值
        pe[:,1::2] = torch.cos(position*div_term) # 奇数维度使用cos函数
        # 增加batch，1，max_len，d_model，方便后续与输入embedding进行相加
        pe = pe.unsqueeze(0)
        # 注册为buffer，把位置编码pe存在 模型里面，不参与训练，但是随着模型保存/加载
        self.register_buffer('pe',pe)
    def forward(self,x):
        # x :输入的embedding形状为batch,seq_len,d_model
        seq_len = x.size(1)
        # 让每个token的embedding加上对应位置的编码
        # self.pe[:,:seq_len,:] 取出前seq_len个位置，形状会变成1,seq_len,d_model，可以和输入x对齐
        # x + self.pe[:,:seq_len,:]:batch,seq_len,d_model ： embedding加上位置编码，transformer就可以知道token的顺序
        return x + self.pe[:,:seq_len,:] 

# 编码器跟编码不一样，经过编码器后，每个token都包含了整个序列的信息，
# 包括每个 token 的表示，是它自身信息、位置信息，以及通过 Self-Attention 聚合得到的其他 token 信息的综合表示。
class Encoder(nn.Module):
    def __init__(self, vocab_size,d_model,n_heads,d_ff,num_layers,dropout=0.1,max_len=5000):
        super().__init__()
        # 词嵌入层，vodab_size：词表大小，包含不用token的总数
        # 将输入的token ID(对原始文本分词得到词表，不同词对应不同ID)转换成连续
        self.embedding = nn.Embedding(vocab_size,d_model)
        # 位置编码加入序列中token的位置信息
        self.pos_encoding = PositionalEncoding(d_model,max_len) 

        # 构建编码器的堆叠结构
        # 堆叠num_layers个encoder
        # nn.ModuleList为网络层准备的列表 用来存放多个子模块
        # 列表推导式，用来生成num_layers个encoder
        self.layers = nn.ModuleList([
            EncoderLayer(d_model,n_heads,d_ff,dropout) for _ in range(num_layers)
        ])
    def forward(self,src,src_mask=None):
        # 将输入token ID转换成embedding向量
        # 输出 shape batch,seq_len,d_model
        # 乘上sqrt(d_model)是为了进行缩放，让后续注意力计算更稳定
        out = self.embedding(src) * math.sqrt(self.embedding.embedding_dim)
        # 经过位置编码
        out = self.pos_encoding(out)
        for layer in self.layers:
            out = layer(out,src_mask) 
        return out # 返回编码后的输出 batch,seq_len,d_model
    
class Decoder(nn.Module):
    def __init__(self,vocab_size,d_model,n_heads,num_layers,d_ff,dropout=0.1,max_len=5000):
        super().__init__()
        # 将目标序列的token ID转换成向量 维度为d_model
        self.embedding = nn.Embedding(vocab_size,d_model)
        # 经过位置编码
        self.pos_encoding = PositionalEncoding(d_model,max_len)
        # 定义解码器列表
        self.layers = nn.ModuleList([
            DecoderLayer(d_model,n_heads,d_ff,dropout) for _ in range(num_layers)
        ])
        # 输出投影层 将decoder的输出映射回原词汇表的大小，从而得到 每个token的预测分布
        self.fc_out = nn.Linear(d_model,vocab_size)
    def forward(self,tgt,memory,tgt_mask=None,memory_mask=None):
        # tgt 目标序列 解码器的输入 memory编码器的输出 也叫上下文信息
        # tgt_mask目标序列的mask 用来屏蔽未来的位置   memory_mask:用来屏蔽pad
        out = self.embedding(tgt) * math.sqrt(self.embedding.embedding_dim) 
        # 添加位置编码
        out = self.pos_encoding(out)
        # 逐层经过decoderlayer
        for layer in self.layers:
            out = layer(out,memory,tgt_mask,memory_mask)
        # 将解码器最后一层输出的隐藏向量映射回原词汇表的维度，得到每个token的预测向量
        return self.fc_out(out) 
    
class Transformer(nn.Module):
    def __init__(self,
                 src_vocab, #原语言词表大小
                 tgt_vocab, #目标语言词表大小
                 d_model=512,#embedding向量的维度
                 n_heads=8,#多头注意力头数
                 num_encoder_layers=6,#编码器层数
                 num_decoder_layers=6,#解码器层数
                 d_ff=2048,#ffn隐藏层维度
                 dropout=0.1,#丢弃比例
                 max_len=5000):#最大序列长度
        super().__init__()
        # 编码器 将源语言的token 编码为上下文表示
        self.encoder = Encoder(
            src_vocab,d_model,n_heads,num_encoder_layers,d_ff,dropout,max_len
            )
        # 解码器 根据编码器的输出和目标语言输入生成预测
        self.decoder = Decoder(
            tgt_vocab,d_model,n_heads,num_decoder_layers,d_ff,dropout,max_len
        )
    
    def forward(self,src,tgt,src_mask=None,tgt_mask=None,memory_mask=None):
        # 编码器前向传播 src_mask用来屏蔽pad
        memory = self.encoder(src,src_mask) 
        # 解码器前向传播  tgt_mask用来屏蔽未来token
        out = self.decoder(tgt,memory,tgt_mask,memory_mask)
        # 返回transform输出 batch,seq_len_tgt,tgt_vocab
        return out
    
def generate_mask(size):
    # 防止解码器看到未来的token  size为序列长度
    # torch.triu(torch.ones(size,size),diagonal=1) 生成一个上三角矩阵,不含对角线
    mask = torch.triu(torch.ones(size,size),diagonal=1).bool()
    # 这样做的目的是明确生成了上三角（需要屏蔽的位置），然后通过mask==0得到可见部分
    return mask==0 # True可见，False屏蔽

src_vocab = 10000 # 原语言词表大小
tgt_vocab = 10000 # 目标语言词表大小
# 初始化模型
model = Transformer(src_vocab,tgt_vocab)
src = torch.randint(0,src_vocab,(32,20)) # 原序列 batch_size=32,seq_len=20  每个元素是token ID
tgt = torch.randint(0,tgt_vocab,(32,20)) # 目标序列 batch_size=32,seq_len=20  每个元素是token ID
# tgt.size(1)取目标序列的长度
tgt_mask = generate_mask(tgt.size(1)).to(tgt.device) 
out = model(src,tgt,tgt_mask=tgt_mask) # 前向传播           
# 每个目标token，对应词表中每个词的预测概率
print(out.shape) # 输出形状 batch,seq_len_tgt,tgt_vocab