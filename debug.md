# 记录一下这个项目遇到的bug与debug过程，顺便可以当作一个项目的复盘吧

## 数据

-使用 user 特征和 item 特征， 特征有稀疏特征（如ID类，性别，年龄），数组特征（如用户兴趣标签，物品标签），连续特征（如用户活跃度，物品热度）item特征还有独有的多模态的嵌入（可选多种不同维度的多模态）

-怎么得到多模态embedding的？题目给的，通过LLM进行嵌入表示得到

- 所有ID经过映射变成统一的re_id，例如用户ID，物品ID，物品多模态表征ID

## 模型

### baseline

SASRec范式，LLM时代的序列推荐baseline
本质还是判别类推荐，对给定的user，item和context，利用user embedding 和 candidate item embedding做内积，生成一个概率

- user features和item features分别embedding，然后再分别自身concat后经过MLP变成token的embedding，而不是user和item聚合成一个token。然后user token放在序列开头，item token经过左padding后得到输入序列

- 序列经过SASRec输出一个代表user的embedding。训练时顺便得到item的DNN embedding参数，训练过程的Loss是预测下一个token，但只有下一个位置是item的token才计入loss

- 推理过程中，candidate item通过之前训练得到的itemDNN，逐个按特征生成对应的embedding然后储存起来。然后经过SASRec推理得到的user embedding在candidate向量库中通过Faiss检索到最近的top-k个向量

### RQ-VAE(RQ-KMeans)

- codebook训练的forward问题，KMeans只起到一个初始化的作用，不是每次forward都要KMeans初始化，也不是用kMeans代替梯度传播训练（注，现在用的是RQ-KMeans构建。因为RQ-KMeans训练更稳定，不需要Encoder，Decoder以及梯度传递过程，RQ-VAE的梯度不稳定难训练，很难扩大codebook每一层的size；还有RQ-KMeans本身输入的是embedding，而不是靠自己Encoder，这样的话，如果Embedding是提前训好的高质量embedding，而不是通过Encoder再编码一次，效果也会比RQ-VAE好；RQ-KMeans也更容易进行重分配，因为codebook中的embedding来自输入，而不是RQ-VAE的encoder后的embedding。RQ-VAE也有好处，可能学到更好的非线性离散表征）
- STE，利用恒等变化近似从codebook中找离残差向量最近的那个向量，也就是loss对encoder之后的向量的梯度等于对decoder之前的码本中的向量的梯度
- 训练过程没有把曝光和点击分开，把这两种行为都计入loss了，这样会导致训练与测评目标不一致。只计入click的item的loss，曝光但未点击的作为负向loss。同时考虑到item是sid表示，loss是对每个sid计算ce后累加
- 输入序列是 [user token, [sid1, sid2, sid3,action type], [sid1, sid2, sid3, action type], ...,[sid1, sid2, sid3, action type]]，每个sid都是一个token，每个行为之间显式加入一个[SEP]token，然后自回归输出sid
- **encoder + decoder** or **decoder-only**。只有decoder only能一次前向监督多个位置。encoder-decoder需要依赖拆成一个个样本的json。encoder-decoder架构参考onerec，使用多模态向量作为codebook的构建，codebook使用RQ-KMeans，大小为三级8192，但没用他的序列表示（user profile + 长期历史，强正反馈样本和近期序列样本倒是用上了）以及强化学习算法ECPO（改造版的GRPO，clip上做了文章）。decoder only架构参考了onepiece。
<!-- - 构建codebook的embedding仅来自于多模态embedding（存疑，要不还是加上item的feature（已加上，一是为了学习更好的特征，因为OnePiece明确说了多模态覆盖不够；二是一定程度上解决数据集中没有多模态embedding物品的冷启动问题））； -->
- 构建codebook的embedding来自于融合的embedding。这个embedding是输入了物品静态稀疏信息，多模态embedding（加物品稀疏信息，一是为了学习更好的特征，因为OnePiece明确说了多模态覆盖不够；二是一定程度上解决数据集中没有多模态embedding物品的冷启动问题）。这个embedding是通过一个对比学习任务学习得到的。将用户序列输入进序列模型中，取next item作为正样本，随机采样作为负样本（基于流行度采样，logQ修正），计算InfoNCE损失。这样做的目的是为了让这个embedding学到更合适的在序列上下文语义，而不是简单的保留主embedding的重构损失（这样的语义只有item的静态信息）。这样得到的embedding去训练codebook，得到的sid更能对齐下游的sid任务。
- 将多模态embedding输入RQ-VAE构建得到sid后，直接把sid作为token输入到sequence model中去，然后这个sid会经过sequence model本身的tokenizer得到它的另一种token_id，然后经过sequence model自己的embedding变成新的embedding，而不是走codebook中的embedding。
- 测试时会碰到无sid的item，冷启动问题，这个时候就设置一个统一的sid，代表未见过的item（注意，sid本身能解决冷启动的问题，但关键是要有这个item的多模态embedding）
- 试了试RQ-KMeans，codebook三级，每级大小8192（学习OneRec），再加上每隔几次迭代就balance一下，冲突率降低了很多。
- 试了试直接用原始多模态embedding进行codebook的构建。一是不全，会出现有item没有分配到sid，然后统一分配到unknown sid的情况，导致后面训练与解码困难；二是冲突率比较高，达到了40%左右。如果用item tower经过InfoNCE训出来的item embedding，由于这个训练过程是next click item，因此学到的embedding是带有协同过滤信号的序列语义的embedding，更好构建SID codebook；同时还能弥补多模态embedding缺失的问题

## 工程

早停，数据读取，多线程
maxlen截断seq时，按照行为序列截断

### baseline

- 正负样本的选择问题，正样本是下一个item，负样本是随机采样一个用户完全没见过的物品

- candidate的冷启动问题，遇到新物品会OOV，这时需要做处理，处理方式为保留数值特征，类别特征置0

- maxlen对齐问题

# RQ-VAE（RQ-KMeans）

- 训练使用自回归范式，直接从原始的seq parquet数据集中读取
- 流式与非流式的loss计算方式不同，自回归范式是[B,L,V]，非流式是[B,V]
- 从sid回退物品id时候，使用beam-search。搜索过程保持合法性检测。同时还可以做前缀缓存。
- loss计算方式是sequence-level的，也就是一个完整序列做输入，向前shift一步做label，然后计算loss，再mask掉不计入loss的action和非click item
- codebook的构建存在大问题，语义重叠度太高了，unique encode只占非常小一部分。embedding各向异性强，局部近邻。需要重点关注。可用长尾分布解释一下。
  - 已经试过加熵辅助loss，效果不行
  - 直接用多模态embeddding进行codebook构建，不经过encoder，decoder也不太行。单一多模态embedding不一定好，可以融合多种多模态embedding以及一些item静态信息（一定程度解决部分item没有多模态embedding的问题）。融合的方式是用重建损失训练，最大程度保留主多模态信息，融合部分item feature
  - codebook训练完后，对含item多的sid bucket进行重分配。重分配流程为分层重分配：选大的bucket（大于某一个阈值），将里面的item先固定sid1，然后搜索近邻的beam_width个sid2（也就是将（sid1，sid2）->（sid1',sid2'）），然后重新将sid2分给搜索到的没有被分配过的sid2。如果冲突率仍然高，就按之前同样的流程重分配整个（sid1，sid2）->（sid1',sid2'）组合
- 测试目标在candidate里面的很少，可能不需要加candidate的约束？还是说这个candidate只是针对竞赛的，本地按这样构建的测试集并不适用？
- 为啥把sid作为token，但embedding不用codebook中现有的embedding，而是让模型自己学一个embedding？
  - 我们把 codebook 当作离散语义 ID 的生成器和召回索引，而不是直接复用 centroid embedding；
  - 因为 centroid 是静态 item embedding 空间的聚类原型，而生成式推荐模型需要在序列条件下学习适配任务的 token 表示。
  - 自学习 token embedding 给模型更大的自由度，可以把 SID 的离散符号映射到模型的 hidden space 中，并通过 next-item/SID prediction 和 InfoNCE 目标端到端优化；
  - codebook 负责降低 item 输出空间和提供可解码的 SID，模型 embedding 负责学习上下文相关的预测语义
- beam_search 
- 为啥backbone换HSTU。大头参数其实都在sparse feature的embedding上，如果按正常的transformer，参数会爆炸多。所以换HSTU（计算公式为 output = RMSNorm(x + out_proj(silu(q(x)k(x)^T + pe(位置，时间) * v(x)) * u(x)))）减少参数量（33倍到14倍）