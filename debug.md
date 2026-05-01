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

- codebook训练的forward问题，KMeans只起到一个初始化的作用，不是每次forward都要KMeans初始化，也不是用kMeans代替梯度传播训练
- STE，利用恒等变化近似从codebook中找离残差向量最近的那个向量，也就是loss对encoder之后的向量的梯度等于对decoder之前的码本中的向量的梯度
- 训练过程没有把曝光和点击分开，把这两种行为都计入loss了，这样会导致训练与测评目标不一致。只计入click的item的loss，曝光但未点击的作为负向loss。同时考虑到item是sid表示，loss是对每个sid计算ce后累加
- 输入序列是 [user token, [sid1, sid2, sid3,action type], [sid1, sid2, sid3, action type], ...,[sid1, sid2, sid3, action type]]，每个sid都是一个token，每个行为之间显式加入一个[SEP]token，然后自回归输出sid
- **encoder + decoder** or **decoder-only**。只有decoder only能一次前向监督多个位置。encoder-decoder需要依赖拆成一个个样本的json。encoder-decoder架构参考onerec，使用多模态向量作为codebook的构建，codebook使用RQ-KMeans，大小为三级8192，但没用他的序列表示（user profile + 长期历史，强正反馈样本和近期序列样本倒是用上了）以及强化学习算法ECPO（改造版的GRPO，clip上做了文章）。decoder only架构参考了onepiece。
- 构建codebook的embedding仅来自于多模态embedding（存疑，要不还是加上item的feature（已加上，一是为了学习更好的特征，因为OnePiece明确说了多模态覆盖不够；二是一定程度上解决数据集中没有多模态embedding物品的冷启动问题））；将多模态embedding输入RQ-VAE构建得到sid后，直接把sid作为token输入到sequence model中去，然后这个sid会经过sequence model本身的tokenizer得到它的另一种token_id，然后经过sequence model自己的embedding变成新的embedding，而不是走codebook中的embedding。
- 测试时会碰到无sid的item，冷启动问题，这个时候就设置一个统一的sid，代表未见过的item（注意，sid本身能解决冷启动的问题，但关键是要有这个item的多模态embedding）
- 试了试RQ-KMeans，codebook三级，每级大小8192（学习OneRec），再加上每隔几次迭代就balance一下，冲突率降低了很多。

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
  - 直接用多模态embeddding进行codebook构建，不经过encoder，decoder也不太行。单一多模态embedding不一定好，可以融合多种多模态embedding
  - 每隔一段epoch之后，进行重分配，平衡codebook
- 测试目标在candidate里面的很少，可能不需要加candidate的约束？还是说这个candidate只是针对竞赛的，本地按这样构建的测试集并不适用？