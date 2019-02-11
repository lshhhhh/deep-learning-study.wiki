# ATRank: An Attention-Based User Behavior Modeling Framework for Recommendation
> 논문: https://arxiv.org/pdf/1711.06632.pdf  
> 코드: https://github.com/jinze1994/ATRank

## Overview
* 이 논문은 "user - object 간의 binary 관계"와 관련하여 설명될 수 있는 **일반적인 user behaviors**에 초점을 맞추고 있다.
* User behavior는 다음과 같이 tuple로 나타낸다.
  * {a=action(behavior type), o=object, t=timestamp}
  * a, t는 atomic feature, o는 object에 해당하는 features
  * Behavior type: `item`, `coupon`, `query` (우리의 경우에는 `clk`, `conv`로 둘 수 있다.)

## Data
* Amazon
  * http://jmcauley.ucsd.edu/data/amazon/
  * 각 user당 behavior sequence (b<sub>1</sub>, b<sub>2</sub>, ..., b<sub>k</sub>, ..., b<sub>n</sub>)
    * Input: Sequence b<sub>1</sub> ~ b<sub>k</sub>
    * Label: b<sub>k+1</sub> (k+1을 예측하기)
  * Train: k = 1, 2, ..., n-2
  * Test: k = n-1
* Model input 만드는 코드는 [`multi/input.py`](https://github.com/jinze1994/ATRank/blob/master/multi/input.py) 참조

## Architecture
<img src="https://cdn-images-1.medium.com/max/2000/1*FRmav7gCL6Rv2HNhB93dHQ.png" width="800">

## Process

* User **U** = {(a<sub>j</sub>, o<sub>j</sub>, t<sub>j</sub>) | j = 1, 2, ..., m}

### Raw Feature Spaces
> 나누기
* **U**를 behavior type에 따라 partition (bg: behavior groups)
  * **G** = {bg<sub>1</sub>, bg<sub>2</sub>, ... , bg<sub>n</sub>}
  * **U** = U<sub>i=1</sub><sup>n</sup> bg<sub>i</sub>

### Behavior Embedding Spaces
> Embedding하기
* 같은 bg<sub>i</sub>에 속한 tuple (a<sub>j</sub>, o<sub>j</sub>, t<sub>j</sub>)들은 같은 embedding building block(f<sub>i</sub>)으로 embed
  * u<sub>ij</sub> = f<sub>i</sub>(a<sub>j</sub>, o<sub>j</sub>, t<sub>j</sub>)
    > i: bg의 index  
    > j: bg<sub>i</sub>에 속한 tuple index (j번째 tuple)

* f<sub>i</sub>
  * **o<sub>j</sub>**: raw features를 embedding 후, concat
  * **a<sub>j</sub>, t<sub>j</sub>**: Temporal(시간) & Behavior Type(행동) Encoding
    * Temporal Encoding (**t<sub>j</sub>**)
      * RNN, CNN을 사용하지 않고도 sequence 시간 정보를 보존하기 위해서는 t<sub>j</sub>를 잘 encoding해야한다.
      * 연속적인 time feature를 바로 encoding하는 것은 어려우므로,
        * -> Bucketize 
          > Continuous -> Categorial  
          > ex) [0, 1), [1, 2), ..., [2<sup>k</sup>, 2<sup>k+1</sup>), .. -> 0, 1, ..., k, ...
        * -> Categorial feature lookups (one-hot encoding)
    * Behavior Type Encoding (**a<sub>j</sub>**)
      * encoding lookup (embedding)
  * u<sub>ij</sub> = emb<sub>i</sub><sup>o</sup>(o<sub>j</sub>) + lookup<sub>i</sub><sup>t</sup>(bucketize<sub>i</sub>(t<sub>j</sub>)) + lookup<sub>i</sub><sup>a</sup>(a<sub>j</sub>)  
      = shape(`feature embedding dim`)  
* 이 layer의 최종 output: **B** = {u<sub>bg<sub>1</sub></sub>, u<sub>bg<sub>2</sub></sub>, ... , u<sub>bg<sub>n</sub></sub>}  
  (이때, u<sub>bg<sub>i</sub></sub> = concat<sub>j</sub>(u<sub>ij</sub>) = shape(`group i의 원소(behavior) 수`, `group i의 feature embedding dim`))
* 코드 ([`multi/model.py`](https://github.com/jinze1994/ATRank/blob/master/multi/model.py))
    ```
    hist_i_emb = tf.concat([
        # a
        tf.nn.embedding_lookup(item_emb_w, self.hist_i_id),
        # o
        tf.nn.embedding_lookup(shop_emb_w, tf.gather(item_feat_shop_list, self.hist_i_id)),
        tf.nn.embedding_lookup(cate_emb_w, tf.gather(item_feat_cate_list, self.hist_i_id)),
        tf.nn.embedding_lookup(brand_emb_w, tf.gather(item_feat_brand_list, self.hist_i_id)),
        tf.nn.embedding_lookup(action_emb_w, self.hist_i_act),
        # t
        tf.one_hot(self.hist_i_time, 12, dtype=tf.float32),
        ], 2)

    hist_q_emb = tf.concat([
        # a
        tf.nn.embedding_lookup(query_emb_w, self.hist_q_id),
        # t
        tf.one_hot(self.hist_q_time, 12, dtype=tf.float32),
        ], 2)

    hist_c_emb = tf.concat([
        # a
        tf.nn.embedding_lookup(coupon_emb_w, self.hist_c_id),
        # o
        tf.nn.embedding_lookup(shop_emb_w, tf.gather(coupon_feat_shop_list, self.hist_c_id)),
        tf.nn.embedding_lookup(cate_emb_w, tf.gather(coupon_feat_cate_list, self.hist_c_id)),
        # t
        tf.one_hot(self.hist_c_time, 12, dtype=tf.float32),
        ], 2)
    ```
* Embedding Sharing
  * Behavior group 간에 embedding sharing을 하는 경우도 있다.
  * 예를 들어, item, coupon behavior의 objects에서 같은 의미를 가지는 것들의 embedding은 sharing이 가능하다.
    * 샵 정보, 카테고리 정보: `shop_emb_w`, `cate_emb_w`
  * 하지만 temporal encoding lookup과 같은 경우에는 sharing하지 않는다. Behavior마다 time이 의미가 다를 수 있기 때문.

### Latent Semantic Spaces
* **B**는 u<sub>bg<sub>i</sub></sub>가 i마다 길이가 다르므로, 모두 같은 길이 vector로 projection한다.  
* **S** = concat<sup>(0)</sup>(F<sub>M<sub>1</sub></sub>(u<sub>bg<sub>1</sub></sub>), F<sub>M<sub>2</sub></sub>(u<sub>bg<sub>2</sub></sub>), ..., F<sub>M<sub>n</sub></sub>(u<sub>bg<sub>n</sub></sub>)) (F<sub>M<sub>i</sub></sub>: group i의 projection 함수)  

* 코드 ([`multi/model.py`](https://github.com/jinze1994/ATRank/blob/master/multi/model.py))
  ```
  i_layer = Dense(self.config['hidden_units'], name='i_layer')
  q_layer = Dense(self.config['hidden_units'], name='q_layer')
  c_layer = Dense(self.config['hidden_units'], name='c_layer')

  hist_i_emb = i_layer(hist_i_emb)
  hist_q_emb = q_layer(hist_q_emb)
  hist_c_emb = c_layer(hist_c_emb)

  hist_emb = tf.concat([hist_i_emb, hist_q_emb, hist_c_emb], 1)
  ```
* **S<sub>k</sub>** = F<sub>P<sub>k</sub></sub>(**S**) (F<sub>P<sub>k</sub></sub>: k번째 semantic space를 만드는 projection 함수)
* 결론적으로, 
  * u<sub>bg<sub>i</sub></sub> = shape(`group i의 원소(behavior) 수`, `group i의 feature embedding dim`)
  * **S<sub>k</sub>** = shape(`모든 일어난 behavior 수`, `k번째 semantic space dim`)

### Self-Attention Layer
> 각 semantic space 안에서의 behavior 관계 capture
* 코드 ([`multi/model.py`#L417](https://github.com/jinze1994/ATRank/blob/master/multi/model.py#L417))
* 참고: [A Brief Overview of Attention Mechanism](https://medium.com/syncedreview/a-brief-overview-of-attention-mechanism-13c578ba9129)

### Downstream Application Network
> Embedding된 user behavior model을 neural network에 적용